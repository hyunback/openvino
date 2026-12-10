// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>

#include "intel_gpu/primitives/megakernel.hpp"
#include "primitive_ocl_base.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

constexpr size_t LWS = 256;
constexpr size_t WG_PER_XE_CORE = 4;  // 64 HW threads per Xe core / (LWS / 16) threads per WG
constexpr size_t PHASES_PER_LAYER = 6;
constexpr size_t SYNC_WORDS = 512;
constexpr size_t TRACE_SLOTS = 8;

std::string fp(float v) {
    std::ostringstream s;
    s << std::setprecision(9) << std::scientific << v << "f";
    return s.str();
}

size_t num_wgs(const cldnn::device_info& info) {
    return info.execution_units_count / 8 * WG_PER_XE_CORE;
}

// + attention partials: heads x (nwg / kv_heads) token partitions x (head_dim + 2) f32
size_t scratch_bytes(const MegaKernel::Config& c, size_t nwg) {
    const size_t qd = c.heads * c.head_dim, kvd = c.kv_heads * c.head_dim;
    return 8 * (2 * c.hidden + qd + 2 * kvd + 2 * c.inter) + 2 * (c.inter + qd) + 4 * c.heads * (nwg / c.kv_heads) * (c.head_dim + 2);
}

bool trace_enabled() {
    return std::getenv("OV_GPU_MEGAKERNEL_TRACE") != nullptr;
}

size_t trace_entries(const MegaKernel::Config& c, size_t nwg) {
    return trace_enabled() ? nwg * (PHASES_PER_LAYER * c.layers + 1) * TRACE_SLOTS : 1;
}

// per phase type (median over layers, and sum over layers) from the cycle counters of one decode step
void print_trace(const std::vector<uint64_t>& tr, size_t nwg, size_t layers, double ns_per_cycle) {
    const size_t nph = PHASES_PER_LAYER * layers + 1;
    auto T = [&](size_t w, size_t p, size_t i) { return static_cast<double>(tr[(w * nph + p) * TRACE_SLOTS + i]); };
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const char* names[] = {"P1 rms+qkv", "P2 rope+kv+attention", "P3 o+res", "P4 rms+gate/up", "P5 silu", "P6 down+res", "lm_head"};
    double t0 = 1e300, t1 = 0;
    for (size_t w = 0; w < nwg; ++w) {
        t0 = std::min(t0, T(w, 0, 0));
        t1 = std::max(t1, T(w, nph - 1, 2));
    }
    const double us = ns_per_cycle / 1000.0;
    std::ostringstream o;
    o << std::fixed << std::setprecision(2);
    o << "[megakernel trace] NWG " << nwg << ", kernel span " << (t1 - t0) * us / 1000.0 << " ms (" << ns_per_cycle << " ns/cycle)\n";
    o << "| Phase | span sum ms | span us | prep us | work med us | work max us | tail us | sync us |\n|---|---|---|---|---|---|---|---|\n";
    for (size_t pt = 0; pt <= PHASES_PER_LAYER; ++pt) {
        std::vector<double> span, prep, wmed, wmax, tail, sync;
        for (size_t p = 0; p < nph; ++p) {
            const bool lm = p == nph - 1;
            if ((pt == PHASES_PER_LAYER) != lm || (!lm && p % PHASES_PER_LAYER != pt))
                continue;
            std::vector<double> pr, wk, en;
            double smin = 1e300, emax = 0, nmin = 1e300;
            for (size_t w = 0; w < nwg; ++w) {
                smin = std::min(smin, T(w, p, 0));
                pr.push_back(T(w, p, 1) - T(w, p, 0));
                wk.push_back(T(w, p, 2) - T(w, p, 1));
                en.push_back(T(w, p, 2));
                emax = std::max(emax, T(w, p, 2));
                if (!lm)
                    nmin = std::min(nmin, T(w, p + 1, 0));
            }
            prep.push_back(median(pr));
            wmed.push_back(median(wk));
            wmax.push_back(*std::max_element(wk.begin(), wk.end()));
            tail.push_back(emax - median(en));
            sync.push_back(lm ? 0 : nmin - emax);
            span.push_back((lm ? emax : nmin) - smin);
        }
        double sum = 0;
        for (double v : span)
            sum += v;
        o << "| " << names[pt] << " | " << sum * us / 1000.0 << " | " << median(span) * us << " | " << median(prep) * us << " | " << median(wmed) * us
          << " | " << median(wmax) * us << " | " << median(tail) * us << " | " << median(sync) * us << " |\n";
    }
    // P2 sub steps (phase index 1 in a layer): 1 -> 3 rope (+v write), 3 -> 7 k write (owner), 7 -> 6 attention blocks,
    // 6 -> 4 WG combine + partial write, 4 -> 5 atomic, 5 -> 2 last-WG combine. median WG, and max WG for k write / last combine
    const int seg[6][2] = {{1, 3}, {3, 7}, {7, 6}, {6, 4}, {4, 5}, {5, 2}};
    const char* seg_names[6] = {"rope", "k write", "attn blocks", "wg combine", "atomic", "last combine"};
    std::ostringstream q;
    q << std::fixed << std::setprecision(2) << "[megakernel trace] P2 us:";
    for (int k = 0; k < 6; ++k) {
        std::vector<double> med, mx;
        for (size_t l = 0; l < layers; ++l) {
            const size_t p = l * PHASES_PER_LAYER + 1;
            std::vector<double> v;
            for (size_t w = 0; w < nwg; ++w)
                v.push_back(T(w, p, seg[k][1]) - T(w, p, seg[k][0]));
            med.push_back(median(v));
            mx.push_back(*std::max_element(v.begin(), v.end()));
        }
        q << " " << seg_names[k] << " " << median(med) * us << " (max " << median(mx) * us << ")";
    }
    q << "\n";
    std::cerr << o.str() << q.str() << std::flush;
}

size_t table_entries(const MegaKernel::Config& c) {
    return c.layers * MegaKernel::PER_LAYER + 4;
}

class MegaKernelDecode : public KernelGenerator {
public:
    MegaKernelDecode() : KernelGenerator("megakernel", "decode") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        const auto& c = params.typed_desc<megakernel>()->_config;
        const size_t nwg = num_wgs(params.get_program().get_engine().get_device_info());
        OPENVINO_ASSERT(nwg % c.kv_heads == 0 && c.heads % c.kv_heads == 0, "[GPU] megakernel: unsupported WG / head split");
        jit.make("MK_LWS", LWS);
        jit.make("MK_NWG", nwg);
        jit.make("MK_PPL", PHASES_PER_LAYER);
        jit.make("MK_H", c.hidden);
        jit.make("MK_NQ", c.heads);
        jit.make("MK_NKV", c.kv_heads);
        jit.make("MK_HD", c.head_dim);
        jit.make("MK_I", c.inter);
        jit.make("MK_V", c.vocab);
        jit.make("MK_L", c.layers);
        // TEMP tuning knobs: OV_GPU_MEGAKERNEL_KS="qkv,o,gu,d", OV_GPU_MEGAKERNEL_UNROLL=n
        int ks[4] = {2, 4, 2, 4};
        if (const char* e = std::getenv("OV_GPU_MEGAKERNEL_KS"))
            std::sscanf(e, "%d,%d,%d,%d", &ks[0], &ks[1], &ks[2], &ks[3]);
        const char* un = std::getenv("OV_GPU_MEGAKERNEL_UNROLL");
        jit.make("MK_KS_QKV", ks[0]);
        jit.make("MK_KS_O", ks[1]);
        jit.make("MK_KS_GU", ks[2]);
        jit.make("MK_KS_D", ks[3]);
        jit.make("MK_UNROLL", un ? std::atoi(un) : 4);
        jit.make("MK_EPS", fp(c.rms_eps));
        jit.make("MK_QK_EPS", fp(c.qk_eps));
        jit.make("MK_SCALE", fp(c.attn_scale));
        jit.make("MK_SPIN", 200000000);
        jit.make("MK_TRACE", trace_enabled() ? 1 : 0);
        std::string params_s, names, cases;
        for (size_t i = 0; i < 2 * c.layers; ++i) {
            const auto n = "kv" + std::to_string(i);
            params_s += (i ? ", " : "") + std::string("__global uchar* ") + n;
            names += (i ? ", " : "") + n;
            cases += "case " + std::to_string(i) + ": return " + n + "; ";
        }
        jit.make("MK_KV_PARAMS", params_s);
        jit.make("MK_KV_NAMES", names);
        jit.make("MK_KV_CASES", cases);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        return {};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {}};
    }
};

class MegaKernelImplOCL : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::MegaKernelImplOCL)

    Stage::Ptr decode = make_stage<MegaKernelDecode>();

    MegaKernelImplOCL() : PrimitiveImplOCL(MegaKernelImpl::get_type_info_static()) {}
    MegaKernelImplOCL(const program_node& node, const RuntimeParams& params) : MegaKernelImplOCL() {
        add_stage(decode, params);
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<MegaKernelImplOCL>(this);
    }

    std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        const auto& c = params.typed_desc<megakernel>()->_config;
        const size_t nwg = num_wgs(params.get_program().get_engine().get_device_info());
        return {BufferDescriptor{table_entries(c), ov::element::u64, false, false},
                BufferDescriptor{scratch_bytes(c, nwg), ov::element::u8, false, false},
                BufferDescriptor{SYNC_WORDS, ov::element::u32, false, false},
                BufferDescriptor{trace_entries(c, nwg), ov::element::u64, false, false}};
    }

    cldnn::event::ptr execute(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& instance) override {
        const auto ht0 = std::chrono::steady_clock::now();
        auto hmark = [&](size_t i) { m_host[i] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ht0).count(); };
        kernel_dump_info.clear_entries();
        cldnn::stream& stream = instance.get_network().get_stream();
        const auto& c = instance.get_typed_desc<megakernel>()->_config;
        const auto& params = *instance.get_impl_params();
        const auto& im = instance.get_intermediates_memories();
        OPENVINO_ASSERT(im.size() == 4, "[GPU] megakernel: internal buffers are not allocated");

        const size_t tokens = params.get_input_layout(MegaKernel::IN_HIDDEN).get_shape()[0];
        const auto sampled = params.get_input_layout(MegaKernel::IN_SAMPLED_TOKENS).get_shape();
        const auto past_lens = params.get_input_layout(MegaKernel::IN_PAST_LENS).get_shape();
        OPENVINO_ASSERT(past_lens.size() == 1 && past_lens[0] == 1, "[GPU] megakernel: only one sequence is supported");
        OPENVINO_ASSERT(sampled.size() == 1 && sampled[0] == 1, "[GPU] megakernel: only the last token logits are supported");

        // first use of these internal buffers: zero scratch and barrier/work counters
        if (im[1]->buffer_ptr() != m_scratch || im[2]->buffer_ptr() != m_sync) {
            im[1]->fill(stream, static_cast<unsigned char>(0), {}, true);
            im[2]->fill(stream, static_cast<unsigned char>(0), {}, true);
            m_scratch = im[1]->buffer_ptr();
            m_sync = im[2]->buffer_ptr();
            m_table.clear();
        }

        hmark(0);
        // device pointer table (constants only, built once per internal buffer set): per layer constants, then final norm + lm_head
        if (m_table.empty()) {
            std::vector<uint64_t> table;
            table.reserve(table_entries(c));
            auto ptr = [&](size_t idx) {
                const auto mem = instance.input_memory_ptr(idx);
                OPENVINO_ASSERT(memory_capabilities::is_usm_type(mem->get_allocation_type()), "[GPU] megakernel: input ", idx,
                                " is not a USM allocation (", mem->get_allocation_type(), ")");
                return reinterpret_cast<uint64_t>(mem->buffer_ptr());
            };
            for (size_t l = 0; l < c.layers; ++l)
                for (size_t j = 0; j < MegaKernel::PER_LAYER; ++j)
                    table.push_back(ptr(MegaKernel::IN_LAYERS + l * MegaKernel::PER_LAYER + j));
            for (size_t idx : {MegaKernel::IN_FINAL_NORM, MegaKernel::IN_LM_W, MegaKernel::IN_LM_SCALE, MegaKernel::IN_LM_ZP})
                table.push_back(ptr(idx));
            m_table = std::move(table);
            im[0]->copy_from(stream, m_table.data(), 0, 0, m_table.size() * sizeof(uint64_t), true);
        }
        hmark(1);
        const size_t nwg = num_wgs(instance.get_network().get_engine().get_device_info());
        // kernel arguments persist on the kernel object: decode sets them again only when a buffer changed (or after a prefill launch)
        const size_t kv0 = MegaKernel::IN_LAYERS + c.layers * MegaKernel::PER_LAYER;
        std::vector<const void*> ptrs;
        ptrs.reserve(11 + 2 * c.layers);
        for (size_t i : {MegaKernel::IN_HIDDEN, MegaKernel::IN_COS, MegaKernel::IN_SIN, MegaKernel::IN_PAST_LENS, MegaKernel::IN_BLOCK_INDICES,
                         MegaKernel::IN_BLOCK_INDICES_BEGINS})
            ptrs.push_back(instance.dep_memory(i).buffer_ptr());
        ptrs.push_back(instance.output_memory(0).buffer_ptr());
        for (const auto& m : im)
            ptrs.push_back(m->buffer_ptr());
        for (size_t i = 0; i < 2 * c.layers; ++i)
            ptrs.push_back(instance.dep_memory(kv0 + i).buffer_ptr());
        const bool set_args = tokens > 1 || ptrs != m_arg_ptrs;
        m_arg_ptrs = tokens > 1 ? std::vector<const void*>{} : std::move(ptrs);
        cldnn::kernel_arguments_desc desc;
        cldnn::kernel_arguments_data args;
        for (uint32_t i : {MegaKernel::IN_HIDDEN, MegaKernel::IN_COS, MegaKernel::IN_SIN, MegaKernel::IN_PAST_LENS, MegaKernel::IN_BLOCK_INDICES,
                           MegaKernel::IN_BLOCK_INDICES_BEGINS}) {
            desc.arguments.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(args.inputs.size())});
            args.inputs.push_back(instance.input_memory_ptr(i));
        }
        desc.arguments.push_back({ArgumentDescriptor::Types::OUTPUT, 0});
        args.outputs.push_back(instance.output_memory_ptr(0));
        for (uint32_t i = 0; i < 3; ++i) {
            desc.arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, i});
            args.intermediates.push_back(im[i]);
        }
        for (uint32_t i = 0; i < 2; ++i)
            desc.arguments.push_back({ArgumentDescriptor::Types::SCALAR, i});
        desc.arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 3});
        args.intermediates.push_back(im[3]);
        for (size_t i = 0; set_args && i < 2 * c.layers; ++i) {
            desc.arguments.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(args.inputs.size())});
            args.inputs.push_back(instance.input_memory_ptr(kv0 + i));
        }
        desc.workGroups.global = {nwg * LWS, 1, 1};
        desc.workGroups.local = {LWS, 1, 1};

        hmark(2);
        // decode: one launch; prefill: one launch per token (logits only for the last one)
        cldnn::event::ptr ev;
        for (size_t t = 0; t < tokens; ++t) {
            cldnn::scalars_desc scalars(2);
            scalars[0].t = cldnn::scalar_desc::Types::INT32;
            scalars[0].v.s32 = static_cast<int32_t>(t);
            scalars[1].t = cldnn::scalar_desc::Types::INT32;
            scalars[1].v.s32 = t + 1 == tokens ? 1 : 0;
            args.scalars = &scalars;
            if (set_args)
                stream.set_arguments(*decode->kernel, desc, args);
            if (tokens == 1)
                hmark(3);
            const bool last = t + 1 == tokens;
            std::vector<cldnn::event::ptr> deps = t == 0 ? events : std::vector<cldnn::event::ptr>{};
            if (t > 0 && ev)
                deps.push_back(ev);
            ev = stream.enqueue_kernel(*decode->kernel, desc, {}, deps, last && instance.needs_completion_event());
        }
        kernel_dump_info.add_entry_point(decode->kernel->get_id());
        if (tokens == 1)
            hmark(4);
        if (std::getenv("OV_GPU_MEGAKERNEL_HOSTTIME") && tokens == 1 && (m_host_n + 1) % 64 == 0) {
            const double n = static_cast<double>(m_host_n + 1);
            std::cerr << std::fixed << std::setprecision(1) << "[megakernel host] us/step (last 64, cumulative from execute entry): state " << m_host[0] / n
                      << ", table " << m_host[1] / n << ", args " << m_host[2] / n << ", set_arguments " << m_host[3] / n << ", enqueue " << m_host[4] / n
                      << " (" << m_host_n + 1 << " steps)\n";
            std::fill(std::begin(m_host), std::end(m_host), 0.0);
            m_host_n = static_cast<size_t>(-1);
        }
        if (tokens == 1)
            ++m_host_n;
        else
            std::fill(std::begin(m_host), std::end(m_host), 0.0);
        if (trace_enabled() && tokens == 1 && ++m_decode_steps % 64 == 16) {
            stream.finish();
            std::vector<uint64_t> tr(trace_entries(c, nwg));
            im[3]->copy_to(stream, tr.data(), 0, 0, tr.size() * sizeof(uint64_t), true);
            const char* f = std::getenv("OV_GPU_MEGAKERNEL_TRACE");
            const double ns_per_cycle = std::atof(f) > 0 ? std::atof(f) : 0.352;
            print_trace(tr, nwg, c.layers, ns_per_cycle);
        }
        return ev;
    }

private:
    std::vector<uint64_t> m_table;
    void* m_scratch = nullptr;
    void* m_sync = nullptr;
    std::vector<const void*> m_arg_ptrs;
    size_t m_decode_steps = 0;
    double m_host[5] = {};
    size_t m_host_n = 0;
};

}  // namespace

std::unique_ptr<primitive_impl> MegaKernelImpl::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<megakernel>());
    return std::make_unique<MegaKernelImplOCL>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::megakernel)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::MegaKernelImplOCL)
