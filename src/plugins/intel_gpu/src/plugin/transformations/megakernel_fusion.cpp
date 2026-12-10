// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel_fusion.hpp"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <sstream>

#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/megakernel.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/serialize.hpp"
#include "ov_ops/gather_compressed.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"
#include "plugin/transformations/fuse_rms_rope.hpp"

namespace ov::intel_gpu {

namespace {

using FCC = ov::intel_gpu::op::FullyConnectedCompressed;
using RMS = ov::op::internal::RMS;
using RoPE = ov::op::internal::RoPE;
using PA = ov::op::PagedAttentionExtension;

struct Dims {
    size_t hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, inter = 0, vocab = 0, group = 0;
};

struct LayerMatch {
    ov::Output<ov::Node> x;  // residual stream input of the layer
    std::shared_ptr<RMS> rms_in, rms_post;
    std::shared_ptr<FCC> fc_qkv, fc_o, fc_gate, fc_up, fc_down;
    std::shared_ptr<ov::Node> split, rope_q, rope_k, pa, add_attn, swish, mul, add_mlp;
    float qk_norm_eps = 0.f;
};

struct ModelMatch {
    Dims dims;
    std::vector<LayerMatch> layers;
    std::shared_ptr<RMS> rms_final;
    std::shared_ptr<ov::Node> gather_last;
    std::shared_ptr<FCC> lm_head;
    ov::Output<ov::Node> embed, cos, sin;
    std::vector<ov::Output<ov::Node>> pa_meta;  // past_lens, subsequence_begins, block_indices, block_indices_begins
    ov::element::Type kv_cache_type;
    float attn_scale = 0.f;
};

class MatchError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

#define MK_CHECK(cond, ...)                                       \
    do {                                                          \
        if (!(cond)) {                                            \
            std::ostringstream ss;                                \
            ss << __VA_ARGS__;                                    \
            throw MatchError(ss.str());                           \
        }                                                         \
    } while (0)

std::shared_ptr<ov::Node> in_node(const std::shared_ptr<ov::Node>& n, size_t idx) {
    return n->get_input_node_shared_ptr(idx);
}

std::shared_ptr<ov::Node> skip_reshape(std::shared_ptr<ov::Node> n) {
    while (ov::is_type<ov::op::v1::Reshape>(n))
        n = in_node(n, 0);
    return n;
}

template <typename T>
std::shared_ptr<T> expect(const std::shared_ptr<ov::Node>& n, const char* what) {
    auto t = ov::as_type_ptr<T>(n);
    MK_CHECK(t, what << ": expected " << T::get_type_info_static().name << ", got " << n->get_type_name() << " (" << n->get_friendly_name() << ")");
    return t;
}

std::shared_ptr<ov::op::v0::Constant> expect_const(const std::shared_ptr<ov::Node>& n, const char* what) {
    return expect<ov::op::v0::Constant>(n, what);
}

size_t num_users(const ov::Output<ov::Node>& out) {
    return out.get_target_inputs().size();
}

// i4 sym [N, K] weight + f16 [N, K / group] scale, no bias, no zp
void check_fc_i4(const std::shared_ptr<FCC>& fc, size_t n, size_t k, size_t group, const char* what) {
    MK_CHECK(fc->get_input_size() == 4, what << ": expected 4 inputs (no zp), got " << fc->get_input_size());
    MK_CHECK(ov::is_type<ov::intel_gpu::op::Placeholder>(in_node(fc, 2)), what << ": has bias");
    auto w = expect_const(in_node(fc, 1), what);
    auto s = expect_const(in_node(fc, 3), what);
    MK_CHECK(w->get_element_type() == ov::element::i4 && w->get_shape() == ov::Shape({n, k}),
             what << ": weight " << w->get_element_type() << w->get_shape() << ", expected i4[" << n << "," << k << "]");
    MK_CHECK(s->get_element_type() == ov::element::f16 && s->get_shape() == ov::Shape({n, k / group}),
             what << ": scale " << s->get_element_type() << s->get_shape());
    MK_CHECK(fc->get_output_element_type(0) == ov::element::f16, what << ": output " << fc->get_output_element_type(0));
}

void check_rms(const std::shared_ptr<RMS>& rms, size_t hidden, float eps, const char* what) {
    auto g = expect_const(in_node(rms, 1), what);
    MK_CHECK(g->get_element_type() == ov::element::f16 && ov::shape_size(g->get_shape()) == hidden, what << ": gamma " << g->get_shape());
    MK_CHECK(static_cast<float>(rms->get_epsilon()) == eps, what << ": eps " << rms->get_epsilon() << " != " << eps);
}

float check_rope(const std::shared_ptr<ov::Node>& node, size_t head_dim, const ModelMatch& m, const char* what) {
    auto rope = expect<RoPE>(node, what);
    const auto& cfg = rope->get_config();
    MK_CHECK(ov::op::internal::is_plain_rotate_half(cfg) && !cfg.use_rope_cache && cfg.rotary_ndims == head_dim, what << ": unsupported RoPE config");
    MK_CHECK(rope->get_input_size() == 4, what << ": RoPE without fused q/k norm");
    MK_CHECK(rope->input_value(1) == m.cos && rope->input_value(2) == m.sin, what << ": cos/sin not shared");
    auto g = expect_const(in_node(rope, 3), what);
    MK_CHECK(ov::shape_size(g->get_shape()) == head_dim, what << ": q/k norm gamma " << g->get_shape());
    const auto it = rope->get_rt_info().find(fuse_rms_rope_epsilon_key);
    MK_CHECK(it != rope->get_rt_info().end(), what << ": no fused rms epsilon");
    return it->second.as<float>();
}

int64_t scalar_i64(const std::shared_ptr<ov::Node>& n, const char* what) {
    auto c = expect_const(n, what);
    MK_CHECK(ov::shape_size(c->get_shape()) == 1, what << ": not a scalar");
    return c->cast_vector<int64_t>()[0];
}

void check_pa(const std::shared_ptr<ov::Node>& node, ModelMatch& m, size_t layer) {
    auto pa = expect<PA>(node, "PagedAttention");
    MK_CHECK(pa->get_input_size() >= 22, "PA: " << pa->get_input_size() << " inputs");
    for (size_t i = 1; i < pa->get_output_size(); ++i)
        MK_CHECK(pa->output(i).get_target_inputs().empty(), "PA: output " << i << " is used");
    const auto kc = expect<ov::op::v0::Parameter>(in_node(pa, 3), "key_cache");
    const auto vc = expect<ov::op::v0::Parameter>(in_node(pa, 4), "value_cache");
    if (layer == 0) {
        m.kv_cache_type = kc->get_element_type();
        m.attn_scale = expect_const(in_node(pa, 9), "attention scale")->cast_vector<float>()[0];
        for (size_t i = 5; i <= 8; ++i)
            m.pa_meta.push_back(pa->input_value(i));
    }
    MK_CHECK(expect_const(in_node(pa, 9), "attention scale")->cast_vector<float>()[0] == m.attn_scale, "attention scale differs");
    MK_CHECK(kc->get_element_type() == m.kv_cache_type && vc->get_element_type() == m.kv_cache_type, "KV cache type differs between layers");
    for (size_t i = 5; i <= 8; ++i)
        MK_CHECK(pa->input_value(i) == m.pa_meta[i - 5], "PA meta input " << i << " not shared");
    MK_CHECK(scalar_i64(in_node(pa, 10), "sliding_window") == 0, "PA: sliding window");
    MK_CHECK(ov::shape_size(pa->get_input_shape(11)) == 0, "PA: alibi");
    for (size_t i : {14, 15, 16, 17, 20})
        MK_CHECK(pa->get_input_partial_shape(i).is_static() && ov::shape_size(pa->get_input_shape(i)) == 0, "PA: optional input " << i << " not empty");
    MK_CHECK(scalar_i64(in_node(pa, 18), "xattention_block_size") == 0, "PA: xattention");
    MK_CHECK(scalar_i64(in_node(pa, 21), "adaptive_rkv_start_size") == 0, "PA: adaptive rkv");
    for (size_t i = 22; i < pa->get_input_size(); ++i)
        MK_CHECK(!pa->get_input_partial_shape(i).is_static() || ov::shape_size(pa->get_input_shape(i)) == 0, "PA: optional input " << i << " not empty");
}

// Walks back from one PA to the layer input and forward to the layer output.
LayerMatch match_layer(const std::shared_ptr<ov::Node>& pa, ModelMatch& m, size_t layer) {
    auto& d = m.dims;
    LayerMatch lm;
    lm.pa = pa;

    // value path: PA.v <- Reshape <- VariadicSplit.2 <- FC_qkv <- RMS <- x
    lm.split = expect<ov::op::v1::VariadicSplit>(skip_reshape(in_node(pa, 2)), "qkv split");
    lm.fc_qkv = expect<FCC>(in_node(lm.split, 0), "fc_qkv");
    lm.rms_in = expect<RMS>(in_node(lm.fc_qkv, 0), "rms_in");
    lm.x = lm.rms_in->input_value(0);

    if (layer == 0) {
        auto wq = expect_const(in_node(lm.fc_qkv, 1), "fc_qkv weight");
        auto rq = expect<RoPE>(skip_reshape(in_node(pa, 0)), "rope_q");
        d.hidden = wq->get_shape()[1];
        d.head_dim = rq->get_config().rotary_ndims;
        d.heads = lm.split->get_output_partial_shape(0).rbegin()->get_length() / d.head_dim;
        d.kv_heads = lm.split->get_output_partial_shape(1).rbegin()->get_length() / d.head_dim;
        d.group = d.hidden / expect_const(in_node(lm.fc_qkv, 3), "fc_qkv scale")->get_shape()[1];
        m.cos = rq->input_value(1);
        m.sin = rq->input_value(2);
    }
    const size_t q = d.heads * d.head_dim, kv = d.kv_heads * d.head_dim;
    check_fc_i4(lm.fc_qkv, q + 2 * kv, d.hidden, d.group, "fc_qkv");
    MK_CHECK(num_users(lm.rms_in->output(0)) == 1, "rms_in has extra users");
    for (size_t i = 0; i < 3; ++i)
        MK_CHECK(num_users(lm.split->output(i)) == 1, "qkv split output " << i << " has extra users");

    lm.rope_q = skip_reshape(in_node(pa, 0));
    lm.rope_k = skip_reshape(in_node(pa, 1));
    const float eps_q = check_rope(lm.rope_q, d.head_dim, m, "rope_q");
    const float eps_k = check_rope(lm.rope_k, d.head_dim, m, "rope_k");
    MK_CHECK(eps_q == eps_k, "q/k norm eps differ");
    lm.qk_norm_eps = eps_q;
    MK_CHECK(skip_reshape(in_node(lm.rope_q, 0)) == lm.split && skip_reshape(in_node(lm.rope_k, 0)) == lm.split, "rope input is not qkv split");
    check_pa(pa, m, layer);

    // PA -> Reshape -> FC_o -> Add(x) -> RMS -> {FC_gate -> Swish, FC_up} -> Mul -> FC_down -> Add
    MK_CHECK(num_users(pa->output(0)) == 1, "PA output has extra users");
    auto pa_user = pa->output(0).get_target_inputs().begin()->get_node()->shared_from_this();
    while (ov::is_type<ov::op::v1::Reshape>(pa_user)) {
        MK_CHECK(num_users(pa_user->output(0)) == 1, "reshape after PA has extra users");
        pa_user = pa_user->output(0).get_target_inputs().begin()->get_node()->shared_from_this();
    }
    lm.fc_o = expect<FCC>(pa_user, "fc_o");
    check_fc_i4(lm.fc_o, d.hidden, q, d.group, "fc_o");
    MK_CHECK(num_users(lm.fc_o->output(0)) == 1, "fc_o has extra users");
    lm.add_attn = expect<ov::op::v1::Add>(lm.fc_o->output(0).get_target_inputs().begin()->get_node()->shared_from_this(), "add_attn");
    MK_CHECK(lm.add_attn->input_value(0) == lm.x || lm.add_attn->input_value(1) == lm.x, "add_attn residual is not layer input");

    MK_CHECK(num_users(lm.add_attn->output(0)) == 2, "add_attn users " << num_users(lm.add_attn->output(0)));
    for (const auto& u : lm.add_attn->output(0).get_target_inputs()) {
        auto n = u.get_node()->shared_from_this();
        if (auto r = ov::as_type_ptr<RMS>(n))
            lm.rms_post = r;
        else if (ov::is_type<ov::op::v1::Add>(n))
            lm.add_mlp = n;
    }
    MK_CHECK(lm.rms_post && lm.add_mlp, "add_attn users are not {RMS, Add}");
    MK_CHECK(num_users(lm.rms_post->output(0)) == 2, "rms_post users");
    for (const auto& u : lm.rms_post->output(0).get_target_inputs()) {
        auto fc = expect<FCC>(u.get_node()->shared_from_this(), "gate/up");
        MK_CHECK(num_users(fc->output(0)) == 1, "gate/up has extra users");
        auto user = fc->output(0).get_target_inputs().begin()->get_node()->shared_from_this();
        if (ov::is_type<ov::op::v4::Swish>(user)) {
            lm.fc_gate = fc;
            lm.swish = user;
        } else {
            lm.fc_up = fc;
        }
    }
    MK_CHECK(lm.fc_gate && lm.fc_up && lm.swish, "gate/up not matched");
    MK_CHECK(lm.swish->get_input_size() == 1, "swish with beta");
    if (layer == 0)
        d.inter = lm.fc_gate->get_output_partial_shape(0).rbegin()->get_length();
    check_fc_i4(lm.fc_gate, d.inter, d.hidden, d.group, "fc_gate");
    check_fc_i4(lm.fc_up, d.inter, d.hidden, d.group, "fc_up");
    MK_CHECK(num_users(lm.swish->output(0)) == 1, "swish users");
    lm.mul = expect<ov::op::v1::Multiply>(lm.swish->output(0).get_target_inputs().begin()->get_node()->shared_from_this(), "swiglu mul");
    MK_CHECK(in_node(lm.mul, 0) == lm.fc_up || in_node(lm.mul, 1) == lm.fc_up, "swiglu mul does not use fc_up");
    MK_CHECK(num_users(lm.mul->output(0)) == 1, "swiglu mul users");
    lm.fc_down = expect<FCC>(lm.mul->output(0).get_target_inputs().begin()->get_node()->shared_from_this(), "fc_down");
    check_fc_i4(lm.fc_down, d.hidden, d.inter, d.group, "fc_down");
    MK_CHECK(num_users(lm.fc_down->output(0)) == 1 && lm.fc_down->output(0).get_target_inputs().begin()->get_node() == lm.add_mlp.get(),
             "fc_down does not feed add_mlp");
    return lm;
}

ModelMatch match_model(const std::shared_ptr<ov::Model>& model) {
    ModelMatch m;
    std::vector<std::shared_ptr<ov::Node>> pas;
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<PA>(node))
            pas.push_back(node);
    }
    MK_CHECK(!pas.empty(), "no PagedAttention");

    std::map<ov::Node*, size_t> layer_of_input;
    for (size_t i = 0; i < pas.size(); ++i) {
        m.layers.push_back(match_layer(pas[i], m, i));
        layer_of_input[m.layers.back().x.get_node()] = i;
    }

    // order layers by the residual chain starting at the embedding
    auto first = std::find_if(m.layers.begin(), m.layers.end(), [](const LayerMatch& l) {
        return ov::is_type<ov::op::internal::GatherCompressed>(l.x.get_node());
    });
    MK_CHECK(first != m.layers.end(), "no layer fed by embedding GatherCompressed");
    m.embed = first->x;
    std::vector<LayerMatch> ordered{*first};
    while (ordered.size() < m.layers.size()) {
        const auto it = layer_of_input.find(ordered.back().add_mlp.get());
        MK_CHECK(it != layer_of_input.end(), "residual chain broken after layer " << ordered.size() - 1);
        ordered.push_back(m.layers[it->second]);
    }
    m.layers = std::move(ordered);

    const float eps = static_cast<float>(m.layers[0].rms_in->get_epsilon());
    for (size_t l = 0; l < m.layers.size(); ++l) {
        const auto& lm = m.layers[l];
        check_rms(lm.rms_in, m.dims.hidden, eps, "rms_in");
        check_rms(lm.rms_post, m.dims.hidden, eps, "rms_post");
        MK_CHECK(lm.qk_norm_eps == m.layers[0].qk_norm_eps, "q/k norm eps differs at layer " << l);
        const size_t expected_users = (l + 1 < m.layers.size()) ? 2 : 1;
        MK_CHECK(num_users(lm.add_mlp->output(0)) == expected_users, "layer " << l << " output users " << num_users(lm.add_mlp->output(0)));
    }

    // final RMS -> Gather(sampled_tokens_indices) -> lm_head (u8 per-channel + zp, f32 out)
    const auto& last = m.layers.back().add_mlp;
    m.rms_final = expect<RMS>(last->output(0).get_target_inputs().begin()->get_node()->shared_from_this(), "rms_final");
    check_rms(m.rms_final, m.dims.hidden, eps, "rms_final");
    MK_CHECK(num_users(m.rms_final->output(0)) == 1, "rms_final users");
    auto after_norm = m.rms_final->output(0).get_target_inputs().begin()->get_node()->shared_from_this();
    if (ov::is_type<ov::op::v8::Gather>(after_norm)) {
        m.gather_last = after_norm;
        MK_CHECK(num_users(after_norm->output(0)) == 1, "last-token gather users");
        after_norm = after_norm->output(0).get_target_inputs().begin()->get_node()->shared_from_this();
    }
    m.lm_head = expect<FCC>(after_norm, "lm_head");
    MK_CHECK(m.lm_head->get_input_size() == 5, "lm_head: expected zp");
    auto w = expect_const(in_node(m.lm_head, 1), "lm_head weight");
    m.dims.vocab = w->get_shape()[0];
    MK_CHECK(w->get_element_type() == ov::element::u8 && w->get_shape() == ov::Shape({m.dims.vocab, m.dims.hidden}), "lm_head weight " << w->get_shape());
    MK_CHECK(expect_const(in_node(m.lm_head, 3), "lm_head scale")->get_shape() == ov::Shape({m.dims.vocab, 1}), "lm_head scale is not per-channel");
    MK_CHECK(expect_const(in_node(m.lm_head, 4), "lm_head zp")->get_element_type() == ov::element::u8, "lm_head zp type");
    return m;
}

// u4 caches: key BY_CHANNEL [blocks, kv_heads, 16 * hd / 2 / hd + 4, hd], value BY_TOKEN [blocks, kv_heads, 16, hd / 2 + 4]
void check_kv_u4(const ModelMatch& m) {
    const auto& d = m.dims;
    const auto& pa0 = m.layers[0].pa;
    const auto kshape = pa0->get_input_partial_shape(3), vshape = pa0->get_input_partial_shape(4);
    MK_CHECK(m.kv_cache_type == ov::element::u8 && kshape.rank().get_length() == 4 && vshape.rank().get_length() == 4, "KV cache is not u8 rank 4");
    const auto k = ov::PartialShape{-1, int64_t(d.kv_heads), int64_t(16 * d.head_dim / 2 / d.head_dim + 4), int64_t(d.head_dim)};
    const auto v = ov::PartialShape{-1, int64_t(d.kv_heads), 16, int64_t(d.head_dim / 2 + 4)};
    MK_CHECK(kshape.compatible(k) && vshape.compatible(v), "KV cache is not u4 (key " << kshape << ", value " << vshape << ")");
}

std::shared_ptr<ov::Node> build_megakernel(const ModelMatch& m) {
    MK_CHECK(m.gather_last, "no last-token Gather before lm_head");
    MK_CHECK(scalar_i64(in_node(m.gather_last, 2), "gather axis") == 0, "last-token Gather axis is not 0");
    check_kv_u4(m);
    using MK = ov::intel_gpu::op::MegaKernel;
    ov::OutputVector in(MK::IN_LAYERS);
    in[MK::IN_HIDDEN] = m.embed;
    in[MK::IN_COS] = m.cos;
    in[MK::IN_SIN] = m.sin;
    for (size_t i = 0; i < 4; ++i)
        in[MK::IN_PAST_LENS + i] = m.pa_meta[i];
    in[MK::IN_SAMPLED_TOKENS] = m.gather_last->input_value(1);
    in[MK::IN_FINAL_NORM] = m.rms_final->input_value(1);
    in[MK::IN_LM_W] = m.lm_head->input_value(1);
    in[MK::IN_LM_SCALE] = m.lm_head->input_value(3);
    in[MK::IN_LM_ZP] = m.lm_head->input_value(4);
    for (const auto& lm : m.layers) {
        for (const auto& v : {lm.rms_in->input_value(1), lm.fc_qkv->input_value(1), lm.fc_qkv->input_value(3), lm.rope_q->input_value(3),
                              lm.rope_k->input_value(3), lm.fc_o->input_value(1), lm.fc_o->input_value(3), lm.rms_post->input_value(1),
                              lm.fc_gate->input_value(1), lm.fc_gate->input_value(3), lm.fc_up->input_value(1), lm.fc_up->input_value(3),
                              lm.fc_down->input_value(1), lm.fc_down->input_value(3)})
            in.push_back(v);
    }
    for (const auto& lm : m.layers) {
        in.push_back(lm.pa->input_value(3));
        in.push_back(lm.pa->input_value(4));
    }
    MK::Config c;
    c.layers = m.layers.size();
    c.hidden = m.dims.hidden;
    c.heads = m.dims.heads;
    c.kv_heads = m.dims.kv_heads;
    c.head_dim = m.dims.head_dim;
    c.inter = m.dims.inter;
    c.vocab = m.dims.vocab;
    c.rms_eps = static_cast<float>(m.layers[0].rms_in->get_epsilon());
    c.qk_eps = m.layers[0].qk_norm_eps;
    c.attn_scale = m.attn_scale;
    MK_CHECK(m.dims.group == 128 && m.dims.head_dim == 128, "group " << m.dims.group << " / head_dim " << m.dims.head_dim << " not supported");
    return std::make_shared<MK>(in, c);
}

void log_match(const ModelMatch& m) {
    const auto& d = m.dims;
    const auto& pa0 = m.layers[0].pa;
    GPU_DEBUG_COUT << "[megakernel] matched " << m.layers.size() << " decoder layers"
                   << " hidden=" << d.hidden << " heads=" << d.heads << " kv_heads=" << d.kv_heads << " head_dim=" << d.head_dim
                   << " inter=" << d.inter << " vocab=" << d.vocab << " group=" << d.group
                   << " rms_eps=" << m.layers[0].rms_in->get_epsilon() << " qk_norm_eps=" << m.layers[0].qk_norm_eps << std::endl;
    GPU_DEBUG_COUT << "[megakernel] kv_cache=" << m.kv_cache_type << " key_cache=" << pa0->get_input_partial_shape(3)
                   << " value_cache=" << pa0->get_input_partial_shape(4) << " attn_scale=" << m.attn_scale << " last_token_gather=" << (m.gather_last ? "yes" : "no")
                   << " lm_head_out=" << m.lm_head->get_output_element_type(0) << m.lm_head->get_output_partial_shape(0) << std::endl;
    GPU_DEBUG_COUT << "[megakernel] embed=" << m.embed.get_node()->get_friendly_name() << " cos=" << m.cos.get_node()->get_friendly_name()
                   << " sin=" << m.sin.get_node()->get_friendly_name() << std::endl;
}

}  // namespace

bool MegaKernelFusion::run_on_model(const std::shared_ptr<ov::Model>& model) {
    if (const char* path = std::getenv("OV_GPU_MEGAKERNEL_DUMP_IR"); path) {
        ov::pass::Serialize(std::string(path) + ".xml", std::string(path) + ".bin").run_on_model(model);
    }

    try {
        const auto m = match_model(model);
        log_match(m);
        if (m_mode == 2) {
            GPU_DEBUG_COUT << "[megakernel] mode=2: match only, graph unchanged" << std::endl;
            return false;
        }
        auto mk = build_megakernel(m);
        mk->set_friendly_name(m.lm_head->get_friendly_name() + "/megakernel");
        ov::copy_runtime_info(m.lm_head, mk);
        ov::replace_node(m.lm_head, mk);
        GPU_DEBUG_COUT << "[megakernel] replaced " << m.layers.size() << " layers + lm_head with MegaKernel (" << mk->get_input_size() << " inputs)"
                       << std::endl;
        return true;
    } catch (const MatchError& e) {
        GPU_DEBUG_COUT << "[megakernel] not applied: " << e.what() << std::endl;
        return false;
    }
}

}  // namespace ov::intel_gpu
