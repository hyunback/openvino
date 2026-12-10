// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable

// Whole-model persistent decode step for a dense Qwen3-style decoder with PagedAttention u4 KV cache.
// One launch = one token: MK_L x (P1 rms+qkv, P2 qk-norm+rope+kv write+attention, P3 o+res, P4 rms+gate/up,
// P5 silu*up, P6 down+res), then final rms + lm_head. Phases are separated by a grid barrier (all WGs co-resident).
// Weights come through a table of device pointers (USM), KV caches (cl_mem) as kernel arguments kv0..kv{2L-1}.

#define SG 16
#define NSG (MK_LWS / SG)
#define QD (MK_NQ * MK_HD)
#define KVD (MK_NKV * MK_HD)
#define QKVD (QD + 2 * KVD)
#define GQA (MK_NQ / MK_NKV)
#define NP (MK_NWG / MK_NKV)
#define GROUP 128
#define FX 4294967296.0f
#define BLK 16
#define K_PAGE (BLK * MK_HD / 2 + 4 * MK_HD)
#define V_PAGE (BLK * MK_HD / 2 + 4 * BLK)

#define TAB_LAYER 14
#define T_RMS_IN 0
#define T_WQKV 1
#define T_SQKV 2
#define T_QN 3
#define T_KN 4
#define T_WO 5
#define T_SO 6
#define T_RMS_POST 7
#define T_WG 8
#define T_SG 9
#define T_WU 10
#define T_SU 11
#define T_WD 12
#define T_SD 13
#define TAB_GLOBAL (MK_L * TAB_LAYER)
#define PTR(T, i) ((const __global T*)(tab[i]))
#define LPTR(T, l, j) PTR(T, (l) * TAB_LAYER + (j))

// scratch layout (bytes)
#define S_AX 0
#define S_AH (S_AX + MK_H * 8)
#define S_AQKV (S_AH + MK_H * 8)
#define S_AG (S_AQKV + QKVD * 8)
#define S_AU (S_AG + MK_I * 8)
#define S_ACT (S_AU + MK_I * 8)
#define S_AT (S_ACT + MK_I * 2)
#define S_PART (S_AT + QD * 2)

#define SLM_HALFS (MK_I > QD ? MK_I : QD)
#define ATTN_CNT 160

// ------------------------------------------------------------------------------------------------ grid barrier
// sync[0] = arrival counter (monotonic across launches, wraps), sync[1] = error flag (spin timeout), sync[2] = phase number at launch end,
// sync[32 + (slot * 2 + j) * 16] = work counters, slot = global phase % 4 (reset one phase ahead).
inline void mk_grid_sync(__global uint* sync, uint target) {
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_work_group);
    if (get_local_id(0) == 0) {
        volatile __global atomic_uint* cnt = (volatile __global atomic_uint*)sync;
        atomic_fetch_add_explicit(cnt, 1u, memory_order_release, memory_scope_device);
        uint spins = 0;
        while ((int)(atomic_load_explicit(cnt, memory_order_relaxed, memory_scope_device) - target) < 0) {
            if (++spins > MK_SPIN) {
                sync[1] = 1;
                break;
            }
        }
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
    }
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_work_group);
}

// debug trace (MK_TRACE): per WG and phase, cycle counter at phase start (0), after the input load (1), after the work (2), P2 sub steps (3..7)
#if MK_TRACE
ulong __attribute__((overloadable)) intel_get_cycle_counter(void);
#define TR(i)                                                                                                         \
    do {                                                                                                              \
        if (get_local_id(0) == 0)                                                                                     \
            trace[((size_t)get_group_id(0) * (MK_PPL * MK_L + 1) + (gphase - gbase)) * 8 + (i)] = intel_get_cycle_counter(); \
    } while (0)
#define TR_END()                       \
    do {                               \
        barrier(CLK_LOCAL_MEM_FENCE);  \
        TR(2);                         \
    } while (0)
#else
#define TR(i)
#define TR_END()
#endif

#define WCTR(j) (sync + 32 + (((gphase) & 3) * 2 + (j)) * 16)
#define NEXT_PHASE()                                                                          \
    do {                                                                                      \
        TR_END();                                                                             \
        ++gphase;                                                                             \
        mk_grid_sync(sync, gphase * (uint)nwg);                                               \
        if (get_group_id(0) == 0 && get_local_id(0) < 2)                                      \
            sync[32 + ((((gphase) + 1) & 3) * 2 + get_local_id(0)) * 16] = 0;                 \
        TR(0);                                                                                \
    } while (0)

// ------------------------------------------------------------------------------------------------ GEMV
// W: i4 sym [N][K/2] (low nibble = even k), S: f16 [N][K/GROUP]. item = (k slice, row pair) grabbed per SG,
// partial sums added into Q32.32 acc (order independent). First item of an SG = its global SG id (static), then the counter (+ nsg). W2 != 0: second matrix of the same shape on the same counter (items >= N / 2 * KS).
// signed nibble s = u - 8 with u = nibble of pk ^ 0x88888888 (exact, same products as the per-nibble shift form).
// byte b of pk = k 2b (low), 2b+1 (high) -> lo bytes = x.s0, s2, s4, s6, hi bytes = x.s1, s3, s5, s7
inline float dot8_i4(uint pk, float8 x) {
    const uint u = pk ^ 0x88888888u;
    const float4 lo = convert_float4(as_uchar4(u & 0x0F0F0F0Fu)) - 8.f;
    const float4 hi = convert_float4(as_uchar4((u >> 4) & 0x0F0F0F0Fu)) - 8.f;
    return x.s0 * lo.s0 + x.s1 * hi.s0 + x.s2 * lo.s1 + x.s3 * hi.s1 + x.s4 * lo.s2 + x.s5 * hi.s2 + x.s6 * lo.s3 + x.s7 * hi.s3;
}

inline void gemv_dyn(const __global uchar* W, const __global half* S, const __local half* xs, int N, int K, int KS,
                     __global long* acc, __global uint* wctr, const __global uchar* W2, const __global half* S2, __global long* acc2) {
    const int lane = get_sub_group_local_id();
    const int G = K / GROUP, GS = G / KS, npairs = N / 2, per = npairs * KS, total = W2 ? 2 * per : per;
    volatile __global atomic_int* c = (volatile __global atomic_int*)wctr;
    const int nsg = get_num_groups(0) * NSG;
    int item = get_group_id(0) * NSG + get_sub_group_id();
    while (item < total) {
        int next = 0;
        if (lane == 0)
            next = nsg + atomic_fetch_add_explicit(c, 1, memory_order_relaxed, memory_scope_device);
        const bool m2 = item >= per;
        const int it = m2 ? item - per : item;
        const __global half* Sm = m2 ? S2 : S;
        const int ks = W2 ? it % KS : it / npairs, r = (W2 ? it / KS : it - ks * npairs) * 2, g0 = ks * GS;
        const __global uint* w0 = (const __global uint*)((m2 ? W2 : W) + (size_t)r * (K / 2));
        const __global uint* w1 = w0 + K / 8;
        float a0 = 0.f, a1 = 0.f;
        __attribute__((opencl_unroll_hint(MK_UNROLL)))
        for (int g = g0; g < g0 + GS; ++g) {
            const uint p0 = intel_sub_group_block_read(w0 + g * SG);
            const uint p1 = intel_sub_group_block_read(w1 + g * SG);
            const float8 xv = convert_float8(vload8(0, xs + g * GROUP + lane * 8));
            a0 += (float)Sm[(size_t)r * G + g] * dot8_i4(p0, xv);
            a1 += (float)Sm[(size_t)(r + 1) * G + g] * dot8_i4(p1, xv);
        }
        a0 = sub_group_reduce_add(a0);
        a1 = sub_group_reduce_add(a1);
        if (lane < 2)
            atom_add((m2 ? acc2 : acc) + r + lane, (long)((lane ? a1 : a0) * FX));
        item = sub_group_broadcast(next, 0);
    }
}

// ------------------------------------------------------------------------------------------------ vector helpers
// n % 8 == 0
inline void load_half_to_slm(const __global half* src, __local half* dst, int n) {
    for (int i = get_local_id(0) * 8; i < n; i += MK_LWS * 8)
        vstore8(vload8(0, src + i), 0, dst + i);
    barrier(CLK_LOCAL_MEM_FENCE);
}

// dst = rms(src) * gamma, src = Q32.32 acc or f16 (when src_h != 0), one global pass (src rounded to f16 in SLM), n % 2 == 0
inline void load_rms_to_slm(const __global long* src, const __global half* src_h, const __global half* gamma, __local half* dst, int n,
                            float eps) {
    float ss = 0.f;
    for (int i = get_local_id(0) * 2; i < n; i += MK_LWS * 2) {
        half2 v;
        if (src_h) {
            v = vload2(0, src_h + i);
        } else {
            const long2 a = vload2(0, src + i);
            v = (half2)((half)((float)a.s0 / FX), (half)((float)a.s1 / FX));
        }
        vstore2(v, 0, dst + i);
        ss += (float)v.s0 * (float)v.s0 + (float)v.s1 * (float)v.s1;
    }
    const float inv = rsqrt(work_group_reduce_add(ss) / n + eps);
    for (int i = get_local_id(0) * 2; i < n; i += MK_LWS * 2) {
        const half2 v = vload2(0, dst + i), g = vload2(0, gamma + i);
        vstore2((half2)((half)((float)v.s0 * inv * (float)g.s0), (half)((float)v.s1 * inv * (float)g.s1)), 0, dst + i);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// every global thread: dst[i] = src (fixed) or src_h (f16) or 0
inline void fx_fill(__global long* dst, const __global long* src, const __global half* src_h, int n) {
    for (int i = get_global_id(0); i < n; i += get_global_size(0))
        dst[i] = src ? src[i] : src_h ? (long)((float)src_h[i] * FX) : 0;
}

// ------------------------------------------------------------------------------------------------ P2: qk-norm + rope, kv write
// one SG per head, lane l owns head dims 8l..8l+7
inline float8 norm_rope(const __global long* in, const __global half* gamma, const __global half* cs, const __global half* sn) {
    const int lane = get_sub_group_local_id();
    const long8 a = vload8(lane, in);
    const half8 g = vload8(lane, gamma), c = vload8(lane, cs), sv = vload8(lane, sn);
    float8 y = convert_float8(convert_half8(convert_float8(a) / FX));
    const float ss = dot(y.lo, y.lo) + dot(y.hi, y.hi);
    const float inv = rsqrt(sub_group_reduce_add(ss) / MK_HD + MK_QK_EPS);
    y = convert_float8(convert_half8(y * inv * convert_float8(g)));
    // rotate half: d < 64 pairs with d + 64 (lane + 8), sign -1 for the first half
    const float8 p = intel_sub_group_shuffle_xor(y, 8);
    return y * convert_float8(c) + (lane < 8 ? -p : p) * convert_float8(sv);
}

// K page (per block, per kv head): [BLK rows][HD/2 bytes] (byte b = channels 2b low, 2b+1 high), then per channel (scale, zp) f16.
// The block is requantized per channel with the new token at row p (same arithmetic as pa_kv_cache_update_ref).
// One work item per byte column b (channels 2b, 2b+1), whole bytes are written.
inline void k_quant_params(half mx, half mn, float* qs, float* qz) {
    float range = (mx == mn) ? 0.004f : (float)(mx - mn);
    const float min_range = fabs((float)mx * 0.1f);
    if (range <= min_range)
        range += fmax(1.0f, min_range);
    *qs = 15.f / range;
    *qz = -(float)mn * *qs;
}

// kslm: SLM copy of the page (prefetched in P1), updated in place; read by the owner WG attention for the current block
inline void k_write_col(__global uchar* page, const __local half* knew, int p, int b, __local uchar* kslm) {
    __global half* comp = (__global half*)(page + BLK * MK_HD / 2);
    const half4 cz = vload4(0, (const __local half*)(kslm + BLK * MK_HD / 2) + 4 * b);
    const half k0 = knew[2 * b], k1 = knew[2 * b + 1];
    half mx0 = k0, mn0 = k0, mx1 = k1, mn1 = k1;
    uchar rows[BLK];
    for (int t = 0; t < BLK; ++t) {
        rows[t] = t < p ? kslm[t * (MK_HD / 2) + b] : 0;
        if (t < p) {
            const half v0 = ((half)(rows[t] & 0xF) - cz.s1) * cz.s0, v1 = ((half)(rows[t] >> 4) - cz.s3) * cz.s2;
            mx0 = fmax(mx0, v0);
            mn0 = fmin(mn0, v0);
            mx1 = fmax(mx1, v1);
            mn1 = fmin(mn1, v1);
        }
    }
    float qs0, qz0, qs1, qz1;
    k_quant_params(mx0, mn0, &qs0, &qz0);
    k_quant_params(mx1, mn1, &qs1, &qz1);
    for (int t = 0; t < BLK; ++t) {
        if (t <= p) {
            const half v0 = t == p ? k0 : ((half)(rows[t] & 0xF) - cz.s1) * cz.s0;
            const half v1 = t == p ? k1 : ((half)(rows[t] >> 4) - cz.s3) * cz.s2;
            const int q0 = clamp(convert_int_rte((float)v0 * qs0 + qz0), 0, 15);
            const int q1 = clamp(convert_int_rte((float)v1 * qs1 + qz1), 0, 15);
            page[t * (MK_HD / 2) + b] = (uchar)(q0 | (q1 << 4));
            kslm[t * (MK_HD / 2) + b] = (uchar)(q0 | (q1 << 4));
        }
    }
    const half4 nc = (half4)((half)(1.0f / (float)(half)qs0), (half)qz0, (half)(1.0f / (float)(half)qs1), (half)qz1);
    vstore4(nc, 0, comp + 4 * b);
    vstore4(nc, 0, (__local half*)(kslm + BLK * MK_HD / 2) + 4 * b);
}

// V page: [BLK rows][HD/2 bytes] (byte b = dims b low, b + HD/2 high), then scale[BLK], zp[BLK] f16. Lane l owns bytes 4l..4l+3.
inline void v_write(__global uchar* page, const __global long* in, int p) {
    const int lane = get_sub_group_local_id();
    half lo[4], hi[4];
    half mx = (half)(-65504.0f), mn = (half)65504.0f;
    for (int j = 0; j < 4; ++j) {
        lo[j] = (half)((float)in[lane * 4 + j] / FX);
        hi[j] = (half)((float)in[MK_HD / 2 + lane * 4 + j] / FX);
        mx = fmax(mx, fmax(lo[j], hi[j]));
        mn = fmin(mn, fmin(lo[j], hi[j]));
    }
    mx = sub_group_reduce_max(mx);
    mn = sub_group_reduce_min(mn);
    const float diff = (mx == mn) ? 0.004f : (float)(mx - mn);
    const float st = 15.f / diff;
    const half sc = (half)st, zp = (half)(-(float)mn * st);
    for (int j = 0; j < 4; ++j) {
        const int ql = clamp(convert_int_rte((float)(lo[j] * sc + zp)), 0, 15);
        const int qh = clamp(convert_int_rte((float)(hi[j] * sc + zp)), 0, 15);
        page[p * (MK_HD / 2) + lane * 4 + j] = (uchar)(ql | (qh << 4));
    }
    if (lane == 0) {
        __global half* comp = (__global half*)(page + BLK * MK_HD / 2);
        comp[p] = (half)(1.0f / (float)sc);
        comp[BLK + p] = zp;
    }
}

// ------------------------------------------------------------------------------------------------ P2: attention
// WG = (kv head, token partition), SG = (GQA head pair, block), lane l owns K channels 8l..8l+7 (K row word l)
// and V dims 4l..4l+3, 64+4l..64+4l+3 (V row word l).

// partial softmax for blocks [b0, b1): SG sgid handles GQA heads HPS * (sgid % HG) + [0, HPS), blocks b0 + sgid / HG (step NSG / HG);
// K/V of a block are loaded once for the HPS heads. Vector types only (no private arrays). red: NSG x HPS x (HD + 2) floats
#define HPS 2
#define HG (GQA / HPS)
#if GQA % HPS != 0
#error "megakernel attention: GQA group size must be a multiple of 2"
#endif

// v.sT (per lane) -> lane T gets the sum over lanes of v.sT
inline float sg_transpose_reduce16v(float16 v) {
    const int lane = get_sub_group_local_id();
    const float8 v8 = ((lane & 8) ? v.hi : v.lo) + intel_sub_group_shuffle_xor((lane & 8) ? v.lo : v.hi, 8);
    const float4 v4 = ((lane & 4) ? v8.hi : v8.lo) + intel_sub_group_shuffle_xor((lane & 4) ? v8.lo : v8.hi, 4);
    const float2 v2 = ((lane & 2) ? v4.hi : v4.lo) + intel_sub_group_shuffle_xor((lane & 2) ? v4.lo : v4.hi, 2);
    return ((lane & 1) ? v2.y : v2.x) + intel_sub_group_shuffle_xor((lane & 1) ? v2.x : v2.y, 1);
}

// K word W (byte b = lane channels 2b low, 2b+1 high) of token component C: both heads' partial dots, nibbles converted once
#define K_DOT2(W, C)                                                                                                                \
    {                                                                                                                               \
        const float4 lo = convert_float4(as_uchar4((W) & 0x0F0F0F0Fu));                                                             \
        const float4 hi = convert_float4(as_uchar4(((W) >> 4) & 0x0F0F0F0Fu));                                                      \
        sv0.C = qs0.s0 * lo.s0 + qs0.s1 * hi.s0 + qs0.s2 * lo.s1 + qs0.s3 * hi.s1 + qs0.s4 * lo.s2 + qs0.s5 * hi.s2 + qs0.s6 * lo.s3 + \
                qs0.s7 * hi.s3;                                                                                                     \
        sv1.C = qs1.s0 * lo.s0 + qs1.s1 * hi.s0 + qs1.s2 * lo.s1 + qs1.s3 * hi.s1 + qs1.s4 * lo.s2 + qs1.s5 * hi.s2 + qs1.s6 * lo.s3 + \
                qs1.s7 * hi.s3;                                                                                                     \
    }

// online softmax update of one head from its per-lane partial dots SV (minus QZ); returns the V weight of the lane's token in PS
#define SOFTMAX_UPD(SV, QZ, M, LS, ACC, PS)                                      \
    {                                                                            \
        const float sr = sg_transpose_reduce16v(SV) - (QZ);                      \
        const float sc = lane < nt ? sr * MK_SCALE : -INFINITY;                  \
        const float mn = fmax(M, sub_group_reduce_max(sc));                      \
        const float corr = exp(M - mn);                                          \
        const float pt = exp(sc - mn);                                           \
        LS = LS * corr + sub_group_reduce_add(pt);                               \
        M = mn;                                                                  \
        PS = pt * vsc;                                                           \
        ACC = ACC * corr - sub_group_reduce_add(PS * vzp);                       \
    }

// V word: byte j = dim 4l+j (low), 64+4l+j (high) -> acc = (lo bytes, hi bytes)
#define V_ACC(W, T)                                                                              \
    {                                                                                            \
        const float8 nv = (float8)(convert_float4(as_uchar4((W) & 0x0F0F0F0Fu)), convert_float4(as_uchar4(((W) >> 4) & 0x0F0F0F0Fu))); \
        acc0 += sub_group_broadcast(ps0, T) * nv;                                                \
        acc1 += sub_group_broadcast(ps1, T) * nv;                                                \
    }

// one block (K page KP in address space AS, V page vp, nt valid tokens) for the SG's HPS heads; qz is summed over lanes
// (the transpose reduce sums the lane partials) and subtracted after the reduce
#define ATTN_BLOCK(AS, KP)  \
    {  \
        const __global half* vcomp = (const __global half*)(vp + BLK * MK_HD / 2);  \
        const half vsc_h = vcomp[lane], vzp_h = vcomp[BLK + lane];  \
        const half16 kz = vload16(lane, (const AS half*)(KP + BLK * MK_HD / 2));  \
        const uint8 k0 = intel_sub_group_block_read8((const AS uint*)(KP));  \
        const uint8 k1 = intel_sub_group_block_read8((const AS uint*)(KP + 8 * (MK_HD / 2)));  \
        const float8 ksc = convert_float8(kz.even), kzp = convert_float8(kz.odd);  \
        const float vsc = lane < nt ? (float)vsc_h : 0.f;  \
        const float vzp = lane < nt ? (float)vzp_h : 0.f;  \
        const float8 qs0 = vload8(0, qsl + h0 * MK_HD + lane * 8) * ksc;  \
        const float8 qs1 = vload8(0, qsl + (h0 + 1) * MK_HD + lane * 8) * ksc;  \
        const float qz0 = sub_group_reduce_add(dot(qs0.lo, kzp.lo) + dot(qs0.hi, kzp.hi));  \
        const float qz1 = sub_group_reduce_add(dot(qs1.lo, kzp.lo) + dot(qs1.hi, kzp.hi));  \
        float16 sv0, sv1;  \
        K_DOT2(k0.s0, s0)  \
        K_DOT2(k0.s1, s1)  \
        K_DOT2(k0.s2, s2)  \
        K_DOT2(k0.s3, s3)  \
        K_DOT2(k0.s4, s4)  \
        K_DOT2(k0.s5, s5)  \
        K_DOT2(k0.s6, s6)  \
        K_DOT2(k0.s7, s7)  \
        K_DOT2(k1.s0, s8)  \
        K_DOT2(k1.s1, s9)  \
        K_DOT2(k1.s2, sa)  \
        K_DOT2(k1.s3, sb)  \
        K_DOT2(k1.s4, sc)  \
        K_DOT2(k1.s5, sd)  \
        K_DOT2(k1.s6, se)  \
        K_DOT2(k1.s7, sf)  \
        float ps0, ps1;  \
        SOFTMAX_UPD(sv0, qz0, m0, ls0, acc0, ps0)  \
        SOFTMAX_UPD(sv1, qz1, m1, ls1, acc1, ps1)  \
        const uint8 v0 = intel_sub_group_block_read8((const __global uint*)vp);  \
        const uint8 v1 = intel_sub_group_block_read8((const __global uint*)(vp + 8 * (MK_HD / 2)));  \
        V_ACC(v0.s0, 0)  \
        V_ACC(v0.s1, 1)  \
        V_ACC(v0.s2, 2)  \
        V_ACC(v0.s3, 3)  \
        V_ACC(v0.s4, 4)  \
        V_ACC(v0.s5, 5)  \
        V_ACC(v0.s6, 6)  \
        V_ACC(v0.s7, 7)  \
        V_ACC(v1.s0, 8)  \
        V_ACC(v1.s1, 9)  \
        V_ACC(v1.s2, 10)  \
        V_ACC(v1.s3, 11)  \
        V_ACC(v1.s4, 12)  \
        V_ACC(v1.s5, 13)  \
        V_ACC(v1.s6, 14)  \
        V_ACC(v1.s7, 15)  \
    }

inline void attn_part(const __global uchar* kc, const __global uchar* vc, const __global int* blk_ids, int kvh, int b0, int b1, int L,
                      const __local float* qsl, __local float* red, const __local uchar* kslm) {
    const int lane = get_sub_group_local_id(), sgid = get_sub_group_id(), h0 = (sgid % HG) * HPS;
    float m0 = -INFINITY, m1 = -INFINITY, ls0 = 0.f, ls1 = 0.f;
    float8 acc0 = 0.f, acc1 = 0.f;
    if (kslm) {
        // owner WG: only the current block b0, K requantized in SLM
        if (sgid < HG && b0 < b1) {
            const __global uchar* vp = vc + ((size_t)blk_ids[b0] * MK_NKV + kvh) * V_PAGE;
            const int nt = L - b0 * BLK;
            ATTN_BLOCK(__local, kslm)
        }
    } else {
        for (int b = b0 + sgid / HG; b < b1; b += NSG / HG) {
            const int blk = blk_ids[b];
            const __global uchar* kp = kc + ((size_t)blk * MK_NKV + kvh) * K_PAGE;
            const __global uchar* vp = vc + ((size_t)blk * MK_NKV + kvh) * V_PAGE;
            const int nt = min(BLK, L - b * BLK);
            ATTN_BLOCK(__global, kp)
        }
    }
    // acc = dims (4l..4l+3, 64+4l..64+4l+3)
    __local float* r0 = red + (sgid * HPS) * (MK_HD + 2);
    __local float* r1 = r0 + (MK_HD + 2);
    vstore4(acc0.lo, 0, r0 + lane * 4);
    vstore4(acc0.hi, 0, r0 + MK_HD / 2 + lane * 4);
    vstore4(acc1.lo, 0, r1 + lane * 4);
    vstore4(acc1.hi, 0, r1 + MK_HD / 2 + lane * 4);
    if (lane == 0) {
        r0[MK_HD] = m0;
        r0[MK_HD + 1] = ls0;
        r1[MK_HD] = m1;
        r1[MK_HD + 1] = ls1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// WG combine per GQA head hh over the NSG / HG SGs holding it -> part[hh * NP * (HD + 2)] = {o[HD] (unnormalized), m, l}
inline void attn_wg_combine(const __local float* red, __global float* part) {
    for (int i = get_local_id(0); i < GQA * (MK_HD + 2); i += MK_LWS) {
        const int hh = i / (MK_HD + 2), d = i % (MK_HD + 2);
        float M = -INFINITY;
        for (int u = 0; u < NSG / HG; ++u)
            M = fmax(M, red[((u * HG + hh / HPS) * HPS + hh % HPS) * (MK_HD + 2) + MK_HD]);
        float sum = 0.f;
        for (int u = 0; u < NSG / HG; ++u) {
            const int e = ((u * HG + hh / HPS) * HPS + hh % HPS) * (MK_HD + 2);
            const float ms = red[e + MK_HD];
            if (ms != -INFINITY)
                sum += red[e + d] * exp(ms - M);
        }
        part[hh * NP * (MK_HD + 2) + d] = d == MK_HD ? M : sum;
    }
}

// last WG of a kv head: combine the NP partials into out[h * HD + d]
inline void attn_combine(const __global float* part, __global half* out) {
    for (int i = get_local_id(0); i < GQA * MK_HD / 2; i += MK_LWS) {
        const int h = i / (MK_HD / 2), d = (i % (MK_HD / 2)) * 2;
        const __global float* ph = part + h * NP * (MK_HD + 2);
        float M = -INFINITY, den = 0.f;
        float2 num = 0.f;
        __attribute__((opencl_unroll_hint)) for (int s = 0; s < NP; ++s) {
            const float2 ml = vload2(0, ph + s * (MK_HD + 2) + MK_HD);
            const float2 o = vload2(0, ph + s * (MK_HD + 2) + d);
            if (ml.x != -INFINITY) {
                const float mn = fmax(M, ml.x), ea = exp(M - mn), eb = exp(ml.x - mn);
                num = num * ea + o * eb;
                den = den * ea + ml.y * eb;
                M = mn;
            }
        }
        vstore2(convert_half2(den > 0.f ? num / den : (float2)0.f), 0, out + h * MK_HD + d);
    }
}

// KV cache i = 2 * layer (+1 for value), selected with a switch over the kernel arguments (MK_KV_CASES from the host)
inline __global uchar* kv_sel(int i, MK_KV_PARAMS) {
    switch (i) {
        MK_KV_CASES
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------ kernel
__attribute__((reqd_work_group_size(MK_LWS, 1, 1))) __attribute__((intel_reqd_sub_group_size(SG)))
KERNEL(megakernel_decode)(const __global half* hidden,        // [T, H]
                          const __global half* cos_t,         // [T, HD]
                          const __global half* sin_t,         // [T, HD]
                          const __global int* past_lens,
                          const __global int* block_indices,
                          const __global int* block_indices_begins,
                          __global float* logits,             // [V]
                          const __global ulong* tab,
                          __global uchar* scratch,
                          __global uint* sync,
                          int token,                          // index of the token inside this launch's input
                          int write_logits,
                          __global ulong* trace,
                          MK_KV_PARAMS) {
    __local half xs[SLM_HALFS];
    __local float qsl[GQA * MK_HD];
    __local half kl[MK_HD];
    __local uint kslm[K_PAGE / 4];
    __local int last_wg;
    const int nwg = get_num_groups(0);
    const uint gbase = sync[2];  // global phase number at launch start, written by the previous launch
    uint gphase = gbase;
    __global long* ax = (__global long*)(scratch + S_AX);
    __global long* ah = (__global long*)(scratch + S_AH);
    __global long* aqkv = (__global long*)(scratch + S_AQKV);
    __global long* ag = (__global long*)(scratch + S_AG);
    __global long* au = (__global long*)(scratch + S_AU);
    __global half* act = (__global half*)(scratch + S_ACT);
    __global half* at = (__global half*)(scratch + S_AT);
    __global float* part = (__global float*)(scratch + S_PART);

    const __global half* x0 = hidden + (size_t)token * MK_H;
    const __global half* cs = cos_t + (size_t)token * MK_HD;
    const __global half* sn = sin_t + (size_t)token * MK_HD;
    const int pos = past_lens[0] + token;
    const __global int* blk_ids = block_indices + block_indices_begins[0];
    const int gsg = get_group_id(0) * NSG + get_sub_group_id();

    if (get_group_id(0) == 0 && get_local_id(0) < 2)
        sync[32 + ((((gphase) + 1) & 3) * 2 + get_local_id(0)) * 16] = 0;
    TR(0);

    for (int l = 0; l < MK_L; ++l) {
        // P1: rms + qkv, seed o-proj output with the residual, clear gate/up acc. The owner WGs of the current block (P2) prefetch
        // its K page (old rows + comp) into SLM, the loads overlap the GEMV
        const bool kown = get_group_id(0) % NP == NP - 1;
        uint2 kpre = 0;
        if (kown && get_local_id(0) < K_PAGE / 8)
            kpre = vload2(get_local_id(0), (const __global uint*)(kv_sel(2 * l, MK_KV_NAMES) +
                                                                 ((size_t)blk_ids[pos / BLK] * MK_NKV + get_group_id(0) / NP) * K_PAGE));
        load_rms_to_slm(ax, l == 0 ? x0 : 0, LPTR(half, l, T_RMS_IN), xs, MK_H, MK_EPS);
        fx_fill(ah, l == 0 ? 0 : ax, l == 0 ? x0 : 0, MK_H);
        fx_fill(ag, 0, 0, MK_I);
        fx_fill(au, 0, 0, MK_I);
        TR(1);
        gemv_dyn(LPTR(uchar, l, T_WQKV), LPTR(half, l, T_SQKV), xs, QKVD, MK_H, MK_KS_QKV, aqkv, WCTR(0), 0, 0, 0);
        if (kown && get_local_id(0) < K_PAGE / 8)
            vstore2(kpre, get_local_id(0), kslm);
        NEXT_PHASE();

        // P2: WG = (kv head, token partition). q/k norm + rope, kv cache write by the owner of the current block, partial
        // attention, the last WG of the kv head combines the NP partials
        TR(1);
        {
            const int kvh = get_group_id(0) / NP, s = get_group_id(0) % NP, lane = get_sub_group_local_id(), sgid = get_sub_group_id();
            // the last partition owns only the current block (it also requantizes K), the others split the older blocks
            const int L = pos + 1, nblk = (L + BLK - 1) / BLK, nold = nblk - 1, bpp = (nold + NP - 2) / (NP - 1);
            const bool own = s == NP - 1;
            const int b0 = own ? nold : s * bpp, b1 = own ? nblk : min(nold, b0 + bpp);
            const int blk = blk_ids[pos / BLK], p = pos % BLK;
            __global uchar* kc = kv_sel(2 * l, MK_KV_NAMES);
            __global uchar* vc = kv_sel(2 * l + 1, MK_KV_NAMES);
            if (sgid < GQA) {
                const float8 y = norm_rope(aqkv + (kvh * GQA + sgid) * MK_HD, LPTR(half, l, T_QN), cs, sn);
                vstore8(convert_float8(convert_half8(y)), 0, qsl + sgid * MK_HD + lane * 8);
            } else if (own && sgid == GQA) {
                vstore8(convert_half8(norm_rope(aqkv + QD + kvh * MK_HD, LPTR(half, l, T_KN), cs, sn)), 0, kl + lane * 8);
            } else if (own && sgid == GQA + 1) {
                v_write(vc + ((size_t)blk * MK_NKV + kvh) * V_PAGE, aqkv + QD + KVD + kvh * MK_HD, p);
            }
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
            TR(3);
            if (own) {
                if (get_local_id(0) < MK_HD / 2)
                    k_write_col(kc + ((size_t)blk * MK_NKV + kvh) * K_PAGE, kl, p, get_local_id(0), (__local uchar*)kslm);
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            TR(7);
            __global float* part_kvh = part + (size_t)kvh * GQA * NP * (MK_HD + 2);
            attn_part(kc, vc, blk_ids, kvh, b0, b1, L, qsl, (__local float*)xs, own ? (const __local uchar*)kslm : (const __local uchar*)0);
            TR(6);
            attn_wg_combine((__local float*)xs, part_kvh + s * (MK_HD + 2));
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
            TR(4);
            if (get_local_id(0) == 0) {
                volatile __global atomic_uint* c = (volatile __global atomic_uint*)(sync + ATTN_CNT + kvh * 16);
                const uint old = atomic_fetch_add_explicit(c, 1u, memory_order_acq_rel, memory_scope_device);
                last_wg = old == NP - 1;
                if (last_wg)
                    atomic_store_explicit(c, 0u, memory_order_relaxed, memory_scope_device);
                atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
            }
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
            TR(5);
            if (last_wg)
                attn_combine(part_kvh, at + kvh * GQA * MK_HD);
        }
        NEXT_PHASE();

        // P3: o-proj (+ residual seeded in P1), clear qkv acc
        load_half_to_slm(at, xs, QD);
        fx_fill(aqkv, 0, 0, QKVD);
        TR(1);
        gemv_dyn(LPTR(uchar, l, T_WO), LPTR(half, l, T_SO), xs, MK_H, QD, MK_KS_O, ah, WCTR(0), 0, 0, 0);
        NEXT_PHASE();

        // P4: rms + gate/up, seed down output with the residual
        load_rms_to_slm(ah, 0, LPTR(half, l, T_RMS_POST), xs, MK_H, MK_EPS);
        fx_fill(ax, ah, 0, MK_H);
        TR(1);
        gemv_dyn(LPTR(uchar, l, T_WG), LPTR(half, l, T_SG), xs, MK_I, MK_H, MK_KS_GU, ag, WCTR(0), LPTR(uchar, l, T_WU), LPTR(half, l, T_SU), au);
        NEXT_PHASE();

        // P5: silu(gate) * up
        TR(1);
        for (int i = get_global_id(0); i < MK_I; i += get_global_size(0)) {
            const float g = (float)(half)((float)ag[i] / FX);
            const float u = (float)(half)((float)au[i] / FX);
            act[i] = (half)(g / (1.f + exp(-g)) * u);
        }
        NEXT_PHASE();

        // P6: down (+ residual seeded in P4)
        load_half_to_slm(act, xs, MK_I);
        TR(1);
        gemv_dyn(LPTR(uchar, l, T_WD), LPTR(half, l, T_SD), xs, MK_H, MK_I, MK_KS_D, ax, WCTR(0), 0, 0, 0);
        NEXT_PHASE();
    }

    if (get_group_id(0) == 0 && get_local_id(0) == 0)
        sync[2] = gphase;
    if (!write_logits) {
        TR(1);
        TR_END();
        return;
    }
    // final rms + lm_head: u8 [V][H], per-row f16 scale and u8 zp, f32 out
    load_rms_to_slm(ax, 0, PTR(half, TAB_GLOBAL + 0), xs, MK_H, MK_EPS);
    TR(1);
    const __global uchar* Wlm = PTR(uchar, TAB_GLOBAL + 1);
    const __global half* Slm = PTR(half, TAB_GLOBAL + 2);
    const __global uchar* Zlm = PTR(uchar, TAB_GLOBAL + 3);
    const int lane = get_sub_group_local_id();
    const int nsg = nwg * NSG;
    for (int r = gsg; r < MK_V; r += nsg) {
        const __global uint* w = (const __global uint*)(Wlm + (size_t)r * MK_H);
        float a = 0.f, xsum = 0.f;
        for (int k = 0; k < MK_H / 4; k += SG) {
            const uint p = intel_sub_group_block_read(w + k);
            const half4 xv = vload4(0, xs + (k + lane) * 4);
            a += (float)xv.s0 * (float)(p & 0xFF) + (float)xv.s1 * (float)((p >> 8) & 0xFF) +
                 (float)xv.s2 * (float)((p >> 16) & 0xFF) + (float)xv.s3 * (float)(p >> 24);
            xsum += (float)xv.s0 + (float)xv.s1 + (float)xv.s2 + (float)xv.s3;
        }
        a = sub_group_reduce_add(a);
        xsum = sub_group_reduce_add(xsum);
        if (lane == 0)
            logits[r] = (float)Slm[r] * (a - (float)Zlm[r] * xsum);
    }
    TR_END();
}
