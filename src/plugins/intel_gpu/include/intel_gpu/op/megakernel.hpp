// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/op.hpp"

namespace ov::intel_gpu::op {

/// \brief MegaKernel - GPU-internal op that runs a whole dense decoder (all layers + final norm + lm_head) with
/// PagedAttention KV caches. Created by MegaKernelFusion (debug option GPU_MEGAKERNEL).
///
/// Inputs (fixed order):
///   IN_HIDDEN .. IN_LM_Z: activations, rope tables, PA metadata, final norm and lm_head (see the constants below)
///   IN_LAYERS + l * PER_LAYER + j: per-layer constants, j in the LayerInput order
///   IN_LAYERS + layers * PER_LAYER + 2 * l (+1): key / value cache of layer l
/// Output: logits f32 [sampled tokens, 1, vocab]
class MegaKernel : public ov::op::Op {
public:
    OPENVINO_OP("MegaKernel", "gpu_opset");

    struct Config {
        size_t layers = 0;
        size_t hidden = 0;
        size_t heads = 0;
        size_t kv_heads = 0;
        size_t head_dim = 0;
        size_t inter = 0;
        size_t vocab = 0;
        float rms_eps = 0.f;
        float qk_eps = 0.f;
        float attn_scale = 0.f;
    };

    enum Input : size_t {
        IN_HIDDEN = 0,
        IN_COS,
        IN_SIN,
        IN_PAST_LENS,
        IN_SUBSEQUENCE_BEGINS,
        IN_BLOCK_INDICES,
        IN_BLOCK_INDICES_BEGINS,
        IN_SAMPLED_TOKENS,
        IN_FINAL_NORM,
        IN_LM_W,
        IN_LM_SCALE,
        IN_LM_ZP,
        IN_LAYERS
    };

    enum LayerInput : size_t {
        L_RMS_IN = 0,
        L_W_QKV,
        L_S_QKV,
        L_Q_NORM,
        L_K_NORM,
        L_W_O,
        L_S_O,
        L_RMS_POST,
        L_W_GATE,
        L_S_GATE,
        L_W_UP,
        L_S_UP,
        L_W_DOWN,
        L_S_DOWN,
        PER_LAYER
    };

    MegaKernel() = default;
    MegaKernel(const ov::OutputVector& args, const Config& config);

    void validate_and_infer_types() override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;
    bool visit_attributes(ov::AttributeVisitor& visitor) override;

    const Config& get_config() const {
        return m_config;
    }

private:
    Config m_config;
};

}  // namespace ov::intel_gpu::op
