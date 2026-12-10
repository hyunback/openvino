// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/op/megakernel.hpp"

namespace ov::intel_gpu::op {

MegaKernel::MegaKernel(const ov::OutputVector& args, const Config& config) : ov::op::Op(args), m_config(config) {
    constructor_validate_and_infer_types();
}

void MegaKernel::validate_and_infer_types() {
    const size_t expected = IN_LAYERS + m_config.layers * (PER_LAYER + 2);
    NODE_VALIDATION_CHECK(this, get_input_size() == expected, "MegaKernel: expected ", expected, " inputs, got ", get_input_size());
    const auto& sampled = get_input_partial_shape(IN_SAMPLED_TOKENS);
    NODE_VALIDATION_CHECK(this, sampled.rank().is_static() && sampled.rank().get_length() == 1, "MegaKernel: sampled tokens must be 1D");
    set_output_type(0, ov::element::f32, ov::PartialShape{sampled[0], 1, static_cast<int64_t>(m_config.vocab)});
}

std::shared_ptr<ov::Node> MegaKernel::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);
    return std::make_shared<MegaKernel>(new_args, m_config);
}

bool MegaKernel::visit_attributes(ov::AttributeVisitor& visitor) {
    visitor.on_attribute("layers", m_config.layers);
    visitor.on_attribute("hidden", m_config.hidden);
    visitor.on_attribute("heads", m_config.heads);
    visitor.on_attribute("kv_heads", m_config.kv_heads);
    visitor.on_attribute("head_dim", m_config.head_dim);
    visitor.on_attribute("inter", m_config.inter);
    visitor.on_attribute("vocab", m_config.vocab);
    visitor.on_attribute("rms_eps", m_config.rms_eps);
    visitor.on_attribute("qk_eps", m_config.qk_eps);
    visitor.on_attribute("attn_scale", m_config.attn_scale);
    return true;
}

}  // namespace ov::intel_gpu::op
