// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/pass.hpp"

namespace ov::intel_gpu {

class MegaKernelFusion : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("MegaKernelFusion");
    explicit MegaKernelFusion(size_t mode) : m_mode(mode) {}
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    size_t m_mode;
};

}  // namespace ov::intel_gpu
