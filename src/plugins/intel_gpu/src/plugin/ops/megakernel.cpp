// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/op/megakernel.hpp"

#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/primitives/megakernel.hpp"

namespace ov::op::internal {
using MegaKernel = ov::intel_gpu::op::MegaKernel;
}  // namespace ov::op::internal

namespace ov::intel_gpu {

static void CreateMegaKernelOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::MegaKernel>& op) {
    auto inputs = p.GetInputInfo(op);
    p.add_primitive(*op, cldnn::megakernel(layer_type_name_ID(op), inputs, op->get_config()));
}

REGISTER_FACTORY_IMPL(internal, MegaKernel);

}  // namespace ov::intel_gpu
