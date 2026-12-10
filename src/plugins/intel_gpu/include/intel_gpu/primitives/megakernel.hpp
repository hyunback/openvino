// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <vector>

#include "intel_gpu/op/megakernel.hpp"
#include "primitive.hpp"

namespace cldnn {
using MegaKernel = ov::intel_gpu::op::MegaKernel;

/// @brief Whole-model decoder megakernel, see ov::intel_gpu::op::MegaKernel for the inputs.
struct megakernel : public primitive_base<megakernel> {
    CLDNN_DECLARE_PRIMITIVE(megakernel)

    megakernel() : primitive_base("", {}) {}

    megakernel(const primitive_id& id, const std::vector<input_info>& inputs, const MegaKernel::Config& config)
        : primitive_base(id, inputs, 1, {optional_data_type()}),
          _config(config) {}

    MegaKernel::Config _config;

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }
        auto rhs_casted = downcast<const megakernel>(rhs);
        return std::memcmp(&_config, &rhs_casted._config, sizeof(_config)) == 0;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<megakernel>::save(ob);
        ob << make_data(&_config, sizeof(_config));
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<megakernel>::load(ib);
        ib >> make_data(&_config, sizeof(_config));
    }
};

}  // namespace cldnn
