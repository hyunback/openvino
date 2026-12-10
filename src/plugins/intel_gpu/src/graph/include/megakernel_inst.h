// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>
#include <vector>

#include "intel_gpu/primitives/megakernel.hpp"
#include "primitive_inst.h"

namespace cldnn {

template <>
struct typed_program_node<megakernel> : public typed_program_node_base<megakernel> {
private:
    using parent = typed_program_node_base<megakernel>;

public:
    using parent::parent;

    typed_program_node(std::shared_ptr<megakernel> prim, program& prog) : parent(prim, prog) {}
    std::vector<size_t> get_shape_infer_dependencies() const override {
        return {};
    }
};

using megakernel_node = typed_program_node<megakernel>;

template <>
class typed_primitive_inst<megakernel> : public typed_primitive_inst_base<megakernel> {
    using parent = typed_primitive_inst_base<megakernel>;
    using parent::parent;

public:
    template <typename ShapeType>
    static std::vector<layout> calc_output_layouts(const megakernel_node& node, const kernel_impl_params& impl_param);
    static layout calc_output_layout(const megakernel_node& node, const kernel_impl_params& impl_param);
    static std::string to_string(const megakernel_node& node);
    typed_primitive_inst(network& network, const megakernel_node& node);
};

using megakernel_inst = typed_primitive_inst<megakernel>;

}  // namespace cldnn
