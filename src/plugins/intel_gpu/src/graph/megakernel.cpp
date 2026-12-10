// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <string>

#include "json_object.h"
#include "megakernel_inst.h"
#include "primitive_type_base.h"

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(megakernel)

template <typename ShapeType>
std::vector<layout> megakernel_inst::calc_output_layouts(const megakernel_node& /*node*/, const kernel_impl_params& impl_param) {
    auto desc = impl_param.typed_desc<megakernel>();
    const auto& sampled = impl_param.get_input_layout(MegaKernel::IN_SAMPLED_TOKENS).get_partial_shape();
    ov::PartialShape out_shape{sampled[0], 1, static_cast<int64_t>(desc->_config.vocab)};
    return {layout(out_shape, ov::element::f32, format::bfyx)};
}

template std::vector<layout> megakernel_inst::calc_output_layouts<ov::PartialShape>(const megakernel_node& node,
                                                                                      const kernel_impl_params& impl_param);

layout megakernel_inst::calc_output_layout(const megakernel_node& node, const kernel_impl_params& impl_param) {
    return calc_output_layouts<ov::PartialShape>(node, impl_param)[0];
}

std::string megakernel_inst::to_string(const megakernel_node& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();
    json_composite info;
    info.add("layers", desc->_config.layers);
    info.add("hidden", desc->_config.hidden);
    info.add("vocab", desc->_config.vocab);
    node_info->add("megakernel info", info);
    std::stringstream primitive_description;
    node_info->dump(primitive_description);
    return primitive_description.str();
}

megakernel_inst::typed_primitive_inst(network& network, const megakernel_node& node) : parent(network, node) {}

}  // namespace cldnn
