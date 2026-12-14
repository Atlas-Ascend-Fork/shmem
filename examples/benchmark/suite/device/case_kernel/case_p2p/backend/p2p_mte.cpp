/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../adapter/adapter_mte.h"
#include "../../../common/dispatch_dtype.h"
#include "../p2p_correctness_kernel.h"
#include "../p2p_measurement_kernel.h"
#include "../p2p_special_channels.h"

namespace {
using Backend = aclshmem_benchmark_backend_t;
using Operation = aclshmem_benchmark_operation_t;
using Plain = p2p_plain_submit_t;
using Options = aclshmem_benchmark_rma_options<Backend::MTE>;

template <typename T, class Channel, class LaunchArgs>
int launch_shape(const LaunchArgs& args, const p2p_attributes_t& attrs)
{
    switch (attrs.layout_kind) {
        case p2p_layout_kind_t::CONTIGUOUS:
            return launch_p2p_kernel<T, p2p_contiguous_shape_t, Plain, Channel>(args);
        case p2p_layout_kind_t::STRIDED:
            return launch_p2p_kernel<T, p2p_strided_shape_t, Plain, Channel>(args);
    }
    return -1;
}

template <typename T, bool IS_PUT, class LaunchArgs>
int launch_mte(const LaunchArgs& args, const p2p_attributes_t& attrs)
{
    switch (attrs.protocol) {
        case p2p_protocol_t::L2:
            if constexpr (std::is_same_v<T, int8_t>) {
                using Channel = p2p_l2_channel_t<IS_PUT, Options>;
                return launch_p2p_kernel<T, p2p_contiguous_shape_t, Plain, Channel>(args);
            }
            break;
        case p2p_protocol_t::RMA:
            if (attrs.source_memory == p2p_memory_t::UB || attrs.destination_memory == p2p_memory_t::UB) {
                return launch_shape<T, p2p_ub_channel_t<IS_PUT>>(args, attrs);
            }
            return launch_shape<T, p2p_gm_channel_t<Backend::MTE, IS_PUT, Options>>(args, attrs);
        default:
            break;
    }
    return -1;
}

template <class LaunchArgs>
int dispatch_mte(const LaunchArgs& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype)
{
    return dispatch_benchmark_dtype(dtype, [&](auto element) {
        using T = decltype(element);
        switch (attrs.operation) {
            case Operation::PUT:
            case Operation::BI_PUT:
                return launch_mte<T, true>(args, attrs);
            case Operation::GET:
            case Operation::BI_GET:
                return launch_mte<T, false>(args, attrs);
        }
        return -1;
    });
}
} // namespace

extern "C" int launch_p2p_correctness(
    const p2p_correctness_args_t& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype,
    aclshmem_benchmark_udma_selector_t)
{
    return dispatch_mte(args, attrs, dtype);
}

extern "C" int launch_p2p_measurement(
    const p2p_measurement_args_t& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype,
    aclshmem_benchmark_udma_selector_t)
{
    return dispatch_mte(args, attrs, dtype);
}
