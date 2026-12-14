/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../adapter/adapter_udma.h"
#include "../../../common/dispatch_dtype.h"
#include "../p2p_correctness_kernel.h"
#include "../p2p_measurement_kernel.h"
#include "../p2p_multi_qp_channel.h"
#include "../p2p_special_channels.h"

namespace {
constexpr auto backend = aclshmem_benchmark_backend_t::UDMA;
using Operation = aclshmem_benchmark_operation_t;
using Pipe = aclshmem_benchmark_udma_wqe_pipe_t;
using Shape = p2p_contiguous_shape_t;
using Plain = p2p_plain_submit_t;
using Aggregate = p2p_aggregate_submit_t;

template <typename T, bool IS_PUT, class Submit, class Options, class LaunchArgs>
int launch_udma_channel(const LaunchArgs& args)
{
#ifndef ACLSHMEM_RELAY_SUPPORT
    if (args.transfer.qp_map_addr != 0) {
        return launch_p2p_kernel<T, Shape, Submit, p2p_multi_qp_channel_t<backend, IS_PUT, Options>>(args);
    }
#endif
    return launch_p2p_kernel<T, Shape, Submit, p2p_gm_channel_t<backend, IS_PUT, Options>>(args);
}

template <typename T, bool IS_PUT, class Submit, pipe_t PIPE, class LaunchArgs>
int launch_udma_rma(const LaunchArgs& args, aclshmem_benchmark_udma_selector_t options)
{
#define LAUNCH_UDMA_OPTIONS(ORDER, FENCE) \
    return launch_udma_channel<T, IS_PUT, Submit, aclshmem_benchmark_udma_rma_options<PIPE, ORDER, FENCE>>(args)
    switch (static_cast<uint32_t>(options.order) * 2U + options.fence) {
        case 0:
            LAUNCH_UDMA_OPTIONS(ACLSHMEMX_UDMA_ODR_NO, 0U);
        case 1:
            LAUNCH_UDMA_OPTIONS(ACLSHMEMX_UDMA_ODR_NO, 1U);
        case 2:
            LAUNCH_UDMA_OPTIONS(ACLSHMEMX_UDMA_ODR_RO, 0U);
        case 3:
            LAUNCH_UDMA_OPTIONS(ACLSHMEMX_UDMA_ODR_RO, 1U);
        case 4:
            LAUNCH_UDMA_OPTIONS(ACLSHMEMX_UDMA_ODR_SO, 0U);
        case 5:
            LAUNCH_UDMA_OPTIONS(ACLSHMEMX_UDMA_ODR_SO, 1U);
        default:
            return -1;
    }
#undef LAUNCH_UDMA_OPTIONS
}

template <typename T, bool IS_PUT, class LaunchArgs>
int launch_udma(const LaunchArgs& args, const p2p_attributes_t& attrs, aclshmem_benchmark_udma_selector_t options)
{
    const bool is_aggregate = attrs.submit_kind == p2p_submit_kind_t::AGGREGATE;
    using DefaultOptions = aclshmem_benchmark_udma_rma_options<>;
    switch (attrs.protocol) {
        case p2p_protocol_t::RMA:
            if (options.wqe_pipe == Pipe::MTE3) {
                return is_aggregate ? launch_udma_rma<T, IS_PUT, Aggregate, PIPE_MTE3>(args, options) :
                                      launch_udma_rma<T, IS_PUT, Plain, PIPE_MTE3>(args, options);
            }
            if (options.wqe_pipe == Pipe::S && !is_aggregate) {
                return launch_udma_rma<T, IS_PUT, Plain, PIPE_S>(args, options);
            }
            break;
#ifdef ACLSHMEM_RELAY_SUPPORT
        case p2p_protocol_t::RELAY: {
            using Channel = p2p_relay_channel_t<IS_PUT, DefaultOptions>;
            return is_aggregate ? launch_p2p_kernel<T, Shape, Aggregate, Channel>(args) :
                                  launch_p2p_kernel<T, Shape, Plain, Channel>(args);
        }
#else
        case p2p_protocol_t::SIGNAL:
            if constexpr (IS_PUT) {
                return launch_p2p_kernel<T, Shape, Plain, p2p_signal_channel_t<DefaultOptions>>(args);
            }
            break;
#endif
        default:
            break;
    }
    return -1;
}

template <class LaunchArgs>
int dispatch_udma(
    const LaunchArgs& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype,
    aclshmem_benchmark_udma_selector_t options)
{
    return dispatch_benchmark_dtype(dtype, [&](auto element) {
        using T = decltype(element);
        switch (attrs.operation) {
            case Operation::PUT:
            case Operation::BI_PUT:
                return launch_udma<T, true>(args, attrs, options);
            case Operation::GET:
            case Operation::BI_GET:
                return launch_udma<T, false>(args, attrs, options);
        }
        return -1;
    });
}
} // namespace

extern "C" int launch_p2p_correctness(
    const p2p_correctness_args_t& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype,
    aclshmem_benchmark_udma_selector_t options)
{
    return dispatch_udma(args, attrs, dtype, options);
}

extern "C" int launch_p2p_measurement(
    const p2p_measurement_args_t& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype,
    aclshmem_benchmark_udma_selector_t options)
{
    return dispatch_udma(args, attrs, dtype, options);
}
