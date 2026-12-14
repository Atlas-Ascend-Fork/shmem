/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../adapter/adapter_rdma.h"
#include "../../../common/dispatch_dtype.h"
#include "../p2p_channel.h"
#include "../p2p_correctness_kernel.h"
#include "../p2p_measurement_kernel.h"
#include "../p2p_multi_qp_channel.h"

namespace {
using Operation = aclshmem_benchmark_operation_t;

#if BENCHMARK_RDMA_EXPLICIT_QP && !defined(BENCHMARK_RDMA_NO_AGGREGATE)
// In this build matrix only XSCALE supports explicit-QP aggregate.
static_assert(
    ACLSHMEM_BENCHMARK_RDMA_AGGREGATE_MAX_OPS == ACLSHMEM_ROCE_QP_AGGREGATE_MAX_OPS,
    "Benchmark XSCALE aggregate limit must mirror the public RoCE Device contract");
#endif

template <typename T, class Channel, class LaunchArgs>
int launch_rdma_channel(const LaunchArgs& args, const p2p_attributes_t& attrs)
{
    using Shape = p2p_contiguous_shape_t;
    switch (attrs.submit_kind) {
        case p2p_submit_kind_t::PLAIN:
            return launch_p2p_kernel<T, Shape, p2p_plain_submit_t, Channel>(args);
#ifndef BENCHMARK_RDMA_NO_AGGREGATE
        case p2p_submit_kind_t::AGGREGATE:
            return launch_p2p_kernel<T, Shape, p2p_aggregate_submit_t, Channel>(args);
#endif
        default:
            return -1;
    }
}

template <typename T, bool IS_PUT, class LaunchArgs>
int launch_rdma(const LaunchArgs& args, const p2p_attributes_t& attrs)
{
    constexpr auto backend = aclshmem_benchmark_backend_t::RDMA;
    using Options = aclshmem_benchmark_rma_options<backend>;
#if BENCHMARK_RDMA_EXPLICIT_QP
    if (args.transfer.qp_map_addr != 0) {
        return launch_rdma_channel<T, p2p_multi_qp_channel_t<backend, IS_PUT, Options>>(args, attrs);
    }
#endif
    return launch_rdma_channel<T, p2p_gm_channel_t<backend, IS_PUT, Options>>(args, attrs);
}

template <class LaunchArgs>
int dispatch_rdma(const LaunchArgs& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype)
{
    return dispatch_benchmark_dtype(dtype, [&](auto element) {
        using T = decltype(element);
        switch (attrs.operation) {
            case Operation::PUT:
            case Operation::BI_PUT:
                return launch_rdma<T, true>(args, attrs);
            case Operation::GET:
            case Operation::BI_GET:
                return launch_rdma<T, false>(args, attrs);
        }
        return -1;
    });
}
} // namespace

extern "C" int launch_p2p_correctness(
    const p2p_correctness_args_t& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype,
    aclshmem_benchmark_udma_selector_t)
{
    return dispatch_rdma(args, attrs, dtype);
}

extern "C" int launch_p2p_measurement(
    const p2p_measurement_args_t& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype,
    aclshmem_benchmark_udma_selector_t)
{
    return dispatch_rdma(args, attrs, dtype);
}
