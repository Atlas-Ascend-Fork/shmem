/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../adapter/adapter_sdma.h"
#include "../../../common/dispatch_dtype.h"
#include "../p2p_channel.h"
#include "../p2p_correctness_kernel.h"
#include "../p2p_measurement_kernel.h"
#include "../p2p_multi_qp_channel.h"

namespace {
template <class LaunchArgs>
int dispatch_sdma(const LaunchArgs& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype)
{
    using Operation = aclshmem_benchmark_operation_t;
    constexpr auto backend = aclshmem_benchmark_backend_t::SDMA;
    using Options = aclshmem_benchmark_rma_options<backend>;
    using Shape = p2p_contiguous_shape_t;
    using Submit = p2p_plain_submit_t;

    return dispatch_benchmark_dtype(dtype, [&](auto element) {
        using T = decltype(element);
        switch (attrs.operation) {
            case Operation::GET:
            case Operation::BI_GET:
                if (args.transfer.qp_map_addr != 0) {
                    return launch_p2p_kernel<T, Shape, Submit, p2p_multi_qp_channel_t<backend, false, Options>>(args);
                }
                return launch_p2p_kernel<T, Shape, Submit, p2p_gm_channel_t<backend, false, Options>>(args);
#ifndef ACLSHMEM_SOC_950
            case Operation::PUT:
            case Operation::BI_PUT:
                if (args.transfer.qp_map_addr != 0) {
                    return launch_p2p_kernel<T, Shape, Submit, p2p_multi_qp_channel_t<backend, true, Options>>(args);
                }
                return launch_p2p_kernel<T, Shape, Submit, p2p_gm_channel_t<backend, true, Options>>(args);
#endif
            default:
                return -1;
        }
    });
}
} // namespace

extern "C" int launch_p2p_correctness(
    const p2p_correctness_args_t& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype,
    aclshmem_benchmark_udma_selector_t)
{
    return dispatch_sdma(args, attrs, dtype);
}

extern "C" int launch_p2p_measurement(
    const p2p_measurement_args_t& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype,
    aclshmem_benchmark_udma_selector_t)
{
    return dispatch_sdma(args, attrs, dtype);
}
