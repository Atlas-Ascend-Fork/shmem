/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_TEAM_RMA_H
#define SHMEMI_BENCHMARK_TEAM_RMA_H

#include "acl/acl.h"
#include "../adapter/adapter_rma_base.h"
#ifdef BENCHMARK_HAS_MTE
#include "../adapter/adapter_mte.h"
#endif
#if !defined(ACLSHMEM_SOC_950) && defined(BENCHMARK_HAS_SDMA)
#include "../adapter/adapter_sdma.h"
#elif defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT) && defined(BENCHMARK_HAS_UDMA)
#include "../adapter/adapter_udma.h"
#endif
#if defined(BENCHMARK_TEAM_RDMA) && defined(BENCHMARK_HAS_RDMA)
#include "../adapter/adapter_rdma.h"
#endif
#include "dispatch_dtype.h"
#include "gm_transfer.h"
#include "team_phases.h"

template <aclshmem_benchmark_backend_t B, bool Put>
struct team_rma_operation_t {
    static constexpr auto backend = B;
    static constexpr bool is_put = Put;
};

template <bool IS_PUT, class Launch>
inline int dispatch_team_rma(aclshmem_benchmark_backend_t backend, uint32_t cores, Launch launch)
{
    using B = aclshmem_benchmark_backend_t;
    if (cores == 0 || (backend == B::MTE && cores != 1)) {
        return -1;
    }
    switch (backend) {
#ifdef BENCHMARK_HAS_MTE
        case B::MTE:
            return launch(team_rma_operation_t<B::MTE, IS_PUT>{});
#endif
#if !defined(ACLSHMEM_SOC_950) && defined(BENCHMARK_HAS_SDMA)
        case B::SDMA:
            return launch(team_rma_operation_t<B::SDMA, IS_PUT>{});
#elif defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT) && defined(BENCHMARK_HAS_UDMA)
        case B::UDMA:
            return launch(team_rma_operation_t<B::UDMA, IS_PUT>{});
#endif
#if defined(BENCHMARK_TEAM_RDMA) && defined(BENCHMARK_HAS_RDMA)
        case B::RDMA:
#if !BENCHMARK_RDMA_EXPLICIT_QP
            if (cores != 1) {
                return -1;
            }
#endif
            return launch(team_rma_operation_t<B::RDMA, IS_PUT>{});
#endif
        default:
            return -1;
    }
}

template <class Args, class Launch>
inline int dispatch_team_kernel(const Args& args, Launch launch)
{
    const auto launch_typed = [&](auto operation) {
        return dispatch_benchmark_dtype(args.dtype, [&](auto element) {
            (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            launch(operation, element);
            return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        });
    };
    using Op = aclshmem_benchmark_operation_t;
    switch (args.op) {
        case Op::PUT:
            return dispatch_team_rma<true>(args.backend, args.core_count, launch_typed);
        case Op::GET:
            return dispatch_team_rma<false>(args.backend, args.core_count, launch_typed);
        default:
            return -1;
    }
}

template <typename T, aclshmem_benchmark_backend_t B, bool IS_PUT>
__aicore__ inline void team_transfer_peer(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* ub, uint32_t ub_capacity_bytes, uint32_t element_count, uint32_t peer,
    uint32_t qp_index)
{
    if (element_count == 0) {
        return;
    }
    benchmark_gm_transfer_batch<T, B, IS_PUT>(
        dst, src, ub, ub_capacity_bytes, element_count, peer, qp_index, TEAM_SYNC_ID, 1);
}

#endif
