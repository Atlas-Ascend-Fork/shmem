/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_P2P_QP_LAYOUT_H
#define SHMEMI_BENCHMARK_P2P_QP_LAYOUT_H

#include "p2p_types.h"
#include "p2p_contiguous_layout.h"

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
__aicore__
#endif
    constexpr uint32_t
    p2p_qp_plan_capacity(aclshmem_benchmark_backend_t backend)
{
    using B = aclshmem_benchmark_backend_t;
    return backend == B::SDMA ? ACLSHMEM_BENCHMARK_SDMA_MAX_QPS :
                                (backend == B::UDMA || backend == B::RDMA ? ACLSHMEM_BENCHMARK_NETWORK_MAX_QPS : 0);
}

// Address geometry uses logical slice order, independent of the communication QP ID.
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
__aicore__
#endif
    inline p2p_contiguous_slice_t
    p2p_qp_physical_slice(
        uint64_t elements, uint32_t slice_count, uint32_t slice_index, uint32_t core, uint64_t gap_elements)
{
    const auto payload = split_transfer(elements, slice_count, slice_index);
    return {payload, payload.offset_elements + uint64_t(core) * gap_elements};
}

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
__aicore__
#endif
    constexpr uint32_t
    p2p_qp_workspace_stride(uint32_t ub_bytes, uint32_t qp_count)
{
    constexpr uint32_t alignment = ACLSHMEM_BENCHMARK_SDMA_UB_ALIGNMENT_BYTES;
    return ub_bytes / qp_count / alignment * alignment;
}

#endif
