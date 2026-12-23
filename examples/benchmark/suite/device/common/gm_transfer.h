/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_GM_TRANSFER_H
#define SHMEMI_BENCHMARK_GM_TRANSFER_H

#include "../adapter/adapter_rma_base.h"

// Issue one peer's plain GM batch, then finish it before reusing the workspace.
template <
    typename T, aclshmem_benchmark_backend_t B, bool IS_PUT, typename Options = aclshmem_benchmark_rma_options<B>,
    typename Shape>
__aicore__ inline void benchmark_gm_transfer_batch(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* ub, uint32_t ub_capacity_bytes, const Shape& shape, uint32_t peer,
    uint32_t qp_index, uint32_t sync_id, uint32_t iterations)
{
    for (uint32_t i = 0; i < iterations; ++i) {
        if constexpr (B == aclshmem_benchmark_backend_t::MTE) {
            // The last MTE3 read is pending when a native NBI copy returns.
            if (i != 0) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(sync_id);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(sync_id);
            }
        }
        if constexpr (IS_PUT) {
            aclshmem_benchmark_put<T, B, Options>(dst, src, ub, ub_capacity_bytes, shape, peer, qp_index, sync_id);
        } else {
            aclshmem_benchmark_get<T, B, Options>(dst, src, ub, ub_capacity_bytes, shape, peer, qp_index, sync_id);
        }
    }
    aclshmem_benchmark_quiet<T, B, Options>(ub, ub_capacity_bytes, peer, qp_index, sync_id);
}

#endif
