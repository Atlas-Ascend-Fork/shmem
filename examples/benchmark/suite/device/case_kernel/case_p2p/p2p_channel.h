/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_P2P_CHANNEL_H
#define SHMEMI_BENCHMARK_P2P_CHANNEL_H

#include "../../adapter/adapter_rma_base.h"
#include "p2p_batch.h"

template <aclshmem_benchmark_backend_t B, bool IS_PUT, class Options>
struct p2p_gm_channel_t {
    using options_t = Options;
    static constexpr auto backend = B;
    static constexpr bool uses_qp_plan = false;
    static constexpr bool has_signal = false;
    static constexpr bool has_ub_endpoint = false;
    static constexpr bool correctness_uses_slots = true;
    static constexpr bool measurement_uses_slots = false;

    template <typename T, class Shape>
    __aicore__ static inline void issue(const p2p_batch_t<T>& batch, const Shape& shape)
    {
        if constexpr (B == aclshmem_benchmark_backend_t::MTE) {
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(batch.sync_id);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(batch.sync_id);
        }
        if constexpr (IS_PUT) {
            aclshmem_benchmark_put<T, B, Options>(
                batch.dst, batch.src, batch.ub, batch.ub_capacity_bytes, shape, batch.peer, batch.qp_index,
                batch.sync_id);
        } else {
            aclshmem_benchmark_get<T, B, Options>(
                batch.dst, batch.src, batch.ub, batch.ub_capacity_bytes, shape, batch.peer, batch.qp_index,
                batch.sync_id);
        }
        if constexpr (B == aclshmem_benchmark_backend_t::MTE) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(batch.sync_id);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(batch.sync_id);
        }
    }

    using aggregate_state_t = aclshmemx_submit_state_t;

    template <typename T>
    __aicore__ static inline void defer(const p2p_batch_t<T>& batch, uint32_t count, aggregate_state_t& state)
    {
        issue_aggregate(batch, count, aclshmemx_defer_t(state));
    }

    template <typename T>
    __aicore__ static inline void submit(const p2p_batch_t<T>& batch, uint32_t count, aggregate_state_t& state)
    {
        issue_aggregate(batch, count, aclshmemx_submit_t(state));
    }

    template <typename T, class Action>
    __aicore__ static inline void issue_aggregate(const p2p_batch_t<T>& batch, uint32_t element_count, Action action)
    {
        if constexpr (IS_PUT) {
            aclshmem_benchmark_aggregate_put<T, B, Options>(
                batch.dst, batch.src, batch.ub, batch.ub_capacity_bytes, element_count, batch.peer, batch.qp_index,
                batch.sync_id, action);
        } else {
            aclshmem_benchmark_aggregate_get<T, B, Options>(
                batch.dst, batch.src, batch.ub, batch.ub_capacity_bytes, element_count, batch.peer, batch.qp_index,
                batch.sync_id, action);
        }
    }

    template <typename T>
    __aicore__ static inline void complete(const p2p_batch_t<T>& batch)
    {
        if constexpr (B == aclshmem_benchmark_backend_t::MTE) {
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            aclshmem_benchmark_quiet<T, B, Options>(
                batch.ub, batch.ub_capacity_bytes, batch.peer, batch.qp_index, batch.sync_id);
        }
    }
};

#endif
