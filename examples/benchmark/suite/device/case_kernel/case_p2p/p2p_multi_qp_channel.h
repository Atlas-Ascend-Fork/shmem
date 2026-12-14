/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_P2P_MULTI_QP_CHANNEL_H
#define SHMEMI_BENCHMARK_P2P_MULTI_QP_CHANNEL_H

#include "../../adapter/adapter_rma_base.h"
#include "p2p_batch.h"

template <aclshmem_benchmark_backend_t B, bool IS_PUT, class Options>
struct p2p_multi_qp_channel_t {
    using options_t = Options;
    static constexpr auto backend = B;
    static constexpr bool uses_qp_plan = true;
    static constexpr bool has_signal = false;
    static constexpr bool has_ub_endpoint = false;
    static constexpr bool correctness_uses_slots = true;
    static constexpr bool measurement_uses_slots = false;

    struct aggregate_state_t {
        aclshmemx_submit_state_t states[p2p_qp_plan_capacity(B)];
    };

    template <typename T>
    __aicore__ static inline void issue(const p2p_batch_t<T>& batch, uint32_t)
    {
        for (uint32_t j = 0; j < batch.qp_count; ++j) {
            const auto& req = batch.qp_requests[j];
            if constexpr (IS_PUT) {
                aclshmem_benchmark_put<T, B, Options>(
                    req.dst, req.src, req.ub, req.ub_capacity_bytes, req.element_count, batch.peer, req.qp_index,
                    req.sync_id);
            } else {
                aclshmem_benchmark_get<T, B, Options>(
                    req.dst, req.src, req.ub, req.ub_capacity_bytes, req.element_count, batch.peer, req.qp_index,
                    req.sync_id);
            }
        }
    }

    template <typename Action, typename T>
    __aicore__ static inline void issue_aggregate(const p2p_batch_t<T>& batch, aggregate_state_t& state)
    {
        for (uint32_t j = 0; j < batch.qp_count; ++j) {
            const auto& req = batch.qp_requests[j];
            if constexpr (IS_PUT) {
                aclshmem_benchmark_aggregate_put<T, B, Options>(
                    req.dst, req.src, req.ub, req.ub_capacity_bytes, req.element_count, batch.peer, req.qp_index,
                    req.sync_id, Action(state.states[j]));
            } else {
                aclshmem_benchmark_aggregate_get<T, B, Options>(
                    req.dst, req.src, req.ub, req.ub_capacity_bytes, req.element_count, batch.peer, req.qp_index,
                    req.sync_id, Action(state.states[j]));
            }
        }
    }

    template <typename T>
    __aicore__ static inline void defer(const p2p_batch_t<T>& batch, uint32_t, aggregate_state_t& state)
    {
        issue_aggregate<aclshmemx_defer_t>(batch, state);
    }

    template <typename T>
    __aicore__ static inline void submit(const p2p_batch_t<T>& batch, uint32_t, aggregate_state_t& state)
    {
        issue_aggregate<aclshmemx_submit_t>(batch, state);
    }

    template <typename T>
    __aicore__ static inline void complete(const p2p_batch_t<T>& batch)
    {
        for (uint32_t j = 0; j < batch.qp_count; ++j) {
            const auto& req = batch.qp_requests[j];
            aclshmem_benchmark_quiet<T, B, Options>(
                req.ub, req.ub_capacity_bytes, batch.peer, req.qp_index, req.sync_id);
        }
    }
};

#endif
