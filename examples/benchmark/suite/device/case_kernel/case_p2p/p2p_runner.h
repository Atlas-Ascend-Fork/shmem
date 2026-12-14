/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_P2P_RUNNER_H
#define SHMEMI_BENCHMARK_P2P_RUNNER_H

#include "p2p_shape.h"
#include "device/gm2gm/shmem_device_cc.h"
#if defined(BENCHMARK_TEAM_RDMA)
#include "device/gm2gm/engine/shmem_device_rdma.h"
#endif
#include "../../../p2p_schedule.h"
#include "p2p_submit.h"

template <aclshmem_benchmark_backend_t B>
__aicore__ inline void p2p_phase_sync()
{
#if defined(BENCHMARK_TEAM_RDMA)
    if constexpr (B == aclshmem_benchmark_backend_t::RDMA) {
        const bool is_multi_core = AscendC::GetBlockNum() > 1;
        // Join the previous phase and release the next phase around the perftest RoCE call.
        if (is_multi_core) {
            AscendC::SyncAll<true>();
        }
        if (!is_multi_core || AscendC::GetBlockIdx() == 0) {
            aclshmemx_roce_barrier_all();
        }
        if (is_multi_core) {
            AscendC::SyncAll<true>();
        }
        return;
    }
#endif
    aclshmemx_sync_vec_all();
}

template <class Submit, class Channel, bool IS_SLOTTED, typename T, class Shape>
__aicore__ inline void p2p_run_batch(p2p_batch_t<T>& batch, const Shape& shape)
{
    if (batch.batch_rounds != 0) {
        Submit::template run<Channel, IS_SLOTTED>(batch, shape);
        Channel::complete(batch);
    }
}

template <class Submit, class Channel, bool IS_SLOTTED, bool ADVANCE_SLOTS, typename T, class Shape>
__aicore__ inline void p2p_run_rounds(
    p2p_batch_t<T>& batch, const Shape& shape, const p2p_batch_schedule_t& rounds, uint64_t first_epoch)
{
    if constexpr (IS_SLOTTED) {
        batch.slot_start = 0;
        if constexpr (Channel::has_signal) {
            batch.first_epoch = first_epoch;
        }
    }
    batch.batch_rounds = rounds.window_rounds;
    for (uint64_t i = 0; i < rounds.full_batches; ++i) {
        p2p_run_batch<Submit, Channel, IS_SLOTTED>(batch, shape);
        if constexpr (IS_SLOTTED) {
            if constexpr (Channel::has_signal) {
                batch.first_epoch += rounds.window_rounds;
            }
            if constexpr (ADVANCE_SLOTS) {
                batch.slot_start += rounds.window_rounds;
            }
        }
    }
    if (rounds.tail_rounds != 0) {
        batch.batch_rounds = rounds.tail_rounds;
        p2p_run_batch<Submit, Channel, IS_SLOTTED>(batch, shape);
    }
}

template <class Channel, class Shape, typename T>
__aicore__ inline uint32_t p2p_prepare_ub(const p2p_batch_t<T>& batch, uint32_t pe, bool is_issuer)
{
    if constexpr (Channel::has_ub_endpoint) {
        if (is_issuer) {
            const uint32_t elements = Channel::template staging_elements<T, Shape>(batch);
            Channel::seed(batch, elements, pe);
            return elements;
        }
    }
    return 0;
}

template <class Channel, typename T>
__aicore__ inline void p2p_copy_ub_to_gm(const p2p_batch_t<T>& batch, uint32_t elements, uint32_t pe)
{
    if constexpr (Channel::has_ub_endpoint) {
        if (elements != 0) {
            Channel::store(batch, elements, pe);
        }
    }
}

template <class Shape, class Submit, class Channel, bool IS_SLOTTED, typename T>
__aicore__ inline void p2p_run_correctness(
    p2p_batch_t<T>& batch, uint32_t pe, bool is_issuer, const p2p_batch_schedule_t& schedule, uint64_t first_epoch)
{
    const auto shape = Shape::get(batch);
    const uint32_t ub_elements = p2p_prepare_ub<Channel, Shape>(batch, pe, is_issuer);
    p2p_phase_sync<Channel::backend>();
    if (is_issuer) {
        p2p_run_rounds<Submit, Channel, IS_SLOTTED, true>(batch, shape, schedule, first_epoch);
    }
    p2p_copy_ub_to_gm<Channel>(batch, ub_elements, pe);
    p2p_phase_sync<Channel::backend>(); // All requests and UB writeback have completed.
}

template <class Shape, class Submit, class Channel, bool IS_SLOTTED, typename T>
__aicore__ inline int64_t p2p_run_measurement(
    p2p_batch_t<T>& batch, uint32_t pe, bool is_issuer, uint32_t warmup_rounds, const p2p_batch_schedule_t& schedule)
{
    const auto shape = Shape::get(batch);
    const uint32_t ub_elements = p2p_prepare_ub<Channel, Shape>(batch, pe, is_issuer);
    if (warmup_rounds != 0) {
        const auto warmup = p2p_split_rounds(warmup_rounds, schedule.window_rounds);
        p2p_phase_sync<Channel::backend>();
        if (is_issuer) {
            p2p_run_rounds<Submit, Channel, IS_SLOTTED, false>(batch, shape, warmup, 0);
        }
    }
    p2p_phase_sync<Channel::backend>();
    if (!is_issuer) {
        return 0;
    }
    const int64_t start_cycles = AscendC::GetSystemCycle();
    p2p_run_rounds<Submit, Channel, IS_SLOTTED, false>(batch, shape, schedule, warmup_rounds);
    const int64_t cycles = AscendC::GetSystemCycle() - start_cycles;
    p2p_copy_ub_to_gm<Channel>(batch, ub_elements, pe);
    return cycles;
}

#endif
