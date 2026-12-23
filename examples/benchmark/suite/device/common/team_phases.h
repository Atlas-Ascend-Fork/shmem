/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_TEAM_PHASES_H
#define SHMEMI_BENCHMARK_TEAM_PHASES_H

#include "kernel_operator.h"
#include "shmem.h"
#include "../benchmark_types.h"
#include "gm_transfer.h"

constexpr uint32_t TEAM_SYNC_ID = 0;

template <aclshmem_benchmark_backend_t B>
struct team_phase_sync_t {
    __ubuf__ uint8_t* scratch;

    __aicore__ inline void wait() const
    {
#if defined(BENCHMARK_TEAM_RDMA)
        if constexpr (B == aclshmem_benchmark_backend_t::RDMA) {
            // RoCE WORLD sync uses QP0 and one shared generation per PE.
            const bool has_multiple_aivs = AscendC::GetBlockNum() > 1;
            if (has_multiple_aivs) {
                AscendC::SyncAll<true>();
            }
            if (AscendC::GetBlockIdx() == 0) {
                aclshmemx_roce_sync_all(scratch, TEAM_SYNC_ID);
            }
            if (has_multiple_aivs) {
                AscendC::SyncAll<true>();
            }
            return;
        }
#endif
        aclshmemx_sync_vec_all();
    }
};

__aicore__ inline void team_flush_duration(__gm__ int64_t* slot)
{
    AscendC::GlobalTensor<int64_t> line;
    line.SetGlobalBuffer(slot);
    AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(
        line);
}

template <aclshmem_benchmark_backend_t B, class Batch>
__aicore__ inline void publish_team_result(
    const Batch& batch, GM_ADDR duration, GM_ADDR core_durations, uint32_t reporter, bool collect, bool timed,
    int64_t cycles)
{
    auto* result = reinterpret_cast<__gm__ int64_t*>(duration);
    // Zero belongs to idle lanes. A bad sample must survive both max reductions.
    if (timed && cycles <= 0) {
        cycles = INT64_MAX;
    }

    // Only multi-AIV issuers have a local workspace. AIV0 keeps its own sample in a register.
    if (core_durations != nullptr) {
        auto* slots = reinterpret_cast<__gm__ int64_t*>(core_durations);
        if (timed && batch.core_index != 0) {
            auto* slot = slots + batch.core_index * ACLSHMEM_BENCHMARK_DURATION_STRIDE;
            *slot = cycles;
            team_flush_duration(slot);
        }
        AscendC::SyncAll<true>();

        if (batch.core_index == 0) {
            int64_t longest = cycles;
            const uint32_t cores = AscendC::GetBlockNum();
            for (uint32_t i = 1; i < cores; ++i) {
                auto* slot = slots + i * ACLSHMEM_BENCHMARK_DURATION_STRIDE;
                team_flush_duration(slot);
                const int64_t value = *slot;
                longest = value > longest ? value : longest;
            }
            *result = longest;
            team_flush_duration(result);
        }
    } else if (timed) {
        *result = cycles;
        team_flush_duration(result);
    }

    batch.sync.wait();

    // Only the reporter collects remote PE durations.
    if (!collect || batch.core_index != 0 || aclshmem_my_pe() != reporter) {
        return;
    }

    int64_t longest = *result;
    auto* ub = reinterpret_cast<__ubuf__ int64_t*>(batch.sync.scratch);
    const uint32_t pes = aclshmem_n_pes();

    for (uint32_t peer = 0; peer < pes; ++peer) {
        if (peer == reporter) {
            continue;
        }

        benchmark_gm_transfer_batch<int64_t, B, false>(
            result, result, ub, batch.params.ub_capacity_bytes, 1, peer, 0, TEAM_SYNC_ID, 1);

        team_flush_duration(result);
        const int64_t value = *result;
        longest = value > longest ? value : longest;
    }

    *result = longest;
    team_flush_duration(result);
}

template <aclshmem_benchmark_backend_t B, bool SYNC_IN_BATCH = false, class Batch>
__aicore__ inline void run_team_phase(
    const Batch& batch, GM_ADDR duration, GM_ADDR core_durations, uint32_t warmup, uint32_t rounds, uint32_t reporter,
    bool collect)
{
    const bool measure = duration != nullptr;
    const bool timed = measure && batch.has_work();

    batch.sync.wait();

    if (!measure || warmup != 0) {
        batch.run(measure ? warmup : rounds);
        if constexpr (!SYNC_IN_BATCH) {
            batch.sync.wait();
        }
    }
    if (!measure) {
        return;
    }

    const int64_t start = timed ? AscendC::GetSystemCycle() : 0;
    batch.run(rounds);
    const int64_t cycles = timed ? AscendC::GetSystemCycle() - start : 0;

    publish_team_result<B>(batch, duration, core_durations, reporter, collect, timed, cycles);
}
#endif
