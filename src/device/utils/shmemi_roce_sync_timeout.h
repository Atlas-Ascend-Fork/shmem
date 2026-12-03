/**
 * @cond IGNORE_COPYRIGHT
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * @endcond
 */
#ifndef SHMEMI_ROCE_SYNC_TIMEOUT_H
#define SHMEMI_ROCE_SYNC_TIMEOUT_H

#include "kernel_operator.h"
#include "shmemi_device_common.h"
#include "utils/shmemi_kernel_debug.h"

#include "utils/shmemi_sync_timeout.h"

constexpr uint64_t ACLSHMEMI_ROCE_SYNC_CYCLES_PER_US = ACLSHMEMI_SYNC_CYCLES_PER_US;

enum class aclshmemi_roce_sync_algorithm_t : int32_t { ROCE = 5 };
enum class aclshmemi_roce_sync_phase_t : int32_t { SEND = 3, WAIT = 4, CQ_WAIT = 5 };

struct aclshmemi_roce_sync_timeout_t {
    uint64_t start = aclshmemi_sync_cycle();
    uint64_t timeout_us;
    aclshmemi_roce_sync_algorithm_t algorithm;
    int32_t team;
    aclshmemi_roce_sync_phase_t phase = aclshmemi_roce_sync_phase_t::SEND;
    int32_t generation = -1;
    int32_t round = -1;
    int32_t slot = -1;
    int32_t peer = -1; // World PE; local waits use the local PE and wait_core.
    int32_t local_round = -1;
    int32_t wait_core = -1;
    int32_t qp = -1;
    int32_t qp_peer = -1;
    int64_t submitted = -1;
    int64_t completed = -1;
    int64_t cq_target = -1;

    ACLSHMEM_DEVICE aclshmemi_roce_sync_timeout_t(
        aclshmemi_roce_sync_algorithm_t algorithm_, int32_t team_, uint32_t timeout_us_)
        : timeout_us(timeout_us_), algorithm(algorithm_), team(team_)
    {}

    ACLSHMEM_DEVICE void check(int64_t expected, int64_t observed)
    {
        const uint64_t elapsed = aclshmemi_sync_cycle() - start;
        if (elapsed < timeout_us * ACLSHMEMI_ROCE_SYNC_CYCLES_PER_US) {
            return;
        }
        int32_t core_type = 0;
        if ASCEND_IS_AIV {
            core_type = 1;
        }
        if ASCEND_IS_AIC {
            core_type = 2;
        }
        aclshmemi_kernel_abort(
            "SHMEM_SYNC_TIMEOUT instance=%u team=%d pe=%d core_type=%d core=%u algorithm=%d phase=%d "
            "generation=%d round=%d slot=%d peer=%d wait_core=%d local_round=%d expected=%lld observed=%lld "
            "elapsed_us=%llu timeout_us=%llu qp=%d qp_peer=%d submitted=%lld completed=%lld cq_target=%lld\n",
            static_cast<uint32_t>(aclshmemi_get_current_entity_id() / 2), team, aclshmemi_get_state()->mype, core_type,
            AscendC::GetBlockIdx(), static_cast<int32_t>(algorithm), static_cast<int32_t>(phase), generation, round,
            slot, peer, wait_core, local_round, static_cast<long long>(expected), static_cast<long long>(observed),
            static_cast<unsigned long long>(elapsed / ACLSHMEMI_ROCE_SYNC_CYCLES_PER_US),
            static_cast<unsigned long long>(timeout_us), qp, qp_peer, static_cast<long long>(submitted),
            static_cast<long long>(completed), static_cast<long long>(cq_target));
    }
};

// The primary template is the empty context used when timeout detection is disabled.
template <bool EnableTimeout>
struct aclshmemi_roce_sync_context_t {
    ACLSHMEM_DEVICE aclshmemi_roce_sync_context_t(aclshmemi_roce_sync_algorithm_t, int32_t, uint32_t) {}
};

template <>
struct aclshmemi_roce_sync_context_t<true> : aclshmemi_roce_sync_timeout_t {
    ACLSHMEM_DEVICE aclshmemi_roce_sync_context_t(
        aclshmemi_roce_sync_algorithm_t algorithm, int32_t team, uint32_t timeout_us)
        : aclshmemi_roce_sync_timeout_t(algorithm, team, timeout_us)
    {}
};

ACLSHMEM_DEVICE void aclshmemi_roce_sync_wait(
    __gm__ int32_t* address, int32_t expected, aclshmemi_roce_sync_timeout_t& context)
{
    uint32_t failures = 0;
    AscendC::GlobalTensor<uint8_t> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address));
    while (true) {
        // Keep this helper independent of the collective header's cache helpers.
        __asm__ __volatile__("");
        AscendC::DataCacheCleanAndInvalid<
            uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(global);
        __asm__ __volatile__("");
        const int32_t observed = *address;
        if (aclshmemi_sync_signal_matches(observed, expected)) {
            return;
        }
        if (aclshmemi_sync_timeout_check_due(failures)) {
            context.check(expected, observed);
        }
    }
}

// CQ progress is supplied by the backend's live consumer, rather than a stale GM mirror.
ACLSHMEM_DEVICE void aclshmemi_roce_sync_check_cq(
    aclshmemi_roce_sync_timeout_t* context, uint32_t& failures, uint32_t pe, uint32_t qp, uint32_t target,
    uint32_t completed)
{
    if (context != nullptr && aclshmemi_sync_timeout_check_due(failures)) {
        context->phase = aclshmemi_roce_sync_phase_t::CQ_WAIT;
        context->peer = pe;
        context->qp = qp;
        context->qp_peer = pe;
        context->cq_target = target;
        context->completed = completed;
        context->check(target, completed);
    }
}
#endif
