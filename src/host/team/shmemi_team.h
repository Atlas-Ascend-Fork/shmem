/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_TEAM_H
#define SHMEMI_TEAM_H

#include <array>
#include <bitset>
#include <cstdint>
#include "host_device/shmem_common_types.h"

using TeamMask = std::array<uint64_t, (ACLSHMEM_MAX_TEAMS + 63) / 64>;

struct aclshmemi_team_context {
    aclshmemx_team_t* pool = nullptr;
    uint8_t* exchange_buffer = nullptr;
    size_t exchange_buffer_bytes = 0;
    size_t core_sync_pool_size = 0;
    std::bitset<ACLSHMEM_MAX_TEAMS> mask;
};

void aclshmemi_team_switch_context(aclshmemi_team_context& current, const aclshmemi_team_context& next);

// 单批最多收集 1024 个 PE，限制大 team 的临时缓冲容量。
constexpr uint32_t TEAM_RECV_BATCH = 1024;

// 每个父 team 保留独立的计数和通知槽。
constexpr uint64_t team_exchange_stride(uint64_t npes)
{
    uint64_t rounds = 0;
    for (uint64_t peers = npes > 0 ? npes - 1 : 0; peers != 0; peers >>= 1) {
        ++rounds;
    }
    return (1 + rounds) * ACLSHMEM_SYNCBIT_SIZE;
}

// 固定预留覆盖最大规模的内部对象，避免挤占用户申请的堆容量。
static_assert(
    SYNC_POOL_SIZE + SYNC_COUNTERS_SIZE + ALIGN_TO((ACLSHMEM_MAX_PES + 2ULL) * sizeof(int32_t), 512ULL) +
            ACLSHMEM_MAX_TEAMS * team_exchange_stride(ACLSHMEM_MAX_PES) + (1ULL + TEAM_RECV_BATCH) * sizeof(TeamMask) <=
        ACLSHMEM_EXTRA_SIZE,
    "ACLSHMEM_EXTRA_SIZE must cover internal control objects and team exchange buffers");

int32_t aclshmemi_team_init(int32_t rank, int32_t size, uint32_t aiv_count);

int32_t aclshmemi_team_finalize(bool collective = true);

int32_t aclshmemi_team_reset_for_resume(uint64_t instance_id);

void aclshmemi_team_populate_from_world_pe_mapping(aclshmemx_team_t* team);

void aclshmemi_team_populate_pe_mappings_from_constant_stride(aclshmemx_team_t* team);

int32_t aclshmemi_team_pe_mapping(aclshmem_team_t team, int pe);

#endif // ACLSHMEMI_TEAM_H
