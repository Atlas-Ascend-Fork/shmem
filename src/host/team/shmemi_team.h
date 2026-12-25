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

#include <bitset>
#include <cstddef>
#include <cstdint>
#include "host_device/shmem_common_types.h"

struct aclshmemi_team_context {
    aclshmemx_team_t* pool = nullptr;
    size_t core_sync_pool_size = 0;
    std::bitset<ACLSHMEM_MAX_TEAMS> mask;
};

void aclshmemi_team_switch_context(aclshmemi_team_context& current, const aclshmemi_team_context& next);

int32_t aclshmemi_team_init(int32_t rank, int32_t size, uint32_t aiv_count);

int32_t aclshmemi_team_finalize(bool collective = true);

int32_t aclshmemi_team_reset_for_resume(uint64_t instance_id);

void aclshmemi_team_populate_from_world_pe_mapping(aclshmemx_team_t* team);

void aclshmemi_team_populate_pe_mappings_from_constant_stride(aclshmemx_team_t* team);

int32_t aclshmemi_team_pe_mapping(aclshmem_team_t team, int pe);

#endif // ACLSHMEMI_TEAM_H
