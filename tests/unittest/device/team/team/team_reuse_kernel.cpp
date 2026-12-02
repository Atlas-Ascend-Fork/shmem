/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "shmem.h"

// 只调用公开 barrier，让测试直接验证槽位复用后的设备同步行为。
extern "C" ACLSHMEM_GLOBAL void team_reuse_barrier(uint64_t config, aclshmem_team_t team)
{
    util_set_ffts_config(config);
    aclshmem_barrier(team);
}

void launch_team_reuse_barrier(void* stream, uint64_t config, aclshmem_team_t team)
{
    team_reuse_barrier<<<1, nullptr, stream>>>(config, team);
}
