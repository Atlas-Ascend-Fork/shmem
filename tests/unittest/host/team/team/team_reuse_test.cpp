/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include "acl/acl.h"
#include "shmemi_host_common.h"
#include "unittest_main_test.h"

void launch_team_reuse_barrier(void* stream, uint64_t config, aclshmem_team_t team);
void delay_next_team_reset_for_test();

namespace {
// 连续更换槽位成员并立即执行 barrier，覆盖旧计数残留和清零时序两个问题。
void test_team_reuse(int rank, int ranks, uint64_t heap_size)
{
    aclrtStream stream = nullptr;
    test_init(rank, ranks, heap_size, &stream);
    ASSERT_NE(stream, nullptr);
    aclshmem_team_t old_slot = ACLSHMEM_TEAM_INVALID;
    // {0,1} 与 {0,2} 交替使用同一槽位，让新加入成员和原成员拥有不同的历史计数。
    for (int round = 0; round < 6; ++round) {
        int stride = round % 2 == 0 ? 1 : 2;
        // 仅延迟新成员的真实清零操作；生产代码不包含这个测试开关。
        if (rank == 2 && stride == 2) {
            delay_next_team_reset_for_test();
        }
        aclshmem_team_t team = ACLSHMEM_TEAM_INVALID;
        ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, stride, 2, &team), ACLSHMEM_SUCCESS);
        // split 返回后立即使用，不以 WORLD barrier 掩盖成员就绪缺口。
        if (team != ACLSHMEM_TEAM_INVALID) {
            EXPECT_EQ(team, 1);
            if (old_slot != ACLSHMEM_TEAM_INVALID) {
                EXPECT_EQ(team, old_slot);
            }
            old_slot = team;
            // 两次 barrier 留下非零历史计数；下一轮必须重新归零并保持成员一致。
            for (int i = 0; i < 2; ++i) {
                launch_team_reuse_barrier(stream, util_get_ffts_config(), team);
                ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
            }
            aclshmem_team_destroy(team);
        }
    }
    aclshmem_barrier_all();
    test_finalize(stream, rank % test_gnpu_num + test_first_npu);
}
} // namespace

TEST(TestTeamApi, TestShmemTeamReuseBarrier)
{
    // 按全局 PE 数统一决定是否执行，避免不同节点一端运行、一端跳过。
    if (test_global_ranks < 3) {
        GTEST_SKIP() << "Changing members requires at least three PEs";
    }
    test_mutil_task(test_team_reuse, 64ULL * 1024 * 1024, test_gnpu_num);
}
