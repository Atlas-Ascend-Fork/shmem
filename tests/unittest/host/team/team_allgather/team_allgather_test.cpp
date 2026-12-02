/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <cstdlib>
#include <vector>
#include <gtest/gtest.h>

#include "acl/acl.h"
#include "shmem.h"
#include "shmemi_host_common.h"
#include "init/shmemi_user_buffer_heap.h"
#include "unittest_main_test.h"
#include "team_allgather_kernel.h"

namespace {
constexpr int slice_size = 16;
constexpr size_t slice_bytes = slice_size * sizeof(int32_t);

size_t team_gather_bytes(int ranks) { return (ranks / 2) * slice_bytes; }

::testing::AssertionResult check_odd_slices(const std::vector<int32_t>& values)
{
    // 第 pe 个分片来自 WORLD 的第 2 * pe + 1 个 rank，报告首个损坏元素的位置。
    for (size_t i = 0; i < values.size(); ++i) {
        int pe = static_cast<int>(i / slice_size);
        int expected = (2 * pe + 1) * slice_size + static_cast<int>(i % slice_size);
        if (values[i] != expected) {
            return ::testing::AssertionFailure()
                   << "element " << i << ": expected " << expected << ", got " << values[i];
        }
    }
    return ::testing::AssertionSuccess();
}
} // namespace

void test_aclshmem_team_all_gather(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream;
    test_init(rank_id, n_ranks, local_mem_size, &stream);
    ASSERT_NE(stream, nullptr);

    const int team_size = n_ranks / 2;
    const size_t gather_bytes = team_gather_bytes(n_ranks);
    auto* buffer = static_cast<uint8_t*>(aclshmem_malloc(gather_bytes));
    aclshmem_team_t team_odd = ACLSHMEM_TEAM_INVALID;
    const bool member = rank_id % 2 == 1;
    int32_t status = aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 1, 2, team_size, &team_odd);
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_NE(buffer, nullptr);
    EXPECT_EQ(team_odd != ACLSHMEM_TEAM_INVALID, member);
    // 父成员共同确认分配和切分成功，避免只有部分奇数 PE 进入 kernel。
    if (buffer == nullptr || (team_odd != ACLSHMEM_TEAM_INVALID) != member) {
        status = ACLSHMEM_INNER_ERROR;
    }
    status = aclshmemi_collective_status_gate(status, n_ranks, &g_boot_handle);
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    if (member && status == ACLSHMEM_SUCCESS) {
        int32_t input[slice_size];
        // 同时编码源 rank 和元素下标，分片错位和非首元素损坏都能检出。
        for (int i = 0; i < slice_size; ++i) {
            input[i] = rank_id * slice_size + i;
        }
        auto* slice = buffer + aclshmem_team_my_pe(team_odd) * slice_bytes;
        EXPECT_EQ(aclrtMemcpy(slice, slice_bytes, input, slice_bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        team_allgather(1, stream, util_get_ffts_config(), buffer, team_odd);
        EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);

        std::vector<int32_t> result(team_size * slice_size);
        EXPECT_EQ(
            aclrtMemcpy(result.data(), gather_bytes, buffer, gather_bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        EXPECT_TRUE(check_odd_slices(result));
    }
    if (team_odd != ACLSHMEM_TEAM_INVALID) {
        aclshmem_team_destroy(team_odd);
    }
    if (buffer != nullptr) {
        aclshmem_free(buffer);
    }

    std::cerr << "[TEST] begin to exit...... rank_id: " << rank_id << std::endl;
    test_finalize(stream, device_id);
}

TEST(TestTeamFunc, TestShmemTeam)
{
    const int process_count = test_gnpu_num;
    // 全局少于两个 rank 时无法组成 odd 子 team，各节点在启动进程前一致跳过。
    if (test_global_ranks < 2) {
        GTEST_SKIP() << "team allgather test requires at least two ranks";
    }
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_team_all_gather, local_mem_size, process_count);
}

TEST(TestTeamFunc, TestShmemAllGatherLayout)
{
    // 32/64 个 WORLD PE 分别需要 1024/2048 字节，同时验证末分片的非首元素可被检出。
    for (int ranks : {32, 64}) {
        size_t bytes = team_gather_bytes(ranks);
        ASSERT_EQ(bytes, ranks == 32 ? 1024U : 2048U);
        std::vector<int32_t> values(bytes / sizeof(int32_t));
        for (int rank = 1; rank < ranks; rank += 2) {
            for (int i = 0; i < slice_size; ++i) {
                values[(rank / 2) * slice_size + i] = rank * slice_size + i;
            }
        }
        EXPECT_TRUE(check_odd_slices(values));
        ++values.back();
        EXPECT_FALSE(check_odd_slices(values));
    }
}
