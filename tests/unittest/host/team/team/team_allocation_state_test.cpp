/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <chrono>
#include <dlfcn.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include <gtest/gtest.h>

#include "acl/acl.h"
#include "mem_entity_def.h"
#include "shmemi_host_common.h"
#include "unittest_main_test.h"

void aclshmemi_team_fail_next_device_update_for_test();
void aclshmemi_team_fill_mask_for_test(int32_t free_team);
void aclshmemi_team_restore_mask_for_test();
bool aclshmemi_fail_init_state_copy_for_test(const void* src);

namespace {
int init_rendezvous[2] = {-1, -1};
// 只让当前用例发起 split 的线程注入故障，其他线程照常调用 ACL。
thread_local bool delay_team_reset = false;
thread_local int reject_team_launch = -1;
thread_local aclError team_launch_error = ACL_SUCCESS;
thread_local int fail_team_init = 0;
thread_local bool init_fault_hit = false;
thread_local size_t fail_team_copy_size = 0;
thread_local bool fail_revoke = false;
thread_local int revoke_updates = 0;
thread_local bool skip_first_team_copy = false;
thread_local bool fail_team_control = false;
thread_local int skip_control_rounds = 0;
thread_local uintptr_t control_slot = 0;
thread_local bool delay_team_publish = false;
thread_local aclrtMemcpyKind fail_team_copy_kind = ACL_MEMCPY_HOST_TO_DEVICE;
} // namespace

// 测试程序只让指定的一次位图或状态拷贝失败，其余调用转给 ACL 动态库。
extern "C" aclError aclrtMemcpy(void* dst, size_t size, const void* src, size_t count, aclrtMemcpyKind kind)
{
    static const auto real_memcpy = reinterpret_cast<decltype(&aclrtMemcpy)>(dlsym(RTLD_NEXT, "aclrtMemcpy"));
    if (aclshmemi_fail_init_state_copy_for_test(src)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    // 记录通知区地址，区分同为 8 字节的控制信号和双 PE 状态回读。
    if (kind == ACL_MEMCPY_HOST_TO_DEVICE && count == sizeof(uint64_t)) {
        control_slot = reinterpret_cast<uintptr_t>(dst);
        if (skip_control_rounds > 0) {
            --skip_control_rounds;
        }
    }
    const auto address = reinterpret_cast<uintptr_t>(src);
    const bool control_copy =
        count == sizeof(uint64_t) &&
        (kind == ACL_MEMCPY_HOST_TO_DEVICE ||
         (address >= control_slot && address < control_slot + team_exchange_stride(g_state.npes)));
    // 单个父成员晚于等待上限发布位图，验证对端能报错退出。
    if (delay_team_publish && kind == ACL_MEMCPY_HOST_TO_DEVICE && count == sizeof(TeamMask)) {
        delay_team_publish = false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    }
    // PE0 已投失败票，PE1 在撤销已发布引用时模拟一次状态更新失败。
    if (kind == ACL_MEMCPY_HOST_TO_DEVICE && src == g_state.p2p_device_heap_base && g_state.team_pools[1] == nullptr) {
        ++revoke_updates;
        if (fail_revoke) {
            fail_revoke = false;
            return ACL_ERROR_INVALID_PARAM;
        }
    }
    if (fail_team_copy_size != 0 && count == fail_team_copy_size && kind == fail_team_copy_kind &&
        control_copy == fail_team_control && (!control_copy || skip_control_rounds == 0)) {
        // 两次状态回读大小相同，测试最终票值时放行第一次回读。
        if (skip_first_team_copy) {
            skip_first_team_copy = false;
        } else {
            fail_team_copy_size = 0;
            return ACL_ERROR_INVALID_PARAM;
        }
    }
    return real_memcpy ? real_memcpy(dst, size, src, count, kind) : ACL_ERROR_INTERNAL_ERROR;
}

// 只在 UT 中拒绝指定的 kernel 提交；未入队的任务不会让后续流同步失败。
extern "C" aclError aclrtLaunchKernelWithArgsArray(
    void* func, uint32_t blocks, aclrtStream stream, aclrtLaunchKernelCfg* cfg, void** args)
{
    static const auto launch =
        reinterpret_cast<decltype(&aclrtLaunchKernelWithArgsArray)>(dlsym(RTLD_NEXT, "aclrtLaunchKernelWithArgsArray"));
    // 倒计数与条件判断分开，轮到指定提交时只拒绝一次。
    if (reject_team_launch > 0) {
        --reject_team_launch;
    } else if (reject_team_launch == 0) {
        reject_team_launch = -1;
        team_launch_error = ACL_ERROR_INVALID_PARAM;
        return team_launch_error;
    }
    return launch ? launch(func, blocks, stream, cfg, args) : ACL_ERROR_INTERNAL_ERROR;
}

extern "C" aclError aclrtLaunchKernelWithHostArgs(
    aclrtFuncHandle func, uint32_t blocks, aclrtStream stream, aclrtLaunchKernelCfg* cfg, void* args, size_t bytes,
    aclrtPlaceHolderInfo* placeholders, size_t count)
{
    static const auto launch =
        reinterpret_cast<decltype(&aclrtLaunchKernelWithHostArgs)>(dlsym(RTLD_NEXT, "aclrtLaunchKernelWithHostArgs"));
    // 倒计数与条件判断分开，轮到指定提交时只拒绝一次。
    if (reject_team_launch > 0) {
        --reject_team_launch;
    } else if (reject_team_launch == 0) {
        reject_team_launch = -1;
        team_launch_error = ACL_ERROR_INVALID_PARAM;
        return team_launch_error;
    }
    return launch ? launch(func, blocks, stream, cfg, args, bytes, placeholders, count) : ACL_ERROR_INTERNAL_ERROR;
}

// 注入的错误只保留到线程下一次查询，其余错误仍从真实 ACL runtime 获取。
extern "C" aclError aclrtGetLastError(aclrtLastErrLevel level)
{
    static const auto last_error =
        reinterpret_cast<decltype(&aclrtGetLastError)>(dlsym(RTLD_NEXT, "aclrtGetLastError"));
    if (level == ACL_RT_THREAD_LEVEL && team_launch_error != ACL_SUCCESS) {
        const auto status = team_launch_error;
        team_launch_error = ACL_SUCCESS;
        return status;
    }
    return last_error ? last_error(level) : ACL_ERROR_INTERNAL_ERROR;
}

void delay_next_team_reset_for_test() { delay_team_reset = true; }

// 模拟某个新成员较晚清零槽位，检查其他成员是否会过早启动 barrier。
extern "C" aclError aclrtMemset(void* ptr, size_t size, int32_t value, size_t count)
{
    if (delay_team_reset && count == SYNC_ARRAY_SIZE) {
        delay_team_reset = false;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    // 新增交换缓冲初始化失败时，健康 PE 也必须进入相同的清理阶段。
    if (fail_team_init == 1) {
        const size_t bytes = ACLSHMEM_MAX_TEAMS * team_exchange_stride(g_state.npes) +
                             (1ULL + std::min<uint32_t>(g_state.npes, TEAM_RECV_BATCH)) * sizeof(TeamMask);
        if (count == bytes) {
            fail_team_init = 0;
            init_fault_hit = true;
            return ACL_ERROR_INVALID_PARAM;
        }
    }
    static const auto real_memset = reinterpret_cast<decltype(&aclrtMemset)>(dlsym(RTLD_NEXT, "aclrtMemset"));
    const auto ret = real_memset ? real_memset(ptr, size, value, count) : ACL_ERROR_INTERNAL_ERROR;
    // 仅在 PE0 耗尽本地堆，让紧接着的交换缓冲分配返回空指针；不插入任何集合操作。
    if (fail_team_init == 2 && ptr == reinterpret_cast<void*>(g_state.core_sync_counter)) {
        fail_team_init = 0;
        const size_t signal_bytes = ((g_state.npes + 2) * sizeof(int32_t) + 511) / 512 * 512;
        const size_t free_bytes = g_state.heap_size - SYNC_POOL_SIZE - SYNC_COUNTERS_SIZE - signal_bytes;
        init_fault_hit = aclshmemi_memory_manager->allocate(free_bytes) != nullptr;
    }
    return ret;
}

namespace {
void test_aclshmem_team_allocation_state(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream;
    test_init(rank_id, n_ranks, local_mem_size, &stream);
    ASSERT_NE(stream, nullptr);

    std::vector<aclshmem_team_t> boundary_teams;
    constexpr int team_count = 65;
    for (int i = 0; i < team_count; ++i) {
        aclshmem_team_t team = ACLSHMEM_TEAM_INVALID;
        ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, n_ranks, &team), ACLSHMEM_SUCCESS);
        boundary_teams.push_back(team);
    }
    ASSERT_GE(boundary_teams.back(), 64);
    EXPECT_EQ(aclshmem_team_n_pes(boundary_teams.back()), n_ranks);

    const aclshmem_team_t first_dynamic_team = boundary_teams.front();
    for (auto team = boundary_teams.rbegin(); team != boundary_teams.rend(); ++team) {
        aclshmem_team_destroy(*team);
    }

    // 默认实例的设备状态直接 D2H 回读，避免探针 kernel 并发写同一个结果缓冲。
    const void* state_addr = reinterpret_cast<const void*>(shm::HYBM_DEVICE_USER_CONTEXT_ADDR);
    aclshmem_device_host_state_t device_state{};
    // 依次覆盖全员失败和仅 PE0 失败；成功发布的成员也须回滚，并允许立即重试。
    for (int failed_pe : {-1, 0}) {
        // -1 保留原有全员故障场景，0 只触发 PE0 的原有测试开关。
        if (failed_pe < 0 || rank_id == failed_pe) {
            aclshmemi_team_fail_next_device_update_for_test();
        }
        fail_revoke = failed_pe == 0 && rank_id == 1;
        revoke_updates = 0;
        const bool retained = fail_revoke;
        aclshmem_team_t failed_team = ACLSHMEM_TEAM_INVALID;
        EXPECT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, n_ranks, &failed_team), ACLSHMEM_INNER_ERROR);
        EXPECT_EQ(failed_team, ACLSHMEM_TEAM_INVALID);
        EXPECT_FALSE(fail_revoke);
        // 撤销失败只更新一次，保留对象和槽位供后续清理。
        if (retained) {
            EXPECT_EQ(revoke_updates, 1);
            ASSERT_NE(g_state.team_pools[first_dynamic_team], nullptr);
        } else {
            EXPECT_EQ(g_state.team_pools[first_dynamic_team], nullptr);
        }

        ASSERT_EQ(
            aclrtMemcpy(
                &device_state, sizeof(device_state), state_addr, sizeof(device_state), ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        // 撤销失败的设备表项须保留原对象，继续回读对象检查成员信息。
        if (retained) {
            ASSERT_EQ(device_state.team_pools[first_dynamic_team], g_state.team_pools[first_dynamic_team]);
            aclshmemx_team_t team_info{};
            ASSERT_EQ(
                aclrtMemcpy(
                    &team_info, sizeof(team_info), device_state.team_pools[first_dynamic_team], sizeof(team_info),
                    ACL_MEMCPY_DEVICE_TO_HOST),
                ACL_SUCCESS);
            EXPECT_EQ(team_info.mype, rank_id);
            EXPECT_EQ(team_info.size, n_ranks);
        } else {
            EXPECT_EQ(device_state.team_pools[first_dynamic_team], nullptr);
        }

        // 任一 PE 保留旧槽位时，新创建须选择另一个共同空闲 ID。
        aclshmem_team_t recovered_team = ACLSHMEM_TEAM_INVALID;
        ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, n_ranks, &recovered_team), ACLSHMEM_SUCCESS);
        const bool slot_retained = failed_pe == 0 && n_ranks > 1;
        EXPECT_EQ(recovered_team, first_dynamic_team + (slot_retained ? 1 : 0));
        aclshmem_barrier(recovered_team);
        aclshmem_team_destroy(recovered_team);
        // 故障消失后显式清理保留的对象，并检查设备表项已被撤销。
        if (retained) {
            aclshmem_team_destroy(first_dynamic_team);
            EXPECT_EQ(g_state.team_pools[first_dynamic_team], nullptr);
            ASSERT_EQ(
                aclrtMemcpy(
                    &device_state, sizeof(device_state), state_addr, sizeof(device_state), ACL_MEMCPY_DEVICE_TO_HOST),
                ACL_SUCCESS);
            EXPECT_EQ(device_state.team_pools[first_dynamic_team], nullptr);
        }
    }

    aclshmemi_team_fail_next_device_update_for_test();
    aclshmem_team_t x_team = ACLSHMEM_TEAM_INVALID;
    aclshmem_team_t y_team = ACLSHMEM_TEAM_INVALID;
    EXPECT_EQ(aclshmem_team_split_2d(ACLSHMEM_TEAM_WORLD, 1, &x_team, &y_team), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(x_team, ACLSHMEM_TEAM_INVALID);
    EXPECT_EQ(y_team, ACLSHMEM_TEAM_INVALID);
    EXPECT_EQ(g_state.team_pools[first_dynamic_team], nullptr);
    if (x_team != ACLSHMEM_TEAM_INVALID) {
        aclshmem_team_destroy(x_team);
    }
    if (y_team != ACLSHMEM_TEAM_INVALID) {
        aclshmem_team_destroy(y_team);
    }

    aclshmemi_team_fill_mask_for_test(first_dynamic_team);
    x_team = ACLSHMEM_TEAM_INVALID;
    y_team = ACLSHMEM_TEAM_INVALID;
    EXPECT_EQ(aclshmem_team_split_2d(ACLSHMEM_TEAM_WORLD, 1, &x_team, &y_team), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(x_team, ACLSHMEM_TEAM_INVALID);
    EXPECT_EQ(y_team, ACLSHMEM_TEAM_INVALID);
    EXPECT_EQ(g_state.team_pools[first_dynamic_team], nullptr);
    if (x_team != ACLSHMEM_TEAM_INVALID) {
        aclshmem_team_destroy(x_team);
    }
    if (y_team != ACLSHMEM_TEAM_INVALID) {
        aclshmem_team_destroy(y_team);
    }
    aclshmemi_team_restore_mask_for_test();

    // A single PE failing during Y creation must make every parent-team member
    // roll back its locally created X/Y teams before returning.
    if (n_ranks == 2) {
        if (rank_id == 0) {
            aclshmemi_team_fill_mask_for_test(first_dynamic_team);
        }
        x_team = ACLSHMEM_TEAM_INVALID;
        y_team = ACLSHMEM_TEAM_INVALID;
        EXPECT_EQ(aclshmem_team_split_2d(ACLSHMEM_TEAM_WORLD, 2, &x_team, &y_team), ACLSHMEM_INNER_ERROR);
        if (rank_id == 0) {
            aclshmemi_team_restore_mask_for_test();
        }
        EXPECT_EQ(x_team, ACLSHMEM_TEAM_INVALID);
        EXPECT_EQ(y_team, ACLSHMEM_TEAM_INVALID);
        EXPECT_EQ(g_state.team_pools[first_dynamic_team], nullptr);

        x_team = ACLSHMEM_TEAM_INVALID;
        y_team = ACLSHMEM_TEAM_INVALID;
        EXPECT_EQ(aclshmem_team_split_2d(ACLSHMEM_TEAM_WORLD, 2, &x_team, &y_team), ACLSHMEM_SUCCESS);
        EXPECT_NE(x_team, ACLSHMEM_TEAM_INVALID);
        EXPECT_NE(y_team, ACLSHMEM_TEAM_INVALID);
        aclshmem_team_destroy(x_team);
        aclshmem_team_destroy(y_team);
    }

    // A failed split must not leave a stale parent-team failure bit that
    // poisons the next collective split.
    x_team = ACLSHMEM_TEAM_INVALID;
    y_team = ACLSHMEM_TEAM_INVALID;
    EXPECT_EQ(aclshmem_team_split_2d(ACLSHMEM_TEAM_WORLD, 1, &x_team, &y_team), ACLSHMEM_SUCCESS);
    EXPECT_NE(x_team, ACLSHMEM_TEAM_INVALID);
    EXPECT_NE(y_team, ACLSHMEM_TEAM_INVALID);
    aclshmem_team_destroy(x_team);
    aclshmem_team_destroy(y_team);

    test_finalize(stream, device_id);
}
} // namespace

TEST(TestTeamApi, TestShmemTeamAllocationState)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_team_allocation_state, local_mem_size, process_count);
}

namespace {
void test_team_bitmap_copy_failure(int rank, int ranks, uint64_t heap_size)
{
    aclrtStream stream = nullptr;
    test_init(rank, ranks, heap_size, &stream);
    ASSERT_NE(stream, nullptr);
    // 默认初始化完成后，team 内部对象不能挤占用户申请的堆容量。
    void* user_heap = aclshmem_malloc(heap_size);
    ASSERT_NE(user_heap, nullptr);
    aclshmem_free(user_heap);
    constexpr size_t bitmap_bytes = ((ACLSHMEM_MAX_TEAMS + 63) / 64) * sizeof(uint64_t);
    // 先完成一次交换，避免首次发送失败时只读到全零缓冲而跳过本地创建、回滚路径。
    aclshmem_team_t warmup_team = ACLSHMEM_TEAM_INVALID;
    ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, ranks, &warmup_team), ACLSHMEM_SUCCESS);
    aclshmem_team_destroy(warmup_team);
    // 分别让子 team 成员和非成员失败，父 team 都必须统一返回并允许立即重试。
    for (int failed_pe : {0, 1}) {
        for (aclrtMemcpyKind kind : {ACL_MEMCPY_HOST_TO_DEVICE, ACL_MEMCPY_DEVICE_TO_HOST}) {
            // 只注入一次位图发送或接收失败，计数器和状态消息保持可用。
            if (rank == failed_pe) {
                fail_team_copy_kind = kind;
                fail_team_copy_size = kind == ACL_MEMCPY_HOST_TO_DEVICE ?
                                          bitmap_bytes :
                                          bitmap_bytes * std::min<uint32_t>(ranks, TEAM_RECV_BATCH);
            }
            aclshmem_team_t team = ACLSHMEM_TEAM_INVALID;
            EXPECT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 2, ranks / 2, &team), ACLSHMEM_INNER_ERROR);
            EXPECT_EQ(team, ACLSHMEM_TEAM_INVALID);
            EXPECT_EQ(fail_team_copy_size, 0U);
            // 旧位图可能使健康 PE 暂时选到其他槽位，失败后所有动态槽都必须释放。
            for (int i = 1; i < ACLSHMEM_MAX_TEAMS; ++i) {
                EXPECT_EQ(g_state.team_pools[i], nullptr);
            }

            // 不额外同步，直接复用释放的槽位并执行 barrier。
            ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, ranks, &team), ACLSHMEM_SUCCESS);
            EXPECT_EQ(team, 1);
            aclshmem_barrier(team);
            aclshmem_team_destroy(team);
        }
    }
    test_finalize(stream, rank % test_gnpu_num + test_first_npu);
}
} // namespace

TEST(TestTeamApi, TestShmemTeamBitmapCopyFailure)
{
    // 全局至少两个 PE 才能覆盖成员与非成员的故障传播，各节点须一致参与。
    if (test_global_ranks < 2) {
        GTEST_SKIP() << "Bitmap failure propagation requires at least two PEs";
    }
    test_mutil_task(test_team_bitmap_copy_failure, 64ULL * 1024 * 1024, test_gnpu_num);
}

namespace {
void test_team_status_copy_failure(int rank, int ranks, uint64_t heap_size)
{
    aclrtStream stream = nullptr;
    test_init(rank, ranks, heap_size, &stream);
    ASSERT_NE(stream, nullptr);

    const auto old_timeout = g_boot_handle.timeControlOut;
    g_boot_handle.timeControlOut = 1;
    // 两个 PE 的状态各占一个 int32_t，拦截器按地址区分状态与控制信号。
    const size_t status_bytes = ranks * sizeof(int32_t);
    if (rank == 0) {
        fail_team_copy_kind = ACL_MEMCPY_DEVICE_TO_HOST;
        fail_team_copy_size = status_bytes;
    }
    aclshmem_team_t team = ACLSHMEM_TEAM_INVALID;
    EXPECT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, ranks, &team), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(team, ACLSHMEM_TEAM_INVALID);
    EXPECT_EQ(fail_team_copy_size, 0U);
    // 各 PE 均须释放已发布的设备槽位。
    for (int i = 1; i < ACLSHMEM_MAX_TEAMS; ++i) {
        EXPECT_EQ(g_state.team_pools[i], nullptr);
    }

    // 不加父 team barrier，直接重试，确认原槽位和新 team 的 barrier 都可用。
    ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, ranks, &team), ACLSHMEM_SUCCESS);
    EXPECT_EQ(team, 1);
    aclshmem_barrier(team);
    aclshmem_team_destroy(team);

    // 最终结果或末次确认失读只返回错误，保留可能已被对端使用的对象。
    for (bool final_ack : {false, true}) {
        if (rank == 1) {
            fail_team_copy_kind = ACL_MEMCPY_DEVICE_TO_HOST;
            fail_team_copy_size = final_ack ? sizeof(uint64_t) : status_bytes;
            fail_team_control = final_ack;
            skip_first_team_copy = !final_ack;
            skip_control_rounds = final_ack ? 6 : 0;
        }
        const auto start = std::chrono::steady_clock::now();
        const auto ret = aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, ranks, &team);
        EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(5));
        if (rank == 1) {
            EXPECT_EQ(ret, ACLSHMEM_INNER_ERROR);
            EXPECT_EQ(team, ACLSHMEM_TEAM_INVALID);
        } else {
            EXPECT_EQ(team, ret == ACLSHMEM_SUCCESS ? 1 : ACLSHMEM_TEAM_INVALID);
        }
        EXPECT_EQ(fail_team_copy_size, 0U);
        EXPECT_NE(g_state.team_pools[1], nullptr);
        fail_team_control = false;
        // 不额外同步，下一次创建避开结果未知的旧槽位，正常 barrier 后再显式清理。
        ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, ranks, &team), ACLSHMEM_SUCCESS);
        EXPECT_EQ(team, 2);
        aclshmem_barrier(team);
        aclshmem_team_destroy(team);
        aclshmem_team_destroy(1);
    }
    // 控制信号单次读写失败直接报错，后续轮次不能冒充当前通知。
    for (auto kind : {ACL_MEMCPY_DEVICE_TO_HOST, ACL_MEMCPY_HOST_TO_DEVICE}) {
        if (rank == 0) {
            fail_team_copy_kind = kind;
            fail_team_copy_size = sizeof(uint64_t);
            fail_team_control = true;
        }
        EXPECT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, ranks, &team), ACLSHMEM_INNER_ERROR);
        EXPECT_EQ(team, ACLSHMEM_TEAM_INVALID);
        EXPECT_EQ(fail_team_copy_size, 0U);
        fail_team_control = false;
        ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, ranks, &team), ACLSHMEM_SUCCESS);
        aclshmem_barrier(team);
        aclshmem_team_destroy(team);
    }
    // 发布超时也只影响本次切分，迟到成员加入后仍能继续创建。
    delay_team_publish = rank == 0;
    EXPECT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, ranks, &team), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(team, ACLSHMEM_TEAM_INVALID);
    ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, ranks, &team), ACLSHMEM_SUCCESS);
    aclshmem_barrier(team);
    aclshmem_team_destroy(team);
    // 首个 X team 在根 PE 发布失败时，两轴均返回 INVALID；下一次 split_2d 可立即重试。
    aclshmem_team_t x, y;
    if (rank == 0) {
        aclshmemi_team_fail_next_device_update_for_test();
    }
    EXPECT_NE(aclshmem_team_split_2d(ACLSHMEM_TEAM_WORLD, 1, &x, &y), ACLSHMEM_SUCCESS);
    EXPECT_EQ(x, ACLSHMEM_TEAM_INVALID);
    EXPECT_EQ(y, ACLSHMEM_TEAM_INVALID);
    ASSERT_EQ(aclshmem_team_split_2d(ACLSHMEM_TEAM_WORLD, 1, &x, &y), ACLSHMEM_SUCCESS);
    aclshmem_team_destroy(x);
    aclshmem_team_destroy(y);
    // PE1 漏读首个 X 的最终结果，后续轴仍成功；二维整体确认必须让两端都返回失败。
    if (rank == 1) {
        fail_team_copy_kind = ACL_MEMCPY_DEVICE_TO_HOST;
        fail_team_copy_size = status_bytes;
        skip_first_team_copy = true;
    }
    EXPECT_EQ(aclshmem_team_split_2d(ACLSHMEM_TEAM_WORLD, 1, &x, &y), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(x, ACLSHMEM_TEAM_INVALID);
    EXPECT_EQ(y, ACLSHMEM_TEAM_INVALID);
    EXPECT_EQ(fail_team_copy_size, 0U);
    ASSERT_EQ(aclshmem_team_split_2d(ACLSHMEM_TEAM_WORLD, 1, &x, &y), ACLSHMEM_SUCCESS);
    aclshmem_barrier(x);
    aclshmem_barrier(y);
    aclshmem_team_destroy(x);
    aclshmem_team_destroy(y);
    g_boot_handle.timeControlOut = old_timeout;
    test_finalize(stream, rank % test_gnpu_num + test_first_npu);
}
} // namespace

TEST(TestTeamApi, TestShmemTeamStatusCopyFailure)
{
    // 该场景需要 PE0 回读失败、PE1 回读成功两路，限定双 PE 运行。
    if (test_global_ranks != 2) {
        GTEST_SKIP() << "Status copy failure propagation requires exactly two PEs";
    }
    test_mutil_task(test_team_status_copy_failure, 64ULL * 1024 * 1024, test_gnpu_num);
}

namespace {
void test_aclshmem_nested_team_slot(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream;
    test_init(rank_id, n_ranks, local_mem_size, &stream);
    ASSERT_NE(stream, nullptr);

    // WORLD 创建偶数父 team，后续仅父成员参加嵌套创建。
    aclshmem_team_t parent = ACLSHMEM_TEAM_INVALID;
    ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 2, n_ranks / 2, &parent), ACLSHMEM_SUCCESS);
    // 父 team 外直接等待 WORLD barrier，嵌套创建不得等待这些 PE。
    if (parent != ACLSHMEM_TEAM_INVALID) {
        const int last_rank = n_ranks / 2 - 1;
        aclshmem_team_t edge = ACLSHMEM_TEAM_WORLD;
        // 尾成员超出父 team 时全员拒绝；恰好命中最后一个父成员时允许创建。
        EXPECT_EQ(aclshmem_team_split_strided(parent, last_rank, 1, 2, &edge), ACLSHMEM_INVALID_PARAM);
        EXPECT_EQ(edge, ACLSHMEM_TEAM_INVALID);
        ASSERT_EQ(aclshmem_team_split_strided(parent, last_rank, 1, 1, &edge), ACLSHMEM_SUCCESS);
        if (rank_id == last_rank * 2) {
            ASSERT_NE(edge, ACLSHMEM_TEAM_INVALID);
            aclshmem_team_destroy(edge);
        } else {
            EXPECT_EQ(edge, ACLSHMEM_TEAM_INVALID);
        }
        // 内部奇数 PE 对应 WORLD 的 {2, 6, ...}，连续复用并检验 barrier 与创建之间的同步计数交接。
        for (int i = 0; i < 4; ++i) {
            aclshmemx_barrier_on_stream(parent, stream);
            ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
            // 单个父成员晚到，防止旧通知让其他成员提前完成请求交换。
            if (rank_id == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            aclshmem_team_t child = ACLSHMEM_TEAM_INVALID;
            ASSERT_EQ(aclshmem_team_split_strided(parent, 1, 2, n_ranks / 4, &child), ACLSHMEM_SUCCESS);
            aclshmemx_barrier_on_stream(parent, stream);
            ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
            if (rank_id % 4 == 2 && rank_id < n_ranks / 4 * 4) {
                EXPECT_GT(child, parent);
                EXPECT_EQ(aclshmem_team_n_pes(child), n_ranks / 4);
                aclshmem_barrier(child);
                aclshmem_team_destroy(child);
            } else {
                EXPECT_EQ(child, ACLSHMEM_TEAM_INVALID);
            }
        }
        aclshmem_team_destroy(parent);
    }
    aclshmem_barrier_all();
    test_finalize(stream, device_id);
}
} // namespace

TEST(TestTeamApi, TestShmemNestedTeamSlot)
{
    // 嵌套成员范围由全局 PE 数决定，与各节点的本地卡数无关。
    if (test_global_ranks < 4 || test_global_ranks % 2 != 0) {
        GTEST_SKIP() << "This case needs an even number of at least four PEs";
    }
    test_mutil_task(test_aclshmem_nested_team_slot, 1024UL * 1024UL * 1024, test_gnpu_num);
}

namespace {
void test_team_launch_failure(int rank, int ranks, uint64_t heap_size)
{
    aclrtStream stream = nullptr;
    test_init(rank, ranks, heap_size, &stream);
    ASSERT_NE(stream, nullptr);
    const auto old_timeout = g_boot_handle.timeControlOut;
    g_boot_handle.timeControlOut = 1;
    aclshmem_team_t occupied = ACLSHMEM_TEAM_INVALID;
    ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 1, 1, 1, &occupied), ACLSHMEM_SUCCESS);
    // 第一次 kernel 是通知 PUT，第二次是位图 GET；旧接收位图尚未反映 PE1 已占用 ID1。
    for (int launch : {1, 0}) {
        if (rank == 0) {
            reject_team_launch = launch;
        }
        aclshmem_team_t team = ACLSHMEM_TEAM_INVALID;
        EXPECT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, ranks, &team), ACLSHMEM_INNER_ERROR);
        EXPECT_EQ(team, ACLSHMEM_TEAM_INVALID);
        EXPECT_EQ(reject_team_launch, -1);
        EXPECT_EQ(team_launch_error, ACL_SUCCESS);
        EXPECT_EQ(aclrtSynchronizeStream(g_state_host.default_stream), ACL_SUCCESS);
        // 异常实现若返回有效句柄，也先清理，避免负向验证在后续 barrier 中卡死。
        if (team != ACLSHMEM_TEAM_INVALID) {
            aclshmem_team_destroy(team);
        }
        ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, ranks, &team), ACLSHMEM_SUCCESS);
        EXPECT_EQ(team, 2);
        aclshmem_barrier(team);
        aclshmem_team_destroy(team);
    }
    if (occupied != ACLSHMEM_TEAM_INVALID) {
        aclshmem_team_destroy(occupied);
    }
    g_boot_handle.timeControlOut = old_timeout;
    test_finalize(stream, rank % test_gnpu_num + test_first_npu);
}

void test_team_init_failure(int rank, int ranks, uint64_t heap_size)
{
    ASSERT_EQ(close(init_rendezvous[1 - rank]), 0);
    const int device = rank % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    // 分别覆盖清零失败和仅一端分配失败，两端都须报错且能够重新初始化。
    for (int fault : {1, 2}) {
        SCOPED_TRACE(fault);
        // 全员完成上一轮 finalize 后再开始新一轮，确保旧 bootstrap 端口已经释放。
        char ready = 0;
        ASSERT_EQ(send(init_rendezvous[rank], &ready, 1, MSG_NOSIGNAL), 1);
        ASSERT_EQ(recv(init_rendezvous[rank], &ready, 1, 0), 1);
        aclshmemx_init_attr_t attr;
        ASSERT_EQ(test_set_attr(rank, ranks, heap_size, test_global_ipport, &attr), ACLSHMEM_SUCCESS);
        fail_team_init = rank == 0 ? fault : 0;
        init_fault_hit = false;
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_INNER_ERROR);
        EXPECT_EQ(fail_team_init, 0);
        EXPECT_EQ(init_fault_hit, rank == 0);
        EXPECT_NE(aclshmemx_init_status(), ACLSHMEM_STATUS_IS_INITIALIZED);
        // 错误返回只保证本地清理完成，等所有 PE 返回后才能复用同一端口重新初始化。
        ASSERT_EQ(send(init_rendezvous[rank], &ready, 1, MSG_NOSIGNAL), 1);
        ASSERT_EQ(recv(init_rendezvous[rank], &ready, 1, 0), 1);
        ASSERT_EQ(test_set_attr(rank, ranks, heap_size, test_global_ipport, &attr), ACLSHMEM_SUCCESS);
        ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
        void* buffer = aclshmem_malloc(heap_size);
        ASSERT_NE(buffer, nullptr);
        aclshmem_free(buffer);
        ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    }
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
    EXPECT_EQ(close(init_rendezvous[rank]), 0);
}
} // namespace

TEST(TestTeamApi, TestShmemTeamLaunchFailure)
{
    // 双 PE 能精确指定首次通知和首次 GET，并复现两端选中不同 ID 的旧行为。
    if (test_global_ranks != 2) {
        GTEST_SKIP() << "Launch failure propagation requires exactly two PEs";
    }
    test_mutil_task(test_team_launch_failure, 64ULL * 1024 * 1024, test_gnpu_num);
}

TEST(TestTeamApi, TestShmemTeamInitFailure)
{
    // 使用本地进程通信隔离两轮初始化，此用例需要同一主机上的两个 PE。
    if (test_global_ranks != 2 || test_gnpu_num != 2) {
        GTEST_SKIP() << "Initialization failure propagation requires two PEs on one host";
    }
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, init_rendezvous), 0);
    const timeval timeout{30, 0};
    // 对端断言失败提前退出时，接收超时让本 PE 也能报告失败，不会无限等待。
    for (int fd : init_rendezvous) {
        ASSERT_EQ(setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), 0);
    }
    test_mutil_task(test_team_init_failure, 64ULL * 1024 * 1024, test_gnpu_num);
    EXPECT_EQ(close(init_rendezvous[0]), 0);
    EXPECT_EQ(close(init_rendezvous[1]), 0);
}
