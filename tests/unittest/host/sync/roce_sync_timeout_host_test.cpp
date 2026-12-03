/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <chrono>
#include <cstdio>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>
#include <gtest/gtest.h>
#include "acl/acl.h"
#include "shmem.h"
#include "shmemi_host_common.h"
#include "init/shmemi_init.h"
#include "unittest_main_test.h"
#include "unittest/utils/roce_sync_timeout_kernel.h"
#include "unittest/utils/sync_timeout_process.h"

namespace {
constexpr uint64_t kLocalBytes = 64ULL << 20;
constexpr uint32_t kIterations = 1000;
constexpr size_t kResultBytes = ROCE_SYNC_TIMEOUT_TEST_SLOT_BYTES;
using sync_timeout_test::kProcessTimeoutSeconds;
constexpr int kNoPublicRoceRoute = 11;

void test_normal(int rank, int ranks, uint64_t bytes, roce_sync_timeout_mode_t mode, uint32_t timeout_us)
{
    alarm(kProcessTimeoutSeconds);
    aclrtStream stream = nullptr;
    ASSERT_EQ(test_rdma_init(rank, ranks, bytes, &stream, timeout_us), ACLSHMEM_SUCCESS);
    ASSERT_FALSE(::testing::Test::HasFailure());
    ASSERT_NE(stream, nullptr);
    uint8_t* output = nullptr;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&output), kResultBytes, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    std::vector<uint64_t> host(kResultBytes / sizeof(uint64_t));
    for (uint32_t blocks : {1U}) {
        SCOPED_TRACE(::testing::Message() << "rank=" << rank << " blocks=" << blocks);
        ASSERT_EQ(aclrtMemset(output, kResultBytes, 0, kResultBytes), ACL_SUCCESS);
        roce_sync_timeout_do(
            blocks, stream, util_get_ffts_config(), mode, roce_sync_timeout_fault_t::NONE, kIterations, output);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpy(host.data(), kResultBytes, output, kResultBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        for (uint32_t core = 0; core < blocks; ++core) {
            EXPECT_EQ(host[core * ROCE_SYNC_TIMEOUT_TEST_SLOT_BYTES / sizeof(uint64_t)], kIterations)
                << "core=" << core;
        }
        ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
    }
    ASSERT_EQ(aclrtFree(output), ACL_SUCCESS);
    test_finalize(stream, rank % test_gnpu_num + test_first_npu);
    alarm(0);
}

void run_normal(roce_sync_timeout_mode_t mode, uint32_t timeout_us = ROCE_SYNC_TIMEOUT_TEST_US)
{
    test_mutil_task(
        [mode, timeout_us](int rank, int ranks, uint64_t bytes) { test_normal(rank, ranks, bytes, mode, timeout_us); },
        kLocalBytes, test_gnpu_num);
}

// A failed device context is deliberately confined to a disposable child.
// Do not finalize or reuse its stream after the expected trap.
void roce_fault_worker(int rank, roce_sync_timeout_mode_t mode, roce_sync_timeout_fault_t fault, int ready_fd)
{
    alarm(kProcessTimeoutSeconds - 5);
    aclrtStream stream = nullptr;
    if (test_rdma_init(rank, 2, kLocalBytes, &stream, ROCE_SYNC_TIMEOUT_TEST_US) != ACLSHMEM_SUCCESS) {
        std::fflush(nullptr);
        _exit(2);
    }
    if (::testing::Test::HasFailure() || stream == nullptr) {
        std::fflush(nullptr);
        _exit(2);
    }
    if (mode == roce_sync_timeout_mode_t::PUBLIC) {
        const uint8_t transport = g_state.topo_list[1 - rank];
        const int has_roce_fallback =
            (transport & ACLSHMEM_TRANSPORT_MTE) == 0 && (transport & ACLSHMEM_TRANSPORT_ROCE) != 0;
        std::array<int, 2> routes{};
        if (g_boot_handle.allgather(&has_roce_fallback, routes.data(), sizeof(has_roce_fallback), &g_boot_handle) !=
            0) {
            _exit(12);
        }
        if (!routes[0] || !routes[1]) {
            test_finalize(stream, rank % test_gnpu_num + test_first_npu);
            std::fflush(nullptr);
            _exit(::testing::Test::HasFailure() ? 13 : kNoPublicRoceRoute);
        }
    }
    uint8_t* output = nullptr;
    if (aclrtMalloc(reinterpret_cast<void**>(&output), kResultBytes, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS) {
        _exit(3);
    }
    if (fault == roce_sync_timeout_fault_t::NONE) {
        uint64_t result = 0;
        if (aclrtMemset(output, kResultBytes, 0, kResultBytes) != ACL_SUCCESS) {
            _exit(14);
        }
        roce_sync_timeout_do(1, stream, util_get_ffts_config(), mode, fault, kIterations, output);
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS ||
            aclrtMemcpy(&result, sizeof(result), output, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
            result != kIterations || aclrtFree(output) != ACL_SUCCESS) {
            _exit(15);
        }
        test_finalize(stream, rank % test_gnpu_num + test_first_npu);
        std::fflush(nullptr);
        _exit(::testing::Test::HasFailure() ? 16 : 0);
    }
    // Exercise the communication path before introducing a missing participant.
    roce_sync_timeout_do(1, stream, util_get_ffts_config(), mode, roce_sync_timeout_fault_t::NONE, 1, output);
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS || aclshmemi_control_barrier_all() != ACLSHMEM_SUCCESS) {
        std::fflush(nullptr);
        _exit(8);
    }
    const auto start = std::chrono::steady_clock::now();
    roce_sync_timeout_do(1, stream, util_get_ffts_config(), mode, fault, 1, output);
    const auto status = aclrtSynchronizeStream(stream);
    if (fault == roce_sync_timeout_fault_t::MISSING_PE && rank == 1) {
        if (status != ACL_SUCCESS) {
            _exit(4);
        }
        sync_timeout_test::park_fault_peer(ready_fd);
    }
    const auto elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    if (elapsed_us < ROCE_SYNC_TIMEOUT_TEST_US) {
        std::fprintf(
            stderr, "Fault returned too early: status=%d elapsed_us=%lld timeout_us=%u\n", status,
            static_cast<long long>(elapsed_us), ROCE_SYNC_TIMEOUT_TEST_US);
        std::fflush(nullptr);
        _exit(9);
    }
    std::fflush(nullptr);
    _exit(status != ACL_SUCCESS ? 0 : 5);
}

void run_isolated(roce_sync_timeout_mode_t mode, roce_sync_timeout_fault_t fault)
{
    if (test_first_rank != 0 || test_global_ranks != 2 || test_gnpu_num != 2) {
        GTEST_SKIP() << "isolated RoCE synchronization requires exactly two local PEs";
    }
    const bool missing_peer = fault == roce_sync_timeout_fault_t::MISSING_PE;
    std::array<sync_timeout_test::fault_child_t, 2> children;
    bool released_peer = false;
    ASSERT_NO_FATAL_FAILURE(sync_timeout_test::run_fault_children(
        children, missing_peer, released_peer,
        [&](int rank, int ready_fd) { roce_fault_worker(rank, mode, fault, ready_fd); }));
    if (mode == roce_sync_timeout_mode_t::PUBLIC && WIFEXITED(children[0].status) &&
        WEXITSTATUS(children[0].status) == kNoPublicRoceRoute && WIFEXITED(children[1].status) &&
        WEXITSTATUS(children[1].status) == kNoPublicRoceRoute) {
        GTEST_SKIP() << "public sync selects RoCE only when the peer is unreachable through MTE";
    }
    sync_timeout_test::expect_fault_children(children, missing_peer, released_peer);
}
} // namespace

TEST(TEST_ROCE_SYNC_TIMEOUT, Normal)
{
#if defined(ACLSHMEM_UT_RDMA_ENABLED)
    run_normal(roce_sync_timeout_mode_t::NORMAL);
#else
    GTEST_SKIP() << "real RoCE synchronization requires an RDMA-enabled build";
#endif
}
TEST(TEST_ROCE_SYNC_TIMEOUT, MissingPe)
{
#if defined(ACLSHMEM_UT_RDMA_ENABLED)
    run_isolated(roce_sync_timeout_mode_t::NORMAL, roce_sync_timeout_fault_t::MISSING_PE);
#else
    GTEST_SKIP() << "real RoCE synchronization requires an RDMA-enabled build";
#endif
}

TEST(TEST_ROCE_SYNC_TIMEOUT, NormalTimeoutDisabled)
{
#if defined(ACLSHMEM_UT_RDMA_ENABLED)
    run_normal(roce_sync_timeout_mode_t::NORMAL, 0);
#else
    GTEST_SKIP() << "real RoCE synchronization requires an RDMA-enabled build";
#endif
}
TEST(TEST_ROCE_SYNC_TIMEOUT, PublicSyncNormal)
{
#if defined(ACLSHMEM_UT_RDMA_ENABLED)
    run_isolated(roce_sync_timeout_mode_t::PUBLIC, roce_sync_timeout_fault_t::NONE);
#else
    GTEST_SKIP() << "real RoCE synchronization requires an RDMA-enabled build";
#endif
}
TEST(TEST_ROCE_SYNC_TIMEOUT, PublicSyncMissingPe)
{
#if defined(ACLSHMEM_UT_RDMA_ENABLED)
    run_isolated(roce_sync_timeout_mode_t::PUBLIC, roce_sync_timeout_fault_t::MISSING_PE);
#else
    GTEST_SKIP() << "real RoCE synchronization requires an RDMA-enabled build";
#endif
}
