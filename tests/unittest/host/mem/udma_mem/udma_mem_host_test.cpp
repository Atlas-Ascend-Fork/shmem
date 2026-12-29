/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <string>
#include <vector>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <gtest/gtest.h>

#include "acl/acl.h"
#include "host/init/shmem_host_init.h"
#include "shmemi_host_common.h"
#include "mem_entity_default.h"
#include "recovery/shmem_resume.h"
#include "unittest/udma_mem_kernel.h"
#include "unittest_main_test.h"
#include "unittest/recovery_test_hooks.h"
#include "unittest/recovery_kernel.h"
#include "dl_hcomm_api.h"
#include "unittest/utils/scope_env.h"

extern int test_gnpu_num;
extern int test_first_npu;
extern void test_mutil_task(std::function<void(int, int, uint64_t)> func, uint64_t local_mem_size, int processCount);
extern int32_t test_udma_init(int rank_id, int n_ranks, uint64_t local_mem_size, aclrtStream* st);
extern void test_finalize(aclrtStream stream, int device_id);

#ifndef ACLSHMEM_RELAY_SUPPORT
extern void test_udma_qp_data_path(
    uint32_t block_dim, void* stream, uint8_t* symmetric, uint8_t* local_buffer, uint64_t* signal_words,
    uint32_t slice_size, int32_t peer, int32_t operation, uint64_t qp_mask);
#endif

constexpr size_t UDMA_TEST_MESSAGE_SIZE = 64;
constexpr uint32_t UDMA_TEST_ACTION_BATCH_COUNT = 2;
constexpr size_t UDMA_TEST_WRAP_WORKSPACE_SIZE = 5UL * 1024UL * 1024UL;
constexpr size_t UDMA_TEST_VA_GAP_GRANULARITY = 2UL * 1024UL * 1024UL;
constexpr uint64_t UDMA_TEST_WRAP_GUARD_VALUE = 0xC0FFEE1234567890ULL;
constexpr size_t UDMA_TEST_WRAP_RESULT_COUNT = 26;
constexpr size_t UDMA_TEST_WRAP_PIPE_S_LAYOUT_IDX = 0;
constexpr size_t UDMA_TEST_WRAP_PIPE_MTE3_LAYOUT_IDX = 1;
constexpr size_t UDMA_TEST_WRAP_PIPE_S_GUARD_IDX = 2;
constexpr size_t UDMA_TEST_WRAP_PIPE_MTE3_GUARD_IDX = 3;
constexpr size_t UDMA_TEST_WRAP_FAA_LAYOUT_IDX = 4;
constexpr size_t UDMA_TEST_WRAP_CAS_LAYOUT_IDX = 5;
constexpr size_t UDMA_TEST_WRAP_FAA_GUARD_IDX = 6;
constexpr size_t UDMA_TEST_WRAP_CAS_GUARD_IDX = 7;
constexpr size_t UDMA_TEST_WRAP_MULTI_SGE_LAYOUT_IDX = 8;
constexpr size_t UDMA_TEST_WRAP_MULTI_SGE_GUARD_IDX = 9;
constexpr size_t UDMA_TEST_WRAP_MAX_SGE_LAYOUT_IDX = 10;
constexpr size_t UDMA_TEST_WRAP_MAX_SGE_GUARD_IDX = 11;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_PIPE_S_WRITE_SWEEP_IDX = 12;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_PIPE_S_READ_SWEEP_IDX = 13;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_PIPE_S_NOTIFY_SWEEP_IDX = 14;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_PIPE_MTE3_WRITE_SWEEP_IDX = 15;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_PIPE_MTE3_READ_SWEEP_IDX = 16;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_PIPE_MTE3_NOTIFY_SWEEP_IDX = 17;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_MID_RING_WRITE_PIPE_S_IDX = 18;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_MID_RING_WRITE_PIPE_MTE3_IDX = 19;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_MID_RING_NOTIFY_PIPE_S_IDX = 20;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_MID_RING_NOTIFY_PIPE_MTE3_IDX = 21;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_RING_END_WRITE_PIPE_S_IDX = 22;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_RING_END_WRITE_PIPE_MTE3_IDX = 23;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_RING_END_NOTIFY_PIPE_MTE3_IDX = 24;
constexpr size_t UDMA_TEST_WRAP_EXTENDED_SGE_GUARD_IDX = 25;
using UdmaActionTestKernel = void (*)(uint32_t, void*, uint8_t*);

static void prepare_udma_action_input(uint32_t* host_data, size_t total_size, uint32_t rank_id)
{
    bzero(host_data, total_size);
    constexpr uint32_t rankOffset = 100;
    size_t words_per_message = UDMA_TEST_MESSAGE_SIZE / sizeof(uint32_t);
    for (uint32_t i = 0; i < UDMA_TEST_ACTION_BATCH_COUNT; ++i) {
        size_t word_offset = (rank_id * UDMA_TEST_ACTION_BATCH_COUNT + i) * words_per_message;
        host_data[word_offset] = rank_id + rankOffset + i;
    }
}

static void verify_udma_action_output(uint32_t* host_data, uint32_t rank_size)
{
    constexpr uint32_t rankOffset = 100;
    size_t words_per_message = UDMA_TEST_MESSAGE_SIZE / sizeof(uint32_t);
    for (uint32_t rank = 0; rank < rank_size; ++rank) {
        for (uint32_t i = 0; i < UDMA_TEST_ACTION_BATCH_COUNT; ++i) {
            size_t word_offset = (rank * UDMA_TEST_ACTION_BATCH_COUNT + i) * words_per_message;
            ASSERT_EQ(host_data[word_offset], rank + rankOffset + i);
        }
    }
}

static void run_udma_action_test(
    aclrtStream stream, uint8_t* gva, uint32_t rank_id, uint32_t rank_size, UdmaActionTestKernel kernel)
{
    size_t totalSize = UDMA_TEST_MESSAGE_SIZE * UDMA_TEST_ACTION_BATCH_COUNT * rank_size;
    uint32_t block_dim = 1;
    uint32_t* inHost;
    uint32_t* outHost;

    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(&inHost), totalSize), 0);
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(&outHost), totalSize), 0);
    prepare_udma_action_input(inHost, totalSize, rank_id);
    bzero(outHost, totalSize);

    ASSERT_EQ(aclrtMemcpy(gva, totalSize, inHost, totalSize, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    kernel(block_dim, stream, gva);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();
    ASSERT_EQ(aclrtMemcpy(outHost, totalSize, gva, totalSize, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    verify_udma_action_output(outHost, rank_size);

    ASSERT_EQ(aclrtFreeHost(inHost), 0);
    ASSERT_EQ(aclrtFreeHost(outHost), 0);
}

#ifndef ACLSHMEM_RELAY_SUPPORT
static void CheckReconnectUdmaQps(aclrtStream stream, uint8_t* symmetric, int rank, int count, uint32_t qps)
{
    const size_t bytes = qps * 64;
    std::vector<uint8_t> input(bytes, static_cast<uint8_t>(rank + 1));
    std::vector<uint8_t> output(bytes);
    uint8_t* local = nullptr;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&local), bytes, ACL_MEM_MALLOC_NORMAL_ONLY), 0);
    const int next = (rank + 1) % count;
    for (int op : {0, 1}) {
        ASSERT_EQ(aclrtMemset(symmetric, bytes, 0, bytes), 0);
        ASSERT_EQ(aclrtMemcpy(local, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), 0);
        if (op == 1) {
            ASSERT_EQ(aclrtMemcpy(symmetric, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), 0);
            ASSERT_EQ(aclrtMemset(local, bytes, 0, bytes), 0);
        }
        ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
        test_udma_qp_data_path(qps, stream, symmetric, local, nullptr, 64, next, op, ~uint64_t{0});
        ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
        ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
        ASSERT_EQ(aclrtMemcpy(output.data(), bytes, op == 0 ? symmetric : local, bytes, ACL_MEMCPY_DEVICE_TO_HOST), 0);
        const int source = op == 0 ? (rank + count - 1) % count : next;
        for (auto value : output) {
            ASSERT_EQ(value, source + 1);
        }
    }
    EXPECT_EQ(aclrtFree(local), 0);
}
#endif

namespace {
struct ReconnectFailure {
    const char* stage;
    int32_t local_status;
    int32_t collective_status;
    bool fail_factory = false;
};

void configure_reconnect_failure(const ReconnectFailure& failure)
{
    auto& hooks = shm::test::recovery_test_hooks();
    if (std::strcmp(failure.stage, "precheck") == 0) {
        hooks.fail_precheck = true;
    } else if (failure.fail_factory) {
        hooks.throw_on_create = true;
    } else if (std::strcmp(failure.stage, "retire") == 0) {
        hooks.fail_close_device = true;
        hooks.close_device_status = failure.local_status;
    } else if (std::strcmp(failure.stage, "register") == 0) {
        hooks.fail_register_mr = true;
        hooks.register_mr_status = failure.local_status;
    } else if (std::strcmp(failure.stage, "connect") == 0) {
        hooks.fail_connect = true;
        hooks.connect_status = failure.local_status;
    } else if (std::strcmp(failure.stage, "publish") == 0) {
        hooks.fail_publish = true;
        hooks.publish_status = failure.local_status;
    }
}

void check_reconnect_failure(int rank, const ReconnectFailure& failure)
{
    shm::test::reset_recovery_test_hooks();
    auto& hooks = shm::test::recovery_test_hooks();
    if (rank == 0) {
        configure_reconnect_failure(failure);
    }
    const int32_t result = aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT);
    const bool injected = hooks.failure_injected;
    if (std::strcmp(failure.stage, "precheck") == 0) {
        EXPECT_EQ(injected, rank == 0);
        EXPECT_EQ(result, failure.collective_status);
        EXPECT_EQ(hooks.close_calls, 0U);
        shm::test::reset_recovery_test_hooks();
        return;
    }

    // Retry with no injected failure to verify it stops before retiring or reopening resources again.
    hooks.open_device_called = false;
    const auto close_calls_before_retry = hooks.close_calls;
    const int32_t retry = aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT);
    const bool retry_opened_device = hooks.open_device_called;
    const auto close_calls_after_retry = hooks.close_calls;
    shm::test::reset_recovery_test_hooks();

    EXPECT_EQ(injected, rank == 0) << failure.stage;
    EXPECT_FALSE(retry_opened_device) << failure.stage;
    EXPECT_EQ(close_calls_after_retry, close_calls_before_retry) << failure.stage;
    EXPECT_EQ(result, failure.collective_status) << failure.stage;
    EXPECT_EQ(retry, ACLSHMEM_INNER_ERROR) << failure.stage;
}
} // namespace

static void run_reconnect_udma(int engines, uint32_t requested_qps, bool check_failures = false)
{
#if !defined(ACLSHMEM_SOC_950)
    GTEST_SKIP() << "UDMA requires Ascend950";
#endif
#if defined(ACLSHMEM_RELAY_SUPPORT)
    if (requested_qps > 1) {
        GTEST_SKIP() << "UDMA relay requires a single QP";
    }
#endif
    if (test_global_ranks < 2 || test_global_ranks > 8 || test_gnpu_num < test_global_ranks || test_first_rank != 0) {
        GTEST_SKIP() << "Requires two to eight local PEs";
    }
    test_mutil_task(
        [engines, requested_qps, check_failures](int rank, int count, uint64_t size) {
            aclrtStream stream{};
            ASSERT_EQ(aclInit(nullptr), 0);
            ASSERT_EQ(aclrtSetDevice(rank % test_gnpu_num + test_first_npu), 0);
            ASSERT_EQ(aclrtCreateStream(&stream), 0);
            ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), 0);
            const uint32_t qps = requested_qps;
            ASSERT_GE(qps, 1U);
            ASSERT_LE(qps, ACLSHMEM_MAX_QP_NUM);
            aclshmemx_init_attr_t attr{};
            ASSERT_EQ(test_set_attr(rank, count, size, test_global_ipport, &attr), 0);
            attr.option_attr.data_op_engine_type = static_cast<data_op_engine_type_t>(engines);
            if (engines & ACLSHMEM_DATA_OP_UDMA) {
                attr.runtime_config.udma_qp_num = qps;
            }
            ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), 0);
            if (engines & ACLSHMEM_DATA_OP_UDMA) {
                uint32_t actual = 0;
                ASSERT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &actual), 0);
                ASSERT_EQ(actual, qps);
            }
            std::printf("RECONNECT_CONFIG rank=%d engines=%d qps=%u\n", rank, engines, qps);
            auto* buffer = static_cast<uint8_t*>(aclshmem_malloc(4096));
            ASSERT_NE(buffer, nullptr);
            constexpr int recoveries = 2;
            for (int round = 0; round <= recoveries; ++round) {
                if (round != 0) {
                    ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
                    const auto begin = std::chrono::steady_clock::now();
                    const int result = aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT);
                    const double elapsed_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
                    std::printf(
                        "RECONNECT_TIMING rank=%d round=%d ms=%.3f result=%d engines=%d\n", rank, round, elapsed_ms,
                        result, engines);
                    std::fflush(stdout);
                    ASSERT_EQ(result, 0);
                }
                if (engines & ACLSHMEM_DATA_OP_UDMA) {
#ifndef ACLSHMEM_RELAY_SUPPORT
                    CheckReconnectUdmaQps(stream, buffer, rank, count, qps);
                    ASSERT_FALSE(::testing::Test::HasFatalFailure());
#else
                    run_udma_action_test(stream, buffer, rank, count, test_udma_put_action_pointer);
                    run_udma_action_test(stream, buffer, rank, count, test_udma_get_action_pointer);
#endif
                }
                if (engines & ACLSHMEM_DATA_OP_MTE) {
                    CheckReconnectMte(stream, buffer, rank, count);
                    ASSERT_FALSE(::testing::Test::HasFatalFailure());
                }
            }
            aclshmem_free(buffer);
            if (check_failures && count == 2) {
                // Simulate backend results at the stage boundary, after any backend collectives.
                constexpr ReconnectFailure failures[] = {
                    {"precheck", ACLSHMEM_INNER_ERROR, ACLSHMEM_INNER_ERROR},
                    {"retire", 107003, ACLSHMEM_INNER_ERROR},
                    {"create", ACLSHMEM_MALLOC_FAILED, ACLSHMEM_MALLOC_FAILED, true},
                    {"register", ACLSHMEM_INVALID_VALUE, ACLSHMEM_INVALID_VALUE},
                    {"connect", -12345, ACLSHMEM_INNER_ERROR},
                    {"publish", 107003, ACLSHMEM_INNER_ERROR},
                };
                uint64_t instance_id = 1;
                for (const auto& failure : failures) {
                    shm::test::ScopedReconnectTestHooks reconnect_hooks;
                    aclshmemx_init_attr_t fresh{};
                    ASSERT_EQ(test_set_attr(rank, count, size, "tcp://127.0.0.1:0", &fresh), ACLSHMEM_SUCCESS);
                    fresh.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
                    fresh.instance_id = instance_id;
                    fresh.comm_args = nullptr;
                    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &fresh), ACLSHMEM_SUCCESS);
                    ASSERT_EQ(aclshmemx_instance_ctx_set(instance_id), ACLSHMEM_SUCCESS);
                    ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
                    check_reconnect_failure(rank, failure);
                    ASSERT_EQ(aclshmemx_finalize(instance_id), ACLSHMEM_SUCCESS);
                    ++instance_id;
                }
                ASSERT_EQ(aclshmemx_instance_ctx_set(0), ACLSHMEM_SUCCESS);
            }
            test_finalize(stream, rank % test_gnpu_num + test_first_npu);
        },
        64UL * 1024 * 1024, test_global_ranks);
}

TEST(ResumeReconnect, RejectsInvalidTransportTransitionStates)
{
    shm::MemEntityDefault entity(0);
    shm::EntityExportInfo endpoint{};
    shm::SliceExportTransportKey key{};
    shm::transport::HybmTransPrepareOptions peers{};

    EXPECT_EQ(entity.PrepareTransportForReconnect(nullptr), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(entity.ReopenTransport(nullptr, endpoint, key), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(entity.ConnectTransport(peers), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(entity.CloseTransport(), ACLSHMEM_SUCCESS);

    EXPECT_EQ(shm::recovery::public_resume_status(ACLSHMEM_SUCCESS), ACLSHMEM_SUCCESS);
    EXPECT_EQ(shm::recovery::public_resume_status(ACLSHMEM_MALLOC_FAILED), ACLSHMEM_MALLOC_FAILED);
    EXPECT_EQ(shm::recovery::public_resume_status(ACLSHMEM_INVALID_VALUE), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(shm::recovery::public_resume_status(107003), ACLSHMEM_INNER_ERROR);
}

TEST(ResumeReconnect, UdmaReplay)
{
#if defined(ACLSHMEM_RELAY_SUPPORT)
    run_reconnect_udma(ACLSHMEM_DATA_OP_UDMA, 1);
#else
    ScopedEnv ports("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());
    run_reconnect_udma(ACLSHMEM_DATA_OP_UDMA, 1, true);
#endif
}

TEST(ResumeReconnect, UdmaMteReplay) { run_reconnect_udma(ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_MTE, 1); }

TEST(ResumeReconnect, UdmaMultipleQpReplay) { run_reconnect_udma(ACLSHMEM_DATA_OP_UDMA, 4); }

#if !defined(ACLSHMEM_RELAY_SUPPORT)
static uint64_t replay_instance_id = 0;
static void ReplayInstancePut(uint32_t blocks, void* stream, uint8_t* ptr)
{
    test_udma_instance_put(blocks, stream, ptr, replay_instance_id);
}
static void ReplayInstanceGet(uint32_t blocks, void* stream, uint8_t* ptr)
{
    test_udma_instance_get(blocks, stream, ptr, replay_instance_id);
}
TEST(ResumeReconnect, UdmaInstanceReplay)
{
#if !defined(ACLSHMEM_SOC_950)
    GTEST_SKIP() << "UDMA requires Ascend950";
#endif
    if (test_global_ranks != 2 || test_gnpu_num < 2 || test_first_rank != 0) {
        GTEST_SKIP() << "Requires two local PEs";
    }
    ScopedEnv ports("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());
    test_mutil_task(
        [](int rank, int size, uint64_t bytes) {
            ASSERT_EQ(aclInit(nullptr), 0);
            const int device = rank % test_gnpu_num + test_first_npu;
            ASSERT_EQ(aclrtSetDevice(device), 0);
            ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), 0);
            aclrtStream stream{};
            ASSERT_EQ(aclrtCreateStream(&stream), 0);
            uint8_t* buffers[2]{};
            for (uint64_t id : {1U, 2U}) {
                aclshmemx_init_attr_t attr{};
                ASSERT_EQ(test_set_attr(rank, size, bytes, "tcp://127.0.0.1:0", &attr), 0);
                attr.instance_id = id;
                attr.comm_args = nullptr;
                attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
                attr.runtime_config.udma_qp_num = id == 1 ? 2 : 4;
                ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), 0);
                ASSERT_EQ(aclshmemx_instance_ctx_set(id), 0);
                buffers[id - 1] = static_cast<uint8_t*>(aclshmem_malloc(128 * size));
                ASSERT_NE(buffers[id - 1], nullptr);
            }
            for (int round = 0; round < 3; ++round) {
                for (uint64_t id : {1U, 2U}) {
                    ASSERT_EQ(aclshmemx_instance_ctx_set(id), 0);
                    if (round != 0) {
                        ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
                        ASSERT_EQ(aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT), 0);
                    }
                    replay_instance_id = id;
                    run_udma_action_test(stream, buffers[id - 1], rank, size, ReplayInstancePut);
                    ASSERT_FALSE(::testing::Test::HasFatalFailure());
                    run_udma_action_test(stream, buffers[id - 1], rank, size, ReplayInstanceGet);
                    ASSERT_FALSE(::testing::Test::HasFatalFailure());
                }
            }
            for (uint64_t id : {2U, 1U}) {
                ASSERT_EQ(aclshmemx_instance_ctx_set(id), 0);
                aclshmem_free(buffers[id - 1]);
                ASSERT_EQ(aclshmemx_finalize(id), 0);
            }
            EXPECT_EQ(aclrtDestroyStream(stream), 0);
            EXPECT_EQ(aclrtResetDevice(device), 0);
            EXPECT_EQ(aclFinalize(), 0);
        },
        64UL * 1024 * 1024, 2);
}
#endif

#if defined(ACLSHMEM_RELAY_SUPPORT)
TEST(ResumeReconnect, RelayReplay)
{
    if (test_global_ranks < 3 || test_gnpu_num != test_global_ranks || test_first_rank != 0) {
        GTEST_SKIP() << "Requires at least three local PEs";
    }
    test_mutil_task(
        [](int rank, int size, uint64_t bytes) {
            aclrtStream stream{};
            ASSERT_EQ(test_udma_init(rank, size, bytes, &stream), 0);
            auto* heap = static_cast<uint8_t*>(aclshmem_malloc(128 * size));
            ASSERT_NE(heap, nullptr);
            for (int round = 0; round < 3; ++round) {
                if (round != 0) {
                    ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
                    ASSERT_EQ(aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT), 0);
                }
                run_udma_action_test(stream, heap, rank, size, test_udma_reconnect_relay);
            }
            aclshmem_free(heap);
            test_finalize(stream, rank % test_gnpu_num + test_first_npu);
        },
        64UL * 1024 * 1024, test_global_ranks);
}
#endif

static void verify_highlevel_put_signal_data(uint32_t* outHost, uint32_t rank_size)
{
    constexpr size_t message_size = 64;
    constexpr uint32_t rank_offset = 10;
    const size_t words_per_message = message_size / sizeof(uint32_t);
    for (uint32_t rank = 0; rank < rank_size; ++rank) {
        for (size_t i = 0; i < words_per_message; ++i) {
            ASSERT_EQ(outHost[rank * words_per_message + i], rank + rank_offset);
        }
    }
}

static void test_udma_highlevel_put_signal_split_case(
    aclrtStream stream, uint8_t* gva, uint32_t rank_id, uint32_t rank_size, size_t message_size, int32_t signal,
    uint32_t family, bool nbi, bool use_tensor)
{
    SCOPED_TRACE(
        ::testing::Message() << "family=" << family << " nbi=" << nbi << " tensor=" << use_tensor
                             << " message_size=" << message_size);
    constexpr uint8_t rank_offset = 10;
    constexpr size_t boundary_offsets[] = {0, 256UL * 1024UL * 1024UL - 1};
    for (size_t offset : boundary_offsets) {
        uint8_t value = static_cast<uint8_t>(rank_id + rank_offset);
        ASSERT_EQ(
            aclrtMemcpy(
                gva + rank_id * message_size + offset, sizeof(value), &value, sizeof(value), ACL_MEMCPY_HOST_TO_DEVICE),
            0);
    }
    if (message_size > 256UL * 1024UL * 1024UL) {
        uint8_t value = static_cast<uint8_t>(rank_id + rank_offset);
        ASSERT_EQ(
            aclrtMemcpy(
                gva + rank_id * message_size + 256UL * 1024UL * 1024UL, sizeof(value), &value, sizeof(value),
                ACL_MEMCPY_HOST_TO_DEVICE),
            0);
        ASSERT_EQ(
            aclrtMemcpy(
                gva + (rank_id + 1) * message_size - 1, sizeof(value), &value, sizeof(value),
                ACL_MEMCPY_HOST_TO_DEVICE),
            0);
    }

    auto* sig_addr = static_cast<uint8_t*>(aclshmem_malloc(rank_size * sizeof(int32_t)));
    ASSERT_NE(sig_addr, nullptr);
    aclshmemi_control_barrier_all();
    test_udma_highlevel_put_signal_split(1, stream, gva, sig_addr, message_size, signal, family, nbi, use_tensor);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();

    for (uint32_t rank = 0; rank < rank_size; ++rank) {
        for (size_t offset : boundary_offsets) {
            uint8_t value = 0;
            ASSERT_EQ(
                aclrtMemcpy(
                    &value, sizeof(value), gva + rank * message_size + offset, sizeof(value),
                    ACL_MEMCPY_DEVICE_TO_HOST),
                0);
            ASSERT_EQ(value, static_cast<uint8_t>(rank + rank_offset));
        }
        if (message_size > 256UL * 1024UL * 1024UL) {
            uint8_t split_value = 0;
            uint8_t tail_value = 0;
            ASSERT_EQ(
                aclrtMemcpy(
                    &split_value, sizeof(split_value), gva + rank * message_size + 256UL * 1024UL * 1024UL,
                    sizeof(split_value), ACL_MEMCPY_DEVICE_TO_HOST),
                0);
            ASSERT_EQ(
                aclrtMemcpy(
                    &tail_value, sizeof(tail_value), gva + (rank + 1) * message_size - 1, sizeof(tail_value),
                    ACL_MEMCPY_DEVICE_TO_HOST),
                0);
            ASSERT_EQ(split_value, static_cast<uint8_t>(rank + rank_offset));
            ASSERT_EQ(tail_value, static_cast<uint8_t>(rank + rank_offset));
        }
    }

    std::vector<int32_t> signal_values(rank_size, 0);
    ASSERT_EQ(
        aclrtMemcpy(
            signal_values.data(), rank_size * sizeof(int32_t), sig_addr, rank_size * sizeof(int32_t),
            ACL_MEMCPY_DEVICE_TO_HOST),
        0);
    for (uint32_t rank = 0; rank < rank_size; ++rank) {
        if (rank != rank_id) {
            ASSERT_EQ(signal_values[rank], signal);
        }
    }
    aclshmem_free(sig_addr);
}

static uint8_t udma_signal_source_byte(uint32_t rank, uint32_t slot, size_t offset)
{
    // Avoid the guard value so missing writes cannot accidentally match.
    return static_cast<uint8_t>((rank * 31 + slot * 13 + offset * 7) % 127);
}

static void test_udma_signal_overload_matrix(
    aclrtStream stream, uint32_t rank_id, uint32_t rank_size, uint8_t* gva, bool use_add)
{
    const size_t slots = static_cast<size_t>(rank_size) * UDMA_SIGNAL_SLOT_COUNT;
    const size_t bank_bytes = slots * UDMA_SIGNAL_SLOT_BYTES;
    const size_t signal_entries = slots + rank_size;
    const size_t signal_bytes = signal_entries * sizeof(int32_t);
    auto* data = gva;
    auto* signals = gva + 2 * bank_bytes;
    std::vector<uint8_t> input(2 * bank_bytes, UDMA_SIGNAL_GUARD);
    std::vector<uint8_t> output(2 * bank_bytes);
    std::vector<int32_t> signal_values(signal_entries, UDMA_SIGNAL_INITIAL);
    std::fill(signal_values.begin() + slots, signal_values.end(), 0);
    for (uint32_t slot = 0; slot < UDMA_SIGNAL_SLOT_COUNT; ++slot) {
        const size_t base = (static_cast<size_t>(rank_id) * UDMA_SIGNAL_SLOT_COUNT + slot) * UDMA_SIGNAL_SLOT_BYTES;
        for (size_t byte = 0; byte < UDMA_SIGNAL_SLOT_BYTES; ++byte) {
            input[base + byte] = udma_signal_source_byte(rank_id, slot, byte);
        }
    }
    ASSERT_EQ(aclrtMemcpy(data, input.size(), input.data(), input.size(), ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclrtMemcpy(signals, signal_bytes, signal_values.data(), signal_bytes, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    test_udma_highlevel_put_signal_overloads(1, stream, data, signals, use_add);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();
    ASSERT_EQ(aclrtMemcpy(output.data(), output.size(), data, output.size(), ACL_MEMCPY_DEVICE_TO_HOST), 0);
    ASSERT_EQ(aclrtMemcpy(signal_values.data(), signal_bytes, signals, signal_bytes, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    for (uint32_t rank = 0; rank < rank_size; ++rank) {
        ASSERT_EQ(signal_values[slots + rank], 0)
            << "contiguous put-with-signal data was not visible when its signal was observed; bitmask identifies "
               "the failing slot";
    }
    for (size_t byte = 0; byte < bank_bytes; ++byte) {
        ASSERT_EQ(output[byte], input[byte]) << "source bank modified at byte=" << byte;
    }
    for (uint32_t rank = 0; rank < rank_size; ++rank) {
        for (uint32_t slot = 0; slot < UDMA_SIGNAL_SLOT_COUNT; ++slot) {
            const size_t index = static_cast<size_t>(rank) * UDMA_SIGNAL_SLOT_COUNT + slot;
            const int32_t expected_signal = rank == rank_id ?
                                                UDMA_SIGNAL_INITIAL :
                                                100 + static_cast<int32_t>(slot) + (use_add ? UDMA_SIGNAL_INITIAL : 0);
            ASSERT_EQ(signal_values[index], expected_signal) << "rank=" << rank << " slot=" << slot;
            for (size_t byte = 0; byte < UDMA_SIGNAL_SLOT_BYTES; ++byte) {
                uint8_t expected = UDMA_SIGNAL_GUARD;
                if (rank != rank_id && byte >= UDMA_SIGNAL_PREFIX_BYTES) {
                    const size_t relative = byte - UDMA_SIGNAL_PREFIX_BYTES;
                    if (relative < UDMA_SIGNAL_COPY_BYTES) {
                        expected = udma_signal_source_byte(rank, slot, UDMA_SIGNAL_PREFIX_BYTES + relative);
                    }
                }
                ASSERT_EQ(output[bank_bytes + index * UDMA_SIGNAL_SLOT_BYTES + byte], expected)
                    << "destination byte=" << byte;
            }
        }
    }
    aclshmemi_control_barrier_all();
}

static void test_udma_put_get(aclrtStream stream, uint8_t* gva, uint32_t rank_id, uint32_t rank_size)
{
    size_t messageSize = 64;
    uint32_t rankOffset = 10;
    uint32_t* inHost;
    uint32_t* outHost;
    size_t totalSize = messageSize * rank_size;
    uint32_t block_dim = 1;

    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(&inHost), totalSize), 0);
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(&outHost), totalSize), 0);
    bzero(inHost, totalSize);
    for (uint32_t i = 0; i < messageSize / sizeof(uint32_t); i++) {
        inHost[i + rank_id * messageSize / sizeof(uint32_t)] = rank_id + rankOffset;
    }

    ASSERT_EQ(aclrtMemcpy(gva, totalSize, inHost, totalSize, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    test_udma_put(block_dim, stream, (uint8_t*)gva);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();
    ASSERT_EQ(aclrtMemcpy(outHost, totalSize, gva, totalSize, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    for (uint32_t i = 0; i < rank_size; i++) {
        ASSERT_EQ(outHost[i * messageSize / sizeof(uint32_t)], i + rankOffset);
    }

    ASSERT_EQ(aclrtMemcpy(gva, totalSize, inHost, totalSize, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    test_udma_get(block_dim, stream, (uint8_t*)gva);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();
    ASSERT_EQ(aclrtMemcpy(outHost, totalSize, gva, totalSize, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    for (uint32_t i = 0; i < rank_size; i++) {
        ASSERT_EQ(outHost[i * messageSize / sizeof(uint32_t)], i + rankOffset);
    }

    ASSERT_EQ(aclrtMemcpy(gva, totalSize, inHost, totalSize, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    test_udma_op_config_put_get(block_dim, stream, (uint8_t*)gva);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();
    ASSERT_EQ(aclrtMemcpy(outHost, totalSize, gva, totalSize, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    for (uint32_t i = 0; i < rank_size; i++) {
        ASSERT_EQ(outHost[i * messageSize / sizeof(uint32_t)], i + rankOffset);
    }

    run_udma_action_test(stream, gva, rank_id, rank_size, test_udma_put_action_pointer);
    run_udma_action_test(stream, gva, rank_id, rank_size, test_udma_put_action_tensor);
    run_udma_action_test(stream, gva, rank_id, rank_size, test_udma_get_action_pointer);
    run_udma_action_test(stream, gva, rank_id, rank_size, test_udma_get_action_tensor);
    run_udma_action_test(stream, gva, rank_id, rank_size, test_udma_op_config_action_pointer);

    // Test udma put signal
    uint8_t* sig_addr = static_cast<uint8_t*>(aclshmem_malloc(rank_size * sizeof(uint64_t)));
    ASSERT_NE(sig_addr, nullptr);

    ASSERT_EQ(aclrtMemcpy(gva, totalSize, inHost, totalSize, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    test_udma_put_signal(block_dim, stream, (uint8_t*)gva, sig_addr);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();

    // Read and validate signals
    std::vector<uint64_t> signal_values(rank_size, 0);
    ASSERT_EQ(
        aclrtMemcpy(
            signal_values.data(), rank_size * sizeof(uint64_t), sig_addr, rank_size * sizeof(uint64_t),
            ACL_MEMCPY_DEVICE_TO_HOST),
        0);

    std::cout << "Signal values received on rank=" << rank_id << ":" << std::endl;
    bool all_signals_set = true;
    for (int i = 0; i < rank_size; i++) {
        if (i == rank_id) {
            continue;
        }
        uint64_t signal = 1000;
        if (signal_values[i] != signal) {
            all_signals_set = false;
        }
    }
    ASSERT_TRUE(all_signals_set) << "Signal for rank " << rank_id << " is not set correctly";

    // Test high-level UDMA put signal
    uint8_t* highlevel_sig_addr = static_cast<uint8_t*>(aclshmem_malloc(rank_size * sizeof(int32_t)));
    ASSERT_NE(highlevel_sig_addr, nullptr);

    ASSERT_EQ(aclrtMemcpy(gva, totalSize, inHost, totalSize, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    test_udma_highlevel_put_signal(block_dim, stream, (uint8_t*)gva, highlevel_sig_addr);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();
    ASSERT_EQ(aclrtMemcpy(outHost, totalSize, gva, totalSize, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    verify_highlevel_put_signal_data(outHost, rank_size);

    std::vector<int32_t> highlevel_signal_values(rank_size, 0);
    ASSERT_EQ(
        aclrtMemcpy(
            highlevel_signal_values.data(), rank_size * sizeof(int32_t), highlevel_sig_addr,
            rank_size * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST),
        0);
    for (uint32_t i = 0; i < rank_size; i++) {
        if (i == rank_id) {
            continue;
        }
        ASSERT_EQ(highlevel_signal_values[i], 1000);
    }

    // Test synchronous high-level UDMA put signal
    ASSERT_EQ(aclrtMemcpy(gva, totalSize, inHost, totalSize, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    test_udma_highlevel_put_signal_sync(block_dim, stream, (uint8_t*)gva, highlevel_sig_addr);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();
    ASSERT_EQ(aclrtMemcpy(outHost, totalSize, gva, totalSize, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    verify_highlevel_put_signal_data(outHost, rank_size);

    ASSERT_EQ(
        aclrtMemcpy(
            highlevel_signal_values.data(), rank_size * sizeof(int32_t), highlevel_sig_addr,
            rank_size * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST),
        0);
    for (uint32_t i = 0; i < rank_size; i++) {
        if (i == rank_id) {
            continue;
        }
        ASSERT_EQ(highlevel_signal_values[i], 2000);
    }

    // Test high-level size put signal
    ASSERT_EQ(aclrtMemcpy(gva, totalSize, inHost, totalSize, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    test_udma_highlevel_put_size_signal(block_dim, stream, (uint8_t*)gva, highlevel_sig_addr);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();
    ASSERT_EQ(aclrtMemcpy(outHost, totalSize, gva, totalSize, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    verify_highlevel_put_signal_data(outHost, rank_size);

    ASSERT_EQ(
        aclrtMemcpy(
            highlevel_signal_values.data(), rank_size * sizeof(int32_t), highlevel_sig_addr,
            rank_size * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST),
        0);
    for (uint32_t i = 0; i < rank_size; i++) {
        if (i == rank_id) {
            continue;
        }
        ASSERT_EQ(highlevel_signal_values[i], 3000);
    }

    // Test synchronous high-level size put signal
    ASSERT_EQ(aclrtMemcpy(gva, totalSize, inHost, totalSize, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    test_udma_highlevel_put_size_signal_sync(block_dim, stream, (uint8_t*)gva, highlevel_sig_addr);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();
    ASSERT_EQ(aclrtMemcpy(outHost, totalSize, gva, totalSize, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    verify_highlevel_put_signal_data(outHost, rank_size);

    ASSERT_EQ(
        aclrtMemcpy(
            highlevel_signal_values.data(), rank_size * sizeof(int32_t), highlevel_sig_addr,
            rank_size * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST),
        0);
    for (uint32_t i = 0; i < rank_size; i++) {
        if (i == rank_id) {
            continue;
        }
        ASSERT_EQ(highlevel_signal_values[i], 4000);
    }

    aclshmem_free(sig_addr);
    aclshmem_free(highlevel_sig_addr);
    ASSERT_EQ(aclrtFreeHost(inHost), 0);
    ASSERT_EQ(aclrtFreeHost(outHost), 0);
}

static uint8_t udma_sge_pattern_byte(uint32_t rank, uint32_t segment, uint32_t offset)
{
    return static_cast<uint8_t>(0x10U + ((rank * 37U + segment * 11U + offset * 3U) & 0x7FU));
}

// Scattered local layout: each segment starts at segment * stride and gaps keep the guard value.
static void fill_udma_sge_scattered(uint8_t* base, uint32_t rank)
{
    uint32_t offset = 0;
    for (uint32_t segment = 0; segment < UDMA_SGE_SEGMENT_COUNT; ++segment) {
        for (uint32_t i = 0; i < UDMA_SGE_SEGMENT_LENGTHS[segment]; ++i) {
            base[segment * UDMA_SGE_SEGMENT_STRIDE + i] = udma_sge_pattern_byte(rank, segment, offset + i);
        }
        offset += UDMA_SGE_SEGMENT_LENGTHS[segment];
    }
}

static void verify_udma_sge_scattered(const uint8_t* base, uint32_t rank, const std::string& context)
{
    // Validate the whole scatter span: data bytes match and gaps keep the guard; all segments are non-zero.
    uint32_t offset = 0;
    for (uint32_t segment = 0; segment < UDMA_SGE_SEGMENT_COUNT; ++segment) {
        for (uint32_t i = 0; i < UDMA_SGE_SEGMENT_STRIDE; ++i) {
            const uint8_t expected = (i < UDMA_SGE_SEGMENT_LENGTHS[segment]) ?
                                         udma_sge_pattern_byte(rank, segment, offset + i) :
                                         UDMA_SGE_FILL_GUARD;
            ASSERT_EQ(base[segment * UDMA_SGE_SEGMENT_STRIDE + i], expected)
                << context << " segment=" << segment << " offset=" << i;
        }
        offset += UDMA_SGE_SEGMENT_LENGTHS[segment];
    }
}

// Packed remote layout: the concatenation of all segments, matching the SGE data order.
static void fill_udma_sge_packed(uint8_t* base, uint32_t rank)
{
    uint32_t offset = 0;
    for (uint32_t segment = 0; segment < UDMA_SGE_SEGMENT_COUNT; ++segment) {
        for (uint32_t i = 0; i < UDMA_SGE_SEGMENT_LENGTHS[segment]; ++i) {
            base[offset + i] = udma_sge_pattern_byte(rank, segment, offset + i);
        }
        offset += UDMA_SGE_SEGMENT_LENGTHS[segment];
    }
}

static void verify_udma_sge_packed(const uint8_t* base, uint32_t rank, const std::string& context)
{
    uint32_t offset = 0;
    for (uint32_t segment = 0; segment < UDMA_SGE_SEGMENT_COUNT; ++segment) {
        for (uint32_t i = 0; i < UDMA_SGE_SEGMENT_LENGTHS[segment]; ++i) {
            ASSERT_EQ(base[offset + i], udma_sge_pattern_byte(rank, segment, offset + i)) << context;
        }
        offset += UDMA_SGE_SEGMENT_LENGTHS[segment];
    }
}

static void fill_udma_sge_desc(
    std::vector<uint8_t>& buffer, uint64_t desc_offset, uint64_t local_segment_base, uint32_t entry_count)
{
    for (uint32_t entry = 0; entry < entry_count; ++entry) {
        aclshmemx_sge_t desc{};
        desc.addr = local_segment_base + entry * UDMA_SGE_SEGMENT_STRIDE;
        desc.len = UDMA_SGE_SEGMENT_LENGTHS[entry];
        desc.reserved = 0;
        std::memcpy(buffer.data() + desc_offset + entry * sizeof(aclshmemx_sge_t), &desc, sizeof(aclshmemx_sge_t));
    }
}

static void test_aclshmem_udma_sge(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    ASSERT_EQ(test_udma_init(rank_id, n_ranks, local_mem_size, &stream), 0);
    ASSERT_NE(stream, nullptr);

    const uint32_t rank = static_cast<uint32_t>(rank_id);
    const uint32_t rank_size = static_cast<uint32_t>(n_ranks);
    const size_t buffer_bytes = static_cast<size_t>(udma_sge_buffer_bytes(rank_size));
    auto* gva = static_cast<uint8_t*>(aclshmem_malloc(buffer_bytes));
    ASSERT_NE(gva, nullptr);
    const size_t signal_bytes = static_cast<size_t>(rank_size) * UDMA_SGE_PIPE_COUNT * sizeof(uint64_t);
    auto* signal = static_cast<uint8_t*>(aclshmem_malloc(signal_bytes));
    ASSERT_NE(signal, nullptr);
    ASSERT_EQ(aclrtMemset(signal, signal_bytes, 0, signal_bytes), 0);

    std::vector<uint8_t> host_buffer(buffer_bytes, UDMA_SGE_FILL_GUARD);
    const uint64_t local_src_offset = udma_sge_local_src_offset(rank_size);
    const uint64_t local_get_offset = udma_sge_local_get_offset(rank_size);
    const uint64_t remote_put_offset = udma_sge_remote_put_offset(rank_size);
    const uint64_t remote_get_offset = udma_sge_remote_get_offset(rank_size);
    const uint64_t signal_dst_offset = udma_sge_signal_dst_offset(rank_size);

    // Local scattered source shared by put and put_signal.
    fill_udma_sge_scattered(host_buffer.data() + local_src_offset, rank);
    fill_udma_sge_desc(
        host_buffer, udma_sge_desc_src_offset(), reinterpret_cast<uint64_t>(gva + local_src_offset),
        UDMA_SGE_SEGMENT_COUNT);

    // Contiguous get source owned by this rank; the kernel reads the peer's slot.
    std::vector<uint8_t> get_source(UDMA_SGE_TOTAL_BYTES);
    fill_udma_sge_packed(get_source.data(), rank);
    std::memcpy(
        host_buffer.data() + remote_get_offset + static_cast<uint64_t>(rank_id) * UDMA_SGE_TOTAL_BYTES,
        get_source.data(), UDMA_SGE_TOTAL_BYTES);

    // One local scatter destination per (peer, pipe) for get.
    for (uint32_t peer = 0; peer < rank_size; ++peer) {
        for (uint32_t pipe_idx = 0; pipe_idx < UDMA_SGE_PIPE_COUNT; ++pipe_idx) {
            const uint64_t desc_offset =
                udma_sge_desc_get_offset(rank_size) +
                (static_cast<uint64_t>(peer) * UDMA_SGE_PIPE_COUNT + pipe_idx) * UDMA_SGE_DESC_BYTES;
            const uint64_t scatter_offset =
                local_get_offset +
                (static_cast<uint64_t>(peer) * UDMA_SGE_PIPE_COUNT + pipe_idx) * UDMA_SGE_LOCAL_SCATTER_BYTES;
            fill_udma_sge_desc(
                host_buffer, desc_offset, reinterpret_cast<uint64_t>(gva + scatter_offset), UDMA_SGE_SEGMENT_COUNT);
        }
    }

    ASSERT_EQ(aclrtMemcpy(gva, buffer_bytes, host_buffer.data(), buffer_bytes, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclshmemi_control_barrier_all(), 0);

    // Put: every source rank writes its scattered segments into each peer's contiguous slot.
    test_udma_put_sge(1, stream, reinterpret_cast<uint8_t*>(gva));
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
    ASSERT_EQ(aclrtMemcpy(host_buffer.data(), buffer_bytes, gva, buffer_bytes, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    for (uint32_t source = 0; source < rank_size; ++source) {
        if (source == rank) {
            continue;
        }
        for (uint32_t pipe_idx = 0; pipe_idx < UDMA_SGE_PIPE_COUNT; ++pipe_idx) {
            const uint8_t* dst =
                host_buffer.data() + remote_put_offset +
                (static_cast<uint64_t>(source) * UDMA_SGE_PIPE_COUNT + pipe_idx) * UDMA_SGE_TOTAL_BYTES;
            verify_udma_sge_packed(
                dst, source,
                "udma_put_nbi (multi-SGE) source=" + std::to_string(source) + " pipe=" + std::to_string(pipe_idx));
        }
    }

    // Get: each rank reads the peer's contiguous slot into its local scatter destinations.
    test_udma_get_sge(1, stream, reinterpret_cast<uint8_t*>(gva));
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
    ASSERT_EQ(aclrtMemcpy(host_buffer.data(), buffer_bytes, gva, buffer_bytes, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    for (uint32_t peer = 0; peer < rank_size; ++peer) {
        if (peer == rank) {
            continue;
        }
        for (uint32_t pipe_idx = 0; pipe_idx < UDMA_SGE_PIPE_COUNT; ++pipe_idx) {
            const uint8_t* dst =
                host_buffer.data() + local_get_offset +
                (static_cast<uint64_t>(peer) * UDMA_SGE_PIPE_COUNT + pipe_idx) * UDMA_SGE_LOCAL_SCATTER_BYTES;
            verify_udma_sge_scattered(
                dst, peer,
                "udma_get_nbi (multi-SGE) peer=" + std::to_string(peer) + " pipe=" + std::to_string(pipe_idx));
        }
    }
    // Self slots are never posted to; they must stay untouched at the guard value.
    for (uint32_t pipe_idx = 0; pipe_idx < UDMA_SGE_PIPE_COUNT; ++pipe_idx) {
        const uint8_t* self_slot =
            host_buffer.data() + local_get_offset +
            (static_cast<uint64_t>(rank) * UDMA_SGE_PIPE_COUNT + pipe_idx) * UDMA_SGE_LOCAL_SCATTER_BYTES;
        for (uint32_t i = 0; i < UDMA_SGE_LOCAL_SCATTER_BYTES; ++i) {
            ASSERT_EQ(self_slot[i], UDMA_SGE_FILL_GUARD)
                << "self scatter slot must stay untouched, pipe=" << pipe_idx << " offset=" << i;
        }
    }

    // Put with signal: same gather as put, plus one remote signal update per source rank.
    test_udma_put_signal_sge(1, stream, reinterpret_cast<uint8_t*>(gva), signal);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
    ASSERT_EQ(aclrtMemcpy(host_buffer.data(), buffer_bytes, gva, buffer_bytes, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    for (uint32_t source = 0; source < rank_size; ++source) {
        if (source == rank) {
            continue;
        }
        for (uint32_t pipe_idx = 0; pipe_idx < UDMA_SGE_PIPE_COUNT; ++pipe_idx) {
            const uint8_t* dst =
                host_buffer.data() + signal_dst_offset +
                (static_cast<uint64_t>(source) * UDMA_SGE_PIPE_COUNT + pipe_idx) * UDMA_SGE_TOTAL_BYTES;
            verify_udma_sge_packed(
                dst, source,
                "udma_put_signal_nbi_sge source=" + std::to_string(source) + " pipe=" + std::to_string(pipe_idx));
        }
    }

    std::vector<uint64_t> signal_values(static_cast<size_t>(rank_size) * UDMA_SGE_PIPE_COUNT, 0);
    ASSERT_EQ(
        aclrtMemcpy(
            signal_values.data(), signal_values.size() * sizeof(uint64_t), signal,
            signal_values.size() * sizeof(uint64_t), ACL_MEMCPY_DEVICE_TO_HOST),
        0);
    for (uint32_t source = 0; source < rank_size; ++source) {
        if (source == rank) {
            continue;
        }
        for (uint32_t pipe_idx = 0; pipe_idx < UDMA_SGE_PIPE_COUNT; ++pipe_idx) {
            EXPECT_EQ(
                signal_values[static_cast<size_t>(source) * UDMA_SGE_PIPE_COUNT + pipe_idx],
                UDMA_SGE_SIGNAL_VALUE + pipe_idx)
                << "signal from source=" << source << " pipe=" << pipe_idx;
        }
    }

    aclshmem_free(signal);
    aclshmem_free(gva);
    test_finalize(stream, device_id);
}

static std::vector<uint8_t> udma_sge_hc_packed(uint32_t rank)
{
    std::vector<uint8_t> packed(UDMA_SGE_HC_TOTAL_BYTES);
    for (uint32_t segment = 0; segment < UDMA_SGE_HC_SEGMENT_COUNT; ++segment) {
        const uint32_t base = segment * UDMA_SGE_HC_SEGMENT_BYTES;
        for (uint32_t i = 0; i < UDMA_SGE_HC_SEGMENT_BYTES; ++i) {
            packed[base + i] = udma_sge_pattern_byte(rank, segment, base + i);
        }
    }
    return packed;
}

static void test_aclshmem_udma_sge_high_count(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    ASSERT_EQ(test_udma_init(rank_id, n_ranks, local_mem_size, &stream), 0);
    ASSERT_NE(stream, nullptr);

    const uint32_t rank = static_cast<uint32_t>(rank_id);
    const uint32_t rank_size = static_cast<uint32_t>(n_ranks);
    const size_t buffer_bytes = static_cast<size_t>(udma_sge_hc_buffer_bytes(rank_size));
    auto* gva = static_cast<uint8_t*>(aclshmem_malloc(buffer_bytes));
    ASSERT_NE(gva, nullptr);

    std::vector<uint8_t> host(buffer_bytes, UDMA_SGE_FILL_GUARD);
    const uint64_t desc_src = udma_sge_hc_desc_offset();
    const uint64_t desc_get = udma_sge_hc_desc_get_offset(rank_size);
    const uint64_t local_src = udma_sge_hc_local_src_offset();
    const uint64_t local_get = udma_sge_hc_local_get_offset(rank_size);
    const uint64_t remote_put = udma_sge_hc_remote_put_offset();
    const uint64_t remote_get = udma_sge_hc_remote_get_offset(rank_size);
    const uint64_t signal_dst = udma_sge_hc_signal_dst_offset(rank_size);
    const uint64_t signal_word = udma_sge_hc_signal_word_offset(rank_size);

    for (uint32_t segment = 0; segment < UDMA_SGE_HC_SEGMENT_COUNT; ++segment) {
        const uint32_t base = segment * UDMA_SGE_HC_SEGMENT_BYTES;
        for (uint32_t i = 0; i < UDMA_SGE_HC_SEGMENT_BYTES; ++i) {
            host[local_src + segment * UDMA_SGE_HC_STRIDE + i] = udma_sge_pattern_byte(rank, segment, base + i);
        }
        aclshmemx_sge_t desc{};
        desc.addr = reinterpret_cast<uint64_t>(gva) + local_src + segment * UDMA_SGE_HC_STRIDE;
        desc.len = UDMA_SGE_HC_SEGMENT_BYTES;
        desc.reserved = 0;
        std::memcpy(host.data() + desc_src + segment * sizeof(aclshmemx_sge_t), &desc, sizeof(aclshmemx_sge_t));
    }

    // Contiguous get source owned by this rank.
    const auto packed = udma_sge_hc_packed(rank);
    std::memcpy(
        host.data() + remote_get + static_cast<uint64_t>(rank) * UDMA_SGE_HC_TOTAL_BYTES, packed.data(),
        UDMA_SGE_HC_TOTAL_BYTES);

    // One scatter descriptor array per (peer, count case, pipe).
    for (uint32_t peer = 0; peer < rank_size; ++peer) {
        for (uint32_t case_idx = 0; case_idx < UDMA_SGE_HC_COUNT_CASES; ++case_idx) {
            for (uint32_t pipe_idx = 0; pipe_idx < UDMA_SGE_HC_PIPE_COUNT; ++pipe_idx) {
                const uint64_t slot =
                    (static_cast<uint64_t>(peer) * UDMA_SGE_HC_COUNT_CASES + case_idx) * UDMA_SGE_HC_PIPE_COUNT +
                    pipe_idx;
                for (uint32_t segment = 0; segment < UDMA_SGE_HC_SEGMENT_COUNT; ++segment) {
                    aclshmemx_sge_t desc{};
                    desc.addr = reinterpret_cast<uint64_t>(gva) + local_get + slot * UDMA_SGE_HC_SPAN +
                                segment * UDMA_SGE_HC_STRIDE;
                    desc.len = UDMA_SGE_HC_SEGMENT_BYTES;
                    desc.reserved = 0;
                    std::memcpy(
                        host.data() + desc_get + (slot * UDMA_SGE_HC_SEGMENT_COUNT + segment) * sizeof(aclshmemx_sge_t),
                        &desc, sizeof(aclshmemx_sge_t));
                }
            }
        }
    }
    std::memset(
        host.data() + signal_word, 0,
        static_cast<size_t>(rank_size) * UDMA_SGE_HC_COUNT_CASES * UDMA_SGE_HC_PIPE_COUNT * sizeof(uint64_t));

    ASSERT_EQ(aclrtMemcpy(gva, buffer_bytes, host.data(), buffer_bytes, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
    test_udma_sge_high_count(1, stream, reinterpret_cast<uint8_t*>(gva));
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
    ASSERT_EQ(aclrtMemcpy(host.data(), buffer_bytes, gva, buffer_bytes, ACL_MEMCPY_DEVICE_TO_HOST), 0);

    for (uint32_t source = 0; source < rank_size; ++source) {
        if (source == rank) {
            continue;
        }
        const auto source_packed = udma_sge_hc_packed(source);
        for (uint32_t case_idx = 0; case_idx < UDMA_SGE_HC_COUNT_CASES; ++case_idx) {
            const uint32_t sge_count = UDMA_SGE_HC_COUNTS[case_idx];
            const uint32_t get_count = UDMA_SGE_HC_GET_COUNTS[case_idx];
            for (uint32_t pipe_idx = 0; pipe_idx < UDMA_SGE_HC_PIPE_COUNT; ++pipe_idx) {
                const uint64_t slot =
                    (static_cast<uint64_t>(source) * UDMA_SGE_HC_COUNT_CASES + case_idx) * UDMA_SGE_HC_PIPE_COUNT +
                    pipe_idx;
                const uint8_t* put = host.data() + remote_put + slot * UDMA_SGE_HC_TOTAL_BYTES;
                ASSERT_EQ(std::memcmp(put, source_packed.data(), sge_count * UDMA_SGE_HC_SEGMENT_BYTES), 0)
                    << "put source=" << source << " sge_count=" << sge_count << " pipe=" << pipe_idx;

                const uint32_t signal_count = (sge_count > 11U) ? 11U : sge_count;
                const uint8_t* signal_data = host.data() + signal_dst + slot * UDMA_SGE_HC_TOTAL_BYTES;
                ASSERT_EQ(std::memcmp(signal_data, source_packed.data(), signal_count * UDMA_SGE_HC_SEGMENT_BYTES), 0)
                    << "signal data source=" << source << " sge_count=" << sge_count << " pipe=" << pipe_idx;

                const uint8_t* got = host.data() + local_get + slot * UDMA_SGE_HC_SPAN;
                for (uint32_t segment = 0; segment < UDMA_SGE_HC_SEGMENT_COUNT; ++segment) {
                    for (uint32_t i = 0; i < UDMA_SGE_HC_STRIDE; ++i) {
                        const uint8_t expected = (segment < get_count && i < UDMA_SGE_HC_SEGMENT_BYTES) ?
                                                     source_packed[segment * UDMA_SGE_HC_SEGMENT_BYTES + i] :
                                                     UDMA_SGE_FILL_GUARD;
                        ASSERT_EQ(got[segment * UDMA_SGE_HC_STRIDE + i], expected)
                            << "get source=" << source << " sge_count=" << sge_count << " pipe=" << pipe_idx
                            << " segment=" << segment << " offset=" << i;
                    }
                }

                const auto* words = reinterpret_cast<const uint64_t*>(host.data() + signal_word);
                EXPECT_EQ(words[slot], UDMA_SGE_HC_SIGNAL_BASE + case_idx * UDMA_SGE_HC_PIPE_COUNT + pipe_idx)
                    << "signal source=" << source << " sge_count=" << sge_count << " pipe=" << pipe_idx;
            }
        }
    }

    aclshmem_free(gva);
    test_finalize(stream, device_id);
}

static void test_aclshmem_udma_sge_stress(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    ASSERT_EQ(test_udma_init(rank_id, n_ranks, local_mem_size, &stream), 0);
    ASSERT_NE(stream, nullptr);

    const uint32_t rank = static_cast<uint32_t>(rank_id);
    const uint32_t rank_size = static_cast<uint32_t>(n_ranks);
    const size_t buffer_bytes = static_cast<size_t>(udma_sge_hc_buffer_bytes(rank_size));
    auto* gva = static_cast<uint8_t*>(aclshmem_malloc(buffer_bytes));
    ASSERT_NE(gva, nullptr);

    std::vector<uint8_t> host(buffer_bytes, UDMA_SGE_FILL_GUARD);
    const uint64_t desc_offset = udma_sge_hc_desc_offset();
    const uint64_t local_src = udma_sge_hc_local_src_offset();
    for (uint32_t segment = 0; segment < UDMA_SGE_HC_SEGMENT_COUNT; ++segment) {
        const uint32_t base = segment * UDMA_SGE_HC_SEGMENT_BYTES;
        for (uint32_t i = 0; i < UDMA_SGE_HC_SEGMENT_BYTES; ++i) {
            host[local_src + segment * UDMA_SGE_HC_STRIDE + i] = udma_sge_pattern_byte(rank, segment, base + i);
        }
        aclshmemx_sge_t desc{};
        desc.addr = reinterpret_cast<uint64_t>(gva) + local_src + segment * UDMA_SGE_HC_STRIDE;
        desc.len = UDMA_SGE_HC_SEGMENT_BYTES;
        desc.reserved = 0;
        std::memcpy(host.data() + desc_offset + segment * sizeof(aclshmemx_sge_t), &desc, sizeof(aclshmemx_sge_t));
    }

    ASSERT_EQ(aclrtMemcpy(gva, buffer_bytes, host.data(), buffer_bytes, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
    test_udma_put_sge_stress(1, stream, reinterpret_cast<uint8_t*>(gva));
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
    ASSERT_EQ(aclrtMemcpy(host.data(), buffer_bytes, gva, buffer_bytes, ACL_MEMCPY_DEVICE_TO_HOST), 0);

    // All-to-all: every peer sends to every other PE, so all source slots are populated. The second
    // per-source slot only receives writes after the SQ ring wraps; it must stay guard if those are lost.
    const uint64_t stress_dst = udma_sge_hc_stress_dst_offset(rank_size);
    const uint64_t wrap_dst = udma_sge_hc_remote_put_offset();
    for (uint32_t source = 0; source < rank_size; ++source) {
        if (source == rank) {
            continue;
        }
        const auto packed = udma_sge_hc_packed(source);
        const uint8_t* dst = host.data() + stress_dst + static_cast<uint64_t>(source) * UDMA_SGE_HC_TOTAL_BYTES;
        ASSERT_EQ(std::memcmp(dst, packed.data(), UDMA_SGE_HC_TOTAL_BYTES), 0)
            << "stress source=" << source << " iterations=" << UDMA_SGE_STRESS_ITERATIONS;
        const uint8_t* wrapped = host.data() + wrap_dst + static_cast<uint64_t>(source) * UDMA_SGE_HC_TOTAL_BYTES;
        ASSERT_EQ(std::memcmp(wrapped, packed.data(), UDMA_SGE_HC_TOTAL_BYTES), 0)
            << "stress wrapped source=" << source << " iterations=" << UDMA_SGE_STRESS_ITERATIONS;
    }

    aclshmem_free(gva);
    test_finalize(stream, device_id);
}

void test_aclshmem_udma_mem(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream;
    auto status = test_udma_init(rank_id, n_ranks, local_mem_size, &stream);
    if (status != 0) {
        return;
    }
    ASSERT_NE(stream, nullptr);

    uint64_t action_test_size = UDMA_TEST_MESSAGE_SIZE * UDMA_TEST_ACTION_BATCH_COUNT * n_ranks;
    uint64_t test_buffer_size = action_test_size > 1024 ? action_test_size : 1024;
    void* ptr = aclshmem_malloc(test_buffer_size);
    test_udma_put_get(stream, (uint8_t*)ptr, rank_id, n_ranks);
    std::cout << "[TEST] begin to exit...... rank_id: " << rank_id << std::endl;
    test_finalize(stream, device_id);
}

void test_aclshmem_udma_mem_with_different_va_base(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    void* va_gap = nullptr;
    const size_t va_gap_size = UDMA_TEST_VA_GAP_GRANULARITY * (static_cast<uint32_t>(rank_id) + 1U);
    aclrtStream stream;
    ASSERT_EQ(test_udma_init_with_va_gap(rank_id, n_ranks, local_mem_size, va_gap_size, &stream, &va_gap), 0);
    ASSERT_NE(stream, nullptr);
    void* ptr = aclshmem_malloc(1024);
    ASSERT_NE(ptr, nullptr);
    test_udma_put_get(stream, static_cast<uint8_t*>(ptr), rank_id, n_ranks);
    aclshmem_free(ptr);
    EXPECT_EQ(aclrtReleaseMemAddress(va_gap), ACL_SUCCESS);
    test_finalize(stream, device_id);
}

TEST(TestMemApi, TestShmemUDMAMem)
{
    const int processCount = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    // test_mutil_task(test_aclshmem_udma_mem, local_mem_size, processCount);
}

TEST(TestMemApi, TestShmemUDMAMemWithDifferentVirtualBases)
{
    if (test_global_ranks < 2 || test_gnpu_num < test_global_ranks) {
        GTEST_SKIP() << "UDMA different-base test requires at least two ranks/devices";
    }
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA different-base test requires Ascend950";
    }
    test_mutil_task(test_aclshmem_udma_mem_with_different_va_base, 1024UL * 1024UL * 1024UL, test_global_ranks);
}

TEST(TestMemApi, TestShmemUDMASge)
{
    constexpr int min_rank_size = 2;
    if (test_global_ranks < min_rank_size) {
        GTEST_SKIP() << "UDMA multi-SGE test requires at least " << min_rank_size << " ranks";
    }
    if (test_gnpu_num < test_global_ranks) {
        GTEST_SKIP() << "UDMA multi-SGE test requires at least " << test_global_ranks << " NPUs";
    }
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA multi-SGE test requires Ascend950";
    }
    test_mutil_task(test_aclshmem_udma_sge, 1024UL * 1024UL * 1024UL, test_global_ranks);
}

TEST(TestMemApi, TestShmemUDMASgeHighCount)
{
    constexpr int min_rank_size = 2;
    if (test_global_ranks < min_rank_size) {
        GTEST_SKIP() << "UDMA high-count multi-SGE test requires at least " << min_rank_size << " ranks";
    }
    if (test_gnpu_num < test_global_ranks) {
        GTEST_SKIP() << "UDMA high-count multi-SGE test requires at least " << test_global_ranks << " NPUs";
    }
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA high-count multi-SGE test requires Ascend950";
    }
    test_mutil_task(test_aclshmem_udma_sge_high_count, 1024UL * 1024UL * 1024UL, test_global_ranks);
}

TEST(TestMemApi, TestShmemUDMASgeStress)
{
    constexpr int min_rank_size = 2;
    if (test_global_ranks < min_rank_size) {
        GTEST_SKIP() << "UDMA multi-SGE stress test requires at least " << min_rank_size << " ranks";
    }
    if (test_gnpu_num < test_global_ranks) {
        GTEST_SKIP() << "UDMA multi-SGE stress test requires at least " << test_global_ranks << " NPUs";
    }
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA multi-SGE stress test requires Ascend950";
    }
    test_mutil_task(test_aclshmem_udma_sge_stress, 1024UL * 1024UL * 1024UL, test_global_ranks);
}

void test_aclshmem_udma_signal_overload(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    ASSERT_EQ(test_udma_init(rank_id, n_ranks, local_mem_size, &stream), 0);
    ASSERT_NE(stream, nullptr);

    const size_t slots = static_cast<size_t>(n_ranks) * UDMA_SIGNAL_SLOT_COUNT;
    const size_t bank_bytes = slots * UDMA_SIGNAL_SLOT_BYTES;
    const size_t gva_size = 2 * bank_bytes + (slots + n_ranks) * sizeof(int32_t);
    auto* gva = static_cast<uint8_t*>(aclshmem_malloc(gva_size));
    ASSERT_NE(gva, nullptr);
    test_udma_signal_overload_matrix(stream, rank_id, n_ranks, gva, false);
    test_udma_signal_overload_matrix(stream, rank_id, n_ranks, gva, true);
    aclshmem_free(gva);
    test_finalize(stream, device_id);
}

static uint8_t noncontiguous_tensor_source_byte(uint32_t rank, uint32_t slot, size_t row, size_t byte)
{
    return static_cast<uint8_t>((rank * 17 + slot * 29 + row * 7 + byte * 3) % 127);
}

void test_aclshmem_noncontiguous_tensor_signal(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    ASSERT_EQ(test_udma_init(rank_id, n_ranks, local_mem_size, &stream), 0);
    ASSERT_NE(stream, nullptr);
    const size_t slots = static_cast<size_t>(n_ranks) * UDMA_SIGNAL_NONCONTIG_SLOT_COUNT;
    const size_t bank_bytes = slots * UDMA_SIGNAL_NONCONTIG_SLOT_BYTES;
    const size_t signal_bytes = slots * sizeof(int32_t);
    const size_t gva_size = 2 * bank_bytes + signal_bytes;
    auto* gva = static_cast<uint8_t*>(aclshmem_malloc(gva_size));
    ASSERT_NE(gva, nullptr);
    auto* signals = gva + 2 * bank_bytes;
    std::vector<uint8_t> input(2 * bank_bytes, UDMA_SIGNAL_GUARD);
    std::vector<uint8_t> output(2 * bank_bytes, UDMA_SIGNAL_GUARD);
    std::vector<int32_t> signal_values(slots, UDMA_SIGNAL_INITIAL);
    for (uint32_t slot = 0; slot < UDMA_SIGNAL_NONCONTIG_SLOT_COUNT; ++slot) {
        const size_t base = (static_cast<size_t>(rank_id) * UDMA_SIGNAL_NONCONTIG_SLOT_COUNT + slot) *
                                UDMA_SIGNAL_NONCONTIG_SLOT_BYTES +
                            UDMA_SIGNAL_NONCONTIG_PREFIX_BYTES;
        for (uint32_t row = 0; row < UDMA_SIGNAL_NONCONTIG_REPEAT; ++row) {
            for (uint32_t byte = 0; byte < UDMA_SIGNAL_NONCONTIG_LENGTH; ++byte) {
                input[base + row * UDMA_SIGNAL_NONCONTIG_LD + byte] =
                    noncontiguous_tensor_source_byte(rank_id, slot, row, byte);
            }
        }
    }
    ASSERT_EQ(aclrtMemcpy(gva, input.size(), input.data(), input.size(), ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclrtMemcpy(signals, signal_bytes, signal_values.data(), signal_bytes, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    test_udma_highlevel_put_signal_noncontiguous_tensor(1, stream, gva, signals);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();
    ASSERT_EQ(aclrtMemcpy(output.data(), output.size(), gva, output.size(), ACL_MEMCPY_DEVICE_TO_HOST), 0);
    ASSERT_EQ(aclrtMemcpy(signal_values.data(), signal_bytes, signals, signal_bytes, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    for (uint32_t sender = 0; sender < static_cast<uint32_t>(n_ranks); ++sender) {
        for (uint32_t slot = 0; slot < UDMA_SIGNAL_NONCONTIG_SLOT_COUNT; ++slot) {
            const size_t index = static_cast<size_t>(sender) * UDMA_SIGNAL_NONCONTIG_SLOT_COUNT + slot;
            const int32_t expected_signal =
                100 + static_cast<int32_t>(slot) + ((slot == 1 || slot == 3) ? UDMA_SIGNAL_INITIAL : 0);
            if (sender == static_cast<uint32_t>(rank_id)) {
                ASSERT_EQ(signal_values[index], UDMA_SIGNAL_INITIAL);
                continue;
            }
            ASSERT_EQ(signal_values[index], expected_signal) << "sender=" << sender << " slot=" << slot;
            const size_t base = bank_bytes + index * UDMA_SIGNAL_NONCONTIG_SLOT_BYTES;
            for (uint32_t byte = 0; byte < UDMA_SIGNAL_NONCONTIG_SLOT_BYTES; ++byte) {
                uint8_t expected = UDMA_SIGNAL_GUARD;
                for (uint32_t row = 0; row < UDMA_SIGNAL_NONCONTIG_REPEAT; ++row) {
                    const uint32_t row_begin = UDMA_SIGNAL_NONCONTIG_PREFIX_BYTES + row * UDMA_SIGNAL_NONCONTIG_LD;
                    if (byte >= row_begin && byte < row_begin + UDMA_SIGNAL_NONCONTIG_LENGTH) {
                        expected = noncontiguous_tensor_source_byte(sender, slot, row, byte - row_begin);
                        break;
                    }
                }
                ASSERT_EQ(output[base + byte], expected) << "sender=" << sender << " slot=" << slot << " byte=" << byte;
            }
        }
    }
    aclshmem_free(gva);
    test_finalize(stream, device_id);
}

TEST(TestMemApi, TestShmemNonContiguousTensorSignal)
{
    if (test_gnpu_num < 2) {
        GTEST_SKIP() << "non-contiguous Tensor signal test requires at least 2 NPUs";
    }
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "non-contiguous Tensor signal test requires Ascend950";
    }
    const uint64_t local_mem_size = ALIGN_UP(64UL * 1024UL * 1024UL, ACLSHMEM_PAGE_SIZE);
    test_mutil_task(test_aclshmem_noncontiguous_tensor_signal, local_mem_size, test_gnpu_num);
}

TEST(TestMemApi, TestShmemUDMASignalOverloads)
{
    const int processCount = test_gnpu_num;
    if (processCount < 2) {
        GTEST_SKIP() << "UDMA high-level overload test requires at least 2 NPUs";
    }
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA high-level overload test requires Ascend950";
    }
    const uint64_t required_mem_size = 64UL * 1024UL * 1024UL;
    const uint64_t local_mem_size = ALIGN_UP(required_mem_size, ACLSHMEM_PAGE_SIZE);
    test_mutil_task(test_aclshmem_udma_signal_overload, local_mem_size, processCount);
}

void test_aclshmem_udma_highlevel_put_signal_split(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream;
    ASSERT_EQ(test_udma_init(rank_id, n_ranks, local_mem_size, &stream), 0);
    ASSERT_NE(stream, nullptr);

    constexpr size_t max_message_size = 256UL * 1024UL * 1024UL + 1;
    const size_t gva_size = max_message_size * n_ranks;
    auto* gva = static_cast<uint8_t*>(aclshmem_malloc(gva_size));
    ASSERT_NE(gva, nullptr);
    ASSERT_EQ(aclrtMemset(gva, gva_size, 0, gva_size), 0);
    int32_t signal = 5000;
    // Keep one exact-limit case, then cover every overload form with a
    // transfer one byte beyond the UDMA limit so splitting is mandatory.
    test_udma_highlevel_put_signal_split_case(
        stream, gva, rank_id, n_ranks, 256UL * 1024UL * 1024UL, signal++, UDMA_SIGNAL_SPLIT_PUTMEM, false, false);
    for (uint32_t family = 0; family < UDMA_SIGNAL_SPLIT_FAMILY_COUNT; ++family) {
        for (uint32_t tensor_index = 0; tensor_index < 2; ++tensor_index) {
            for (uint32_t nbi_index = 0; nbi_index < 2; ++nbi_index) {
                test_udma_highlevel_put_signal_split_case(
                    stream, gva, rank_id, n_ranks, max_message_size, signal++, family, nbi_index != 0,
                    tensor_index != 0);
            }
        }
    }
    aclshmem_free(gva);
    test_finalize(stream, device_id);
}

TEST(TestMemApi, TestShmemUDMAHighLevelPutSignalSplit)
{
    constexpr int min_rank_size = 2;
    if (test_global_ranks < min_rank_size) {
        GTEST_SKIP() << "UDMA split boundary test requires at least " << min_rank_size << " ranks";
    }
    if (test_gnpu_num < test_global_ranks) {
        GTEST_SKIP() << "UDMA split boundary test requires at least " << test_global_ranks << " NPUs";
    }
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA split boundary test requires Ascend950";
    }
    // The test allocates one max-sized message region per rank, plus a signal
    // array. Size the symmetric heap for the configured worker count instead
    // of keeping the old two-rank 1 GiB budget.
    constexpr size_t max_message_size = 256UL * 1024UL * 1024UL + 1;
    const uint64_t requested_size = max_message_size * static_cast<size_t>(test_global_ranks) +
                                    static_cast<size_t>(test_global_ranks) * sizeof(int32_t);
    const uint64_t local_mem_size = ALIGN_UP(requested_size, ACLSHMEM_PAGE_SIZE);
    test_mutil_task(test_aclshmem_udma_highlevel_put_signal_split, local_mem_size, test_global_ranks);
}

void test_aclshmem_udma_put_signal_sq_wrap(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    ASSERT_EQ(test_udma_init(rank_id, n_ranks, local_mem_size, &stream), 0);
    ASSERT_NE(stream, nullptr);

    auto* workspace = static_cast<uint8_t*>(aclshmem_malloc(UDMA_TEST_WRAP_WORKSPACE_SIZE));
    ASSERT_NE(workspace, nullptr);
    ASSERT_EQ(aclrtMemset(workspace, UDMA_TEST_WRAP_WORKSPACE_SIZE, 0, UDMA_TEST_WRAP_WORKSPACE_SIZE), 0);

    test_udma_put_signal_sq_wrap(1, stream, workspace);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);

    std::vector<uint64_t> result(UDMA_TEST_WRAP_RESULT_COUNT, 0);
    ASSERT_EQ(
        aclrtMemcpy(
            result.data(), result.size() * sizeof(uint64_t), workspace, result.size() * sizeof(uint64_t),
            ACL_MEMCPY_DEVICE_TO_HOST),
        0);
    EXPECT_EQ(result[UDMA_TEST_WRAP_PIPE_S_LAYOUT_IDX], 1U) << "PIPE_S wrap WQE layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_PIPE_MTE3_LAYOUT_IDX], 1U) << "PIPE_MTE3 wrap WQE layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_PIPE_S_GUARD_IDX], UDMA_TEST_WRAP_GUARD_VALUE) << "PIPE_S wrote past the SQ ring";
    EXPECT_EQ(result[UDMA_TEST_WRAP_PIPE_MTE3_GUARD_IDX], UDMA_TEST_WRAP_GUARD_VALUE)
        << "PIPE_MTE3 wrote past the SQ ring";
    EXPECT_EQ(result[UDMA_TEST_WRAP_FAA_LAYOUT_IDX], 1U) << "FAA wrap WQE layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_CAS_LAYOUT_IDX], 1U) << "CAS wrap WQE layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_FAA_GUARD_IDX], UDMA_TEST_WRAP_GUARD_VALUE) << "FAA wrote past the SQ ring";
    EXPECT_EQ(result[UDMA_TEST_WRAP_CAS_GUARD_IDX], UDMA_TEST_WRAP_GUARD_VALUE) << "CAS wrote past the SQ ring";
    EXPECT_EQ(result[UDMA_TEST_WRAP_MULTI_SGE_LAYOUT_IDX], 1U) << "multi-SGE wrap WQE layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_MULTI_SGE_GUARD_IDX], UDMA_TEST_WRAP_GUARD_VALUE)
        << "multi-SGE wrote past the SQ ring";
    EXPECT_EQ(result[UDMA_TEST_WRAP_MAX_SGE_LAYOUT_IDX], 1U) << "max-SGE wrap WQE layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_MAX_SGE_GUARD_IDX], UDMA_TEST_WRAP_GUARD_VALUE) << "max-SGE wrote past the SQ ring";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_PIPE_S_WRITE_SWEEP_IDX], 1U)
        << "extended PIPE_S WRITE sweep layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_PIPE_S_READ_SWEEP_IDX], 1U)
        << "extended PIPE_S READ sweep layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_PIPE_S_NOTIFY_SWEEP_IDX], 1U)
        << "extended PIPE_S WRITE_WITH_NOTIFY sweep layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_PIPE_MTE3_WRITE_SWEEP_IDX], 1U)
        << "extended PIPE_MTE3 WRITE sweep layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_PIPE_MTE3_READ_SWEEP_IDX], 1U)
        << "extended PIPE_MTE3 READ sweep layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_PIPE_MTE3_NOTIFY_SWEEP_IDX], 1U)
        << "extended PIPE_MTE3 WRITE_WITH_NOTIFY sweep layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_MID_RING_WRITE_PIPE_S_IDX], 1U)
        << "extended mid-ring PIPE_S WRITE layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_MID_RING_WRITE_PIPE_MTE3_IDX], 1U)
        << "extended mid-ring PIPE_MTE3 WRITE layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_MID_RING_NOTIFY_PIPE_S_IDX], 1U)
        << "extended mid-ring PIPE_S WRITE_WITH_NOTIFY layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_MID_RING_NOTIFY_PIPE_MTE3_IDX], 1U)
        << "extended mid-ring PIPE_MTE3 WRITE_WITH_NOTIFY layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_RING_END_WRITE_PIPE_S_IDX], 1U)
        << "extended ring-end PIPE_S WRITE layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_RING_END_WRITE_PIPE_MTE3_IDX], 1U)
        << "extended ring-end PIPE_MTE3 WRITE layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_RING_END_NOTIFY_PIPE_MTE3_IDX], 1U)
        << "extended ring-end PIPE_MTE3 WRITE_WITH_NOTIFY layout is invalid";
    EXPECT_EQ(result[UDMA_TEST_WRAP_EXTENDED_SGE_GUARD_IDX], UDMA_TEST_WRAP_GUARD_VALUE)
        << "extended multi-SGE sweep wrote past the SQ ring";

    aclshmem_free(workspace);
    test_finalize(stream, device_id);
}

TEST(TestMemApi, TestShmemUDMAPutSignalSqWrap)
{
    constexpr int min_rank_size = 2;
    if (test_global_ranks < min_rank_size) {
        GTEST_SKIP() << "UDMA SQ wrap test requires at least " << min_rank_size << " ranks";
    }
    if (test_gnpu_num < test_global_ranks) {
        GTEST_SKIP() << "UDMA SQ wrap test requires at least " << test_global_ranks << " NPUs";
    }
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA SQ wrap test requires Ascend950";
    }
    const uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    test_mutil_task(test_aclshmem_udma_put_signal_sq_wrap, local_mem_size, test_global_ranks);
}

namespace {

constexpr size_t UDMA_HIGHLEVEL_LOCAL_REGION_COUNT = 8;

void test_aclshmem_udma_highlevel_local_rma(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    ASSERT_EQ(test_udma_init(rank_id, n_ranks, local_mem_size, &stream), 0);
    ASSERT_NE(stream, nullptr);

    ASSERT_EQ(g_state.mype, rank_id);
    EXPECT_NE(g_state.topo_list[rank_id] & ACLSHMEM_TRANSPORT_MTE, 0);
    EXPECT_EQ(g_state.topo_list[rank_id] & ACLSHMEM_TRANSPORT_UDMA, 0);

    const size_t total_size = UDMA_TEST_MESSAGE_SIZE * UDMA_HIGHLEVEL_LOCAL_REGION_COUNT;
    auto* symmetric = static_cast<uint8_t*>(aclshmem_malloc(total_size));
    ASSERT_NE(symmetric, nullptr);

    std::vector<uint8_t> host_data(total_size, 0);
    for (size_t source_region = 0; source_region < UDMA_HIGHLEVEL_LOCAL_REGION_COUNT; source_region += 2) {
        for (size_t offset = 0; offset < UDMA_TEST_MESSAGE_SIZE; ++offset) {
            host_data[source_region * UDMA_TEST_MESSAGE_SIZE + offset] =
                static_cast<uint8_t>(source_region * 17 + offset + 1);
        }
    }
    ASSERT_EQ(aclrtMemcpy(symmetric, total_size, host_data.data(), total_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);

    test_udma_highlevel_local_rma(1, stream, symmetric, util_get_ffts_config());
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    ASSERT_EQ(aclrtMemcpy(host_data.data(), total_size, symmetric, total_size, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    for (size_t source_region = 0; source_region < UDMA_HIGHLEVEL_LOCAL_REGION_COUNT; source_region += 2) {
        const size_t destination_region = source_region + 1;
        for (size_t offset = 0; offset < UDMA_TEST_MESSAGE_SIZE; ++offset) {
            const size_t source_offset = source_region * UDMA_TEST_MESSAGE_SIZE + offset;
            const size_t destination_offset = destination_region * UDMA_TEST_MESSAGE_SIZE + offset;
            EXPECT_EQ(host_data[destination_offset], host_data[source_offset])
                << "source_region=" << source_region << ", offset=" << offset;
        }
    }

    aclshmem_free(symmetric);
    test_finalize(stream, device_id);
}

} // namespace

TEST(TestMemApi, TestShmemUDMAHighLevelLocalRma)
{
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA high-level local RMA test requires Ascend950";
    }
    const int process_count = test_gnpu_num;
    const uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    test_mutil_task(test_aclshmem_udma_highlevel_local_rma, local_mem_size, process_count);
}

static bool udma_highlevel_peers_ready(int rank_id, int n_ranks)
{
    const int peer = (rank_id + 1) % n_ranks;
    aclshmemx_net_layer_t net_layer{};
    const int ready = (g_state.topo_list[peer] & ACLSHMEM_TRANSPORT_UDMA) != 0 &&
                      (g_state.topo_list[peer] & ACLSHMEM_TRANSPORT_SDMA) == 0 &&
                      aclshmemx_get_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, peer, 0, &net_layer) == ACLSHMEM_SUCCESS;
    if (!ready) {
        std::cout << "UDMA NOT COVERED: local_pe=" << rank_id << ", peer=" << peer
                  << " requires UDMA topology, an established QP route and no higher-priority SDMA" << std::endl;
    }
    // All PEs must make the same decision before allocating buffers or entering test barriers.
    std::vector<int> readiness(static_cast<size_t>(n_ranks), 0);
    const int ret = g_boot_handle.allgather(&ready, readiness.data(), sizeof(ready), &g_boot_handle);
    EXPECT_EQ(ret, 0) << "Failed to exchange UDMA test preconditions";
    return ret == 0 && std::all_of(readiness.begin(), readiness.end(), [](int value) { return value != 0; });
}

void test_aclshmem_udma_highlevel_get_semantics(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    ASSERT_EQ(test_udma_init(rank_id, n_ranks, local_mem_size, &stream), 0);
    ASSERT_NE(stream, nullptr);

    constexpr size_t region_bytes = UDMA_HIGHLEVEL_GET_SEMANTICS_REGION_BYTES;
    if (!udma_highlevel_peers_ready(rank_id, n_ranks)) {
        test_finalize(stream, device_id);
        GTEST_SKIP() << "UDMA NOT COVERED: at least one tested peer lacks the required UDMA configuration";
    }
    const size_t data_bytes = 2 * static_cast<size_t>(n_ranks) * region_bytes;
    const size_t status_bytes = static_cast<size_t>(n_ranks) * sizeof(uint32_t);
    auto* symmetric = static_cast<uint8_t*>(aclshmem_malloc(data_bytes + status_bytes));
    ASSERT_NE(symmetric, nullptr);
    auto* status = reinterpret_cast<uint32_t*>(symmetric + data_bytes);

    std::vector<uint8_t> host_data(data_bytes, 0xCD);
    // Only the owning PE populates its source slot, so a GET from the wrong PE reads guard bytes.
    for (uint32_t offset = 0; offset < region_bytes; ++offset) {
        host_data[static_cast<size_t>(rank_id) * region_bytes + offset] =
            static_cast<uint8_t>((static_cast<uint32_t>(rank_id) * 17 + offset + 3) & 0xFF);
    }
    std::vector<uint32_t> status_host(static_cast<size_t>(n_ranks), 0xFFFFFFFFU);
    ASSERT_EQ(aclrtMemcpy(symmetric, data_bytes, host_data.data(), data_bytes, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclrtMemcpy(status, status_bytes, status_host.data(), status_bytes, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();

    test_udma_highlevel_get_semantics(1, stream, symmetric, reinterpret_cast<uint8_t*>(status), util_get_ffts_config());
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();

    ASSERT_EQ(aclrtMemcpy(status_host.data(), status_bytes, status, status_bytes, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    for (uint32_t rank = 0; rank < static_cast<uint32_t>(n_ranks); ++rank) {
        if (rank == static_cast<uint32_t>(rank_id)) {
            EXPECT_EQ(status_host[rank], 0U) << "get semantic errors on local_pe=" << rank_id;
        }
    }

    std::vector<uint8_t> result(data_bytes, 0);
    ASSERT_EQ(aclrtMemcpy(result.data(), data_bytes, symmetric, data_bytes, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    const size_t destination_base = static_cast<size_t>(n_ranks) * region_bytes;
    for (uint32_t rank = 0; rank < static_cast<uint32_t>(n_ranks); ++rank) {
        const uint32_t peer = (rank + 1) % static_cast<uint32_t>(n_ranks);
        for (uint32_t offset = 0; offset < region_bytes; ++offset) {
            const uint32_t chunk = offset / UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES;
            const uint32_t inner = offset % UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES;
            const uint32_t bytes = chunk < 2 ?
                                       UDMA_HIGHLEVEL_GET_SEMANTICS_BYTES :
                                       (chunk < 4 ? UDMA_HIGHLEVEL_GET_SEMANTICS_SIZE_NELEMS * sizeof(uint32_t) :
                                                    UDMA_HIGHLEVEL_SEMANTICS_TYPED_NELEMS * sizeof(uint32_t));
            const uint8_t expected = rank == static_cast<uint32_t>(rank_id) &&
                                             inner >= UDMA_HIGHLEVEL_SEMANTICS_PREFIX_BYTES &&
                                             inner < UDMA_HIGHLEVEL_SEMANTICS_PREFIX_BYTES + bytes ?
                                         static_cast<uint8_t>((peer * 17 + offset + 3) & 0xFF) :
                                         0xCD;
            EXPECT_EQ(result[destination_base + static_cast<size_t>(rank) * region_bytes + offset], expected)
                << "rank=" << rank << " offset=" << offset;
        }
    }

    aclshmem_free(symmetric);
    test_finalize(stream, device_id);
}

TEST(TestMemApi, TestShmemUDMAHighLevelGetSemantics)
{
    const int process_count = test_gnpu_num;
    if (test_global_ranks < 2) {
        GTEST_SKIP() << "UDMA high-level get semantic test requires at least 2 NPUs";
    }
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA high-level get semantic test requires Ascend950";
    }
    const uint64_t local_mem_size = ALIGN_UP(64UL * 1024UL * 1024UL, ACLSHMEM_PAGE_SIZE);
    test_mutil_task(test_aclshmem_udma_highlevel_get_semantics, local_mem_size, process_count);
}

void test_aclshmem_udma_highlevel_put_semantics(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    ASSERT_EQ(test_udma_init(rank_id, n_ranks, local_mem_size, &stream), 0);
    ASSERT_NE(stream, nullptr);

    constexpr size_t region_bytes = UDMA_HIGHLEVEL_PUT_SEMANTICS_REGION_BYTES;
    if (!udma_highlevel_peers_ready(rank_id, n_ranks)) {
        test_finalize(stream, device_id);
        GTEST_SKIP() << "UDMA NOT COVERED: at least one tested peer lacks the required UDMA configuration";
    }
    const size_t data_bytes = 2 * static_cast<size_t>(n_ranks) * region_bytes;
    auto* symmetric = static_cast<uint8_t*>(aclshmem_malloc(data_bytes));
    ASSERT_NE(symmetric, nullptr);

    std::vector<uint8_t> host_data(data_bytes, UDMA_SIGNAL_GUARD);
    for (uint32_t rank = 0; rank < static_cast<uint32_t>(n_ranks); ++rank) {
        for (uint32_t offset = 0; offset < region_bytes; ++offset) {
            host_data[static_cast<size_t>(rank) * region_bytes + offset] =
                static_cast<uint8_t>((rank * 23 + offset + 5) & 0xFF);
        }
    }
    ASSERT_EQ(aclrtMemcpy(symmetric, data_bytes, host_data.data(), data_bytes, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();

    test_udma_highlevel_put_semantics(1, stream, symmetric, util_get_ffts_config());
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();

    std::vector<uint8_t> result(data_bytes, 0);
    ASSERT_EQ(aclrtMemcpy(result.data(), data_bytes, symmetric, data_bytes, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    const size_t destination_base = static_cast<size_t>(n_ranks) * region_bytes;
    for (uint32_t rank = 0; rank < static_cast<uint32_t>(n_ranks); ++rank) {
        const uint32_t received_slot = (static_cast<uint32_t>(rank_id) + n_ranks - 1) % n_ranks;
        for (uint32_t offset = 0; offset < region_bytes; ++offset) {
            const uint32_t chunk = offset / UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES;
            const uint32_t inner = offset % UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES;
            const uint32_t bytes = chunk < 2 ?
                                       UDMA_HIGHLEVEL_PUT_SEMANTICS_BYTES :
                                       (chunk < 4 ? UDMA_HIGHLEVEL_PUT_SEMANTICS_SIZE_NELEMS * sizeof(uint32_t) :
                                                    UDMA_HIGHLEVEL_SEMANTICS_TYPED_NELEMS * sizeof(uint32_t));
            const uint8_t expected = rank == received_slot && inner >= UDMA_HIGHLEVEL_SEMANTICS_PREFIX_BYTES &&
                                             inner < UDMA_HIGHLEVEL_SEMANTICS_PREFIX_BYTES + bytes ?
                                         static_cast<uint8_t>((rank * 23 + offset + 5) & 0xFF) :
                                         UDMA_SIGNAL_GUARD;
            EXPECT_EQ(result[destination_base + static_cast<size_t>(rank) * region_bytes + offset], expected)
                << "rank=" << rank << ", offset=" << offset;
        }
    }

    aclshmem_free(symmetric);
    test_finalize(stream, device_id);
}

TEST(TestMemApi, TestShmemUDMAHighLevelPutSemantics)
{
    const int process_count = test_gnpu_num;
    if (test_global_ranks < 2) {
        GTEST_SKIP() << "UDMA high-level put semantic test requires at least 2 NPUs";
    }
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA high-level put semantic test requires Ascend950";
    }
    const uint64_t local_mem_size = ALIGN_UP(64UL * 1024UL * 1024UL, ACLSHMEM_PAGE_SIZE);
    test_mutil_task(test_aclshmem_udma_highlevel_put_semantics, local_mem_size, process_count);
}

namespace {

#ifndef ACLSHMEM_RELAY_SUPPORT
constexpr uint32_t UDMA_QP_TEST_SLICE_SIZE = 64;

enum class UdmaQpTestOperation : int32_t {
    PUT = 0,
    GET = 1,
    PUT_SIGNAL = 2,
};

uint8_t udma_qp_test_pattern(int rank_id, uint32_t offset)
{
    return static_cast<uint8_t>((static_cast<uint32_t>(rank_id + 1) * 37 + offset) & 0xFF);
}

void prepare_udma_qp_test_data(std::vector<uint8_t>& data, int rank_id)
{
    for (uint32_t i = 0; i < data.size(); ++i) {
        data[i] = udma_qp_test_pattern(rank_id, i);
    }
}

void verify_udma_qp_test_data(const std::vector<uint8_t>& data, int expected_rank, uint64_t mask = ~uint64_t{0})
{
    for (uint32_t i = 0; i < data.size(); ++i) {
        const uint8_t expected =
            (mask & (uint64_t{1} << (i / UDMA_QP_TEST_SLICE_SIZE))) != 0 ? udma_qp_test_pattern(expected_rank, i) : 0;
        ASSERT_EQ(data[i], expected) << "offset=" << i;
    }
}

void run_udma_qp_kernel(
    aclrtStream stream, uint32_t qp_num, uint8_t* symmetric, uint8_t* local_buffer, uint64_t* signal_words, int peer,
    UdmaQpTestOperation operation, uint64_t mask = ~uint64_t{0})
{
    test_udma_qp_data_path(
        qp_num, stream, symmetric, local_buffer, signal_words, UDMA_QP_TEST_SLICE_SIZE, peer,
        static_cast<int32_t>(operation), mask);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();
}

void test_aclshmem_udma_qp_data_path(
    int rank_id, int n_ranks, uint64_t local_mem_size, uint32_t qp_num, int sparse = 0, bool shared = false)
{
    const int device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device_id), ACL_SUCCESS);
    ASSERT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    // Deliberately use a different process preset to exercise the init override.
    ASSERT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attributes{};
    ASSERT_EQ(test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes), ACLSHMEM_SUCCESS);
    attributes.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
    attributes.runtime_config.udma_qp_num = qp_num;
    std::vector<uint64_t> bitmap(n_ranks, 0);
    aclshmem_udma_qp_config_t config{};
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
    std::vector<uint32_t> layers(qp_num, ACLSHMEM_NET_LAYER_DEFAULT);
    config.qp_net_layer = layers.data();
#endif
    attributes.runtime_config.udma_qp_config = &config;
    if (sparse != 0) {
        for (int p = 0; p < n_ranks; ++p) {
            if (p == rank_id) {
                continue;
            }
            bitmap[p] = 1;
            if (sparse == 1) {
                bitmap[p] |= uint64_t{1} << (qp_num - 1);
                if ((p + rank_id) % 2 == 0) {
                    bitmap[p] |= uint64_t{1} << 2;
                }
            }
        }
        config.peer_count = n_ranks;
        config.words_per_peer = 1;
        config.qp_bitmap = bitmap.data();
    }
    attributes.runtime_config.udma_shared_jetty = shared ? ACLSHMEM_CONFIG_ENABLED : ACLSHMEM_CONFIG_DISABLED;

    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes), ACLSHMEM_SUCCESS);
    uint32_t effective_q = 0;
    ASSERT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &effective_q), ACLSHMEM_SUCCESS);
    ASSERT_EQ(effective_q, qp_num);
    if (sparse != 0) {
        for (int peer = 0; peer < n_ranks; ++peer) {
            if (peer == rank_id) {
                continue;
            }
            // Include the first out-of-range index as well as holes in the sparse bitmap.
            for (uint32_t q = 0; q <= qp_num; ++q) {
                const bool selected = q < qp_num && (bitmap[peer] & (uint64_t{1} << q));
                aclshmemx_net_layer_t layer = ACLSHMEM_NET_LAYER_DEFAULT;
                EXPECT_EQ(
                    aclshmemx_get_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, peer, q, &layer),
                    selected ? ACLSHMEM_SUCCESS : ACLSHMEM_INVALID_VALUE);
                if (!selected) {
                    EXPECT_EQ(layer, ACLSHMEM_NET_LAYER_DEFAULT);
                }
            }
        }
    }
    ASSERT_NE(stream, nullptr);

    const size_t data_size = static_cast<size_t>(qp_num) * UDMA_QP_TEST_SLICE_SIZE;
    const size_t signal_size = static_cast<size_t>(qp_num) * sizeof(uint64_t);
    auto* symmetric = static_cast<uint8_t*>(aclshmem_malloc(data_size));
    auto* signal_words = static_cast<uint64_t*>(aclshmem_malloc(signal_size));
    uint8_t* local_buffer = nullptr;
    ASSERT_NE(symmetric, nullptr);
    ASSERT_NE(signal_words, nullptr);
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&local_buffer), data_size, ACL_MEM_MALLOC_NORMAL_ONLY), 0);

    std::vector<uint8_t> own_data(data_size);
    std::vector<uint8_t> zero_data(data_size, 0);
    std::vector<uint8_t> output(data_size);
    std::vector<uint64_t> zero_signals(qp_num, 0);
    std::vector<uint64_t> output_signals(qp_num);
    prepare_udma_qp_test_data(own_data, rank_id);

    const int next_rank = rank_id + 1 == n_ranks ? 0 : rank_id + 1;
    const int previous_rank = rank_id == 0 ? n_ranks - 1 : rank_id - 1;
    const uint64_t next_mask = sparse ? bitmap[next_rank] : ~uint64_t{0};
    const uint64_t previous_mask = sparse ? bitmap[previous_rank] : ~uint64_t{0};

    ASSERT_EQ(aclrtMemcpy(symmetric, data_size, zero_data.data(), data_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclrtMemcpy(local_buffer, data_size, own_data.data(), data_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    run_udma_qp_kernel(
        stream, qp_num, symmetric, local_buffer, signal_words, next_rank, UdmaQpTestOperation::PUT, next_mask);
    ASSERT_EQ(aclrtMemcpy(output.data(), data_size, symmetric, data_size, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    verify_udma_qp_test_data(output, previous_rank, previous_mask);

    ASSERT_EQ(aclrtMemcpy(symmetric, data_size, own_data.data(), data_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclrtMemcpy(local_buffer, data_size, zero_data.data(), data_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    run_udma_qp_kernel(
        stream, qp_num, symmetric, local_buffer, signal_words, next_rank, UdmaQpTestOperation::GET, next_mask);
    ASSERT_EQ(aclrtMemcpy(output.data(), data_size, local_buffer, data_size, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    verify_udma_qp_test_data(output, next_rank, next_mask);

    ASSERT_EQ(aclrtMemcpy(symmetric, data_size, zero_data.data(), data_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclrtMemcpy(local_buffer, data_size, own_data.data(), data_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclrtMemcpy(signal_words, signal_size, zero_signals.data(), signal_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    run_udma_qp_kernel(
        stream, qp_num, symmetric, local_buffer, signal_words, next_rank, UdmaQpTestOperation::PUT_SIGNAL, next_mask);
    ASSERT_EQ(aclrtMemcpy(output.data(), data_size, symmetric, data_size, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    verify_udma_qp_test_data(output, previous_rank, previous_mask);
    ASSERT_EQ(aclrtMemcpy(output_signals.data(), signal_size, signal_words, signal_size, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    for (uint32_t qp_idx = 0; qp_idx < qp_num; ++qp_idx) {
        const uint64_t expected_signal = (previous_mask & (uint64_t{1} << qp_idx)) ?
                                             ((static_cast<uint64_t>(previous_rank + 1) << 32) | (qp_idx + 1)) :
                                             0;
        ASSERT_EQ(output_signals[qp_idx], expected_signal) << "qp_idx=" << qp_idx;
    }

    ASSERT_EQ(aclrtFree(local_buffer), 0);
    aclshmem_free(signal_words);
    aclshmem_free(symmetric);
    test_finalize(stream, device_id);
}

void run_udma_qp_data_path_test(uint32_t qp_num, int sparse = 0, bool shared = false)
{
#if defined(ACLSHMEM_UT_HCOMM_HAS_CHANNEL_NAME) && defined(ACLSHMEM_SOC_950)
    if (test_global_ranks < 2 || test_gnpu_num < 1) {
        GTEST_SKIP() << "UDMA remote data path requires at least two participating PEs";
    }
    if (shared && (shm::DlHcommApi::LoadLibrary() != ACLSHMEM_SUCCESS || !shm::DlHcommApi::HasChannelConfigApis())) {
        GTEST_SKIP() << "Shared jetty requires channel-config APIs in the runtime library";
    }
    const int process_count = test_gnpu_num;
    const uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    test_mutil_task(
        [qp_num, sparse, shared](int rank_id, int n_ranks, uint64_t heap_size) {
            test_aclshmem_udma_qp_data_path(rank_id, n_ranks, heap_size, qp_num, sparse, shared);
        },
        local_mem_size, process_count);
#else
    GTEST_SKIP() << "UDMA QP data path requires Ascend950 and HCOMM headers providing HcommChannelDesc::channelName; "
                 << qp_num << "-QP UDMA data path was not executed.";
#endif
}
#endif

} // namespace

#ifndef ACLSHMEM_RELAY_SUPPORT
TEST(TestMemApi, TestShmemUDMA2QpDataPath) { run_udma_qp_data_path_test(2); }

TEST(TestMemApi, TestShmemUDMA4QpDataPath) { run_udma_qp_data_path_test(4); }

TEST(TestMemApi, TestShmemUDMA8QpDataPath) { run_udma_qp_data_path_test(8); }
#endif

namespace {

constexpr size_t UDMA_REDUCE_SLOT_BYTES = 64;
// Keep in sync with the put-reduce slot semantics in examples/udma_value_reduce/udma_value_reduce_kernel.h.
constexpr uint32_t UDMA_REDUCE_REGIONS_PER_RANK = 4;
constexpr uint32_t UDMA_REDUCE_ELEMS = UDMA_REDUCE_SLOT_BYTES / sizeof(int32_t);
constexpr uint64_t UDMA_PUT_VALUE_MAGIC = 0x5A5A000000000000ULL;
constexpr int32_t UDMA_REDUCE_SRC_GUARD = -123456789;

int32_t udma_reduce_src_value(int rank, uint32_t elem) { return rank * 100 + static_cast<int32_t>(elem); }

int32_t udma_reduce_src_guard(int rank, uint32_t elem)
{
    return UDMA_REDUCE_SRC_GUARD - rank * 1000 - static_cast<int32_t>(elem);
}

// Seed the destination one below, equal to, or one above the source so both operands win for
// MAX/MIN depending on the element index.
int32_t udma_reduce_seed_value(int rank, uint32_t elem)
{
    return udma_reduce_src_value(rank, elem) + static_cast<int32_t>(elem % 3) - 1;
}

template <typename Word, typename PrepareFunc, typename VerifyFunc, typename LaunchFunc>
void run_udma_reduce_case(
    int rank_id, int n_ranks, uint64_t local_mem_size, size_t total_bytes, PrepareFunc prepare, VerifyFunc verify,
    LaunchFunc launch)
{
    const int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    ASSERT_EQ(test_udma_init(rank_id, n_ranks, local_mem_size, &stream), 0);
    ASSERT_NE(stream, nullptr);

    auto* symmetric = static_cast<uint8_t*>(aclshmem_malloc(total_bytes));
    ASSERT_NE(symmetric, nullptr);

    std::vector<Word> host_data(total_bytes / sizeof(Word), 0);
    prepare(host_data);
    ASSERT_EQ(aclrtMemcpy(symmetric, total_bytes, host_data.data(), total_bytes, ACL_MEMCPY_HOST_TO_DEVICE), 0);

    ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
    launch(1, stream, symmetric);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    ASSERT_EQ(aclshmemi_control_barrier_all(), 0);

    ASSERT_EQ(aclrtMemcpy(host_data.data(), total_bytes, symmetric, total_bytes, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    verify(host_data);

    aclshmem_free(symmetric);
    test_finalize(stream, device_id);
}

void prepare_udma_put_value_reduce_input(std::vector<int32_t>& data, int rank_size, int rank_id)
{
    const size_t slot_words = UDMA_REDUCE_SLOT_BYTES / sizeof(int32_t);
    for (int writer = 0; writer < rank_size; ++writer) {
        int32_t* src = data.data() + static_cast<size_t>(writer) * UDMA_REDUCE_REGIONS_PER_RANK * slot_words;
        int32_t* sum_dst = src + slot_words;
        int32_t* max_dst = src + 2 * slot_words;
        int32_t* min_dst = src + 3 * slot_words;
        for (uint32_t i = 0; i < UDMA_REDUCE_ELEMS; ++i) {
            src[i] = (writer == rank_id) ? udma_reduce_src_value(writer, i) : udma_reduce_src_guard(writer, i);
            sum_dst[i] = 1;
            max_dst[i] = udma_reduce_seed_value(writer, i);
            min_dst[i] = udma_reduce_seed_value(writer, i);
        }
    }
}

void verify_udma_put_value_reduce_output(const std::vector<int32_t>& data, int rank_size, int rank_id)
{
    const size_t slot_words = UDMA_REDUCE_SLOT_BYTES / sizeof(int32_t);
    for (int writer = 0; writer < rank_size; ++writer) {
        if (writer == rank_id) {
            continue; // a PE does not send to itself, so its own slot keeps the host-initialized value
        }
        const int32_t* src = data.data() + static_cast<size_t>(writer) * UDMA_REDUCE_REGIONS_PER_RANK * slot_words;
        // UDMA WRITE_WITH_REDUCE reduces element-wise: dst[i] OP src[i].
        // The peer's reduce applies the writer's src[i] into dst[i] of the same
        // symmetric slot, so the expected value of element i is the
        // host-initialized seed reduced with the writer's own src[i] --
        // not a reduction across all elements.
        const int32_t* sum_dst = src + slot_words;
        const int32_t* max_dst = src + 2 * slot_words;
        const int32_t* min_dst = src + 3 * slot_words;
        for (uint32_t i = 0; i < UDMA_REDUCE_ELEMS; ++i) {
            const int32_t src_value = udma_reduce_src_value(writer, i);
            const int32_t seed_value = udma_reduce_seed_value(writer, i);
            ASSERT_EQ(sum_dst[i], 1 + src_value) << "writer=" << writer << ", elem=" << i;
            ASSERT_EQ(max_dst[i], std::max(src_value, seed_value)) << "writer=" << writer << ", elem=" << i;
            ASSERT_EQ(min_dst[i], std::min(src_value, seed_value)) << "writer=" << writer << ", elem=" << i;
        }
    }

    const uint8_t* value_region = reinterpret_cast<const uint8_t*>(
        data.data() + static_cast<size_t>(rank_size) * UDMA_REDUCE_REGIONS_PER_RANK * slot_words);
    for (int writer = 0; writer < rank_size; ++writer) {
        if (writer == rank_id) {
            continue;
        }
        uint64_t actual_value = 0;
        std::memcpy(
            &actual_value, value_region + static_cast<size_t>(writer) * UDMA_REDUCE_SLOT_BYTES, sizeof(actual_value));
        ASSERT_EQ(actual_value, UDMA_PUT_VALUE_MAGIC | static_cast<uint64_t>(writer)) << "writer=" << writer;
    }
}

void test_aclshmem_udma_put_value_reduce(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const size_t slot_words = UDMA_REDUCE_SLOT_BYTES / sizeof(int32_t);
    const size_t total_words = static_cast<size_t>(n_ranks) * (UDMA_REDUCE_REGIONS_PER_RANK + 1) * slot_words;
    run_udma_reduce_case<int32_t>(
        rank_id, n_ranks, local_mem_size, total_words * sizeof(int32_t),
        [rank_id, n_ranks](std::vector<int32_t>& data) { prepare_udma_put_value_reduce_input(data, n_ranks, rank_id); },
        [rank_id, n_ranks](const std::vector<int32_t>& data) {
            verify_udma_put_value_reduce_output(data, n_ranks, rank_id);
        },
        test_udma_put_value_reduce);
}

// Type-encoding coverage: int32 is covered above; each remaining reduce dtype gets a 64-byte
// src/dst slot pair, followed by one inline-value slot.
constexpr uint32_t UDMA_TYPE_SLOT_BYTES = 64;
constexpr uint32_t UDMA_TYPE_REDUCE_TYPES = 6;
constexpr uint32_t UDMA_TYPE_VALUE_SLOT = UDMA_TYPE_REDUCE_TYPES * 2;
constexpr uint32_t UDMA_TYPE_SLOTS_PER_RANK = UDMA_TYPE_VALUE_SLOT + 1;
constexpr uint32_t UDMA_TYPE_RANK_BYTES = UDMA_TYPE_SLOTS_PER_RANK * UDMA_TYPE_SLOT_BYTES;

template <typename T>
void fill_udma_type_slot(uint8_t* slot, T value)
{
    for (size_t i = 0; i < UDMA_TYPE_SLOT_BYTES / sizeof(T); ++i) {
        std::memcpy(slot + i * sizeof(T), &value, sizeof(T));
    }
}

template <typename T>
void expect_udma_type_slot(const uint8_t* slot, T expected, int source_rank, const char* type_name)
{
    for (size_t i = 0; i < UDMA_TYPE_SLOT_BYTES / sizeof(T); ++i) {
        T actual{};
        std::memcpy(&actual, slot + i * sizeof(T), sizeof(T));
        EXPECT_EQ(actual, expected) << "source=" << source_rank << ", type=" << type_name << ", elem=" << i;
    }
}

void prepare_udma_type_coverage_input(std::vector<uint8_t>& data, int rank_size, int rank_id)
{
    for (int writer = 0; writer < rank_size; ++writer) {
        uint8_t* base = data.data() + static_cast<size_t>(writer) * UDMA_TYPE_RANK_BYTES;
        const bool own_source = writer == rank_id;
        const int8_t int8_source = own_source ? 1 : 7;
        const int16_t int16_source = own_source ? 1 : 7;
        const uint32_t uint32_source = own_source ? 1U : 7U;
        const uint16_t half_source = own_source ? 0x3C00U : 0x4700U;          // half 1.0 / 7.0
        const uint32_t float_source = own_source ? 0x3F800000U : 0x40E00000U; // float 1.0 / 7.0
        const uint16_t bf16_source = own_source ? 0x3F80U : 0x40E0U;          // bfloat16 1.0 / 7.0
        fill_udma_type_slot<int8_t>(base + 0 * UDMA_TYPE_SLOT_BYTES, int8_source);
        fill_udma_type_slot<int8_t>(base + 1 * UDMA_TYPE_SLOT_BYTES, 2);
        fill_udma_type_slot<int16_t>(base + 2 * UDMA_TYPE_SLOT_BYTES, int16_source);
        fill_udma_type_slot<int16_t>(base + 3 * UDMA_TYPE_SLOT_BYTES, 2);
        fill_udma_type_slot<uint32_t>(base + 4 * UDMA_TYPE_SLOT_BYTES, uint32_source);
        fill_udma_type_slot<uint32_t>(base + 5 * UDMA_TYPE_SLOT_BYTES, 2U);
        fill_udma_type_slot<uint16_t>(base + 6 * UDMA_TYPE_SLOT_BYTES, half_source);
        fill_udma_type_slot<uint16_t>(base + 7 * UDMA_TYPE_SLOT_BYTES, 0x3C00U); // half 1.0
        fill_udma_type_slot<uint32_t>(base + 8 * UDMA_TYPE_SLOT_BYTES, float_source);
        fill_udma_type_slot<uint32_t>(base + 9 * UDMA_TYPE_SLOT_BYTES, 0x3F800000U); // float 1.0
        fill_udma_type_slot<uint16_t>(base + 10 * UDMA_TYPE_SLOT_BYTES, bf16_source);
        fill_udma_type_slot<uint16_t>(base + 11 * UDMA_TYPE_SLOT_BYTES, 0x3F80U); // bfloat16 1.0
    }
}

void verify_udma_type_coverage_output(const std::vector<uint8_t>& data, int rank_size, int rank_id)
{
    for (int writer = 0; writer < rank_size; ++writer) {
        if (writer == rank_id) {
            continue;
        }
        const uint8_t* base = data.data() + static_cast<size_t>(writer) * UDMA_TYPE_RANK_BYTES;
        expect_udma_type_slot<int8_t>(base + 1 * UDMA_TYPE_SLOT_BYTES, 3, writer, "int8_t");
        expect_udma_type_slot<int16_t>(base + 3 * UDMA_TYPE_SLOT_BYTES, 3, writer, "int16_t");
        expect_udma_type_slot<uint32_t>(base + 5 * UDMA_TYPE_SLOT_BYTES, 3U, writer, "uint32_t");
        expect_udma_type_slot<uint16_t>(base + 7 * UDMA_TYPE_SLOT_BYTES, 0x4000U, writer, "half");        // 2.0
        expect_udma_type_slot<uint32_t>(base + 9 * UDMA_TYPE_SLOT_BYTES, 0x40000000U, writer, "float");   // 2.0f
        expect_udma_type_slot<uint16_t>(base + 11 * UDMA_TYPE_SLOT_BYTES, 0x4000U, writer, "bfloat16_t"); // 2.0
        uint16_t actual_value = 0;
        std::memcpy(&actual_value, base + UDMA_TYPE_VALUE_SLOT * UDMA_TYPE_SLOT_BYTES, sizeof(actual_value));
        EXPECT_EQ(actual_value, 0x3C00U) << "writer=" << writer << ", half inline value";
    }
}

void test_aclshmem_udma_put_value_type_coverage(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const size_t total_bytes = static_cast<size_t>(n_ranks) * UDMA_TYPE_RANK_BYTES;
    run_udma_reduce_case<uint8_t>(
        rank_id, n_ranks, local_mem_size, total_bytes,
        [rank_id, n_ranks](std::vector<uint8_t>& data) { prepare_udma_type_coverage_input(data, n_ranks, rank_id); },
        [rank_id, n_ranks](const std::vector<uint8_t>& data) {
            verify_udma_type_coverage_output(data, n_ranks, rank_id);
        },
        test_udma_put_value_type_coverage);
}

// Get-reduce: each PE reads every other PE's src slot and reduces it into its own per-peer
// destination slot (dst[i] = dst[i] OP src[i]), matching the put-reduce layout style.
void prepare_udma_get_reduce_input(std::vector<int32_t>& data, int rank_size, int rank_id)
{
    const uint32_t rank_count = static_cast<uint32_t>(rank_size);
    const uint32_t my_pe = static_cast<uint32_t>(rank_id);
    for (uint32_t pe = 0; pe < rank_count; ++pe) {
        int32_t* src = data.data() + udma_get_reduce_src_offset(pe, rank_count) / sizeof(int32_t);
        for (uint32_t i = 0; i < UDMA_GET_REDUCE_ELEMS; ++i) {
            src[i] = (pe == my_pe) ? udma_reduce_src_value(static_cast<int>(pe), i) :
                                     udma_reduce_src_guard(static_cast<int>(pe), i);
        }
        for (uint32_t peer = 0; peer < rank_count; ++peer) {
            int32_t* sum_dst = data.data() + udma_get_reduce_dst_offset(pe, peer, UDMA_GET_REDUCE_OP_ADD, rank_count) /
                                                 sizeof(int32_t);
            int32_t* max_dst = data.data() + udma_get_reduce_dst_offset(pe, peer, UDMA_GET_REDUCE_OP_MAX, rank_count) /
                                                 sizeof(int32_t);
            int32_t* min_dst = data.data() + udma_get_reduce_dst_offset(pe, peer, UDMA_GET_REDUCE_OP_MIN, rank_count) /
                                                 sizeof(int32_t);
            for (uint32_t i = 0; i < UDMA_GET_REDUCE_ELEMS; ++i) {
                sum_dst[i] = 1;
                max_dst[i] = udma_reduce_seed_value(static_cast<int>(peer), i);
                min_dst[i] = udma_reduce_seed_value(static_cast<int>(peer), i);
            }
        }
    }
}

void verify_udma_get_reduce_output(const std::vector<int32_t>& data, int rank_size, int rank_id)
{
    const uint32_t rank_count = static_cast<uint32_t>(rank_size);
    const uint32_t my_pe = static_cast<uint32_t>(rank_id);
    for (uint32_t peer = 0; peer < rank_count; ++peer) {
        if (peer == my_pe) {
            continue;
        }
        const int32_t* sum_dst =
            data.data() + udma_get_reduce_dst_offset(my_pe, peer, UDMA_GET_REDUCE_OP_ADD, rank_count) / sizeof(int32_t);
        const int32_t* max_dst =
            data.data() + udma_get_reduce_dst_offset(my_pe, peer, UDMA_GET_REDUCE_OP_MAX, rank_count) / sizeof(int32_t);
        const int32_t* min_dst =
            data.data() + udma_get_reduce_dst_offset(my_pe, peer, UDMA_GET_REDUCE_OP_MIN, rank_count) / sizeof(int32_t);
        // UDMA READ_WITH_REDUCE reduces element-wise into local dst: dst[i] OP src[i].
        for (uint32_t i = 0; i < UDMA_GET_REDUCE_ELEMS; ++i) {
            const int32_t src_value = udma_reduce_src_value(static_cast<int>(peer), i);
            const int32_t seed_value = udma_reduce_seed_value(static_cast<int>(peer), i);
            ASSERT_EQ(sum_dst[i], 1 + src_value) << "peer=" << peer << ", elem=" << i;
            ASSERT_EQ(max_dst[i], std::max(src_value, seed_value)) << "peer=" << peer << ", elem=" << i;
            ASSERT_EQ(min_dst[i], std::min(src_value, seed_value)) << "peer=" << peer << ", elem=" << i;
        }
    }
}

void test_aclshmem_udma_get_reduce(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const uint32_t rank_count = static_cast<uint32_t>(n_ranks);
    const size_t total_bytes = static_cast<size_t>(udma_get_reduce_buffer_bytes(rank_count));
    run_udma_reduce_case<int32_t>(
        rank_id, n_ranks, local_mem_size, total_bytes,
        [rank_id, n_ranks](std::vector<int32_t>& data) { prepare_udma_get_reduce_input(data, n_ranks, rank_id); },
        [rank_id, n_ranks](const std::vector<int32_t>& data) { verify_udma_get_reduce_output(data, n_ranks, rank_id); },
        test_udma_get_reduce);
}

// Type-encoding coverage: int32 is covered above; each remaining reduce dtype gets a 64-byte
// src slot per PE and one 64-byte destination slot per peer and dtype.
void prepare_udma_get_reduce_type_coverage_input(std::vector<uint8_t>& data, int rank_size, int rank_id)
{
    const uint32_t rank_count = static_cast<uint32_t>(rank_size);
    const uint32_t my_pe = static_cast<uint32_t>(rank_id);
    auto src_slot = [&](uint32_t pe, uint32_t type_idx) {
        return data.data() + udma_get_reduce_type_src_offset(pe, type_idx, rank_count);
    };
    auto dst_slot = [&](uint32_t pe, uint32_t peer, uint32_t type_idx) {
        return data.data() + udma_get_reduce_type_dst_offset(pe, peer, type_idx, rank_count);
    };
    for (uint32_t pe = 0; pe < rank_count; ++pe) {
        const bool own_source = pe == my_pe;
        const int8_t int8_source = own_source ? 1 : 7;
        const int16_t int16_source = own_source ? 1 : 7;
        const uint32_t uint32_source = own_source ? 1U : 7U;
        const uint16_t half_source = own_source ? 0x3C00U : 0x4700U;          // half 1.0 / 7.0
        const uint32_t float_source = own_source ? 0x3F800000U : 0x40E00000U; // float 1.0 / 7.0
        const uint16_t bf16_source = own_source ? 0x3F80U : 0x40E0U;          // bfloat16 1.0 / 7.0
        fill_udma_type_slot<int8_t>(src_slot(pe, 0), int8_source);
        fill_udma_type_slot<int16_t>(src_slot(pe, 1), int16_source);
        fill_udma_type_slot<uint32_t>(src_slot(pe, 2), uint32_source);
        fill_udma_type_slot<uint16_t>(src_slot(pe, 3), half_source);
        fill_udma_type_slot<uint32_t>(src_slot(pe, 4), float_source);
        fill_udma_type_slot<uint16_t>(src_slot(pe, 5), bf16_source);
        for (uint32_t peer = 0; peer < rank_count; ++peer) {
            fill_udma_type_slot<int8_t>(dst_slot(pe, peer, 0), 2);
            fill_udma_type_slot<int16_t>(dst_slot(pe, peer, 1), 2);
            fill_udma_type_slot<uint32_t>(dst_slot(pe, peer, 2), 2U);
            fill_udma_type_slot<uint16_t>(dst_slot(pe, peer, 3), 0x3C00U);     // half 1.0
            fill_udma_type_slot<uint32_t>(dst_slot(pe, peer, 4), 0x3F800000U); // float 1.0
            fill_udma_type_slot<uint16_t>(dst_slot(pe, peer, 5), 0x3F80U);     // bfloat16 1.0
        }
    }
}

void verify_udma_get_reduce_type_coverage_output(const std::vector<uint8_t>& data, int rank_size, int rank_id)
{
    const uint32_t rank_count = static_cast<uint32_t>(rank_size);
    const uint32_t my_pe = static_cast<uint32_t>(rank_id);
    for (uint32_t peer = 0; peer < rank_count; ++peer) {
        if (peer == my_pe) {
            continue;
        }
        auto dst_slot = [&](uint32_t type_idx) {
            return data.data() + udma_get_reduce_type_dst_offset(my_pe, peer, type_idx, rank_count);
        };
        expect_udma_type_slot<int8_t>(dst_slot(0), 3, static_cast<int>(peer), "int8_t");
        expect_udma_type_slot<int16_t>(dst_slot(1), 3, static_cast<int>(peer), "int16_t");
        expect_udma_type_slot<uint32_t>(dst_slot(2), 3U, static_cast<int>(peer), "uint32_t");
        expect_udma_type_slot<uint16_t>(dst_slot(3), 0x4000U, static_cast<int>(peer), "half");       // 2.0
        expect_udma_type_slot<uint32_t>(dst_slot(4), 0x40000000U, static_cast<int>(peer), "float");  // 2.0f
        expect_udma_type_slot<uint16_t>(dst_slot(5), 0x4000U, static_cast<int>(peer), "bfloat16_t"); // 2.0
    }
}

void test_aclshmem_udma_get_reduce_type_coverage(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const uint32_t rank_count = static_cast<uint32_t>(n_ranks);
    const size_t total_bytes = static_cast<size_t>(udma_get_reduce_type_buffer_bytes(rank_count));
    run_udma_reduce_case<uint8_t>(
        rank_id, n_ranks, local_mem_size, total_bytes,
        [rank_id, n_ranks](std::vector<uint8_t>& data) {
            prepare_udma_get_reduce_type_coverage_input(data, n_ranks, rank_id);
        },
        [rank_id, n_ranks](const std::vector<uint8_t>& data) {
            verify_udma_get_reduce_type_coverage_output(data, n_ranks, rank_id);
        },
        test_udma_get_reduce_type_coverage);
}

// Boundary-value coverage: extreme int32_t operands plus source-wins, equal, and destination-wins
// cases. The last three source elements carry the source rank so a wrong peer offset is caught.
int32_t udma_get_reduce_boundary_src_value(int rank, uint32_t elem)
{
    constexpr int32_t kMin = std::numeric_limits<int32_t>::min();
    constexpr int32_t kMax = std::numeric_limits<int32_t>::max();
    constexpr int32_t kSrc[UDMA_GET_REDUCE_BOUNDARY_ELEMS] = {kMin, kMax, kMin, kMax,     kMin + 1, kMax - 1, -1, 0,
                                                              1,    kMin, kMax, kMin + 1, kMax - 1, 0,        0,  0};
    if (elem >= 13U) {
        return rank * 100 + static_cast<int32_t>(elem);
    }
    return kSrc[elem];
}

int32_t udma_get_reduce_boundary_sum_seed(uint32_t elem)
{
    constexpr int32_t kSeed[UDMA_GET_REDUCE_BOUNDARY_ELEMS] = {1, -1, 0, 0, -1, 1, 1, -1, 0, 1, -1, -1, 1, -1, 1, -1};
    return kSeed[elem];
}

int32_t udma_get_reduce_boundary_max_seed(uint32_t elem)
{
    constexpr int32_t kMin = std::numeric_limits<int32_t>::min();
    constexpr int32_t kMax = std::numeric_limits<int32_t>::max();
    constexpr int32_t kSeed[UDMA_GET_REDUCE_BOUNDARY_ELEMS] = {kMin, kMax, kMin + 1, kMax - 1, kMin, kMax, 0,    -1,
                                                               1,    kMax, kMin,     kMin,     kMax, 0,    kMax, 0};
    return kSeed[elem];
}

int32_t udma_get_reduce_boundary_min_seed(uint32_t elem)
{
    constexpr int32_t kMin = std::numeric_limits<int32_t>::min();
    constexpr int32_t kMax = std::numeric_limits<int32_t>::max();
    constexpr int32_t kSeed[UDMA_GET_REDUCE_BOUNDARY_ELEMS] = {kMin, kMax, kMin + 1, kMax - 1, kMin, kMax, 0,    1,
                                                               1,    kMin, kMax,     kMax,     kMin, kMax, kMin, kMax};
    return kSeed[elem];
}

void prepare_udma_get_reduce_boundary_input(std::vector<int32_t>& data, int rank_size, int rank_id)
{
    const uint32_t rank_count = static_cast<uint32_t>(rank_size);
    const uint32_t my_pe = static_cast<uint32_t>(rank_id);
    for (uint32_t pe = 0; pe < rank_count; ++pe) {
        int32_t* src = data.data() + udma_get_reduce_boundary_src_offset(pe) / sizeof(int32_t);
        int32_t* sum_dst =
            data.data() + udma_get_reduce_boundary_dst_offset(pe, UDMA_GET_REDUCE_OP_ADD) / sizeof(int32_t);
        int32_t* max_dst =
            data.data() + udma_get_reduce_boundary_dst_offset(pe, UDMA_GET_REDUCE_OP_MAX) / sizeof(int32_t);
        int32_t* min_dst =
            data.data() + udma_get_reduce_boundary_dst_offset(pe, UDMA_GET_REDUCE_OP_MIN) / sizeof(int32_t);
        for (uint32_t i = 0; i < UDMA_GET_REDUCE_BOUNDARY_ELEMS; ++i) {
            src[i] = (pe == my_pe) ? udma_get_reduce_boundary_src_value(static_cast<int>(pe), i) :
                                     udma_reduce_src_guard(static_cast<int>(pe), i);
            sum_dst[i] = udma_get_reduce_boundary_sum_seed(i);
            max_dst[i] = udma_get_reduce_boundary_max_seed(i);
            min_dst[i] = udma_get_reduce_boundary_min_seed(i);
        }
    }
}

void verify_udma_get_reduce_boundary_output(const std::vector<int32_t>& data, int rank_size, int rank_id)
{
    const uint32_t rank_count = static_cast<uint32_t>(rank_size);
    const uint32_t my_pe = static_cast<uint32_t>(rank_id);
    const uint32_t peer = (my_pe + 1U) % rank_count;
    const int32_t* sum_dst =
        data.data() + udma_get_reduce_boundary_dst_offset(my_pe, UDMA_GET_REDUCE_OP_ADD) / sizeof(int32_t);
    const int32_t* max_dst =
        data.data() + udma_get_reduce_boundary_dst_offset(my_pe, UDMA_GET_REDUCE_OP_MAX) / sizeof(int32_t);
    const int32_t* min_dst =
        data.data() + udma_get_reduce_boundary_dst_offset(my_pe, UDMA_GET_REDUCE_OP_MIN) / sizeof(int32_t);
    for (uint32_t i = 0; i < UDMA_GET_REDUCE_BOUNDARY_ELEMS; ++i) {
        const int32_t src_value = udma_get_reduce_boundary_src_value(static_cast<int>(peer), i);
        const int32_t sum_seed = udma_get_reduce_boundary_sum_seed(i);
        const int32_t max_seed = udma_get_reduce_boundary_max_seed(i);
        const int32_t min_seed = udma_get_reduce_boundary_min_seed(i);
        ASSERT_EQ(sum_dst[i], sum_seed + src_value) << "peer=" << peer << ", elem=" << i;
        ASSERT_EQ(max_dst[i], std::max(max_seed, src_value)) << "peer=" << peer << ", elem=" << i;
        ASSERT_EQ(min_dst[i], std::min(min_seed, src_value)) << "peer=" << peer << ", elem=" << i;
    }
}

void test_aclshmem_udma_get_reduce_boundary(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const uint32_t rank_count = static_cast<uint32_t>(n_ranks);
    const size_t total_bytes = static_cast<size_t>(udma_get_reduce_boundary_buffer_bytes(rank_count));
    run_udma_reduce_case<int32_t>(
        rank_id, n_ranks, local_mem_size, total_bytes,
        [rank_id, n_ranks](std::vector<int32_t>& data) {
            prepare_udma_get_reduce_boundary_input(data, n_ranks, rank_id);
        },
        [rank_id, n_ranks](const std::vector<int32_t>& data) {
            verify_udma_get_reduce_boundary_output(data, n_ranks, rank_id);
        },
        test_udma_get_reduce_boundary);
}

} // namespace

TEST(TestMemApi, TestShmemUDMAPutValueReduce)
{
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA put value/reduce test requires Ascend950";
    }
    const int process_count = test_gnpu_num;
    if (process_count < 2) {
        GTEST_SKIP() << "UDMA put value/reduce test requires at least 2 NPUs";
    }
    const uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    test_mutil_task(test_aclshmem_udma_put_value_reduce, local_mem_size, process_count);
}

TEST(TestMemApi, TestShmemUDMAPutValueTypeCoverage)
{
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA type coverage test requires Ascend950";
    }
    const int process_count = test_gnpu_num;
    if (process_count < 2) {
        GTEST_SKIP() << "UDMA type coverage test requires at least 2 NPUs";
    }
    const uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    test_mutil_task(test_aclshmem_udma_put_value_type_coverage, local_mem_size, process_count);
}

TEST(TestMemApi, TestShmemUDMAGetReduce)
{
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA get reduce test requires Ascend950";
    }
    const int process_count = test_gnpu_num;
    if (process_count < 2) {
        GTEST_SKIP() << "UDMA get reduce test requires at least 2 NPUs";
    }
    const uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    test_mutil_task(test_aclshmem_udma_get_reduce, local_mem_size, process_count);
}

TEST(TestMemApi, TestShmemUDMAGetReduceTypeCoverage)
{
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA get reduce type coverage test requires Ascend950";
    }
    const int process_count = test_gnpu_num;
    if (process_count < 2) {
        GTEST_SKIP() << "UDMA get reduce type coverage test requires at least 2 NPUs";
    }
    const uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    test_mutil_task(test_aclshmem_udma_get_reduce_type_coverage, local_mem_size, process_count);
}

TEST(TestMemApi, TestShmemUDMAGetReduceBoundary)
{
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA get reduce boundary test requires Ascend950";
    }
    const int process_count = test_gnpu_num;
    if (process_count < 2) {
        GTEST_SKIP() << "UDMA get reduce boundary test requires at least 2 NPUs";
    }
    const uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    test_mutil_task(test_aclshmem_udma_get_reduce_boundary, local_mem_size, process_count);
}

#ifndef ACLSHMEM_RELAY_SUPPORT
TEST(TestMemApi, TestSparseQpConfigUdma4QpDataPath) { run_udma_qp_data_path_test(4, 1); }
TEST(TestMemApi, TestSparseQpConfigUdma8QpDataPath) { run_udma_qp_data_path_test(8, 1); }
TEST(TestMemApi, TestSparseQpConfigUdmaQp0Only) { run_udma_qp_data_path_test(8, 2); }
TEST(TestMemApi, TestSparseQpConfigUdmaShared) { run_udma_qp_data_path_test(4, 1, true); }
#endif
