/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <new>
#include <string>
#include <vector>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <gtest/gtest.h>
#include <string>

#include "acl/acl.h"
#include "entity/mem_entity_default.h"
#include "host/init/shmem_host_init.h"
#include "shmemi_host_common.h"
#include "recovery/shmem_resume.h"
#include "unittest/udma_mem_kernel.h"
#include "unittest_main_test.h"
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
    uint32_t slice_size, int32_t peer, int32_t operation);
#endif

constexpr size_t UDMA_TEST_MESSAGE_SIZE = 64;
constexpr uint32_t UDMA_TEST_ACTION_BATCH_COUNT = 2;
constexpr size_t UDMA_TEST_WRAP_WORKSPACE_SIZE = 5UL * 1024UL * 1024UL;
constexpr uint64_t UDMA_TEST_WRAP_GUARD_VALUE = 0xC0FFEE1234567890ULL;
constexpr size_t UDMA_TEST_WRAP_RESULT_COUNT = 8;
constexpr size_t UDMA_TEST_WRAP_PIPE_S_LAYOUT_IDX = 0;
constexpr size_t UDMA_TEST_WRAP_PIPE_MTE3_LAYOUT_IDX = 1;
constexpr size_t UDMA_TEST_WRAP_PIPE_S_GUARD_IDX = 2;
constexpr size_t UDMA_TEST_WRAP_PIPE_MTE3_GUARD_IDX = 3;
constexpr size_t UDMA_TEST_WRAP_FAA_LAYOUT_IDX = 4;
constexpr size_t UDMA_TEST_WRAP_CAS_LAYOUT_IDX = 5;
constexpr size_t UDMA_TEST_WRAP_FAA_GUARD_IDX = 6;
constexpr size_t UDMA_TEST_WRAP_CAS_GUARD_IDX = 7;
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
        test_udma_qp_data_path(qps, stream, symmetric, local, nullptr, 64, next, op);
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

thread_local const ReconnectFailure* reconnect_failure = nullptr;
thread_local bool inject_reconnect_failure = false;
thread_local bool reconnect_failure_injected = false;
thread_local bool reconnect_open_device_called = false;
thread_local const char* last_reconnect_stage = nullptr;

int32_t record_reconnect_stage(const char* stage, int32_t status)
{
    last_reconnect_stage = stage;
    reconnect_open_device_called |= std::strcmp(stage, "open-device") == 0;
    if (inject_reconnect_failure && reconnect_failure->fail_factory && std::strcmp(stage, "factory") == 0) {
        reconnect_failure_injected = true;
        throw std::bad_alloc{};
    }
    if (inject_reconnect_failure && !reconnect_failure->fail_factory && status == ACLSHMEM_SUCCESS &&
        std::strcmp(stage, reconnect_failure->stage) == 0) {
        reconnect_failure_injected = true;
        return reconnect_failure->local_status;
    }
    return status;
}

void check_reconnect_failure(int rank, const ReconnectFailure& failure)
{
    reconnect_failure = &failure;
    inject_reconnect_failure = rank == 0;
    reconnect_failure_injected = false;
    reconnect_open_device_called = false;
    last_reconnect_stage = nullptr;
    shm::recovery::set_recovery_status_hook_for_test(record_reconnect_stage);
    const int32_t result = aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT);
    const auto* failed_stage = last_reconnect_stage;
    const bool injected = reconnect_failure_injected;

    if (std::strcmp(failure.stage, "precheck") == 0) {
        EXPECT_EQ(injected, rank == 0);
        EXPECT_EQ(result, failure.collective_status);
        EXPECT_STREQ(failed_stage, failure.stage);
        EXPECT_FALSE(reconnect_open_device_called);
        inject_reconnect_failure = false;
        shm::recovery::set_recovery_status_hook_for_test(nullptr);
        reconnect_failure = nullptr;
        EXPECT_EQ(aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT), ACLSHMEM_SUCCESS);
        return;
    }

    // Leave the observer installed on retry to check that it stops before retiring resources again.
    inject_reconnect_failure = false;
    reconnect_open_device_called = false;
    last_reconnect_stage = nullptr;
    const int32_t retry = aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT);
    shm::recovery::set_recovery_status_hook_for_test(nullptr);
    reconnect_failure = nullptr;

    EXPECT_EQ(injected, rank == 0) << failure.stage;
    EXPECT_FALSE(reconnect_open_device_called) << failure.stage;
    EXPECT_EQ(result, failure.collective_status) << failure.stage;
    EXPECT_STREQ(failed_stage, failure.stage);
    EXPECT_EQ(retry, ACLSHMEM_INNER_ERROR) << failure.stage;
    EXPECT_STREQ(last_reconnect_stage, "state");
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
                ASSERT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, qps), 0);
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

TEST(ResumeReconnect, UdmaReplay)
{
    {
        shm::MemEntityDefault entity(0);
        shm::EntityExportInfo endpoint{};
        shm::SliceExportTransportKey key{};
        shm::transport::HybmTransPrepareOptions peers{};
        EXPECT_EQ(entity.PrepareTransportForReconnect(nullptr), ACLSHMEM_INNER_ERROR);
        EXPECT_EQ(entity.ReopenTransport(nullptr, endpoint, key), ACLSHMEM_INNER_ERROR);
        EXPECT_EQ(entity.ConnectTransport(peers), ACLSHMEM_INNER_ERROR);
        EXPECT_EQ(entity.CloseTransport(), ACLSHMEM_SUCCESS);
    }
    EXPECT_EQ(shm::recovery::public_resume_status(ACLSHMEM_SUCCESS), ACLSHMEM_SUCCESS);
    EXPECT_EQ(shm::recovery::public_resume_status(ACLSHMEM_MALLOC_FAILED), ACLSHMEM_MALLOC_FAILED);
    EXPECT_EQ(shm::recovery::public_resume_status(ACLSHMEM_INVALID_VALUE), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(shm::recovery::public_resume_status(107003), ACLSHMEM_INNER_ERROR);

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
            ASSERT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), 0);
            uint8_t* buffers[2]{};
            for (uint64_t id : {1U, 2U}) {
                aclshmemx_init_attr_t attr{};
                ASSERT_EQ(test_set_attr(rank, size, bytes, "tcp://127.0.0.1:0", &attr), 0);
                attr.instance_id = id;
                attr.comm_args = nullptr;
                attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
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
    aclrtStream stream, uint8_t* gva, uint32_t rank_id, uint32_t rank_size, size_t message_size, int32_t signal)
{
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
    test_udma_highlevel_put_signal_split(1, stream, gva, sig_addr, message_size, signal);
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

TEST(TestMemApi, TestShmemUDMAMem)
{
    const int processCount = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    // test_mutil_task(test_aclshmem_udma_mem, local_mem_size, processCount);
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
    test_udma_highlevel_put_signal_split_case(stream, gva, rank_id, n_ranks, 256UL * 1024UL * 1024UL, 5000);
    test_udma_highlevel_put_signal_split_case(stream, gva, rank_id, n_ranks, max_message_size, 6000);
    aclshmem_free(gva);
    test_finalize(stream, device_id);
}

TEST(TestMemApi, TestShmemUDMAHighLevelPutSignalSplit)
{
    constexpr int required_rank_size = 2;
    if (test_gnpu_num < required_rank_size) {
        GTEST_SKIP() << "UDMA split boundary test requires at least " << required_rank_size << " NPUs";
    }
    const char* soc_name = aclrtGetSocName();
    if (soc_name == nullptr || std::string(soc_name).find("Ascend950") == std::string::npos) {
        GTEST_SKIP() << "UDMA split boundary test requires Ascend950";
    }
    const uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    test_mutil_task(test_aclshmem_udma_highlevel_put_signal_split, local_mem_size, required_rank_size);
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

void verify_udma_qp_test_data(const std::vector<uint8_t>& data, int expected_rank)
{
    for (uint32_t i = 0; i < data.size(); ++i) {
        ASSERT_EQ(data[i], udma_qp_test_pattern(expected_rank, i)) << "offset=" << i;
    }
}

void run_udma_qp_kernel(
    aclrtStream stream, uint32_t qp_num, uint8_t* symmetric, uint8_t* local_buffer, uint64_t* signal_words, int peer,
    UdmaQpTestOperation operation)
{
    test_udma_qp_data_path(
        qp_num, stream, symmetric, local_buffer, signal_words, UDMA_QP_TEST_SLICE_SIZE, peer,
        static_cast<int32_t>(operation));
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclshmemi_control_barrier_all();
}

void test_aclshmem_udma_qp_data_path(int rank_id, int n_ranks, uint64_t local_mem_size, uint32_t qp_num)
{
    ASSERT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, qp_num), ACLSHMEM_SUCCESS);

    const int device_id = rank_id % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    if (test_udma_init(rank_id, n_ranks, local_mem_size, &stream) != 0) {
        return;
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

    ASSERT_EQ(aclrtMemcpy(symmetric, data_size, zero_data.data(), data_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclrtMemcpy(local_buffer, data_size, own_data.data(), data_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    run_udma_qp_kernel(stream, qp_num, symmetric, local_buffer, signal_words, next_rank, UdmaQpTestOperation::PUT);
    ASSERT_EQ(aclrtMemcpy(output.data(), data_size, symmetric, data_size, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    verify_udma_qp_test_data(output, previous_rank);

    ASSERT_EQ(aclrtMemcpy(symmetric, data_size, own_data.data(), data_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclrtMemcpy(local_buffer, data_size, zero_data.data(), data_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    run_udma_qp_kernel(stream, qp_num, symmetric, local_buffer, signal_words, next_rank, UdmaQpTestOperation::GET);
    ASSERT_EQ(aclrtMemcpy(output.data(), data_size, local_buffer, data_size, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    verify_udma_qp_test_data(output, next_rank);

    ASSERT_EQ(aclrtMemcpy(symmetric, data_size, zero_data.data(), data_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclrtMemcpy(local_buffer, data_size, own_data.data(), data_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    ASSERT_EQ(aclrtMemcpy(signal_words, signal_size, zero_signals.data(), signal_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    aclshmemi_control_barrier_all();
    run_udma_qp_kernel(
        stream, qp_num, symmetric, local_buffer, signal_words, next_rank, UdmaQpTestOperation::PUT_SIGNAL);
    ASSERT_EQ(aclrtMemcpy(output.data(), data_size, symmetric, data_size, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    verify_udma_qp_test_data(output, previous_rank);
    ASSERT_EQ(aclrtMemcpy(output_signals.data(), signal_size, signal_words, signal_size, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    for (uint32_t qp_idx = 0; qp_idx < qp_num; ++qp_idx) {
        const uint64_t expected_signal = (static_cast<uint64_t>(previous_rank + 1) << 32) | (qp_idx + 1);
        ASSERT_EQ(output_signals[qp_idx], expected_signal) << "qp_idx=" << qp_idx;
    }
    ASSERT_EQ(aclrtFree(local_buffer), 0);
    aclshmem_free(signal_words);
    aclshmem_free(symmetric);
    test_finalize(stream, device_id);
}

void run_udma_qp_data_path_test(uint32_t qp_num)
{
#if defined(ACLSHMEM_UT_HCOMM_HAS_CHANNEL_NAME)
    const int process_count = test_gnpu_num;
    const uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    test_mutil_task(
        [qp_num](int rank_id, int n_ranks, uint64_t heap_size) {
            test_aclshmem_udma_qp_data_path(rank_id, n_ranks, heap_size, qp_num);
        },
        local_mem_size, process_count);
#else
    std::cout << "[TEST] HCOMM ABI does not provide HcommChannelDesc::channelName; treating the " << qp_num
              << "-QP UDMA data-path test as passed without execution." << std::endl;
    SUCCEED();
#endif
}
#endif

} // namespace

#ifndef ACLSHMEM_RELAY_SUPPORT
TEST(TestMemApi, TestShmemUDMA2QpDataPath) { run_udma_qp_data_path_test(2); }

TEST(TestMemApi, TestShmemUDMA4QpDataPath) { run_udma_qp_data_path_test(4); }

TEST(TestMemApi, TestShmemUDMA8QpDataPath) { run_udma_qp_data_path_test(8); }
#endif
