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
#include <cstring>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>
#include <gtest/gtest.h>
#include "acl/acl.h"
#include "shmem.h"
#include "shmemi_host_common.h"
#include "unittest_main_test.h"
#include "unittest/utils/sync_timeout_kernel.h"
#include "unittest/utils/sync_timeout_process.h"
#include "unittest/utils/scope_env.h"

namespace {
constexpr uint64_t kLocalBytes = 64ULL << 20;
constexpr uint32_t kIterations = 1000;
constexpr size_t kResultBytes = 32 * SYNC_TIMEOUT_TEST_SLOT_BYTES;
using sync_timeout_test::kProcessTimeoutSeconds;

void expect_device_timeout(uint64_t timeout_us, uint64_t instance_id = 0)
{
    aclrtStream stream = nullptr;
    ASSERT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS);
    uint8_t* output = nullptr;
    ASSERT_EQ(
        aclrtMalloc(reinterpret_cast<void**>(&output), SYNC_TIMEOUT_TEST_SLOT_BYTES, ACL_MEM_MALLOC_NORMAL_ONLY),
        ACL_SUCCESS);
    sync_timeout_do(
        1, stream, util_get_ffts_config(), sync_timeout_mode_t::SIGNAL, sync_timeout_fault_t::NONE, 0, output,
        instance_id);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    std::array<uint64_t, 2> host{};
    ASSERT_EQ(aclrtMemcpy(host.data(), sizeof(host), output, sizeof(host), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    EXPECT_EQ(host[1], timeout_us);
    EXPECT_EQ(aclrtFree(output), ACL_SUCCESS);
    EXPECT_EQ(aclrtDestroyStream(stream), ACL_SUCCESS);
}

void test_normal(int rank, int ranks, uint64_t bytes, sync_timeout_mode_t mode, uint64_t timeout_us)
{
    alarm(kProcessTimeoutSeconds);
    aclrtStream stream = nullptr;
    test_init(rank, ranks, bytes, &stream, timeout_us == ACLSHMEM_SYNC_TIMEOUT_DEFAULT_US ? 0 : timeout_us);
    ASSERT_FALSE(::testing::Test::HasFailure());
    ASSERT_NE(stream, nullptr);
    uint8_t* output = nullptr;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&output), kResultBytes, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    std::vector<uint64_t> host(kResultBytes / sizeof(uint64_t));
    for (uint32_t blocks : {2U, 4U, 8U, 16U, 32U}) {
        SCOPED_TRACE(::testing::Message() << "rank=" << rank << " blocks=" << blocks);
        ASSERT_EQ(aclrtMemset(output, kResultBytes, 0, kResultBytes), ACL_SUCCESS);
        sync_timeout_do(blocks, stream, util_get_ffts_config(), mode, sync_timeout_fault_t::NONE, kIterations, output);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpy(host.data(), kResultBytes, output, kResultBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        for (uint32_t core = 0; core < blocks; ++core) {
            const auto slot = core * SYNC_TIMEOUT_TEST_SLOT_BYTES / sizeof(uint64_t);
            EXPECT_EQ(host[slot], kIterations) << "core=" << core;
            EXPECT_EQ(host[slot + 1], timeout_us) << "core=" << core;
        }
        ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
    }
    if (timeout_us != ACLSHMEM_SYNC_TIMEOUT_DEFAULT_US) {
        // The last finalize resets the process configuration. Verify the next initialization on device too.
        ASSERT_EQ(aclrtFree(output), ACL_SUCCESS);
        test_finalize(stream, rank % test_gnpu_num + test_first_npu);
        test_init(rank, ranks, bytes, &stream);
        ASSERT_FALSE(::testing::Test::HasFailure());
        ASSERT_NE(stream, nullptr);
        ASSERT_EQ(
            aclrtMalloc(reinterpret_cast<void**>(&output), kResultBytes, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemset(output, kResultBytes, 0, kResultBytes), ACL_SUCCESS);
        sync_timeout_do(2, stream, util_get_ffts_config(), mode, sync_timeout_fault_t::NONE, 1, output);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpy(host.data(), kResultBytes, output, kResultBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        EXPECT_EQ(host[1], ACLSHMEM_SYNC_TIMEOUT_DEFAULT_US);
    }
    ASSERT_EQ(aclrtFree(output), ACL_SUCCESS);
    test_finalize(stream, rank % test_gnpu_num + test_first_npu);
    alarm(0);
}

void run_normal(sync_timeout_mode_t mode, uint64_t timeout_us = ACLSHMEM_SYNC_TIMEOUT_DEFAULT_US)
{
    test_mutil_task(
        [mode, timeout_us](int rank, int ranks, uint64_t bytes) { test_normal(rank, ranks, bytes, mode, timeout_us); },
        kLocalBytes, test_gnpu_num);
}

// A failed device context is deliberately confined to a disposable child.
// Do not finalize or reuse its stream after the expected trap.
void fault_worker(int rank, sync_timeout_mode_t mode, sync_timeout_fault_t fault, uint64_t timeout_us, int ready_fd)
{
    alarm(kProcessTimeoutSeconds - 5);
    aclrtStream stream = nullptr;
    test_init(rank, 2, kLocalBytes, &stream, timeout_us);
    if (::testing::Test::HasFailure() || stream == nullptr) {
        std::fflush(nullptr);
        _exit(2);
    }
    uint8_t* output = nullptr;
    if (aclrtMalloc(reinterpret_cast<void**>(&output), kResultBytes, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS) {
        _exit(3);
    }
    // Verify the same kernel and communication path before injecting the fault.
    sync_timeout_do(2, stream, util_get_ffts_config(), mode, sync_timeout_fault_t::NONE, 1, output);
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS || aclshmemi_control_barrier_all() != ACLSHMEM_SUCCESS) {
        std::fflush(nullptr);
        _exit(8);
    }
    const auto start = std::chrono::steady_clock::now();
    sync_timeout_do(2, stream, util_get_ffts_config(), mode, fault, 1, output);
    const auto status = aclrtSynchronizeStream(stream);
    const auto elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    if (fault == sync_timeout_fault_t::MISSING_PE && rank == 1) {
        if (status != ACL_SUCCESS) {
            _exit(4);
        }
        sync_timeout_test::park_fault_peer(ready_fd);
    }
    // Device printf delivery after trap is runtime-dependent. Check observable
    // failure and timing instead; captured logs remain available on assertion failure.
    if (elapsed_us < static_cast<int64_t>(timeout_us)) {
        std::fprintf(
            stderr, "Fault returned too early: status=%d elapsed_us=%lld timeout_us=%llu\n", status,
            static_cast<long long>(elapsed_us), static_cast<unsigned long long>(timeout_us));
        std::fflush(nullptr);
        _exit(9);
    }
    std::fflush(nullptr);
    _exit(status != ACL_SUCCESS ? 0 : 5);
}

void run_fault(sync_timeout_mode_t mode, sync_timeout_fault_t fault, uint64_t timeout_us = SYNC_TIMEOUT_TEST_US)
{
    if (test_first_rank != 0 || test_global_ranks != 2 || test_gnpu_num != 2) {
        GTEST_SKIP() << "fault isolation requires exactly two local PEs";
    }
    const bool missing_peer = fault == sync_timeout_fault_t::MISSING_PE;
    std::array<sync_timeout_test::fault_child_t, 2> children;
    bool released_peer = false;
    ASSERT_NO_FATAL_FAILURE(sync_timeout_test::run_fault_children(
        children, missing_peer, released_peer,
        [&](int rank, int ready_fd) { fault_worker(rank, mode, fault, timeout_us, ready_fd); }));
    sync_timeout_test::expect_fault_children(children, missing_peer, released_peer);
}
} // namespace

void test_configuration(int rank, int, uint64_t bytes)
{
    alarm(90);
    const int device = rank % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    // Bind the single-PE bootstrap locally using the test runner's allocated port.
    const char* port = std::strrchr(test_global_ipport, ':');
    ASSERT_NE(port, nullptr);
    const std::string endpoint = std::string("tcp://127.0.0.1") + port;
    // Fail after runtime configuration resolution: no UID means bootstrap must reject this attempt.
    aclshmemx_init_attr_t failed{};
    test_set_attr(0, 1, bytes, endpoint.c_str(), &failed);
    failed.comm_args = nullptr;
    failed.timeout_config.sync_timeout_us = 125000;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &failed), ACLSHMEM_INVALID_PARAM);
    // New-layout validation must reject malformed sizes and both ends of all reserved arrays.
    for (int invalid = 0; invalid < 8; ++invalid) {
        aclshmemx_init_attr_t attr{};
        test_set_attr(0, 1, bytes, endpoint.c_str(), &attr);
        if (invalid < 2) {
            attr.timeout_config.struct_size = invalid == 0 ? 0 : sizeof(aclshmem_timeout_config_t) + 4;
        } else if (invalid < 4) {
            attr.timeout_config.reserved[invalid == 2 ? 0 : 13] = 1;
        } else if (invalid < 6) {
            attr.runtime_config.reserved[invalid == 4 ? 0 : (std::size(attr.runtime_config.reserved) - 1)] = 1;
        } else {
            attr.reserved[invalid == 6 ? 0 : 32] = UINT64_MAX;
        }
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_INVALID_PARAM);
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
    }
    // Check conversion boundaries and the unspecified/default value without waiting for a timeout.
    for (uint32_t value : {uint32_t{0}, uint32_t{1}, uint32_t{ACLSHMEM_SYNC_TIMEOUT_MAX_US}}) {
        aclshmemx_init_attr_t attr{};
        test_set_attr(0, 1, bytes, endpoint.c_str(), &attr);
        attr.timeout_config.sync_timeout_us = value;
        if (value == 1) {
            attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_SDMA;
            attr.runtime_config.sdma_qp_num = 2;
        }
        ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
        expect_device_timeout(value == 0 ? ACLSHMEM_SYNC_TIMEOUT_DEFAULT_US : value);
        if (value == 1) {
            uint32_t count = 0;
            ASSERT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &count), ACLSHMEM_SUCCESS);
            EXPECT_EQ(count, 2U);
        }
        ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    }
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
    alarm(0);
}

TEST(TEST_SYNC_TIMEOUT, ConfigurationValidation) { test_mutil_task(test_configuration, kLocalBytes, 1); }

// Put the exact old caller buffer against an inaccessible page. Reading the new tail
// would fault, even if its contents happened to look like a valid default configuration.
void test_legacy_configuration(int rank, int, uint64_t bytes)
{
    alarm(90);
    const int device = rank % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    // Bind the single-PE bootstrap locally using the test runner's allocated port.
    const char* port = std::strrchr(test_global_ipport, ':');
    ASSERT_NE(port, nullptr);
    const std::string endpoint = std::string("tcp://127.0.0.1") + port;
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    void* mapping = mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(mapping, MAP_FAILED);
    ASSERT_EQ(mprotect(static_cast<char*>(mapping) + page, page, PROT_NONE), 0);
    for (size_t size : {size_t{120}, size_t{184}}) {
        aclshmemx_init_attr_t attr{};
        test_set_attr(0, 1, bytes, endpoint.c_str(), &attr);
        attr.option_attr.version = size == 120 ? (1 << 16) + 120 : (2 << 16) + 184;
        if (size == 184) {
            attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_SDMA;
            attr.runtime_config.sdma_qp_num = 2;
        }
        attr.timeout_config.struct_size = 0; // These layouts have no timeout_config.
        auto* old = reinterpret_cast<aclshmemx_init_attr_t*>(static_cast<char*>(mapping) + page - size);
        std::memcpy(old, &attr, size);
        ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, old), ACLSHMEM_SUCCESS);
        expect_device_timeout(ACLSHMEM_SYNC_TIMEOUT_DEFAULT_US);
        if (size == 184) {
            uint32_t count = 0;
            ASSERT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &count), ACLSHMEM_SUCCESS);
            EXPECT_EQ(count, 2U);
        }
        ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
        if (size == 184) {
            attr.runtime_config.reserved[std::size(attr.runtime_config.reserved) - 1] = 1;
            std::memcpy(old, &attr, size);
            EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, old), ACLSHMEM_INVALID_PARAM);
            EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
        }
    }
    EXPECT_EQ(munmap(mapping, page * 2), 0);
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
    alarm(0);
}

TEST(TEST_SYNC_TIMEOUT, LegacyConfigurationLayouts) { test_mutil_task(test_legacy_configuration, kLocalBytes, 1); }

void test_configuration_inheritance(int rank, int, uint64_t bytes)
{
    alarm(90);
    const int device = rank % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    std::array<aclshmemx_init_attr_t, 5> attributes{};
    auto init = [&](uint64_t instance, uint64_t timeout) {
        auto& attr = attributes[instance];
        attr = aclshmemx_init_attr_t{};
        test_set_attr(0, 1, bytes, "tcp://127.0.0.1:0", &attr);
        attr.instance_id = instance;
        attr.comm_args = nullptr;
        attr.timeout_config.sync_timeout_us = timeout;
        return aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);
    };
    ASSERT_EQ(init(1, 250000), ACLSHMEM_SUCCESS);
    expect_device_timeout(250000, 1);
    ASSERT_EQ(init(2, 0), ACLSHMEM_SUCCESS);
    expect_device_timeout(250000, 2);
    EXPECT_EQ(init(3, 100000), ACLSHMEM_NOT_SUPPORTED);
    ASSERT_EQ(init(3, 250000), ACLSHMEM_SUCCESS);
    expect_device_timeout(250000, 3);
    ASSERT_EQ(aclshmemx_finalize(1), ACLSHMEM_SUCCESS);
    EXPECT_EQ(init(4, 100000), ACLSHMEM_NOT_SUPPORTED);
    ASSERT_EQ(aclshmemx_finalize(3), ACLSHMEM_SUCCESS);
    ASSERT_EQ(aclshmemx_finalize(2), ACLSHMEM_SUCCESS);
    ASSERT_EQ(init(1, 0), ACLSHMEM_SUCCESS);
    expect_device_timeout(ACLSHMEM_SYNC_TIMEOUT_DEFAULT_US, 1);
    ASSERT_EQ(aclshmemx_finalize(1), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
    alarm(0);
}

TEST(TEST_SYNC_TIMEOUT, ConfigurationInheritanceAndConflict)
{
    ScopedEnv ports("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());
    test_mutil_task(test_configuration_inheritance, kLocalBytes, 1);
}
TEST(TEST_SYNC_TIMEOUT, ConfiguredThresholdAndReset) { run_normal(sync_timeout_mode_t::SIGNAL, 250000); }
TEST(TEST_SYNC_TIMEOUT, V3Normal) { run_normal(sync_timeout_mode_t::V3); }
TEST(TEST_SYNC_TIMEOUT, V4Normal) { run_normal(sync_timeout_mode_t::V4); }
TEST(TEST_SYNC_TIMEOUT, PublicVecNormal) { run_normal(sync_timeout_mode_t::VEC); }
TEST(TEST_SYNC_TIMEOUT, SoftwareLocalNormal) { run_normal(sync_timeout_mode_t::SOFT); }
TEST(TEST_SYNC_TIMEOUT, SignalCurrentNextAndWraparound) { run_normal(sync_timeout_mode_t::SIGNAL); }
TEST(TEST_SYNC_TIMEOUT, V3MissingPe) { run_fault(sync_timeout_mode_t::V3, sync_timeout_fault_t::MISSING_PE); }
TEST(TEST_SYNC_TIMEOUT, V4MissingPe) { run_fault(sync_timeout_mode_t::V4, sync_timeout_fault_t::MISSING_PE, 250000); }
TEST(TEST_SYNC_TIMEOUT, SoftwareLocalMissingCore)
{
    run_fault(sync_timeout_mode_t::SOFT, sync_timeout_fault_t::MISSING_CORE);
}

TEST(TEST_SYNC_TIMEOUT, V3TimeoutEnabledNormal) { run_normal(sync_timeout_mode_t::V3, 5000000); }
TEST(TEST_SYNC_TIMEOUT, V4TimeoutEnabledNormal) { run_normal(sync_timeout_mode_t::V4, 5000000); }
TEST(TEST_SYNC_TIMEOUT, PublicVecTimeoutEnabledNormal) { run_normal(sync_timeout_mode_t::VEC, 5000000); }
TEST(TEST_SYNC_TIMEOUT, SoftwareLocalTimeoutEnabledNormal) { run_normal(sync_timeout_mode_t::SOFT, 5000000); }
