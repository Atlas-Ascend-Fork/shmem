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

#include <arpa/inet.h>
#include <acl/acl.h>
#include <cstdint>
#include <dlfcn.h>
#include <string>

#include "shmemi_host_common.h"
#include "shmemi_host_def.h"
#include "init/shmemi_init.h"
#include "unittest_main_test.h"
#include "unittest/recovery_test_hooks.h"
#include "init/shmemi_user_buffer_heap.h"
#include "store_factory.h"
#include "store_utils.h"

namespace {
constexpr int kInjectedSdmaFreeError = ACLSHMEM_DL_FUNC_FAILED;
thread_local bool fail_sdma_workspace_free = false;
thread_local bool fail_init_state_copy = false;
thread_local bool fail_rollback_team_free = false;
#ifdef USE_ACLRT_MEM_FABRIC_HANDLE
thread_local void* fail_unmap_at = nullptr;
thread_local void* fail_address_release_at = nullptr;
#endif
} // namespace

extern "C" aclError aclrtFree(void* ptr)
{
    static const auto free_device = reinterpret_cast<decltype(&aclrtFree)>(dlsym(RTLD_NEXT, "aclrtFree"));
    if (fail_sdma_workspace_free && ptr != nullptr && reinterpret_cast<uintptr_t>(ptr) == g_state.sdma_workspace_addr) {
        fail_sdma_workspace_free = false;
        return kInjectedSdmaFreeError;
    }
    if (fail_rollback_team_free && ptr != nullptr && ptr == g_state.team_pools[ACLSHMEM_TEAM_WORLD]) {
        fail_rollback_team_free = false;
        return ACLSHMEM_DL_FUNC_FAILED;
    }
    return free_device ? free_device(ptr) : ACL_ERROR_INTERNAL_ERROR;
}

bool aclshmemi_fail_init_state_copy_for_test(const void* src)
{
    if (!fail_init_state_copy || !g_state.is_aclshmem_initialized || src != g_state.p2p_device_heap_base) {
        return false;
    }
    fail_init_state_copy = false;
    return true;
}

#ifdef USE_ACLRT_MEM_FABRIC_HANDLE
extern "C" aclError aclrtUnmapMem(void* ptr)
{
    static const auto unmap = reinterpret_cast<decltype(&aclrtUnmapMem)>(dlsym(RTLD_NEXT, "aclrtUnmapMem"));
    if (ptr != nullptr && ptr == fail_unmap_at) {
        fail_unmap_at = nullptr;
        return ACL_ERROR_INVALID_PARAM;
    }
    return unmap ? unmap(ptr) : ACL_ERROR_INTERNAL_ERROR;
}

extern "C" aclError aclrtReleaseMemAddress(void* ptr)
{
    static const auto release =
        reinterpret_cast<decltype(&aclrtReleaseMemAddress)>(dlsym(RTLD_NEXT, "aclrtReleaseMemAddress"));
    if (ptr != nullptr && ptr == fail_address_release_at) {
        fail_address_release_at = nullptr;
        return ACL_ERROR_INVALID_PARAM;
    }
    return release ? release(ptr) : ACL_ERROR_INTERNAL_ERROR;
}
#endif

// UID mode embeds magic in the UID struct via aclshmemx_get_uniqueid.

// UID mode: init/finalize loop using ACLSHMEMX_INIT_WITH_UNIQUEID.
// The test_mutil_task_uid_loop helper regenerates the UID via
// aclshmemx_get_uniqueid() on rank 0 each iteration and distributes
// it through pipes.  magic is embedded in the UID struct and
// distributed together with the struct via pipes.
static void loop_init_finalize_uid(int rank_id, int n_ranks, uint64_t local_mem_size, aclshmemx_uniqueid_t& uid)
{
    aclshmemx_init_attr_t attr;
    int ret = aclshmemx_set_attr_uniqueid_args(rank_id, n_ranks, static_cast<int64_t>(local_mem_size), &uid, &attr);
    EXPECT_EQ(ret, ACLSHMEM_SUCCESS);
    ret = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
    EXPECT_EQ(ret, ACLSHMEM_SUCCESS);

    aclshmem_barrier_all();
    EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
}

// UID init/finalize first, then default init on the same port.
// This verifies that the port is properly released after UID finalize
// so a subsequent default-mode init can reuse the same port.
static void uid_then_default_same_port(int rank_id, int n_ranks, uint64_t local_mem_size, aclshmemx_uniqueid_t& uid)
{
    // Step 1: UID init/finalize
    {
        aclshmemx_init_attr_t attr;
        int ret = aclshmemx_set_attr_uniqueid_args(rank_id, n_ranks, static_cast<int64_t>(local_mem_size), &uid, &attr);
        EXPECT_EQ(ret, ACLSHMEM_SUCCESS);
        ret = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
        EXPECT_EQ(ret, ACLSHMEM_SUCCESS);
        aclshmem_barrier_all();
        EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    }

    // Step 2: Extract ip:port from the UID struct
    auto* uid_state = reinterpret_cast<aclshmemi_bootstrap_uid_state_t*>(&uid);
    std::string ipport;
    if (uid_state->addr.type == ADDR_IPv6) {
        char ip_str[INET6_ADDRSTRLEN] = {0};
        inet_ntop(AF_INET6, &uid_state->addr.addr.addr6.sin6_addr, ip_str, sizeof(ip_str));
        uint16_t port = ntohs(uid_state->addr.addr.addr6.sin6_port);
        ipport = "tcp6://[" + std::string(ip_str) + "]:" + std::to_string(port);
    } else {
        char ip_str[INET_ADDRSTRLEN] = {0};
        inet_ntop(AF_INET, &uid_state->addr.addr.addr4.sin_addr, ip_str, sizeof(ip_str));
        uint16_t port = ntohs(uid_state->addr.addr.addr4.sin_port);
        ipport = "tcp://" + std::string(ip_str) + ":" + std::to_string(port);
    }

    SHM_LOG_INFO("uid_then_default_same_port: rank=" << rank_id << " reusing port " << ipport << " after UID finalize");

    // Step 3: Default init on the same port
    {
        aclshmemx_init_attr_t attr;
        int ret = test_set_attr(rank_id, n_ranks, local_mem_size, ipport.c_str(), &attr);
        EXPECT_EQ(ret, ACLSHMEM_SUCCESS);
        ret = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);
        EXPECT_EQ(ret, ACLSHMEM_SUCCESS) << "rank " << rank_id << " failed to default-init on reused port " << ipport;
        aclshmem_barrier_all();
        EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    }
}

TEST(TestFinalizeBarrier, RepeatInitFinalizeNoErrorUid)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 256UL * 1024UL * 1024; // 256MB
    test_mutil_task_uid_loop(loop_init_finalize_uid, local_mem_size, process_count, /*loop_count=*/5);
}

static void check_abort_without_bootstrap_collectives(data_op_engine_type_t engines)
{
    test_mutil_task_uid_loop(
        [engines](int rank, int ranks, uint64_t bytes, aclshmemx_uniqueid_t& uid) {
            aclshmemx_init_attr_t attr{};
            ASSERT_EQ(aclshmemx_set_attr_uniqueid_args(rank, ranks, bytes, &uid, &attr), ACLSHMEM_SUCCESS);
            attr.option_attr.data_op_engine_type = engines;
            ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr), ACLSHMEM_SUCCESS);

            g_boot_handle.barrier = [](aclshmemi_bootstrap_handle_t*) -> int {
                ADD_FAILURE() << "abort called the bootstrap barrier";
                return ACLSHMEM_BOOTSTRAP_ERROR;
            };
            g_boot_handle.allgather = [](const void*, void*, int, aclshmemi_bootstrap_handle_t*) -> int {
                ADD_FAILURE() << "abort called bootstrap allgather";
                return ACLSHMEM_BOOTSTRAP_ERROR;
            };
            ASSERT_EQ(aclshmemx_abort(), ACLSHMEM_SUCCESS);
            EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
            EXPECT_EQ(aclshmemx_abort(), ACLSHMEM_NOT_INITED);
        },
        256UL * 1024UL * 1024UL, test_gnpu_num, 2);
}

TEST(TestFinalizeBarrier, AbortDoesNotUseBootstrapCollectives)
{
    check_abort_without_bootstrap_collectives(ACLSHMEM_DATA_OP_MTE);
}

TEST(TestFinalizeBarrier, AbortSdmaDoesNotUseBootstrapCollectives)
{
    check_abort_without_bootstrap_collectives(
        static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_SDMA));
}

TEST(TestFinalizeBarrier, AbortRetainsSdmaResourcesAfterCloseFailure)
{
    if (test_gnpu_num < 2) {
        GTEST_SKIP() << "SDMA transport requires multiple PEs";
    }
    test_mutil_task_uid_loop(
        [](int rank, int ranks, uint64_t bytes, aclshmemx_uniqueid_t& uid) {
            aclshmemx_init_attr_t attr{};
            ASSERT_EQ(aclshmemx_set_attr_uniqueid_args(rank, ranks, bytes, &uid, &attr), ACLSHMEM_SUCCESS);
            attr.option_attr.data_op_engine_type =
                static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_SDMA);
            ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr), ACLSHMEM_SUCCESS);
            const auto workspace = g_state.sdma_workspace_addr;
            ASSERT_NE(workspace, 0U);

            fail_sdma_workspace_free = true;
            ASSERT_EQ(aclshmemx_abort(), kInjectedSdmaFreeError);
            EXPECT_FALSE(fail_sdma_workspace_free);
            EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_SHM_CREATED);
            EXPECT_EQ(g_state.sdma_workspace_addr, workspace);
            EXPECT_NE(g_state_host.notify_arr[0], nullptr);
            EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_NOT_SUPPORTED);
            ASSERT_EQ(aclshmemx_abort(), ACLSHMEM_SUCCESS);
            EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
            EXPECT_EQ(g_state.sdma_workspace_addr, 0U);
            EXPECT_EQ(g_state_host.notify_arr[0], nullptr);
        },
        256UL * 1024UL * 1024UL, test_gnpu_num, 2);
}

TEST(TestFinalizeBarrier, CollectiveStatusGatePropagatesFailureAcrossRanks)
{
    if (test_gnpu_num < 2 || test_global_ranks != test_gnpu_num || test_first_rank != 0) {
        GTEST_SKIP() << "Requires multiple PEs on one host";
    }
    test_mutil_task_uid_loop(
        [](int rank, int ranks, uint64_t bytes, aclshmemx_uniqueid_t& uid) {
            aclshmemx_init_attr_t attr{};
            ASSERT_EQ(aclshmemx_set_attr_uniqueid_args(rank, ranks, bytes, &uid, &attr), ACLSHMEM_SUCCESS);
            ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr), ACLSHMEM_SUCCESS);
            const int32_t local_status = rank == 0 ? ACLSHMEM_INNER_ERROR : ACLSHMEM_SUCCESS;
            EXPECT_EQ(aclshmemi_collective_status_gate(local_status, ranks, &g_boot_handle), ACLSHMEM_INNER_ERROR);
            EXPECT_EQ(aclshmemi_collective_status_gate(ACLSHMEM_SUCCESS, ranks, &g_boot_handle), ACLSHMEM_SUCCESS);
            ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
            EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
        },
        256UL * 1024UL * 1024UL, test_gnpu_num, 2);
}

TEST(TestFinalizeBarrier, FinalizeReturnsBackendFailureOnAllRanks)
{
    if (test_gnpu_num < 2 || test_global_ranks != test_gnpu_num || test_first_rank != 0) {
        GTEST_SKIP() << "Requires multiple PEs on one host";
    }
    test_mutil_task_uid_loop(
        [](int rank, int ranks, uint64_t bytes, aclshmemx_uniqueid_t& uid) {
            aclshmemx_init_attr_t attr{};
            ASSERT_EQ(aclshmemx_set_attr_uniqueid_args(rank, ranks, bytes, &uid, &attr), ACLSHMEM_SUCCESS);
            ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr), ACLSHMEM_SUCCESS);
            if (rank == 0) {
                shm::test::recovery_test_hooks().fail_backend_release = true;
            }
            ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_INNER_ERROR);
            EXPECT_FALSE(shm::test::recovery_test_hooks().fail_backend_release);
            EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_SHM_CREATED);
            ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
            EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
        },
        256UL * 1024UL * 1024UL, test_gnpu_num, 2);
}

TEST(TestFinalizeBarrier, InitRollbackRetriesTeamCleanupBeforeHeap)
{
    test_mutil_task_uid_loop(
        [](int rank, int ranks, uint64_t bytes, aclshmemx_uniqueid_t& uid) {
            aclshmemx_init_attr_t attr{};
            ASSERT_EQ(aclshmemx_set_attr_uniqueid_args(rank, ranks, bytes, &uid, &attr), ACLSHMEM_SUCCESS);
            fail_init_state_copy = true;
            fail_rollback_team_free = true;
            ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr), ACLSHMEM_DL_FUNC_FAILED);
            EXPECT_FALSE(fail_init_state_copy);
            EXPECT_FALSE(fail_rollback_team_free);
            EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_SHM_CREATED);
            EXPECT_NE(g_state.team_pools[ACLSHMEM_TEAM_WORLD], nullptr);
            EXPECT_NE(g_state.heap_base, nullptr);
            ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
            EXPECT_EQ(g_state.team_pools[ACLSHMEM_TEAM_WORLD], nullptr);
            EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
        },
        256UL * 1024UL * 1024UL, test_gnpu_num, 2);
}

TEST(TestFinalizeBarrier, AbortRetriesUnmapAndAddressRelease)
{
#ifdef USE_ACLRT_MEM_FABRIC_HANDLE
    if (test_gnpu_num < 2 || test_global_ranks != test_gnpu_num || test_first_rank != 0) {
        GTEST_SKIP() << "Requires multiple PEs on one host";
    }
    test_mutil_task_uid_loop(
        [](int rank, int ranks, uint64_t bytes, aclshmemx_uniqueid_t& uid) {
            aclshmemx_init_attr_t attr{};
            ASSERT_EQ(aclshmemx_set_attr_uniqueid_args(rank, ranks, bytes, &uid, &attr), ACLSHMEM_SUCCESS);
            ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr), ACLSHMEM_SUCCESS);
            const int peer = (rank + 1) % ranks;
            fail_unmap_at = g_state.p2p_device_heap_base[peer];
            fail_address_release_at = g_state.p2p_device_heap_base[0];
            ASSERT_NE(fail_unmap_at, nullptr);
            ASSERT_NE(fail_address_release_at, nullptr);
            ASSERT_EQ(aclshmemx_abort(), ACL_ERROR_INVALID_PARAM);
            EXPECT_EQ(fail_unmap_at, nullptr);
            EXPECT_NE(fail_address_release_at, nullptr);
            EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_SHM_CREATED);
            ASSERT_EQ(aclshmemx_abort(), ACLSHMEM_DL_FUNC_FAILED);
            EXPECT_EQ(fail_address_release_at, nullptr);
            EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_SHM_CREATED);
            ASSERT_EQ(aclshmemx_abort(), ACLSHMEM_SUCCESS);
            EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
        },
        256UL * 1024UL * 1024UL, test_gnpu_num, 2);
#else
    GTEST_SKIP() << "Requires the ACL/Fabric heap backend";
#endif
}

TEST(TestFinalizeBarrier, AbortRdmaDoesNotUseBootstrapCollectives)
{
#if defined(ACLSHMEM_UT_RDMA_ENABLED)
    check_abort_without_bootstrap_collectives(
        static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_ROCE));
#else
    GTEST_SKIP() << "RDMA support is disabled in this build";
#endif
}

TEST(TestFinalizeBarrier, AbortUdmaDoesNotUseBootstrapCollectives)
{
#if defined(ACLSHMEM_UT_ASCEND950)
    check_abort_without_bootstrap_collectives(
        static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_UDMA));
#else
    GTEST_SKIP() << "UDMA requires Ascend950";
#endif
}

TEST(TestFinalizeBarrier, AbortMixedTransportsDoesNotUseBootstrapCollectives)
{
#if defined(ACLSHMEM_UT_ASCEND950) && defined(ACLSHMEM_UT_RDMA_ENABLED)
    check_abort_without_bootstrap_collectives(static_cast<data_op_engine_type_t>(
        ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_ROCE | ACLSHMEM_DATA_OP_SDMA | ACLSHMEM_DATA_OP_UDMA));
#else
    GTEST_SKIP() << "Mixed transports require Ascend950 with RDMA enabled";
#endif
}

// UID init/finalize then default init on the same port.
// Verifies that the port is properly released after UID finalize.
// Uses test_mutil_task_uid_loop (loop_count=1) because the children
// need aclInit/aclrtSetDevice which that helper sets up.
TEST(TestFinalizeBarrier, UidThenDefaultSamePort)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 256UL * 1024UL * 1024; // 256MB
    test_mutil_task_uid_loop(uid_then_default_same_port, local_mem_size, process_count, /*loop_count=*/3);
}

// Verify magic isolation at the config_store level:
//   - Server with magic=A accepts client with magic=A
//   - Server with magic=A rejects client with magic=B
// This test runs in a single process (no fork/mpi) and uses StoreFactory directly.
TEST(ConfigStoreMagicIsolation, WrongMagicRejectedCorrectMagicAccepted)
{
    const char* ip = "127.0.0.1";
    const uint16_t port = 19997;
    constexpr uint16_t magicA = 0xAAAA;
    constexpr uint16_t magicB = 0xBBBB;

    shm::store::StoreFactory::SetTlsInfo(false, nullptr, 0);

    // 1. Create server on port with magicA
    auto srv = shm::store::StoreFactory::CreateStore(
        ip, port, /*isServer=*/true, /*rankId=*/0,
        /*connMaxRetry=*/120000, /*sockFd=*/-1, magicA);
    ASSERT_NE(srv, nullptr) << "server store creation with magicA should succeed";

    // 2. Client with WRONG magic — connMaxRetry=1 so it actually sends the wrong
    //    AccConnReq and lets the server exercise its magic-mismatch rejection path.
    auto badClient = shm::store::StoreFactory::CreateStore(
        ip, port, /*isServer=*/false, /*rankId=*/1,
        /*connMaxRetry=*/1, /*sockFd=*/-1, magicB);
    EXPECT_EQ(badClient, nullptr) << "client with wrong magic (magicB) should be rejected by server with magicA";

    // 3. Client with CORRECT magic — should connect successfully
    auto goodClient = shm::store::StoreFactory::CreateStore(
        ip, port, /*isServer=*/false, /*rankId=*/2,
        /*connMaxRetry=*/1, /*sockFd=*/-1, magicA);
    ASSERT_NE(goodClient, nullptr) << "client with correct magic (magicA) should connect successfully";

    // 4. Verify basic Set/Get operations work over the magic-matched connection
    std::string key = "magic_test_key";
    std::string value = "magic_test_value";
    EXPECT_EQ(goodClient->Set(key, value), 0);

    std::string got;
    EXPECT_EQ(goodClient->Get(key, got, 5000), 0);
    EXPECT_EQ(got, value);

    // 5. Clean up
    shm::store::StoreFactory::DestroyStore();
}
