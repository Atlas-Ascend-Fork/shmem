/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifdef ACLSHMEMI_PCIE_HOST_HEAP_ENABLED

// Keep this first so the test build checks the header's include dependencies.
#include "init/backends/shmemi_pcie_host_heap.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <string>
#include <gtest/gtest.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include "unittest/pcie_host_heap_kernel.h"
#include "shmem.h"
#include "shmemi_host_common.h"
#include "init/backends/shmemi_init_backend.h"
#include "init/shmemi_init.h"
#include "mem/shmemi_mgr.h"
#include "unittest_main_test.h"

namespace {
constexpr size_t PAGE_BYTES = 4096;
constexpr size_t BUFFER_BYTES = 6 * PAGE_BYTES;
constexpr size_t OFFSET = PAGE_BYTES - 32;
constexpr uint8_t GUARD = 0xcd;
constexpr std::array<uint32_t, 9> LENGTHS{1, 31, 32, 33, 656, 16383, 16384, 16385, 20481};
static_assert(OFFSET + LENGTHS.back() < BUFFER_BYTES);

uint8_t pattern(int rank, bool put) { return static_cast<uint8_t>((rank % 63) + (put ? 0x80 : 0x20)); }

void expect_buffer(const uint8_t* data, uint32_t bytes, uint8_t value)
{
    EXPECT_TRUE(std::all_of(data, data + OFFSET, [](uint8_t byte) { return byte == GUARD; }));
    EXPECT_TRUE(std::all_of(data + OFFSET, data + OFFSET + bytes, [value](uint8_t byte) { return byte == value; }));
    EXPECT_TRUE(std::all_of(data + OFFSET + bytes, data + BUFFER_BYTES, [](uint8_t byte) { return byte == GUARD; }));
}

void test_pcie_host_heap(int rank, int ranks, uint64_t heap_bytes)
{
    const int device = rank % test_gnpu_num + test_first_npu;
    aclrtStream stream = nullptr;
    test_init(rank, ranks, heap_bytes, &stream);
    ASSERT_NE(stream, nullptr);
    ASSERT_NE(init_manager, nullptr);
    uint32_t access = ACLSHMEM_MEM_ACCESS_NONE;
    EXPECT_EQ(aclshmemx_get_host_heap_access(nullptr), ACLSHMEM_INVALID_PARAM);
    EXPECT_EQ(aclshmemx_get_host_heap_access(&access), ACLSHMEM_SUCCESS);
    if (!init_manager->uses_pcie_host_heap()) {
        const uint32_t expected = init_manager->supports_host_heap() ?
                                      ACLSHMEM_MEM_ACCESS_HOST | ACLSHMEM_MEM_ACCESS_DEVICE :
                                      ACLSHMEM_MEM_ACCESS_NONE;
        EXPECT_EQ(access, expected);
        test_finalize(stream, device);
        GTEST_SKIP() << "The PE group did not select the PCIe HOST_SIDE backend";
    }
    EXPECT_EQ(access, ACLSHMEM_MEM_ACCESS_DEVICE);
    EXPECT_EQ(aclshmemx_get_heap_base(HOST_SIDE), nullptr);
    EXPECT_EQ(aclshmemx_align(2 * PAGE_BYTES, BUFFER_BYTES, HOST_SIDE), nullptr);
    EXPECT_EQ(aclshmemx_get_heap_base(HOST_SIDE), nullptr);
    EXPECT_EQ(aclshmemx_calloc(0, BUFFER_BYTES, HOST_SIDE), nullptr);
    EXPECT_EQ(aclshmemx_calloc(SIZE_MAX, 2, HOST_SIDE), nullptr);
    EXPECT_EQ(aclshmemx_get_heap_base(HOST_SIDE), nullptr);
#ifdef DEBUG_MODE
    if (ranks > 1) {
        EXPECT_EQ(aclshmemx_malloc(rank == 0 ? 16 : 32, HOST_SIDE), nullptr);
        EXPECT_EQ(aclshmemx_calloc(rank == 0 ? 1 : 2, BUFFER_BYTES, HOST_SIDE), nullptr);
        EXPECT_EQ(aclshmemx_align(rank == 0 ? 64 : 128, BUFFER_BYTES, HOST_SIDE), nullptr);
        EXPECT_EQ(aclshmemx_calloc(rank == 0 ? 0 : 1, BUFFER_BYTES, HOST_SIDE), nullptr);
        EXPECT_EQ(aclshmemx_calloc(rank == 0 ? SIZE_MAX : 1, 2, HOST_SIDE), nullptr);
        EXPECT_EQ(aclshmemx_get_heap_base(HOST_SIDE), nullptr);
        EXPECT_EQ(aclshmemx_align(rank == 0 ? 2 * PAGE_BYTES : PAGE_BYTES, BUFFER_BYTES, HOST_SIDE), nullptr);
        EXPECT_EQ(aclshmemx_get_heap_base(HOST_SIDE), nullptr);
    }
#endif

    auto* host = static_cast<uint8_t*>(aclshmemx_align(PAGE_BYTES, BUFFER_BYTES, HOST_SIDE));
    ASSERT_NE(host, nullptr);
    access = ACLSHMEM_MEM_ACCESS_NONE;
    EXPECT_EQ(aclshmemx_get_host_heap_access(&access), ACLSHMEM_SUCCESS);
    EXPECT_EQ(access, ACLSHMEM_MEM_ACCESS_DEVICE);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(host) % PAGE_BYTES, 0U);
    auto* cpu = static_cast<uint8_t*>(init_manager->host_heap_cpu_address(host, BUFFER_BYTES));
    ASSERT_EQ(
        init_manager->host_heap_status(cpu != nullptr ? ACLSHMEM_SUCCESS : ACLSHMEM_INNER_ERROR), ACLSHMEM_SUCCESS);
    EXPECT_NE(static_cast<void*>(cpu), static_cast<void*>(host));
    EXPECT_EQ(aclshmem_ptr(host, rank), host);
    for (int peer = 0; peer < ranks; ++peer) {
        if (g_state.p2p_host_heap_base[peer] == nullptr) {
            EXPECT_EQ(aclshmem_ptr(host + OFFSET, peer), nullptr);
        }
    }
    const auto heap_base = reinterpret_cast<uintptr_t>(g_state.host_heap_base);
    const auto* heap_end = reinterpret_cast<const void*>(heap_base + g_state.heap_size);
    auto* cpu_base = static_cast<uint8_t*>(init_manager->host_heap_cpu_address(g_state.host_heap_base, 1));
    ASSERT_EQ(
        init_manager->host_heap_status(cpu_base != nullptr ? ACLSHMEM_SUCCESS : ACLSHMEM_INNER_ERROR),
        ACLSHMEM_SUCCESS);
    EXPECT_EQ(init_manager->host_heap_cpu_address(heap_end, 0), cpu_base + g_state.heap_size);
    EXPECT_EQ(init_manager->host_heap_cpu_address(heap_end, 1), nullptr);
    EXPECT_EQ(init_manager->host_heap_cpu_address(reinterpret_cast<void*>(heap_base - 1), 1), nullptr);

    uint8_t* hbm = nullptr;
    uint64_t* translated = nullptr;
    const auto hbm_status = aclrtMalloc(reinterpret_cast<void**>(&hbm), BUFFER_BYTES, ACL_MEM_MALLOC_HUGE_FIRST);
    const auto ptr_status =
        aclrtMalloc(reinterpret_cast<void**>(&translated), sizeof(*translated), ACL_MEM_MALLOC_HUGE_FIRST);
    ASSERT_EQ(
        init_manager->host_heap_status(
            hbm_status == ACL_SUCCESS && ptr_status == ACL_SUCCESS ? ACLSHMEM_SUCCESS : ACLSHMEM_MALLOC_FAILED),
        ACLSHMEM_SUCCESS);
    std::array<uint8_t, BUFFER_BYTES> observed{};
    for (auto bytes : LENGTHS) {
        for (int distance = 0; distance < ranks; ++distance) {
            const int peer = (rank + distance) % ranks;
            const int sender = (rank + ranks - distance) % ranks;
            const bool local_peer = g_state.p2p_host_heap_base[peer] != nullptr;
            const bool local_sender = g_state.p2p_host_heap_base[sender] != nullptr;
            std::memset(cpu, GUARD, BUFFER_BYTES);
            std::memset(cpu + OFFSET, pattern(rank, false), bytes);
            EXPECT_EQ(aclrtMemset(hbm, BUFFER_BYTES, GUARD, BUFFER_BYTES), ACL_SUCCESS);
            ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
            if (local_peer) {
                pcie_host_heap_transfer(stream, host + OFFSET, hbm + OFFSET, translated, bytes, peer, false);
                EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
                EXPECT_EQ(
                    aclrtMemcpy(observed.data(), observed.size(), hbm, BUFFER_BYTES, ACL_MEMCPY_DEVICE_TO_HOST),
                    ACL_SUCCESS);
                expect_buffer(observed.data(), bytes, pattern(peer, false));
                uint64_t address = 0;
                EXPECT_EQ(
                    aclrtMemcpy(&address, sizeof(address), translated, sizeof(address), ACL_MEMCPY_DEVICE_TO_HOST),
                    ACL_SUCCESS);
                EXPECT_EQ(address, reinterpret_cast<uint64_t>(aclshmem_ptr(host + OFFSET, peer)));
            }
            ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
            expect_buffer(cpu, bytes, pattern(rank, false));

            std::memset(cpu, GUARD, BUFFER_BYTES);
            observed.fill(GUARD);
            std::fill_n(observed.data() + OFFSET, bytes, pattern(rank, true));
            EXPECT_EQ(
                aclrtMemcpy(hbm, BUFFER_BYTES, observed.data(), observed.size(), ACL_MEMCPY_HOST_TO_DEVICE),
                ACL_SUCCESS);
            ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
            if (local_peer) {
                pcie_host_heap_transfer(stream, host + OFFSET, hbm + OFFSET, translated, bytes, peer, true);
                EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
                EXPECT_EQ(
                    aclrtMemcpy(observed.data(), observed.size(), hbm, BUFFER_BYTES, ACL_MEMCPY_DEVICE_TO_HOST),
                    ACL_SUCCESS);
                expect_buffer(observed.data(), bytes, pattern(rank, true));
            }
            ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
            expect_buffer(cpu, bytes, local_sender ? pattern(sender, true) : GUARD);
            ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
        }
    }

    aclshmemx_free(host, HOST_SIDE);
    auto* dirty = aclshmemx_malloc(BUFFER_BYTES, HOST_SIDE);
    ASSERT_NE(dirty, nullptr);
    auto* dirty_cpu = init_manager->host_heap_cpu_address(dirty, BUFFER_BYTES);
    ASSERT_EQ(
        init_manager->host_heap_status(dirty_cpu != nullptr ? ACLSHMEM_SUCCESS : ACLSHMEM_INNER_ERROR),
        ACLSHMEM_SUCCESS);
    std::memset(dirty_cpu, GUARD, BUFFER_BYTES);
    aclshmemx_free(dirty, HOST_SIDE);
    auto* zeroed = aclshmemx_calloc(BUFFER_BYTES, 1, HOST_SIDE);
    ASSERT_NE(zeroed, nullptr);
    EXPECT_EQ(zeroed, dirty);
    auto* zeroed_cpu = static_cast<uint8_t*>(init_manager->host_heap_cpu_address(zeroed, BUFFER_BYTES));
    EXPECT_EQ(zeroed_cpu, dirty_cpu);
    EXPECT_TRUE(zeroed_cpu != nullptr && std::all_of(zeroed_cpu, zeroed_cpu + BUFFER_BYTES, [](uint8_t byte) {
                    return byte == 0;
                }));
    // Read the CPU-cleared bytes from each same-host peer through AIV MTE.
    ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
    for (int peer = 0; peer < ranks; ++peer) {
        if (g_state.p2p_host_heap_base[peer] != nullptr) {
            EXPECT_EQ(aclrtMemset(hbm, BUFFER_BYTES, GUARD, BUFFER_BYTES), ACL_SUCCESS);
            pcie_host_heap_transfer(
                stream, static_cast<uint8_t*>(zeroed) + OFFSET, hbm + OFFSET, translated, LENGTHS.back(), peer, false);
            EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
            EXPECT_EQ(
                aclrtMemcpy(observed.data(), observed.size(), hbm, BUFFER_BYTES, ACL_MEMCPY_DEVICE_TO_HOST),
                ACL_SUCCESS);
            expect_buffer(observed.data(), LENGTHS.back(), 0);
        }
    }
    EXPECT_EQ(aclrtFree(translated), ACL_SUCCESS);
    EXPECT_EQ(aclrtFree(hbm), ACL_SUCCESS);
    aclshmemx_free(zeroed, HOST_SIDE);

    // Exhaust just one local allocator before a valid symmetric allocation.
    auto* local_block = rank == 0 ? aclshmemi_host_memory_manager->allocate(g_state.heap_size) : nullptr;
    const auto local_status = rank != 0 || local_block != nullptr ? ACLSHMEM_SUCCESS : ACLSHMEM_MALLOC_FAILED;
    ASSERT_EQ(init_manager->host_heap_status(local_status), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_malloc(BUFFER_BYTES, HOST_SIDE), nullptr);
    if (local_block != nullptr) {
        EXPECT_EQ(aclshmemi_host_memory_manager->release(local_block), ACLSHMEM_SUCCESS);
    }
    auto* recovered = aclshmemx_malloc(BUFFER_BYTES, HOST_SIDE);
    const auto recovery_status = recovered != nullptr ? ACLSHMEM_SUCCESS : ACLSHMEM_MALLOC_FAILED;
    ASSERT_EQ(init_manager->host_heap_status(recovery_status), ACLSHMEM_SUCCESS);
    EXPECT_EQ(recovered, dirty);
    aclshmemx_free(nullptr, HOST_SIDE);
#ifdef DEBUG_MODE
    if (ranks > 1) {
        uint64_t size = 0;
        aclshmemx_free(rank == 0 ? nullptr : recovered, HOST_SIDE);
        EXPECT_TRUE(aclshmemi_host_memory_manager->allocated_size(recovered, size));
        aclshmemx_free(rank == 0 ? static_cast<uint8_t*>(recovered) + 1 : recovered, HOST_SIDE);
        EXPECT_TRUE(aclshmemi_host_memory_manager->allocated_size(recovered, size));
    }
#endif
    aclshmemx_free(recovered, HOST_SIDE);

    test_finalize(stream, device);
}

TEST(HostSidePcie, ReleaseRequiresPublicationRevocation)
{
    pcie_host_heap_t pool;
    aclshmem_device_host_state_t host{};
    aclshmem_device_host_state_t device{};
    int host_heap_marker = 0;
    int hbm_marker = 0;
    void* host_table[] = {&host_heap_marker};
    host.host_heap_base = device.host_heap_base = &host_heap_marker;
    host.p2p_host_heap_base = device.p2p_host_heap_base = host_table;
    host.rdma_host_heap_base = device.rdma_host_heap_base = host_table;
    host.sdma_host_heap_base = device.sdma_host_heap_base = host_table;
    host.heap_base = device.heap_base = &hbm_marker;

    // A failed publication can leave a device reference even after local detach.
    pool.may_be_published = true;
    pool.detach(host, device);
    for (const auto* state : {&host, &device}) {
        EXPECT_EQ(state->host_heap_base, nullptr);
        EXPECT_EQ(state->p2p_host_heap_base, nullptr);
        EXPECT_EQ(state->rdma_host_heap_base, nullptr);
        EXPECT_EQ(state->sdma_host_heap_base, nullptr);
        EXPECT_EQ(state->heap_base, &hbm_marker);
    }
    EXPECT_EQ(pool.release(), ACLSHMEM_SMEM_ERROR);
    pool.may_be_published = false;
    EXPECT_EQ(pool.release(), ACLSHMEM_SUCCESS);
}

TEST(HostSidePcie, SharedPoolBulkMte) { test_mutil_task(test_pcie_host_heap, 64 * 1024 * 1024, test_gnpu_num); }

TEST(HostSidePcie, SharedObjectExchangeFailureRollsBack)
{
    pcie_host_heap_t pool;
    pool.local_pes = 1;
    pool.stride = pool.bytes = PAGE_BYTES;
    aclshmem_device_host_state_t host{};
    aclshmem_device_host_state_t device{};
    host.npes = 1;
    aclshmemi_bootstrap_handle_t boot{};
    std::string object_name;
    boot.bootstrap_state = &object_name;
    boot.npes = host.npes;
    boot.allgather = [](const void* send, void* recv, int bytes, aclshmemi_bootstrap_handle_t* handle) -> int {
        if (bytes == static_cast<int>(sizeof(int32_t))) {
            std::memcpy(recv, send, bytes);
            return ACLSHMEM_SUCCESS;
        }
        const auto* name = static_cast<const char*>(send);
        *static_cast<std::string*>(handle->bootstrap_state) = name;
        const int fd = shm_open(name, O_RDWR, 0);
        EXPECT_GE(fd, 0);
        if (fd >= 0) {
            close(fd);
        }
        return ACLSHMEM_INNER_ERROR;
    };
    EXPECT_EQ(pool.setup(host, device, &boot), ACLSHMEM_INNER_ERROR);
    EXPECT_TRUE(pool.allocation_disabled);
    EXPECT_EQ(host.host_heap_base, nullptr);
    EXPECT_EQ(host.p2p_host_heap_base, nullptr);
    EXPECT_EQ(device.p2p_host_heap_base, nullptr);
    EXPECT_EQ(pool.release(), ACLSHMEM_SUCCESS);
    ASSERT_FALSE(object_name.empty());
    const int fd = shm_open(object_name.c_str(), O_RDWR, 0);
    const int open_error = errno;
    EXPECT_EQ(fd, -1);
    EXPECT_EQ(open_error, ENOENT);
    if (fd >= 0) {
        close(fd);
    }
}
} // namespace
#endif
