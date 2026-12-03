/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <gtest/gtest.h>
#include "init/shmemi_init_attr_snapshot.h"
#include "init/shmemi_qp_plan.h"

namespace {
struct PlanBootstrap {
    uint32_t ranks;
    bool sparse;
    bool asymmetric;
    uint32_t first{0};
    uint32_t calls{0};
    size_t largestResponse{0};
    int failAtCall{-1};

    static int Gather(const void* send, void* receive, int size, aclshmemi_bootstrap_handle_t* handle)
    {
        auto& self = *static_cast<PlanBootstrap*>(handle->bootstrap_state);
        const size_t bytes = static_cast<size_t>(size) * self.ranks;
        self.largestResponse = std::max(self.largestResponse, bytes + self.ranks * sizeof(uint32_t));
        if (self.largestResponse > 10UL * 1024 * 1024) {
            return ACLSHMEM_INVALID_VALUE;
        }
        const auto call = self.calls++;
        const bool header = call == 1;
        if (header || size == sizeof(int32_t)) {
            for (uint32_t rank = 0; rank < self.ranks; ++rank) {
                std::memcpy(static_cast<uint8_t*>(receive) + rank * size, send, size);
            }
            if (size == sizeof(int32_t) && static_cast<int>(call) == self.failAtCall) {
                static_cast<int32_t*>(receive)[1] = ACLSHMEM_MALLOC_FAILED;
            }
            return ACLSHMEM_SUCCESS;
        }
        const uint32_t count = size / sizeof(uint64_t);
        auto* output = static_cast<uint8_t*>(receive);
        for (uint32_t sender = 0; sender < self.ranks; ++sender) {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t target = self.first + i;
                uint64_t word = sender == target ? 0 : 0x81;
                if (self.asymmetric && sender == 0 && target == self.ranks - 1) {
                    word = 1;
                }
                for (uint32_t byte = 0; byte < 8; ++byte) {
                    output[static_cast<size_t>(sender) * size + i * 8 + byte] = word >> (8 * byte);
                }
            }
        }
        self.first += count;
        return ACLSHMEM_SUCCESS;
    }
};

TEST(TestSparseQpPlan, BoundsBootstrapResponsesAndChecksCrossChunkSymmetry)
{
    for (uint32_t ranks : {2U, 4U, 1024U, 2048U, 16384U}) {
        for (bool sparse : {false, true}) {
            for (bool asymmetric : {false, true}) {
                if (!sparse && asymmetric) {
                    continue;
                }
                const uint32_t me = ranks - 1;
                shm::transport::UdmaQpConfig udma;
                shm::transport::TransportOptions::RdmaQpConfig rdma;
                rdma.qpNum = 8;
                rdma.qpBitmap.specified = sparse;
                rdma.qpBitmap.peerCount = ranks;
                rdma.qpBitmap.wordsPerPeer = 1;
                rdma.qpBitmap.words.assign(ranks, 0x81);
                rdma.qpBitmap.words[me] = 0;
                PlanBootstrap mock{ranks, sparse, asymmetric};
                aclshmemi_bootstrap_handle_t handle{};
                handle.bootstrap_state = &mock;
                handle.allgather = PlanBootstrap::Gather;
                EXPECT_EQ(
                    shm::ConfirmRuntimeQpPlan(ranks, me, 1, udma, rdma, ACLSHMEM_DATA_OP_ROCE, handle),
                    asymmetric ? ACLSHMEM_INVALID_VALUE : ACLSHMEM_SUCCESS)
                    << "ranks=" << ranks << " sparse=" << sparse;
                EXPECT_LE(mock.largestResponse, 10UL * 1024 * 1024);
                if (!sparse) {
                    EXPECT_EQ(mock.calls, 2U);
                }
            }
        }
    }
}

TEST(TestSparseQpPlan, PeerAllocationFailureStopsBeforePlanExchange)
{
    shm::transport::UdmaQpConfig udma;
    udma.netLayerPolicy.emplace(0, 1);
    shm::transport::TransportOptions::RdmaQpConfig rdma;
    for (int fail_at : {0, 2}) {
        PlanBootstrap mock{2, false, false};
        mock.failAtCall = fail_at;
        aclshmemi_bootstrap_handle_t handle{};
        handle.bootstrap_state = &mock;
        handle.allgather = PlanBootstrap::Gather;
        EXPECT_EQ(
            shm::ConfirmRuntimeQpPlan(2, 0, 1, udma, rdma, ACLSHMEM_DATA_OP_UDMA, handle), ACLSHMEM_MALLOC_FAILED);
        EXPECT_EQ(mock.calls, static_cast<uint32_t>(fail_at + 1));
    }
}

TEST(TestSparseQpPlan, LegacySnapshotDoesNotReadPastCallerObject)
{
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    void* memory = mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(memory, MAP_FAILED);
    auto* prefix = static_cast<uint8_t*>(memory) + page - 120;
    ASSERT_EQ(mprotect(static_cast<uint8_t*>(memory) + page, page, PROT_NONE), 0);
    for (int32_t version : {0, (1 << 16) + 24, (1 << 16) + 120, (1 << 16) + 184}) {
        aclshmemx_init_attr_t source{};
        source.option_attr.version = version;
        source.instance_id = 7;
        std::memcpy(prefix, &source, 120);
        aclshmemx_init_attr_t snapshot{};
        ASSERT_EQ(
            shm::SnapshotInitAttr(*reinterpret_cast<const aclshmemx_init_attr_t*>(prefix), snapshot), ACLSHMEM_SUCCESS);
        EXPECT_EQ(snapshot.instance_id, 7U);
        EXPECT_EQ(snapshot.runtime_config.udma_qp_num, 0U);
        EXPECT_EQ(snapshot.runtime_config.udma_qp_config, nullptr);
        EXPECT_EQ(snapshot.runtime_config.rdma_qp_config, nullptr);
    }
    constexpr size_t runtime_prefix_size = offsetof(aclshmemx_init_attr_t, timeout_config);
    aclshmemx_init_attr_t source{};
    source.option_attr.version = (2 << 16) + runtime_prefix_size;
    aclshmem_udma_qp_config_t udma{};
    aclshmem_rdma_qp_config_t rdma{};
    source.runtime_config.udma_qp_num = 2;
    source.runtime_config.udma_qp_config = &udma;
    source.runtime_config.rdma_qp_config = &rdma;
    source.timeout_config.sync_timeout_us = 123;
    auto* runtime_prefix = prefix + 120 - runtime_prefix_size;
    std::memcpy(runtime_prefix, &source, runtime_prefix_size);
    aclshmemx_init_attr_t snapshot{};
    ASSERT_EQ(
        shm::SnapshotInitAttr(*reinterpret_cast<const aclshmemx_init_attr_t*>(runtime_prefix), snapshot),
        ACLSHMEM_SUCCESS);
    EXPECT_EQ(snapshot.runtime_config.udma_qp_num, 2U);
    EXPECT_EQ(snapshot.runtime_config.udma_qp_config, nullptr);
    EXPECT_EQ(snapshot.runtime_config.rdma_qp_config, nullptr);
    EXPECT_EQ(snapshot.timeout_config.sync_timeout_us, 0U);
    EXPECT_EQ(munmap(memory, page * 2), 0);
}
} // namespace
