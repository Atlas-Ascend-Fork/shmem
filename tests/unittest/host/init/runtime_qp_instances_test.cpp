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
#include <gtest/gtest.h>
#include "shmem.h"
#include "init/shmemi_init.h"
#include "utils/under_api/dl_hccp_def.h"
#include "unittest_main_test.h"
#include "unittest/utils/scope_env.h"
#include "unittest/utils/user_buffer_mapping.h"

namespace {

void CheckCount(data_op_engine_type_t engine, uint32_t expected, int ranks)
{
    uint32_t count = 0;
    ASSERT_EQ(aclshmemx_get_qp_num(engine, &count), ACLSHMEM_SUCCESS);
    EXPECT_EQ(count, expected);
    EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_MTE, &count), ACLSHMEM_NOT_SUPPORTED);
    const auto disabled = engine == ACLSHMEM_DATA_OP_SDMA ? ACLSHMEM_DATA_OP_UDMA : ACLSHMEM_DATA_OP_SDMA;
    EXPECT_EQ(aclshmemx_get_qp_num(disabled, &count), ACLSHMEM_NOT_SUPPORTED);
    if (engine == ACLSHMEM_DATA_OP_SDMA && ranks > 1) {
        // stars_channel_flag_info_t starts with flag and totalQueueNum.
        uint32_t header[2]{};
        ASSERT_NE(g_state.sdma_workspace_addr, 0U);
        ASSERT_EQ(
            aclrtMemcpy(
                header, sizeof(header), reinterpret_cast<void*>(g_state.sdma_workspace_addr), sizeof(header),
                ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        EXPECT_EQ(header[1], expected);
        std::array<uint32_t, ACLSHMEM_MAX_AIV_PER_NPU> notify_ids{};
        ASSERT_EQ(
            aclrtMemcpy(
                notify_ids.data(), sizeof(notify_ids),
                reinterpret_cast<void*>(g_state.sdma_workspace_addr + ACLSHMEM_STARS_NOTIFY_ADDR_OFFSET),
                expected * sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        for (uint32_t q = 0; q < expected; ++q) {
            ASSERT_NE(g_state_host.notify_arr[q], nullptr);
            uint32_t notify_id = 0;
            ASSERT_EQ(aclrtGetNotifyId(g_state_host.notify_arr[q], &notify_id), ACL_SUCCESS);
            EXPECT_EQ(notify_id, notify_ids[q]) << "qp=" << q;
        }
        for (uint32_t q = expected; q < ACLSHMEM_MAX_AIV_PER_NPU; ++q) {
            EXPECT_EQ(g_state_host.notify_arr[q], nullptr) << "qp=" << q;
        }
    }
#ifdef ACLSHMEM_RDMA_V2_SUPPORT
    if (engine == ACLSHMEM_DATA_OP_ROCE && ranks > 1) {
        shm::AiQpRMAQueueInfo info{};
        ASSERT_NE(g_state.qp_info, 0U);
        ASSERT_EQ(
            aclrtMemcpy(
                &info, sizeof(info), reinterpret_cast<void*>(g_state.qp_info), sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        ASSERT_EQ(info.count, expected);
        ASSERT_NE(info.sq, nullptr);
        ASSERT_NE(info.scq, nullptr);
        for (int peer = 0; peer < ranks; ++peer) {
            if (peer == g_state.mype) {
                continue;
            }
            for (uint32_t q = 0; q < expected; ++q) {
                const uint64_t slot = static_cast<uint64_t>(peer) * expected + q;
                shm::AiQpRMAWQ sq{};
                shm::AiQpRMACQ cq{};
                ASSERT_EQ(
                    aclrtMemcpy(&sq, sizeof(sq), info.sq + slot, sizeof(sq), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
                ASSERT_EQ(
                    aclrtMemcpy(&cq, sizeof(cq), info.scq + slot, sizeof(cq), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
                EXPECT_NE(sq.bufAddr, 0U) << "peer=" << peer << " qp=" << q;
                EXPECT_GT(sq.depth, 0U);
                EXPECT_NE(cq.bufAddr, 0U);
                EXPECT_GT(cq.depth, 0U);
            }
        }
    }
#endif
}

void CheckInstances(
    int rank, int ranks, uint64_t bytes, data_op_engine_type_t engine, const aclshmemx_buffer_desc_t* buffers)
{
    const bool mte_only = engine == ACLSHMEM_DATA_OP_MTE;
    if (!mte_only) {
        ASSERT_EQ(aclshmemx_set_qp_num(engine, 8), ACLSHMEM_SUCCESS);
    }

    for (uint64_t id : {1UL, 2UL}) {
        aclshmemx_init_attr_t attr{};
        ASSERT_EQ(test_set_attr(rank, ranks, bytes, "tcp://127.0.0.1:0", &attr), ACLSHMEM_SUCCESS);
        attr.instance_id = id;
        attr.comm_args = nullptr;
        // Instance B also enables MTE; masks need only match within each instance.
        attr.option_attr.data_op_engine_type =
            static_cast<data_op_engine_type_t>(engine | (id == 2 ? ACLSHMEM_DATA_OP_MTE : 0));
        const uint32_t requested = id == 1 ? 4 : 0;
        if (engine == ACLSHMEM_DATA_OP_SDMA) {
            attr.runtime_config.sdma_qp_num = requested;
        }
        if (engine == ACLSHMEM_DATA_OP_UDMA) {
            attr.runtime_config.udma_qp_num = requested;
        }
        if (engine == ACLSHMEM_DATA_OP_ROCE) {
            attr.runtime_config.rdma_qp_num = requested;
        }
        const int status = buffers == nullptr ? aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr) :
                                                aclshmemx_init_attr_with_buffers(
                                                    ACLSHMEMX_INIT_WITH_DEFAULT, &attr, &buffers[id - 1], 1);
        ASSERT_EQ(status, ACLSHMEM_SUCCESS) << "instance=" << id;
    }
    for (uint64_t id : {1UL, 2UL, 1UL}) {
        ASSERT_EQ(aclshmemx_instance_ctx_set(id), ACLSHMEM_SUCCESS);
        if (mte_only) {
            uint32_t count = 0;
            EXPECT_EQ(aclshmemx_get_qp_num(engine, &count), ACLSHMEM_NOT_SUPPORTED);
            EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &count), ACLSHMEM_NOT_SUPPORTED);
        } else {
            CheckCount(engine, id == 1 ? 4 : 8, ranks);
        }
        EXPECT_EQ(aclshmemx_set_qp_num(engine, 8), ACLSHMEM_NOT_SUPPORTED);
        EXPECT_EQ(aclshmemx_set_qp_num(engine, 1), ACLSHMEM_NOT_SUPPORTED);
    }
    ASSERT_EQ(aclshmemx_finalize(2), ACLSHMEM_SUCCESS);
    ASSERT_EQ(aclshmemx_instance_ctx_set(1), ACLSHMEM_SUCCESS);
    if (!mte_only) {
        CheckCount(engine, 4, ranks);
    }
    EXPECT_EQ(aclshmemx_set_qp_num(engine, 8), ACLSHMEM_NOT_SUPPORTED);
#ifndef ACLSHMEM_RDMA_V2_SUPPORT
    // Check the unsupported override while A is alive, using a separate bootstrap endpoint.
    aclshmemx_init_attr_t unsupported{};
    ASSERT_EQ(test_set_attr(rank, ranks, bytes, test_global_ipport, &unsupported), ACLSHMEM_SUCCESS);
    unsupported.comm_args = nullptr;
    unsupported.option_attr.data_op_engine_type = engine;
    unsupported.runtime_config.rdma_qp_num = 1;
    const int rejected = buffers == nullptr ?
                             aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &unsupported) :
                             aclshmemx_init_attr_with_buffers(ACLSHMEMX_INIT_WITH_DEFAULT, &unsupported, buffers, 1);
    EXPECT_EQ(rejected, ACLSHMEM_NOT_SUPPORTED);
    ASSERT_EQ(aclshmemx_instance_ctx_set(1), ACLSHMEM_SUCCESS);
    if (!mte_only) {
        CheckCount(engine, 4, ranks);
    }
#endif
    if (engine == ACLSHMEM_DATA_OP_SDMA && buffers == nullptr) {
        aclshmemx_init_attr_t rejected{};
        ASSERT_EQ(test_set_attr(rank, ranks, bytes, "tcp://127.0.0.1:0", &rejected), ACLSHMEM_SUCCESS);
        rejected.instance_id = 3;
        rejected.comm_args = nullptr;
        rejected.option_attr.data_op_engine_type = engine;
        rejected.runtime_config.sdma_qp_num = ACLSHMEM_MAX_AIV_PER_NPU + 1;
        ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &rejected), ACLSHMEM_INVALID_VALUE);
        ASSERT_EQ(aclshmemx_instance_ctx_get()->id, 1U);
        CheckCount(engine, 4, ranks);
        void* block = aclshmem_malloc(64);
        ASSERT_NE(block, nullptr);
        aclshmem_free(block);
        ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
    }
    ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    if (mte_only) {
        return;
    }
    uint32_t count = 0;
    EXPECT_EQ(aclshmemx_get_qp_num(engine, &count), ACLSHMEM_SUCCESS);
    EXPECT_EQ(count, 1U);
    EXPECT_EQ(aclshmemx_set_qp_num(engine, 1), ACLSHMEM_SUCCESS);
}

void RunInstances(int rank, int ranks, uint64_t bytes, data_op_engine_type_t engine, bool with_buffers)
{
    const int device = rank % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    if (!with_buffers) {
        CheckInstances(ranks == 1 ? 0 : rank, ranks, bytes, engine, nullptr);
    } else {
#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
        int32_t access_id = -1;
        ASSERT_EQ(user_buffer_test::GetAccessDevice(device, &access_id), ACL_SUCCESS);
        aclrtPhysicalMemProp prop{};
        prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
        prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
        prop.memAttr = ACL_HBM_MEM_HUGE;
        prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        size_t granularity = 0;
        ASSERT_EQ(
            aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity), ACL_SUCCESS);
        const uint64_t size = ((ACLSHMEM_PAGE_SIZE + granularity - 1) / granularity) * granularity;
        std::array<aclshmemx_buffer_desc_t, 2> buffers{};
        std::array<aclshmemx_buffer_optional_attr_t, 2> optional{};
        // Each independent instance owns a distinct caller allocation.
        for (size_t i = 0; i < buffers.size(); ++i) {
            ASSERT_EQ(aclrtMallocPhysical(&optional[i].mem_handle, size, &prop, 0), ACL_SUCCESS);
            ASSERT_EQ(aclrtReserveMemAddress(&buffers[i].addr, size, 0, nullptr, 0), ACL_SUCCESS);
            ASSERT_EQ(aclrtMapMem(buffers[i].addr, size, 0, optional[i].mem_handle, 0), ACL_SUCCESS);
            aclrtMemAccessDesc access{};
            access.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
            access.location.id = access_id;
            access.flags = ACL_RT_MEM_ACCESS_FLAGS_READWRITE;
            ASSERT_EQ(aclrtMemSetAccess(buffers[i].addr, size, &access, 1), ACL_SUCCESS);
            buffers[i].size = size;
            buffers[i].optional_attr = &optional[i];
        }
        CheckInstances(ranks == 1 ? 0 : rank, ranks, bytes, engine, buffers.data());
        for (size_t i = 0; i < buffers.size(); ++i) {
            EXPECT_EQ(aclrtUnmapMem(buffers[i].addr), ACL_SUCCESS);
            EXPECT_EQ(aclrtReleaseMemAddress(buffers[i].addr), ACL_SUCCESS);
            EXPECT_EQ(aclrtFreePhysical(optional[i].mem_handle), ACL_SUCCESS);
        }
#else
        FAIL() << "Fabric handle APIs required";
#endif
    }
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

void RunLocalGroup(data_op_engine_type_t engine, bool with_buffers, bool single_pe = false)
{
    if (!single_pe && (test_gnpu_num < 2 || test_first_rank != 0 || test_global_ranks != test_gnpu_num)) {
        GTEST_SKIP() << "Two local NPUs and a single-host runner required";
    }
    ScopedEnv ports("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());
    const int ranks = single_pe ? 1 : 2;
    test_mutil_task(
        [=](int rank, int, uint64_t bytes) { RunInstances(rank, ranks, bytes, engine, with_buffers); },
        64UL * 1024 * 1024, ranks);
}

TEST(RuntimeQpInstancesTest, MteTwoPe) { RunLocalGroup(ACLSHMEM_DATA_OP_MTE, false); }

TEST(RuntimeQpInstancesTest, MteWithBuffersTwoPe)
{
#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
    RunLocalGroup(ACLSHMEM_DATA_OP_MTE, true);
#else
    GTEST_SKIP() << "Fabric handle APIs required";
#endif
}

TEST(RuntimeQpInstancesTest, SdmaTwoPe) { RunLocalGroup(ACLSHMEM_DATA_OP_SDMA, false); }

TEST(RuntimeQpInstancesTest, UdmaTwoPe)
{
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
    RunLocalGroup(ACLSHMEM_DATA_OP_UDMA, false);
#else
    GTEST_SKIP() << "Ascend950 direct UDMA required";
#endif
}

TEST(RuntimeQpInstancesTest, UdmaWithBuffersTwoPe)
{
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT) && defined(HAS_ACLRT_MEM_FABRIC_HANDLE)
    RunLocalGroup(ACLSHMEM_DATA_OP_UDMA, true);
#else
    GTEST_SKIP() << "Ascend950 direct UDMA required";
#endif
}

TEST(RuntimeQpInstancesTest, RdmaV2SinglePe)
{
#ifdef ACLSHMEM_RDMA_V2_SUPPORT
    // Logical configuration only: a single PE does not open a RoCE link.
    RunLocalGroup(ACLSHMEM_DATA_OP_ROCE, false, true);
#else
    GTEST_SKIP() << "RDMA v2 required";
#endif
}

TEST(RuntimeQpInstancesTest, RdmaV2TwoPe)
{
#ifdef ACLSHMEM_RDMA_V2_SUPPORT
    RunLocalGroup(ACLSHMEM_DATA_OP_ROCE, false);
#else
    GTEST_SKIP() << "RDMA v2 and a working RoCE environment required";
#endif
}

} // namespace
