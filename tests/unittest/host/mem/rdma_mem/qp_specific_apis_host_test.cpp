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
#include <iostream>

#include <gtest/gtest.h>

#include "acl/acl.h"
#include "host/init/shmem_host_init.h"
#include "init/shmemi_init.h"
#include "qp_specific_apis_test_kernels.h"
#include "shmem.h"
#include "shmemi_host_common.h"
#include "unittest_main_test.h"
#include "utils/under_api/dl_hccp_def.h"

static void check_reconnected_queue_indices(
    int rank, int ranks, uint32_t qps, const std::vector<uint64_t>& bitmap, bool initial)
{
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    shm::AiQpRMAQueueInfo info{};
    ASSERT_NE(g_state.qp_info, 0U);
    ASSERT_EQ(
        aclrtMemcpy(
            &info, sizeof(info), reinterpret_cast<void*>(g_state.qp_info), sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_SUCCESS);
    ASSERT_EQ(info.count, qps);
    for (int peer = 0; peer < ranks; ++peer) {
        if (peer == rank) {
            continue;
        }
        for (uint32_t q = 0; q < qps; ++q) {
            if ((bitmap[peer] & (uint64_t{1} << q)) == 0) {
                continue;
            }
            const auto index = static_cast<size_t>(peer) * qps + q;
            shm::AiQpRMAWQ sq{};
            shm::AiQpRMACQ cq{};
            ASSERT_EQ(
                aclrtMemcpy(&sq, sizeof(sq), info.sq + index, sizeof(sq), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
            ASSERT_EQ(
                aclrtMemcpy(&cq, sizeof(cq), info.scq + index, sizeof(cq), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
            for (uint64_t address : {sq.headAddr, sq.tailAddr, cq.tailAddr}) {
                ASSERT_NE(address, 0U);
                uint32_t value = 1;
                ASSERT_EQ(
                    aclrtMemcpy(
                        &value, sizeof(value), reinterpret_cast<void*>(address), sizeof(value),
                        ACL_MEMCPY_DEVICE_TO_HOST),
                    ACL_SUCCESS);
                if (initial) {
                    EXPECT_EQ(value, 0U) << "peer=" << peer << ", qp=" << q;
                } else if (address == sq.headAddr) {
                    EXPECT_GT(value, 0U) << "peer=" << peer << ", qp=" << q;
                }
            }
        }
    }
#else
    (void)rank;
    (void)ranks;
    (void)qps;
    (void)bitmap;
    (void)initial;
#endif
}

static void run_sparse_rdma_qp(int rank, int ranks, uint64_t heap_size, uint32_t Q, bool reconnect)
{
    constexpr size_t words_per_qp = 16;
    const int device = rank % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attr{};
    test_set_attr(rank, ranks, heap_size, test_global_ipport, &attr);
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_ROCE;
    attr.runtime_config.rdma_qp_num = Q;
    std::vector<uint64_t> bitmap(ranks, 0);
    for (int p = 0; p < ranks; ++p) {
        if (p != rank) {
            bitmap[p] = 1 | (uint64_t{1} << (Q - 1)) | (Q > 2 && (p + rank) % 2 == 0 ? uint64_t{4} : 0);
        }
    }
    aclshmem_rdma_qp_config_t config{};
    config.peer_count = ranks;
    config.words_per_peer = 1;
    config.qp_bitmap = bitmap.data();
    attr.runtime_config.rdma_qp_config = &config;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
    aclrtStream stream = nullptr;
    ASSERT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS);
    const size_t words = static_cast<size_t>(ranks) * Q * words_per_qp;
    const size_t bytes = words * sizeof(uint32_t);
    auto* data = static_cast<uint8_t*>(aclshmem_malloc(bytes));
    ASSERT_NE(data, nullptr);
    std::vector<uint32_t> input(words, 0), output(words);
    for (size_t i = static_cast<size_t>(rank) * Q * words_per_qp; i < static_cast<size_t>(rank + 1) * Q * words_per_qp;
         ++i) {
        input[i] = static_cast<uint32_t>(100 + i);
    }
    const int rounds = reconnect ? 3 : 1;
    for (int round = 0; round < rounds; ++round) {
        if (round != 0) {
            check_reconnected_queue_indices(rank, ranks, Q, bitmap, false);
            ASSERT_FALSE(::testing::Test::HasFatalFailure());
            ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
            ASSERT_EQ(aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT), ACLSHMEM_SUCCESS);
            check_reconnected_queue_indices(rank, ranks, Q, bitmap, true);
            ASSERT_FALSE(::testing::Test::HasFatalFailure());
        }
        for (uint32_t operation = 0; operation < 3; ++operation) {
            ASSERT_EQ(aclrtMemcpy(data, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
            ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
            test_sparse_rdma_qp(1, stream, data, Q, operation, util_get_ffts_config());
            if (operation == 2) {
                aclshmem_handle_t handle{};
                handle.team_id = ACLSHMEM_TEAM_WORLD;
                aclshmemx_handle_wait(handle, stream);
            }
            ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(stream, 30), ACL_SUCCESS);
            ASSERT_EQ(aclshmemi_control_barrier_all(), ACLSHMEM_SUCCESS);
            ASSERT_EQ(aclrtMemcpy(output.data(), bytes, data, bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
            for (size_t i = 0; i < words; ++i) {
                const uint32_t peer = static_cast<uint32_t>(i / (Q * words_per_qp));
                const uint32_t q = static_cast<uint32_t>((i / words_per_qp) % Q);
                const uint32_t expected = peer == static_cast<uint32_t>(rank) || (bitmap[peer] & (uint64_t{1} << q)) ?
                                              static_cast<uint32_t>(100 + i) :
                                              0;
                ASSERT_EQ(output[i], expected) << "op=" << operation << ", peer=" << peer << ", q=" << q;
            }
        }
    }
    aclshmem_free(data);
    test_finalize(stream, device);
}

TEST(TestMemApi, TestSparseQpConfigRdmaDataAndCompletion)
{
#if defined(ACLSHMEM_RDMA_V2_SUPPORT)
    if (test_global_ranks < 2 || test_gnpu_num < 1) {
        GTEST_SKIP() << "At least two participating PEs required";
    }
    test_mutil_task(
        [](int rank, int ranks, uint64_t size) { run_sparse_rdma_qp(rank, ranks, size, 8, false); }, 64UL * 1024 * 1024,
        test_gnpu_num);
#else
    GTEST_SKIP() << "RDMA v2 required";
#endif
}

TEST(ResumeReconnect, RdmaMultipleQpReplay)
{
#if defined(ACLSHMEM_RDMA_V2_SUPPORT)
    if (test_global_ranks < 2 || test_gnpu_num < test_global_ranks || test_first_rank != 0) {
        GTEST_SKIP() << "Requires at least two local PEs";
    }
    test_mutil_task(
        [](int rank, int ranks, uint64_t size) { run_sparse_rdma_qp(rank, ranks, size, 2, true); }, 64UL * 1024 * 1024,
        test_global_ranks);
#else
    GTEST_SKIP() << "RDMA v2 required";
#endif
}

TEST(ResumeReconnect, RdmaSparseQpReplay)
{
#if defined(ACLSHMEM_RDMA_V2_SUPPORT)
    if (test_global_ranks < 2 || test_gnpu_num < test_global_ranks || test_first_rank != 0) {
        GTEST_SKIP() << "Requires at least two local PEs";
    }
    test_mutil_task(
        [](int rank, int ranks, uint64_t size) { run_sparse_rdma_qp(rank, ranks, size, 8, true); }, 64UL * 1024 * 1024,
        test_global_ranks);
#else
    GTEST_SKIP() << "RDMA v2 required";
#endif
}

namespace {
constexpr size_t MESSAGE_SIZE = 64;
constexpr size_t AGGREGATE_MESSAGE_SIZE = 256 * sizeof(uint32_t);
constexpr uint32_t REQUESTED_QP_NUM = 2;
constexpr uint32_t RANK_OFFSET = 10;
constexpr int TIMEOUT = 30;

#if defined(ACLSHMEMI_RDMA_K_BACKEND_XSCALE) || defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
constexpr bool kQpSpecificBackendSupported = true;
#else
constexpr bool kQpSpecificBackendSupported = false;
#endif

using QpSpecificKernel = void (*)(uint32_t, void*, uint8_t*, uint64_t);

void init_rank_pattern(uint32_t* host_ptr, uint32_t rank_id, uint32_t rank_size, size_t message_size)
{
    std::memset(host_ptr, 0, message_size * rank_size);
    const size_t elem_per_rank = message_size / sizeof(uint32_t);
    for (size_t i = 0; i < elem_per_rank; ++i) {
        host_ptr[rank_id * elem_per_rank + i] = rank_id + RANK_OFFSET;
    }
}

void check_all_rank_pattern(const uint32_t* host_ptr, uint32_t rank_size, size_t message_size)
{
    const size_t elem_per_rank = message_size / sizeof(uint32_t);
    for (uint32_t rank = 0; rank < rank_size; ++rank) {
        for (size_t elem = 0; elem < elem_per_rank; ++elem) {
            ASSERT_EQ(host_ptr[rank * elem_per_rank + elem], rank + RANK_OFFSET);
        }
    }
}

void run_qp_specific_case(
    aclrtStream stream, uint8_t* gva, uint32_t rank_id, uint32_t rank_size, uint32_t qp_num, size_t message_size,
    QpSpecificKernel kernel)
{
    const size_t total_size = message_size * rank_size;
    uint32_t* in_host = nullptr;
    uint32_t* out_host = nullptr;
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(&in_host), total_size), 0);
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(&out_host), total_size), 0);

    init_rank_pattern(in_host, rank_id, rank_size, message_size);
    ASSERT_EQ(aclrtMemcpy(gva, total_size, in_host, total_size, ACL_MEMCPY_HOST_TO_DEVICE), 0);

    aclshmemi_control_barrier_all();
    kernel(qp_num, stream, gva, util_get_ffts_config());
    ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(stream, TIMEOUT), 0);

    ASSERT_EQ(aclrtMemcpy(out_host, total_size, gva, total_size, ACL_MEMCPY_DEVICE_TO_HOST), 0);
    check_all_rank_pattern(out_host, rank_size, message_size);

    ASSERT_EQ(aclrtFreeHost(in_host), 0);
    ASSERT_EQ(aclrtFreeHost(out_host), 0);
}

void test_rdma_qp_specific_apis(int rank_id, int rank_size, uint64_t local_mem_size)
{
    int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, REQUESTED_QP_NUM), 0);

    aclrtStream stream = nullptr;
    auto status = test_rdma_init(rank_id, rank_size, local_mem_size, &stream);
    ASSERT_EQ(status, 0);
    ASSERT_NE(stream, nullptr);

    const size_t total_size = AGGREGATE_MESSAGE_SIZE * rank_size;
    void* ptr = aclshmem_malloc(total_size);
    ASSERT_NE(ptr, nullptr);

    run_qp_specific_case(
        stream, static_cast<uint8_t*>(ptr), rank_id, rank_size, REQUESTED_QP_NUM, MESSAGE_SIZE,
        test_rdma_roce_qp_put_nbi_raw_do);
    run_qp_specific_case(
        stream, static_cast<uint8_t*>(ptr), rank_id, rank_size, REQUESTED_QP_NUM, MESSAGE_SIZE,
        test_rdma_roce_qp_get_nbi_raw_do);
    run_qp_specific_case(
        stream, static_cast<uint8_t*>(ptr), rank_id, rank_size, REQUESTED_QP_NUM, MESSAGE_SIZE,
        test_rdma_roce_qp_put_nbi_tensor_do);
    run_qp_specific_case(
        stream, static_cast<uint8_t*>(ptr), rank_id, rank_size, REQUESTED_QP_NUM, MESSAGE_SIZE,
        test_rdma_roce_qp_get_nbi_tensor_do);
    run_qp_specific_case(
        stream, static_cast<uint8_t*>(ptr), rank_id, rank_size, REQUESTED_QP_NUM, AGGREGATE_MESSAGE_SIZE,
        test_rdma_roce_qp_put_nbi_raw_aggregate_do);
    run_qp_specific_case(
        stream, static_cast<uint8_t*>(ptr), rank_id, rank_size, REQUESTED_QP_NUM, AGGREGATE_MESSAGE_SIZE,
        test_rdma_roce_qp_get_nbi_raw_aggregate_do);
    run_qp_specific_case(
        stream, static_cast<uint8_t*>(ptr), rank_id, rank_size, REQUESTED_QP_NUM, AGGREGATE_MESSAGE_SIZE,
        test_rdma_roce_qp_put_nbi_tensor_aggregate_do);
    run_qp_specific_case(
        stream, static_cast<uint8_t*>(ptr), rank_id, rank_size, REQUESTED_QP_NUM, AGGREGATE_MESSAGE_SIZE,
        test_rdma_roce_qp_get_nbi_tensor_aggregate_do);

    aclshmem_free(ptr);
    std::cout << "[TEST] begin to exit...... rank_id: " << rank_id << std::endl;
    test_finalize(stream, device_id);
}
} // namespace

TEST(TestMemApi, TestShmemRdmaQpSpecificApis)
{
    if (!kQpSpecificBackendSupported) {
        GTEST_SKIP() << "RDMA QP-specific APIs require XSCALE or HNS_1825 backend.";
    }

    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 64;
    test_mutil_task(test_rdma_qp_specific_apis, local_mem_size, process_count);
}
