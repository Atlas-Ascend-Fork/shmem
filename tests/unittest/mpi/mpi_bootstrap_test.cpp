/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdlib>
#include <unistd.h>
#include <mpi.h>
#include <gtest/gtest.h>
#include "acl/acl.h"
#include "shmem.h"

namespace {
bool ReadLauncherGroup(int& rank, int& size)
{
    const char* rank_env = std::getenv("OMPI_COMM_WORLD_RANK");
    const char* size_env = std::getenv("OMPI_COMM_WORLD_SIZE");
    if (rank_env == nullptr) {
        rank_env = std::getenv("PMI_RANK");
        size_env = std::getenv("PMI_SIZE");
    }
    if (rank_env == nullptr || size_env == nullptr) {
        ADD_FAILURE() << "Launch with mpiexec -n 2 and Open MPI or PMI rank/size variables";
        return false;
    }
    rank = std::atoi(rank_env);
    size = std::atoi(size_env);
    if (size != 2 || rank < 0 || rank >= size) {
        ADD_FAILURE() << "Expected a two-rank MPI test group";
        return false;
    }
    return true;
}

void CheckFailureAndRetry(bool application_owned, bool explicit_world = false)
{
    int rank = 0, ranks = 0;
    ASSERT_TRUE(ReadLauncherGroup(rank, ranks));
    const char* first_device = std::getenv("SHMEM_UT_FIRST_DEVICE");
    const int device = rank + (first_device == nullptr ? 0 : std::atoi(first_device));
    MPI_Comm source = MPI_COMM_WORLD;
    if (application_owned) {
        ASSERT_EQ(MPI_Init(nullptr, nullptr), MPI_SUCCESS);
        ASSERT_EQ(MPI_Comm_split(MPI_COMM_WORLD, 0, ranks - rank, &source), MPI_SUCCESS);
        ASSERT_EQ(MPI_Comm_rank(source, &rank), MPI_SUCCESS);
    }
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_SDMA, 8), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attr{};
    attr.my_pe = rank;
    attr.n_pes = ranks;
    attr.local_mem_size = 64ULL << 20;
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_SDMA;
    attr.runtime_config.sdma_qp_num = 4;
    attr.runtime_config.udma_qp_num = rank == 0 ? ACLSHMEM_MAX_QP_NUM + 1 : 4;
    attr.comm_args = application_owned || explicit_world ? &source : nullptr;
    if (application_owned) {
        MPI_Comm local = MPI_COMM_NULL;
        MPI_Comm inter = MPI_COMM_NULL;
        ASSERT_EQ(MPI_Comm_split(source, rank, 0, &local), MPI_SUCCESS);
        ASSERT_EQ(MPI_Intercomm_create(local, 0, source, 1 - rank, 37, &inter), MPI_SUCCESS);
        auto unsupported = attr;
        // Both heap entry points must reach the MPI plugin's intercommunicator check.
        constexpr uint32_t first_timeout_above_store_limit = 2147484U;
        unsupported.option_attr.shm_init_timeout = first_timeout_above_store_limit;
        unsupported.option_attr.control_operation_timeout = first_timeout_above_store_limit;
        unsupported.runtime_config.udma_qp_num = 4;
        unsupported.comm_args = &inter;
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_MPI, &unsupported), ACLSHMEM_NOT_SUPPORTED);
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
        constexpr size_t buffer_size = 2ULL << 20;
        aclshmemx_buffer_desc_t buffer{};
        aclshmemx_buffer_optional_attr_t optional{};
        aclrtPhysicalMemProp property{};
        property.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
        property.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        property.location.id = device;
        property.memAttr = ACL_HBM_MEM_HUGE;
        ASSERT_EQ(aclrtReserveMemAddress(&buffer.addr, buffer_size, 0, nullptr, 0), ACL_SUCCESS);
        ASSERT_EQ(aclrtMallocPhysical(&optional.mem_handle, buffer_size, &property, 0), ACL_SUCCESS);
        ASSERT_EQ(aclrtMapMem(buffer.addr, buffer_size, 0, optional.mem_handle, 0), ACL_SUCCESS);
        buffer.size = buffer_size;
        buffer.optional_attr = &optional;
        unsupported.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
        EXPECT_EQ(
            aclshmemx_init_attr_with_buffers(ACLSHMEMX_INIT_WITH_MPI, &unsupported, &buffer, 1),
            ACLSHMEM_NOT_SUPPORTED);
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(aclrtUnmapMem(buffer.addr), ACL_SUCCESS);
        EXPECT_EQ(aclrtReleaseMemAddress(buffer.addr), ACL_SUCCESS);
        EXPECT_EQ(aclrtFreePhysical(optional.mem_handle), ACL_SUCCESS);
#endif
        ASSERT_EQ(MPI_Comm_free(&inter), MPI_SUCCESS);
        ASSERT_EQ(MPI_Comm_free(&local), MPI_SUCCESS);
    }
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_MPI, &attr), ACLSHMEM_INVALID_VALUE);
    int finalized = 0;
    ASSERT_EQ(MPI_Finalized(&finalized), MPI_SUCCESS);
    ASSERT_EQ(finalized, 0);
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
    attr.runtime_config.udma_qp_num = 4;
    attr.n_pes = rank == 0 ? 1 : ranks;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_MPI, &attr), ACLSHMEM_INVALID_PARAM);
    attr.n_pes = ranks;
    attr.my_pe = 0;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_MPI, &attr), ACLSHMEM_INVALID_PARAM);
    attr.my_pe = rank;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_MPI, &attr), ACLSHMEM_SUCCESS);
    uint32_t count = 0;
    ASSERT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &count), ACLSHMEM_SUCCESS);
    EXPECT_EQ(count, 4U);
    void* block = aclshmem_malloc(64);
    ASSERT_NE(block, nullptr);
    aclshmem_free(block);
    aclshmem_barrier_all();
    // Each live instance must retain its own duplicated communicator.
    aclshmemx_init_attr_t second = attr;
    second.instance_id = 1;
    if (!application_owned && !explicit_world && rank == 1) {
        // Both ranks use WORLD, with implicit and explicit representations.
        second.comm_args = &source;
    }
    second.runtime_config.sdma_qp_num = 8;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_MPI, &second), ACLSHMEM_SUCCESS);
    ASSERT_EQ(aclshmemx_finalize(0), ACLSHMEM_SUCCESS);
    ASSERT_EQ(MPI_Finalized(&finalized), MPI_SUCCESS);
    EXPECT_EQ(finalized, 0);
    ASSERT_EQ(aclshmemx_instance_ctx_set(1), ACLSHMEM_SUCCESS);
    ASSERT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &count), ACLSHMEM_SUCCESS);
    EXPECT_EQ(count, 8U);
    // Nonzero-instance device kernels are outside this test's Host bootstrap contract.
    // Finalize below exercises the second instance's own bootstrap communicator.
    ASSERT_EQ(MPI_Barrier(source), MPI_SUCCESS);
    ASSERT_EQ(aclshmemx_finalize(1), ACLSHMEM_SUCCESS);
    ASSERT_EQ(MPI_Finalized(&finalized), MPI_SUCCESS);
    EXPECT_EQ(finalized, application_owned ? 0 : 1);
    if (application_owned) {
        ASSERT_EQ(MPI_Barrier(source), MPI_SUCCESS);
        ASSERT_EQ(MPI_Comm_free(&source), MPI_SUCCESS);
        ASSERT_EQ(MPI_Finalize(), MPI_SUCCESS);
    } else {
        // A finalized MPI world cannot be restarted; reject it before MPI_Comm_dup.
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_MPI, &attr), ACLSHMEM_NOT_SUPPORTED);
    }
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

TEST(MpiBootstrapTest, ApplicationOwnedFailureAndRetry) { CheckFailureAndRetry(true); }
TEST(MpiBootstrapTest, LibraryOwnedFailureAndRetry) { CheckFailureAndRetry(false); }
TEST(MpiBootstrapTest, LibraryOwnedExplicitWorldFailureAndRetry) { CheckFailureAndRetry(false, true); }

TEST(MpiBootstrapTest, TimeoutConfigurationFailureOnOneRank)
{
    int rank = 0, ranks = 0;
    ASSERT_TRUE(ReadLauncherGroup(rank, ranks));
    alarm(90);
    const char* first_device = std::getenv("SHMEM_UT_FIRST_DEVICE");
    const int device = rank + (first_device == nullptr ? 0 : std::atoi(first_device));
    ASSERT_EQ(MPI_Init(nullptr, nullptr), MPI_SUCCESS);
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);

    aclshmemx_init_attr_t attr{};
    attr.my_pe = rank;
    attr.n_pes = ranks;
    attr.local_mem_size = 64ULL << 20;
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
    if (rank == 1) {
        attr.timeout_config.struct_size = 0;
    }
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_MPI, &attr), ACLSHMEM_INVALID_PARAM);
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);

    MPI_Comm self = MPI_COMM_SELF;
    aclshmemx_init_attr_t existing{};
    existing.my_pe = 0;
    existing.n_pes = 1;
    existing.local_mem_size = attr.local_mem_size;
    existing.option_attr.data_op_engine_type = attr.option_attr.data_op_engine_type;
    existing.comm_args = &self;
    existing.timeout_config.sync_timeout_us = rank == 0 ? 5000000U : 6000000U;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_MPI, &existing), ACLSHMEM_SUCCESS);

    attr.timeout_config.struct_size = sizeof(aclshmem_timeout_config_t);
    attr.timeout_config.sync_timeout_us = 5000000U;
    attr.instance_id = 1;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_MPI, &attr), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_IS_INITIALIZED);
    void* block = aclshmem_malloc(64);
    ASSERT_NE(block, nullptr);
    aclshmem_free(block);
    EXPECT_EQ(aclshmem_team_sync(ACLSHMEM_TEAM_WORLD), ACLSHMEM_SUCCESS);

    ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    ASSERT_EQ(MPI_Barrier(MPI_COMM_WORLD), MPI_SUCCESS);
    EXPECT_EQ(MPI_Finalize(), MPI_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
    alarm(0);
}

TEST(MpiBootstrapTest, LibraryOwnedFailureWithoutRetry)
{
    int rank = 0, ranks = 0;
    ASSERT_TRUE(ReadLauncherGroup(rank, ranks));
    const char* first_device = std::getenv("SHMEM_UT_FIRST_DEVICE");
    const int device = rank + (first_device == nullptr ? 0 : std::atoi(first_device));
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    aclshmemx_init_attr_t attr{};
    attr.my_pe = rank;
    attr.n_pes = 2;
    attr.local_mem_size = 64ULL << 20;
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_SDMA;
    attr.runtime_config.udma_qp_num = rank == 0 ? ACLSHMEM_MAX_QP_NUM + 1 : 4;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_MPI, &attr), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
    int initialized = 0, finalized = 0;
    ASSERT_EQ(MPI_Initialized(&initialized), MPI_SUCCESS);
    ASSERT_EQ(initialized, 1);
    ASSERT_EQ(MPI_Finalized(&finalized), MPI_SUCCESS);
    ASSERT_EQ(finalized, 0);
    // No retry or live instance remains; the application explicitly ends MPI.
    ASSERT_EQ(MPI_Barrier(MPI_COMM_WORLD), MPI_SUCCESS);
    ASSERT_EQ(MPI_Finalize(), MPI_SUCCESS);
    ASSERT_EQ(MPI_Finalized(&finalized), MPI_SUCCESS);
    EXPECT_EQ(finalized, 1);
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}
} // namespace

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
