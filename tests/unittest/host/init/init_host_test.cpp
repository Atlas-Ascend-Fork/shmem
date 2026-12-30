/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <netinet/in.h>
#include <errno.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <gtest/gtest.h>
#include <type_traits>
#include "shmemi_host_common.h"
#include "utils/exception/shmem_exception_report.h"
#include "utils/under_api/dl_hcomm_api.h"
#include "host/init/shmem_host_init.h"
#include "host/shmem_host_def.h"
#include "init/shmemi_init.h"
#include "unittest_main_test.h"
#include "unittest/recovery_kernel.h"
#include "unittest/utils/scope_env.h"
#include "transport/transport_def.h"
namespace shm {
constexpr uint32_t timeout = 50;
void logger_test_example(int level, const char* msg)
{
    // do print here
}

void exception_report_test_callback(void* exception_info) { (void)exception_info; }
} // namespace shm

static_assert(sizeof(aclshmem_init_optional_attr_t) == 24, "Unexpected init optional attr ABI change");
static_assert(sizeof(aclshmem_timeout_config_t) == 64, "Unexpected timeout config ABI change");
static_assert(offsetof(aclshmemx_init_attr_t, comm_args) == 104, "Existing fields must not move");
static_assert(offsetof(aclshmemx_init_attr_t, instance_id) == 112, "Existing fields must not move");
static_assert(offsetof(aclshmemx_init_attr_t, runtime_config) == 120, "Runtime config must not move");
static_assert(offsetof(aclshmemx_init_attr_t, timeout_config) == 184, "Timeout config must be appended");
static_assert(sizeof(aclshmem_runtime_config_t) == 64, "Unexpected runtime config ABI change");
static_assert(offsetof(aclshmemx_init_attr_t, reserved) == 248, "General reserved space must be appended");
static_assert(sizeof(aclshmemx_init_attr_t) == 512, "Unexpected init attr ABI change");
static_assert(alignof(aclshmemx_init_attr_t) == 8, "Preserve the init attr alignment");
static_assert(sizeof(aclshmemx_net_layer_t) == sizeof(uint32_t), "Unexpected netLayer ABI width");
static_assert(alignof(aclshmem_runtime_config_t) == 8, "Unexpected runtime alignment");
static_assert(offsetof(aclshmem_runtime_config_t, sdma_qp_num) == 4, "Unexpected SDMA count offset");
static_assert(offsetof(aclshmem_runtime_config_t, udma_qp_num) == 8, "Unexpected UDMA count offset");
static_assert(offsetof(aclshmem_runtime_config_t, rdma_qp_num) == 12, "Unexpected RDMA count offset");
static_assert(offsetof(aclshmem_runtime_config_t, reserved) == 32, "Unexpected reserved offset");
static_assert(offsetof(aclshmemx_init_attr_t, runtime_config) == 120, "Unexpected runtime offset");

void test_aclshmem_init(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    int status = ACLSHMEM_SUCCESS;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    aclshmemx_init_attr_t attributes;
    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_EQ(g_state.mype, rank_id);
    EXPECT_EQ(g_state.npes, n_ranks);
    EXPECT_NE(g_state.heap_base, nullptr);
    EXPECT_NE(g_state.p2p_device_heap_base[rank_id], nullptr);
    EXPECT_EQ(g_state.heap_size, local_mem_size + ACLSHMEM_EXTRA_SIZE);
    EXPECT_NE(g_state.team_pools[0], nullptr);
    status = aclshmemx_init_status();
    EXPECT_EQ(status, ACLSHMEM_STATUS_IS_INITIALIZED);
    status = aclshmem_finalize();
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

std::string runtime_qp_local_endpoint(int rank)
{
    const std::string endpoint(test_global_ipport);
    const auto launcher_port = std::stoul(endpoint.substr(endpoint.rfind(':') + 1));
    // Keep local workers in the launcher's port range, with room for retry endpoints.
    constexpr uint32_t first_port = 1025;
    constexpr uint32_t port_count = 65536 - first_port;
    const auto worker_offset = 2U * static_cast<uint32_t>(rank % test_gnpu_num);
    const auto port = first_port + (launcher_port + port_count - first_port + worker_offset) % port_count;
    return "tcp://127.0.0.1:" + std::to_string(port);
}

std::string runtime_qp_next_endpoint(const char* endpoint)
{
    const std::string url(endpoint);
    const auto separator = url.rfind(':');
    const auto port = std::stoul(url.substr(separator + 1));
    return url.substr(0, separator + 1) + std::to_string(port == 65535 ? 1025 : port + 1);
}

void test_qp_reconfiguration_after_last_finalize(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), ACL_SUCCESS);
    EXPECT_EQ(aclrtSetDevice(device_id), ACL_SUCCESS);
    EXPECT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_SUCCESS);

    aclshmemx_init_attr_t attributes;
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 0, ACLSHMEM_NET_LAYER_0), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 1, ACLSHMEM_NET_LAYER_1), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1), ACLSHMEM_INVALID_VALUE);
    uint32_t configured_qp_num = 0;
    EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &configured_qp_num), ACLSHMEM_SUCCESS);
    EXPECT_EQ(configured_qp_num, 2U);
#endif
    test_set_attr(0, 1, local_mem_size, runtime_qp_local_endpoint(rank_id).c_str(), &attributes);
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 4), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 0, ACLSHMEM_NET_LAYER_0), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);

    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 4), ACLSHMEM_SUCCESS);
    test_set_attr(0, 1, local_mem_size, runtime_qp_local_endpoint(rank_id).c_str(), &attributes);
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_SUCCESS);

    EXPECT_EQ(aclrtResetDevice(device_id), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

void test_aclshmem_init_invalid_rank_id(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    int erank_id = -1;
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    int status = ACLSHMEM_SUCCESS;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    aclshmemx_init_attr_t attributes;
    test_set_attr(erank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);

    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);

    EXPECT_EQ(status, ACLSHMEM_INVALID_VALUE);
    status = aclshmemx_init_status();
    EXPECT_EQ(status, ACLSHMEM_STATUS_NOT_INITIALIZED);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

void test_aclshmem_init_invalid_n_ranks(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    int en_ranks = ACLSHMEM_MAX_PES + 1;
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    int status = ACLSHMEM_SUCCESS;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    aclshmemx_uniqueid_t uid;

    aclshmemx_init_attr_t attributes;
    test_set_attr(rank_id, en_ranks, local_mem_size, test_global_ipport, &attributes);

    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);

    EXPECT_EQ(status, ACLSHMEM_INVALID_VALUE);
    status = aclshmemx_init_status();
    EXPECT_EQ(status, ACLSHMEM_STATUS_NOT_INITIALIZED);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

void test_aclshmem_init_rank_id_over_size(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    int status = ACLSHMEM_SUCCESS;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    aclshmemx_init_attr_t attributes;
    test_set_attr(rank_id + n_ranks, n_ranks, local_mem_size, test_global_ipport, &attributes);

    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    EXPECT_EQ(status, ACLSHMEM_INVALID_PARAM);
    status = aclshmemx_init_status();
    EXPECT_EQ(status, ACLSHMEM_STATUS_NOT_INITIALIZED);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

void test_aclshmem_init_zero_mem(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    // local_mem_size = 0
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    int status = ACLSHMEM_SUCCESS;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    aclshmemx_init_attr_t attributes;
    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);

    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    EXPECT_EQ(status, ACLSHMEM_INVALID_VALUE);
    status = aclshmemx_init_status();
    EXPECT_EQ(status, ACLSHMEM_STATUS_NOT_INITIALIZED);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

void test_shmem_init_huge_pool(int pe_id, int n_pes, uint64_t local_mem_size)
{
    constexpr uint64_t gib = 1024ULL * 1024ULL * 1024ULL;
    constexpr uint32_t hbm_half_divisor = 2;
    uint32_t device_id = pe_id % test_gnpu_num + test_first_npu;
    int status = ACLSHMEM_SUCCESS;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    size_t hbm_free, hbm_total;
    ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &hbm_free, &hbm_total), 0);
    const uint64_t hbm_safe_limit = hbm_total / hbm_half_divisor;
    ASSERT_GT(hbm_safe_limit, ACLSHMEM_EXTRA_SIZE);
    const uint64_t max_local_mem_size = (hbm_safe_limit - ACLSHMEM_EXTRA_SIZE) / gib * gib;
    if (local_mem_size > max_local_mem_size) {
        std::cout << "[TEST] reduce huge-pool size from " << local_mem_size << " to " << max_local_mem_size
                  << " bytes because total HBM is " << hbm_total << " bytes" << std::endl;
        local_mem_size = max_local_mem_size;
    }
    shmem_set_conf_store_tls(false, nullptr, 0);
    aclshmemx_init_attr_t attributes;
    test_set_attr(pe_id, n_pes, local_mem_size, test_global_ipport, &attributes);

    status = shmem_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_EQ(g_state.mype, pe_id);
    EXPECT_EQ(g_state.npes, n_pes);
    EXPECT_NE(g_state.heap_base, nullptr);
    EXPECT_NE(g_state.p2p_device_heap_base[pe_id], nullptr);
    EXPECT_EQ(g_state.heap_size, local_mem_size + ACLSHMEM_EXTRA_SIZE);
    EXPECT_NE(g_state.team_pools[0], nullptr);
    status = shmem_init_status();
    EXPECT_EQ(status, ACLSHMEM_STATUS_IS_INITIALIZED);
    status = shmem_finalize();
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

void test_shmem_init(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    int status = ACLSHMEM_SUCCESS;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    shmem_set_conf_store_tls(false, nullptr, 0);
    aclshmemx_init_attr_t attributes;
    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);

    status = shmem_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_EQ(g_state.mype, rank_id);
    EXPECT_EQ(g_state.npes, n_ranks);
    EXPECT_NE(g_state.heap_base, nullptr);
    EXPECT_NE(g_state.p2p_device_heap_base[rank_id], nullptr);
    EXPECT_EQ(g_state.heap_size, local_mem_size + ACLSHMEM_EXTRA_SIZE);
    EXPECT_NE(g_state.team_pools[0], nullptr);
    status = shmem_init_status();
    EXPECT_EQ(status, ACLSHMEM_STATUS_IS_INITIALIZED);
    status = shmem_finalize();
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}
void aclshmem_test_logger(int level, const char* msg)
{
    if (level < 1) {
        return;
    }
    if (msg == NULL) {
        printf("extern log set :(null)\n");
        return;
    }
    const char* level_name = "unknown";
    switch (level) {
        case 0:
            level_name = "debug";
            break;
        case 1:
            level_name = "info";
            break;
        case 2:
            level_name = "warn";
            break;
        case 3:
            level_name = "error";
            break;
        case 4:
            level_name = "fatal";
            break;
        default:
            break;
    }

    printf("extern log set [%s]: %s\n", level_name, msg);
}

void test_aclshmem_extern_logger(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    int status = ACLSHMEM_SUCCESS;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    EXPECT_EQ(aclshmemx_set_extern_logger(aclshmem_test_logger), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attributes;
    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_EQ(g_state.mype, rank_id);
    EXPECT_EQ(g_state.npes, n_ranks);
    EXPECT_NE(g_state.heap_base, nullptr);
    EXPECT_NE(g_state.p2p_device_heap_base[rank_id], nullptr);
    EXPECT_EQ(g_state.heap_size, local_mem_size + ACLSHMEM_EXTRA_SIZE);
    EXPECT_NE(g_state.team_pools[0], nullptr);
    status = aclshmemx_init_status();
    EXPECT_EQ(status, ACLSHMEM_STATUS_IS_INITIALIZED);
    status = aclshmem_finalize();
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
    if (::testing::Test::HasFailure()) {
        exit(1);
    }
}

void test_aclshmem_init_invalid_ip(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    int status = ACLSHMEM_SUCCESS;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    aclshmemx_init_attr_t attributes;
    test_set_attr(rank_id, n_ranks, local_mem_size, "tcp://123.45.67.89:2345", &attributes);
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    EXPECT_EQ(status, ACLSHMEM_INNER_ERROR);
    status = aclshmem_finalize();
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

void test_aclshmem_repeatedly_init(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    int status = ACLSHMEM_SUCCESS;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    ASSERT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_SDMA, 8), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attributes;
    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);
    attributes.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_SDMA;
    attributes.runtime_config.sdma_qp_num = 4;
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    ASSERT_EQ(status, ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_IS_INITIALIZED);
    uint32_t count = 0;
    ASSERT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &count), ACLSHMEM_SUCCESS);
    EXPECT_EQ(count, 4U);
    EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &count), ACLSHMEM_NOT_SUPPORTED);
    void* block = aclshmem_malloc(64);
    ASSERT_NE(block, nullptr);
    aclshmem_free(block);
    aclshmem_barrier_all();
    status = aclshmem_finalize();
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    sleep(2);
    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_EQ(g_state.mype, rank_id);
    EXPECT_EQ(g_state.npes, n_ranks);
    EXPECT_NE(g_state.heap_base, nullptr);
    EXPECT_NE(g_state.p2p_device_heap_base[rank_id], nullptr);
    EXPECT_EQ(g_state.heap_size, local_mem_size + ACLSHMEM_EXTRA_SIZE);
    EXPECT_NE(g_state.team_pools[0], nullptr);
    status = aclshmemx_init_status();
    EXPECT_EQ(status, ACLSHMEM_STATUS_IS_INITIALIZED);
    status = aclshmem_finalize();
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

std::vector<std::string> split_env(const std::string& s, char delimiter)
{
    std::vector<std::string> tokens;
    std::string token;
    std::istringstream tokenStream(s);
    while (std::getline(tokenStream, token, delimiter)) {
        tokens.push_back(token);
    }
    return tokens;
}

namespace {
constexpr const char* cant_access_worker_rank_env = "ACLSHMEM_UT_CANT_ACCESS_WORKER_RANK";
// Distinguishes a worker that ran the test from a filtered worker that exits with 0.
constexpr int cant_access_worker_success_exit_code = 42;

void terminate_cant_access_workers(const std::vector<pid_t>& pids)
{
    for (const pid_t pid : pids) {
        kill(pid, SIGKILL);
    }
    for (const pid_t pid : pids) {
        while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
        }
    }
}
} // namespace

// The launcher exposes one physical device to each worker, which CANN maps to logical device 0 before main.
void test_aclshmem_init_cant_access(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    int status = ACLSHMEM_SUCCESS;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(status = aclrtSetDevice(0), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    aclshmemx_init_attr_t attributes;
    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_NE(g_state.heap_base, nullptr);
    status = aclshmem_finalize();
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(0), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

// =============================== Multi-Instance UT ===============================
// 多实例初始化公共逻辑：
// 返回 0 表示当前 pe 在 dev_list 中且初始化成功; 返回 -1 表示当前 pe 不参与该实例
static int multi_instance_init(
    int rank_id, uint64_t local_mem_size, uint64_t instance_id, std::vector<int>& dev_list, aclshmemx_init_attr_t& attr,
    bool& joined)
{
    auto it = std::find(dev_list.begin(), dev_list.end(), rank_id);
    if (it == dev_list.end()) {
        joined = false;
        return ACLSHMEM_SUCCESS; // 当前 pe 不在该实例的设备列表中, 不做初始化
    }
    joined = true;

    // 默认模式下 port 必须为 0
    const char* ipport = "tcp://127.0.0.1:0";
    int local_pe_id = static_cast<int>(std::distance(dev_list.begin(), it));

    int status = test_set_attr(local_pe_id, static_cast<int>(dev_list.size()), local_mem_size, ipport, &attr);
    // 多实例默认模式要求 comm_args 为 nullptr
    attr.instance_id = instance_id;
    attr.comm_args = nullptr;
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);
    return status;
}

// 全部 rank 单实例创建 -> 校验状态 -> 销毁
void test_aclshmem_multi_instance_single(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    uint64_t INSTANCE_ID = 1;
    aclshmemx_init_attr_t attr;
    std::vector<int> dev_list;
    for (int i = 0; i < n_ranks; ++i) {
        dev_list.push_back(i); // {0,1,...,n_ranks-1}
    }

    bool joined = false;
    int ret = multi_instance_init(rank_id, local_mem_size, INSTANCE_ID, dev_list, attr, joined);
    EXPECT_EQ(ret, ACLSHMEM_SUCCESS);

    if (joined) {
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_IS_INITIALIZED);
        EXPECT_EQ(attr.instance_id, INSTANCE_ID);
        EXPECT_EQ(aclshmemx_finalize(attr.instance_id), ACLSHMEM_SUCCESS);
    }

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

// 实例内 malloc/free (设备子集 {max(2, n_ranks/2)})
void test_aclshmem_multi_instance_malloc(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    uint64_t INSTANCE_ID = 1;
    aclshmemx_init_attr_t attr;
    int subset = std::max(2, n_ranks / 2); // n_ranks=2->2, 4->2, 8->4
    std::vector<int> dev_list;
    for (int i = 0; i < subset; ++i)
        dev_list.push_back(i);

    bool joined = false;
    int ret = multi_instance_init(rank_id, local_mem_size, INSTANCE_ID, dev_list, attr, joined);
    EXPECT_EQ(ret, ACLSHMEM_SUCCESS);

    if (joined) {
        void* ptr = aclshmem_malloc(1024);
        EXPECT_NE(ptr, nullptr);
        std::vector<uint64_t> host_buf(1024 / sizeof(uint64_t), INSTANCE_ID);
        EXPECT_EQ(aclrtMemcpy(ptr, 1024, host_buf.data(), 1024, ACL_MEMCPY_HOST_TO_DEVICE), 0);
        aclshmem_free(ptr);

        EXPECT_EQ(aclshmemx_finalize(attr.instance_id), ACLSHMEM_SUCCESS);
    }

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

// 同一进程同时归属两个设备重叠的实例
// instance 2 -> 首尾, instance 4 -> 末两个, pe n_ranks-1 同时属于这两个实例
void test_aclshmem_multi_instance_overlap(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    // 若总rank小于1, 不执行该UT
    if (n_ranks <= 1) {
        return;
    }

    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    uint64_t INSTANCE_ID2 = 2;
    aclshmemx_init_attr_t inst2_attr;
    std::vector<int> inst2_dev = {0, n_ranks - 1}; // 首 + 尾
    bool joined2 = false;
    int ret2 = multi_instance_init(rank_id, local_mem_size, INSTANCE_ID2, inst2_dev, inst2_attr, joined2);
    EXPECT_EQ(ret2, ACLSHMEM_SUCCESS);
    if (joined2) {
        EXPECT_EQ(inst2_attr.instance_id, INSTANCE_ID2);
    }

    uint64_t INSTANCE_ID4 = 4;
    aclshmemx_init_attr_t inst4_attr;
    std::vector<int> inst4_dev = {n_ranks - 2, n_ranks - 1}; // 末尾两个
    bool joined4 = false;
    int ret4 = multi_instance_init(rank_id, local_mem_size, INSTANCE_ID4, inst4_dev, inst4_attr, joined4);
    EXPECT_EQ(ret4, ACLSHMEM_SUCCESS);
    if (joined4) {
        EXPECT_EQ(inst4_attr.instance_id, INSTANCE_ID4);
    }

    // pe(n_ranks-1) 此时同时持有 instance 2 与 instance 4，分别做一次内存操作后再销毁
    if (joined2) {
        // 需要先切换context为instance 2
        int status = aclshmemx_instance_ctx_set(INSTANCE_ID2);
        EXPECT_EQ(status, ACLSHMEM_SUCCESS);

        void* ptr = aclshmem_malloc(1024);
        EXPECT_NE(ptr, nullptr);
        aclshmem_free(ptr);
        EXPECT_EQ(aclshmemx_finalize(inst2_attr.instance_id), ACLSHMEM_SUCCESS);
    }

    if (joined4) {
        // 需要先切换context为instance 4
        int status = aclshmemx_instance_ctx_set(INSTANCE_ID4);
        EXPECT_EQ(status, ACLSHMEM_SUCCESS);

        void* ptr = aclshmem_malloc(1024);
        EXPECT_NE(ptr, nullptr);
        aclshmem_free(ptr);
        EXPECT_EQ(aclshmemx_finalize(inst4_attr.instance_id), ACLSHMEM_SUCCESS);
    }

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

// 错误用例 —— 多实例下传入非法 instance_id（0 视为非法 / 未占用）
void test_aclshmem_multi_instance_invalid_id(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    aclshmemx_init_attr_t attr;
    std::vector<int> dev_list;
    for (int i = 0; i < n_ranks; ++i)
        dev_list.push_back(i); // {0,1,...,n_ranks-1}
    auto it = std::find(dev_list.begin(), dev_list.end(), rank_id);
    if (it != dev_list.end()) {
        const char* ipport = "tcp://127.0.0.1:0";
        int local_pe_id = static_cast<int>(std::distance(dev_list.begin(), it));
        attr.instance_id = 1025; // 非法 instance_id
        test_set_attr(local_pe_id, static_cast<int>(dev_list.size()), local_mem_size, ipport, &attr);
        attr.comm_args = nullptr;
        int status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);
        EXPECT_EQ(status, ACLSHMEM_INVALID_VALUE);
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
    }

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

TEST(TestInitAPI, TestSetRdmaQpNumBeforeInit)
{
#if defined(ACLSHMEM_RDMA_V2_SUPPORT)
    for (uint32_t configured_qp_num : {1U, 2U, 4U, 8U, ACLSHMEM_MAX_QP_NUM}) {
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, configured_qp_num), ACLSHMEM_SUCCESS);
    }

    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, 0), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, ACLSHMEM_MAX_QP_NUM + 1), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, 1), ACLSHMEM_SUCCESS);
#else
    for (uint32_t configured_qp_num : {0U, 1U, 2U, 4U, 8U, ACLSHMEM_MAX_QP_NUM, ACLSHMEM_MAX_QP_NUM + 1}) {
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, configured_qp_num), ACLSHMEM_NOT_SUPPORTED);
    }
#endif
}

TEST(TestInitAPI, TestSetUdmaQpNumBeforeInit)
{
    for (uint32_t configured_qp_num : {1U, 2U, 4U, 8U, ACLSHMEM_MAX_QP_NUM}) {
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, configured_qp_num), ACLSHMEM_SUCCESS);
    }

    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 0), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, ACLSHMEM_MAX_QP_NUM + 1), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1), ACLSHMEM_SUCCESS);
}

// =============================== runtime_config UT ===============================

// 纯布局回归：值初始化的 attr 自动带格式 3 version、全 DEFAULT 配置与全零预留区。
TEST(TestInitAPI, TestRuntimeConfigAttrVersionDefault)
{
    aclshmemx_init_attr_t attr{};
    EXPECT_EQ(attr.option_attr.version, (3 << 16) + 512);
    EXPECT_TRUE(
        std::all_of(std::begin(attr.reserved), std::end(attr.reserved), [](uint64_t value) { return value == 0; }));
    EXPECT_EQ(attr.runtime_config.sdma_qp_num, 0U);
    EXPECT_EQ(attr.runtime_config.udma_qp_num, 0U);
    EXPECT_EQ(attr.runtime_config.rdma_qp_num, 0U);
    EXPECT_EQ(attr.runtime_config.udma_shared_jetty, ACLSHMEM_CONFIG_DEFAULT);
    EXPECT_EQ(attr.timeout_config.sync_timeout_us, 0U);
    EXPECT_EQ(attr.timeout_config.struct_size, sizeof(aclshmem_timeout_config_t));
    EXPECT_TRUE(std::all_of(
        attr.timeout_config.reserved, attr.timeout_config.reserved + 14, [](uint32_t value) { return value == 0; }));
    EXPECT_TRUE(std::all_of(
        std::begin(attr.runtime_config.reserved), std::end(attr.runtime_config.reserved),
        [](uint32_t value) { return value == 0; }));
}

void test_runtime_qp_count_overrides(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    const uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device_id), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    // Each iteration independently initializes, publishes Q, and resets presets at finalize.
    for (uint32_t requested : {0U, 1U, 2U}) {
        ASSERT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_SDMA, 4), ACLSHMEM_SUCCESS);
        ASSERT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 8), ACLSHMEM_SUCCESS);
        uint32_t q = 0;
        ASSERT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &q), ACLSHMEM_SUCCESS);
        EXPECT_EQ(q, 4U);
        aclshmemx_init_attr_t attr{};
        test_set_attr(0, 1, local_mem_size, runtime_qp_local_endpoint(rank_id).c_str(), &attr);
        attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_SDMA;
        attr.runtime_config.sdma_qp_num = requested;
        attr.runtime_config.udma_qp_num = 2;
        ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
        const uint32_t expected = requested == 0 ? 4 : requested;
        ASSERT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &q), ACLSHMEM_SUCCESS);
        EXPECT_EQ(q, expected);
        attr.runtime_config.sdma_qp_num = 3;
        EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &q), ACLSHMEM_SUCCESS);
        EXPECT_EQ(q, expected);
        EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &q), ACLSHMEM_NOT_SUPPORTED);
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_SDMA, expected), ACLSHMEM_NOT_SUPPORTED);
        ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
        EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &q), ACLSHMEM_SUCCESS);
        EXPECT_EQ(q, 1U);
    }
    EXPECT_EQ(aclrtResetDevice(device_id), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

TEST(TestInitAPI, TestRuntimeQpCountOverridesAndLogicalQuery)
{
    test_mutil_task(test_runtime_qp_count_overrides, 1024UL * 1024UL * 1024, 1);
}

void test_runtime_qp_finalize_error(int rank, int, uint64_t bytes)
{
    const int device = rank % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attr{};
    ASSERT_EQ(test_set_attr(0, 1, bytes, runtime_qp_local_endpoint(rank).c_str(), &attr), ACLSHMEM_SUCCESS);
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_SDMA;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
    static int (*real_finalize)(aclshmemi_bootstrap_handle_t*) = nullptr;
    static int cleanup_calls = 0;
    cleanup_calls = 0;
    real_finalize = g_boot_handle.finalize;
    g_boot_handle.finalize = [](aclshmemi_bootstrap_handle_t* handle) {
        ++cleanup_calls;
        const int status = real_finalize(handle);
        return status == ACLSHMEM_SUCCESS ? ACLSHMEM_INVALID_VALUE : status;
    };
    EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(cleanup_calls, 1);
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    EXPECT_EQ(cleanup_calls, 1);
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

TEST(TestInitAPI, TestRuntimeQpCountFinalizePropagatesBootstrapError)
{
    test_mutil_task(test_runtime_qp_finalize_error, 64UL * 1024 * 1024, 1);
}

template <typename Block>
void test_sparse_qp_config_invalid(int rank_id, int ranks, uint64_t local_mem_size, data_op_engine_type_t engine)
{
    const uint32_t device = rank_id % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    const std::string original(test_global_ipport);
    const auto separator = original.rfind(':');
    ASSERT_NE(separator, std::string::npos);
    const auto base_port = std::stoul(original.substr(separator + 1));
    for (int scenario = 0; scenario < 10; ++scenario) {
        const auto endpoint = original.substr(0, separator + 1) + std::to_string(base_port + 100 + scenario);
        aclshmemx_init_attr_t attr{};
        ASSERT_EQ(test_set_attr(rank_id, ranks, local_mem_size, endpoint.c_str(), &attr), ACLSHMEM_SUCCESS);
        attr.comm_args = nullptr;
        attr.option_attr.data_op_engine_type = engine;
        if (engine == ACLSHMEM_DATA_OP_UDMA) {
            attr.runtime_config.udma_qp_num = 4;
        } else {
            attr.runtime_config.rdma_qp_num = 4;
        }
        std::vector<uint64_t> bitmap(ranks, 1);
        bitmap[rank_id] = 0;
        Block config{};
        config.peer_count = ranks;
        config.words_per_peer = 1;
        config.qp_bitmap = bitmap.data();
        const int expected = scenario == 0 || scenario == 6                  ? ACLSHMEM_NOT_SUPPORTED :
                             scenario == 1 || scenario == 2 || scenario == 5 ? ACLSHMEM_INVALID_PARAM :
                                                                               ACLSHMEM_INVALID_VALUE;
        // Only rank 0 is invalid: every other PE must still return the same error.
        if (rank_id == 0) {
            if (scenario == 0)
                config.version = 2;
            if (scenario == 1)
                config.struct_size = 63;
            if (scenario == 2)
                config.reserved[std::size(config.reserved) - 1] = 1;
            if (scenario == 3)
                config.peer_count = ranks + 1;
            if (scenario == 4)
                bitmap[rank_id] = 1;
            if (scenario == 5)
                config.qp_bitmap = nullptr;
            if (scenario == 6)
                attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
            if (scenario == 7)
                bitmap[1] = 0x11;
            if (scenario == 8)
                bitmap[1] = 8;
            if (scenario == 9)
                config.words_per_peer = 0;
        }
        if constexpr (std::is_same_v<Block, aclshmem_udma_qp_config_t>) {
            attr.runtime_config.udma_qp_config = &config;
        } else {
            attr.runtime_config.rdma_qp_config = &config;
        }
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), expected) << scenario;
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
    }
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

TEST(TestInitAPI, TestSparseRdmaConfigRejectsSinglePeInvalidBlocks)
{
#ifdef ACLSHMEM_RDMA_V2_SUPPORT
    if (test_gnpu_num < 2)
        GTEST_SKIP() << "Two NPUs required";
    test_mutil_task(
        [](int rank, int ranks, uint64_t size) {
            test_sparse_qp_config_invalid<aclshmem_rdma_qp_config_t>(rank, ranks, size, ACLSHMEM_DATA_OP_ROCE);
        },
        16UL * 1024 * 1024, 2);
#else
    GTEST_SKIP() << "RDMA v2 required";
#endif
}

TEST(TestInitAPI, TestSparseUdmaConfigRejectsSinglePeInvalidBlocks)
{
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
    if (test_gnpu_num < 2) {
        GTEST_SKIP() << "Two NPUs required";
    }
    test_mutil_task(
        [](int rank, int ranks, uint64_t size) {
            test_sparse_qp_config_invalid<aclshmem_udma_qp_config_t>(rank, ranks, size, ACLSHMEM_DATA_OP_UDMA);
        },
        16UL * 1024 * 1024, 2);
#else
    GTEST_SKIP() << "Direct UDMA required";
#endif
}

void test_udma_sparse_config_asymmetric(int rank, int ranks, uint64_t heap_size)
{
    const uint32_t device = rank % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attr{};
    ASSERT_EQ(test_set_attr(rank, ranks, heap_size, test_global_ipport, &attr), ACLSHMEM_SUCCESS);
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
    attr.runtime_config.udma_qp_num = 4;
    std::vector<uint64_t> words(ranks, 5);
    words[rank] = 0;
    aclshmem_udma_qp_config_t config{};
    config.peer_count = ranks;
    config.words_per_peer = 1;
    config.qp_bitmap = words.data();
    // Rank 0 selects QP0/QP2, while other PEs default to all four QPs.
    if (rank == 0) {
        attr.runtime_config.udma_qp_config = &config;
    }
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

TEST(TestInitAPI, TestUdmaSparseConfigRejectsAsymmetricMixedIntent)
{
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
    if (test_gnpu_num < 2) {
        GTEST_SKIP() << "Two NPUs required";
    }
    test_mutil_task(test_udma_sparse_config_asymmetric, 16UL * 1024 * 1024, 2);
#else
    GTEST_SKIP() << "Direct UDMA required";
#endif
}

TEST(TestInitAPI, TestSparseQpConfigPreservesMultiwordIndices)
{
    shm::transport::QpBitmapConfig bitmap;
    bitmap.specified = true;
    bitmap.peerCount = 2;
    bitmap.wordsPerPeer = 17;
    bitmap.words.resize(34, 0);
    bitmap.words[17] = 1 | (uint64_t{1} << 63);
    bitmap.words[18] = 1 | (uint64_t{1} << 36);
    bitmap.words[32] = uint64_t{1} << 63;
    bitmap.words[33] = 1;
    EXPECT_EQ(
        shm::transport::BuildSelectedQpIndices(bitmap, 1, 1025), (std::vector<uint32_t>{0, 63, 64, 100, 1023, 1024}));
    EXPECT_TRUE(shm::transport::BuildSelectedQpIndices(bitmap, 0, 1025).empty());
}

#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
void test_sparse_qp_count_mismatch(int rank_id, int ranks, uint64_t heap_size)
{
    const uint32_t device = rank_id % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attr{};
    test_set_attr(rank_id, ranks, heap_size, test_global_ipport, &attr);
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
    attr.runtime_config.udma_qp_num = rank_id == 0 ? 4 : 8;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

#endif

TEST(TestInitAPI, TestSparseQpConfigRejectsMismatchedLogicalQ)
{
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
    if (test_gnpu_num < 2) {
        GTEST_SKIP() << "Two NPUs required";
    }
    test_mutil_task(test_sparse_qp_count_mismatch, 16UL * 1024 * 1024, test_gnpu_num);
#else
    GTEST_SKIP() << "Direct UDMA on Ascend950 required";
#endif
}

void test_runtime_qp_count_single_pe(int rank_id, uint64_t local_mem_size, data_op_engine_type_t engine)
{
    const uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device_id), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    for (uint32_t requested : {1U, 4U, ACLSHMEM_MAX_QP_NUM}) {
        ASSERT_EQ(aclshmemx_set_qp_num(engine, 8), ACLSHMEM_SUCCESS);
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
        if (engine == ACLSHMEM_DATA_OP_UDMA) {
            ASSERT_EQ(aclshmemx_set_qp_net_layer(engine, 2, ACLSHMEM_NET_LAYER_1), ACLSHMEM_SUCCESS);
        }
#endif
        auto attr = std::make_unique<aclshmemx_init_attr_t>();
        test_set_attr(0, 1, local_mem_size, runtime_qp_local_endpoint(rank_id).c_str(), attr.get());
        attr->option_attr.data_op_engine_type = engine;
        if (engine == ACLSHMEM_DATA_OP_UDMA) {
            attr->runtime_config.udma_qp_num = requested;
        } else {
            attr->runtime_config.rdma_qp_num = requested;
        }
        ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, attr.get()), ACLSHMEM_SUCCESS);
        // The getter must use the successful engine snapshot, not the caller's mutable attr.
        attr->option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_SDMA;
        uint32_t q = 0;
        EXPECT_EQ(aclshmemx_get_qp_num(engine, &q), ACLSHMEM_SUCCESS);
        EXPECT_EQ(q, requested);
        attr.reset();
        EXPECT_EQ(aclshmemx_get_qp_num(engine, &q), ACLSHMEM_SUCCESS);
        EXPECT_EQ(q, requested);
        EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &q), ACLSHMEM_NOT_SUPPORTED);
        ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    }
    EXPECT_EQ(aclrtResetDevice(device_id), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

TEST(TestInitAPI, TestRuntimeQpCountSinglePeUdma)
{
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
    test_mutil_task(
        [](int rank, int, uint64_t size) { test_runtime_qp_count_single_pe(rank, size, ACLSHMEM_DATA_OP_UDMA); },
        1024UL * 1024UL * 1024, 1);
#else
    GTEST_SKIP() << "Direct Ascend950 UDMA required";
#endif
}

TEST(TestInitAPI, TestRuntimeQpCountSinglePeRdma)
{
#if defined(ACLSHMEM_RDMA_V2_SUPPORT)
    test_mutil_task(
        [](int rank, int, uint64_t size) { test_runtime_qp_count_single_pe(rank, size, ACLSHMEM_DATA_OP_ROCE); },
        1024UL * 1024UL * 1024, 1);
#else
    GTEST_SKIP() << "RDMA v2 required";
#endif
}

void test_runtime_qp_count_two_pe_sdma(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    const uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device_id), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    ASSERT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_SDMA, rank_id == 0 ? 4 : 2), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attr{};
    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attr);
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_SDMA;
    // Different sources on each PE resolve to the same Q.
    attr.runtime_config.sdma_qp_num = rank_id == 0 ? 2 : 0;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
    uint32_t q = 0;
    EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &q), ACLSHMEM_SUCCESS);
    EXPECT_EQ(q, 2U);
    EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device_id), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

TEST(TestInitAPI, TestRuntimeQpCountTwoPeSdma)
{
    if (test_gnpu_num < 2 || test_first_rank != 0 || test_global_ranks != test_gnpu_num) {
        GTEST_SKIP() << "Two local NPUs and a single-host runner required";
    }
    test_mutil_task(
        [](int rank, int, uint64_t bytes) { test_runtime_qp_count_two_pe_sdma(rank, 2, bytes); }, 64UL * 1024 * 1024,
        2);
}

void test_runtime_qp_count_invalid(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    const uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device_id), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    ASSERT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 4), ACLSHMEM_SUCCESS);
    for (int engine = 0; engine < 3; ++engine) {
        aclshmemx_init_attr_t attr{};
        test_set_attr(0, 1, local_mem_size, runtime_qp_local_endpoint(rank_id).c_str(), &attr);
        if (engine == 0) {
            attr.runtime_config.sdma_qp_num = ACLSHMEM_MAX_AIV_PER_NPU + 1;
        } else if (engine == 1) {
            attr.runtime_config.udma_qp_num = ACLSHMEM_MAX_QP_NUM + 1;
        } else {
            attr.runtime_config.rdma_qp_num = ACLSHMEM_MAX_QP_NUM + 1;
        }
#if !defined(ACLSHMEM_RDMA_V2_SUPPORT)
        const int expected = engine == 2 ? ACLSHMEM_NOT_SUPPORTED : ACLSHMEM_INVALID_VALUE;
#else
        const int expected = ACLSHMEM_INVALID_VALUE;
#endif
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), expected);
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
        uint32_t q = 0;
        EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &q), ACLSHMEM_SUCCESS);
        EXPECT_EQ(q, 4U);
    }
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device_id), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

TEST(TestInitAPI, TestRuntimeQpCountRejectsInvalidWithoutChangingPreset)
{
    test_mutil_task(test_runtime_qp_count_invalid, 1024UL * 1024UL * 1024, 1);
}

TEST(TestInitAPI, TestRuntimeQpCountDefaultEndpointMembershipChange)
{
    if (test_first_rank != 0 || test_global_ranks != test_gnpu_num || test_gnpu_num < 2) {
        GTEST_SKIP() << "Two local participants and a single-host runner required";
    }
    int ready[2];
    ASSERT_EQ(pipe(ready), 0);
    test_mutil_task(
        [&](int rank, int, uint64_t bytes) {
            ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
            aclshmemx_init_attr_t attr{};
            ASSERT_EQ(test_set_attr(rank, 2, bytes, test_global_ipport, &attr), ACLSHMEM_SUCCESS);
            attr.option_attr.shm_init_timeout = 10;
            attr.option_attr.control_operation_timeout = 10;
            if (rank == 0) {
                close(ready[0]);
                attr.n_pes = 1;
                ASSERT_EQ(aclshmemi_bootstrap_init(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
                EXPECT_EQ(g_boot_handle.session_magic, SHMEMI_DEFAULT_CONN_MAGIC);
                ASSERT_EQ(aclshmemi_bootstrap_finalize(), ACLSHMEM_SUCCESS);
                // PE1 starts only after the single-PE service has closed completely.
                const char token = 1;
                ASSERT_EQ(write(ready[1], &token, sizeof(token)), sizeof(token));
                close(ready[1]);
                attr.n_pes = 2;
            } else {
                close(ready[1]);
                pollfd descriptor{ready[0], POLLIN, 0};
                ASSERT_EQ(poll(&descriptor, 1, 20000), 1);
                char token = 0;
                ASSERT_EQ(read(ready[0], &token, sizeof(token)), sizeof(token));
                close(ready[0]);
            }
            ASSERT_EQ(aclshmemi_bootstrap_init(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
            EXPECT_EQ(g_boot_handle.session_magic, SHMEMI_DEFAULT_CONN_MAGIC);
            int ranks[2] = {-1, -1};
            ASSERT_EQ(g_boot_handle.allgather(&rank, ranks, sizeof(rank), &g_boot_handle), ACLSHMEM_SUCCESS);
            EXPECT_EQ(ranks[0], 0);
            EXPECT_EQ(ranks[1], 1);
            ASSERT_EQ(g_boot_handle.barrier(&g_boot_handle), ACLSHMEM_SUCCESS);
            EXPECT_EQ(aclshmemi_bootstrap_finalize(), ACLSHMEM_SUCCESS);
        },
        64UL * 1024 * 1024, 2);
    close(ready[0]);
    close(ready[1]);
}

void test_runtime_qp_count_collective_retry_new_endpoint(int rank, int, uint64_t bytes)
{
    const int device = rank % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attr{};
    ASSERT_EQ(test_set_attr(rank, 2, bytes, test_global_ipport, &attr), ACLSHMEM_SUCCESS);
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
#endif
    attr.runtime_config.udma_qp_num = rank == 0 ? ACLSHMEM_MAX_QP_NUM + 1 : 4;
    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_INVALID_VALUE);
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(30));
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
    // Retry on a distinct endpoint; DEFAULT does not isolate overlapping attempts.
    const auto retry_endpoint = runtime_qp_next_endpoint(attr.ip_port);
    ASSERT_LT(retry_endpoint.size(), sizeof(attr.ip_port));
    std::snprintf(attr.ip_port, sizeof(attr.ip_port), "%s", retry_endpoint.c_str());
    attr.runtime_config.udma_qp_num = 4;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
    ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

TEST(TestInitAPI, TestRuntimeQpCountCollectiveFailureAndRetryWithNewEndpoint)
{
    if (test_gnpu_num < 2 || test_first_rank != 0 || test_global_ranks != test_gnpu_num) {
        GTEST_SKIP() << "Two local NPUs and a single-host runner required";
    }
    test_mutil_task(test_runtime_qp_count_collective_retry_new_endpoint, 64UL * 1024 * 1024, 2);
}

void test_runtime_qp_count_relay(int rank, int ranks, uint64_t bytes)
{
    const int device = rank % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attr{};
    ASSERT_EQ(
        test_set_attr(
            ranks == 1 ? 0 : rank, ranks, bytes,
            ranks == 1 ? runtime_qp_local_endpoint(rank).c_str() : test_global_ipport, &attr),
        ACLSHMEM_SUCCESS);
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
    attr.runtime_config.udma_qp_num = 4;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_NOT_SUPPORTED);
    const auto retry_endpoint = runtime_qp_next_endpoint(attr.ip_port);
    ASSERT_LT(retry_endpoint.size(), sizeof(attr.ip_port));
    std::snprintf(attr.ip_port, sizeof(attr.ip_port), "%s", retry_endpoint.c_str());
    attr.runtime_config.udma_qp_num = 1;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
    uint32_t q = 0;
    EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &q), ACLSHMEM_SUCCESS);
    EXPECT_EQ(q, 1U);
    // Keep A alive while B independently validates its relay count.
    aclshmemx_init_attr_t second{};
    ASSERT_EQ(test_set_attr(ranks == 1 ? 0 : rank, ranks, bytes, "tcp://127.0.0.1:0", &second), ACLSHMEM_SUCCESS);
    second.instance_id = 1;
    second.comm_args = nullptr;
    second.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
    second.runtime_config.udma_qp_num = 4;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &second), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_STREQ(second.ip_port, "tcp://127.0.0.1:0");
    ASSERT_EQ(aclshmemx_instance_ctx_set(0), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_IS_INITIALIZED);
    EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &q), ACLSHMEM_SUCCESS);
    EXPECT_EQ(q, 1U);
    EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_SDMA, &q), ACLSHMEM_NOT_SUPPORTED);
    // Instance 2 maps to a fresh DEFAULT endpoint; do not reuse the failed instance 1 endpoint.
    second.instance_id = 2;
    second.runtime_config.udma_qp_num = 1;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &second), ACLSHMEM_SUCCESS);
    for (uint64_t id : {0UL, 2UL, 0UL}) {
        ASSERT_EQ(aclshmemx_instance_ctx_set(id), ACLSHMEM_SUCCESS);
        EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &q), ACLSHMEM_SUCCESS);
        EXPECT_EQ(q, 1U);
    }
    EXPECT_EQ(aclshmemx_finalize(2), ACLSHMEM_SUCCESS);
    ASSERT_EQ(aclshmemx_instance_ctx_set(0), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &q), ACLSHMEM_SUCCESS);
    EXPECT_EQ(q, 1U);
    EXPECT_EQ(aclshmemx_finalize(0), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

TEST(TestInitAPI, TestRuntimeQpCountRelaySinglePe)
{
#if defined(ACLSHMEM_SOC_950) && defined(ACLSHMEM_RELAY_SUPPORT)
    ScopedEnv ports("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());
    test_mutil_task(
        [](int rank, int, uint64_t bytes) { test_runtime_qp_count_relay(rank, 1, bytes); }, 64UL * 1024 * 1024, 1);
#else
    GTEST_SKIP() << "Ascend950 relay build required";
#endif
}

TEST(TestInitAPI, TestRuntimeQpCountRelayTwoPe)
{
#if defined(ACLSHMEM_SOC_950) && defined(ACLSHMEM_RELAY_SUPPORT)
    ScopedEnv ports("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());
    if (test_gnpu_num < 2 || test_first_rank != 0 || test_global_ranks != test_gnpu_num) {
        GTEST_SKIP() << "Two local NPUs and a single-host runner required";
    }
    test_mutil_task(
        [](int rank, int, uint64_t bytes) { test_runtime_qp_count_relay(rank, 2, bytes); }, 64UL * 1024 * 1024, 2);
#else
    GTEST_SKIP() << "Ascend950 relay build required";
#endif
}

// 解码拒绝：未知 version（格式号 >3、已知格式但尺寸不符、负数、垃圾值）。校验发生在 bootstrap
// 之前，回环地址不会被触碰；设备操作放在 fork 子进程中按公式选卡，避免主进程执行 aclrt 接口
// 后毒害后续子进程的 setdevice（issue #276）。
void test_runtime_config_rejects_unknown_version(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    for (int32_t bad_version :
         {0x00040000, (2 << 16) + 24, (3 << 16) + 184, (3 << 16) + 248, (3 << 16) + 504, (4 << 16) + 512,
          (5 << 16) + 512, -1, 0x7FFFFFFF}) {
        aclshmemx_init_attr_t attr{};
        test_set_attr(rank_id, 1, local_mem_size, "tcp://127.0.0.1:0", &attr);
        attr.option_attr.version = bad_version;
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_INVALID_PARAM)
            << "version=" << bad_version;
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED) << "version=" << bad_version;
    }

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

TEST(TestInitAPI, TestRuntimeConfigRejectsUnknownVersion)
{
    const int process_count = 1;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_runtime_config_rejects_unknown_version, local_mem_size, process_count);
}

// 解码拒绝：当前格式下 reserved 必须全零。
void test_runtime_config_rejects_non_zero_reserved(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    for (int slot : {0, 7}) {
        aclshmemx_init_attr_t attr{};
        test_set_attr(rank_id, 1, local_mem_size, "tcp://127.0.0.1:0", &attr);
        attr.runtime_config.reserved[slot] = 1;
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_INVALID_PARAM)
            << "reserved slot=" << slot;
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED) << "reserved slot=" << slot;
    }

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

TEST(TestInitAPI, TestRuntimeConfigRejectsNonZeroReserved)
{
    const int process_count = 1;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_runtime_config_rejects_non_zero_reserved, local_mem_size, process_count);
}

// 解码拒绝：三态枚举取值必须在 {0,1,2} 内。
void test_runtime_config_rejects_invalid_state_value(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    aclshmemx_init_attr_t attr{};
    test_set_attr(rank_id, 1, local_mem_size, "tcp://127.0.0.1:0", &attr);
    attr.runtime_config.udma_shared_jetty = static_cast<aclshmem_config_state_t>(7);
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_INVALID_PARAM);
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

TEST(TestInitAPI, TestRuntimeConfigRejectsInvalidStateValue)
{
    const int process_count = 1;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_runtime_config_rejects_invalid_state_value, local_mem_size, process_count);
}

// 历史值集合（memset-0 / 旧头 NSDMI / 旧 helper / 未修 helper 对新头重编译）均按 120 字节
// 旧前缀解释，runtime_config 视为全 DEFAULT，init 应成功（MTE 引擎，无需 UDMA 数据面）。
void test_runtime_config_legacy_versions_init(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    for (int32_t legacy_version :
         {0, (1 << 16) + 24, (1 << 16) + 120, (1 << 16) + 184,
          static_cast<int32_t>((1 << 16) + sizeof(aclshmemx_init_attr_t))}) {
        aclshmemx_init_attr_t attr{};
        test_set_attr(rank_id, 1, local_mem_size, test_global_ipport, &attr);
        attr.option_attr.version = legacy_version;
        attr.timeout_config.sync_timeout_us = UINT32_MAX; // Legacy layouts must not read the tail.
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS)
            << "legacy version=" << legacy_version;
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_IS_INITIALIZED);
        EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    }

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

TEST(TestInitAPI, TestRuntimeConfigLegacyVersionsInitAsDefault)
{
    const int process_count = 1;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_runtime_config_legacy_versions_init, local_mem_size, process_count);
}

// 格式 3 + 显式 DISABLED：格式 3 接受路径（DEFAULT 全链路由存量 UT 隐式覆盖）。
void test_runtime_config_explicit_disabled_init(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    aclshmemx_init_attr_t attr{};
    test_set_attr(rank_id, 1, local_mem_size, test_global_ipport, &attr);
    attr.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DISABLED;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

TEST(TestInitAPI, TestRuntimeConfigExplicitDisabledInit)
{
    const int process_count = 1;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_runtime_config_explicit_disabled_init, local_mem_size, process_count);
}

// 显式 ENABLED 的能力校验：缺 channel config API 时 init 应失败为 NOT_SUPPORTED 且不污染
// 进程配置（后续 DISABLED init 应成功）；有 API 时两个方向均成功。初始化前库尚未加载，
// 因此先按需 LoadLibrary 再探符号（与库内 apply_runtime_config 相同口径）。
void test_runtime_config_enabled_capability(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    const bool apis_available =
        (shm::DlHcommApi::LoadLibrary() == ACLSHMEM_SUCCESS) && shm::DlHcommApi::HasChannelConfigApis();

    aclshmemx_init_attr_t attr{};
    test_set_attr(rank_id, 1, local_mem_size, test_global_ipport, &attr);
    attr.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_ENABLED;
    if (!apis_available) {
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_NOT_SUPPORTED);
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);

        // 失败路径不提交配置：显式 DISABLED 仍可成功 init。
        aclshmemx_init_attr_t disabled_attr{};
        test_set_attr(rank_id, 1, local_mem_size, test_global_ipport, &disabled_attr);
        disabled_attr.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DISABLED;
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &disabled_attr), ACLSHMEM_SUCCESS);
        EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    } else {
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_SUCCESS);
        EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    }

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

TEST(TestInitAPI, TestRuntimeConfigEnabledWithoutApisRejected)
{
    const int process_count = 1;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_runtime_config_enabled_capability, local_mem_size, process_count);
}

// 冻结语义：实例1 显式 ENABLED 成功后，实例2 显式 DISABLED 因冲突失败（DISABLED 不触发
// 能力校验，NOT_SUPPORTED 只能来自冻结分支）；改 ENABLED 重试成功；全部 finalize 后配置
// 复位，单实例 DISABLED 重新可用。
void test_runtime_config_frozen_across_instances(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    if (shm::DlHcommApi::LoadLibrary() != ACLSHMEM_SUCCESS || !shm::DlHcommApi::HasChannelConfigApis()) {
        // 缺 channel config API 的运行库无法进入"已冻结的开启态"，冻结冲突场景不可达。
        GTEST_SKIP() << "requires the libhcomm channel config APIs";
    }

    // 实例 1：显式 ENABLED。
    aclshmemx_init_attr_t attr1{};
    test_set_attr(0, 1, local_mem_size, "tcp://127.0.0.1:0", &attr1);
    attr1.instance_id = 1;
    attr1.comm_args = nullptr;
    attr1.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_ENABLED;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr1), ACLSHMEM_SUCCESS);

    // 实例 2：显式 DISABLED 与冻结值冲突。
    aclshmemx_init_attr_t attr2{};
    test_set_attr(0, 1, local_mem_size, "tcp://127.0.0.1:0", &attr2);
    attr2.instance_id = 2;
    attr2.comm_args = nullptr;
    attr2.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DISABLED;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr2), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_EQ(aclshmemx_instance_ctx_get()->id, 1U);
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_IS_INITIALIZED);
    EXPECT_EQ(aclshmemx_instance_ctx_set(2), ACLSHMEM_INNER_ERROR);
    EXPECT_STREQ(attr2.ip_port, "tcp://127.0.0.1:0");

    // Retry instance 2 with a matching mode; the failed attempt preserves instance 1.
    aclshmemx_init_attr_t attr2_retry{};
    test_set_attr(0, 1, local_mem_size, "tcp://127.0.0.1:0", &attr2_retry);
    attr2_retry.instance_id = 2;
    attr2_retry.comm_args = nullptr;
    attr2_retry.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_ENABLED;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr2_retry), ACLSHMEM_SUCCESS);

    EXPECT_EQ(aclshmemx_finalize(2), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_finalize(1), ACLSHMEM_SUCCESS);

    // 最后一个实例 finalize 后配置复位：单实例显式 DISABLED 重新可用。
    aclshmemx_init_attr_t attr3{};
    test_set_attr(0, 1, local_mem_size, runtime_qp_local_endpoint(rank_id).c_str(), &attr3);
    attr3.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DISABLED;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr3), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

TEST(TestInitAPI, TestRuntimeConfigFrozenAcrossInstances)
{
    ScopedEnv env_port("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());

    const int process_count = 1;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_runtime_config_frozen_across_instances, local_mem_size, process_count);
}

TEST(TestInitAPI, TestSetQpNetLayerAndGetQpNumBeforeInit)
{
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 3), ACLSHMEM_SUCCESS);
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 0, ACLSHMEM_NET_LAYER_0), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 0, ACLSHMEM_NET_LAYER_1), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 0, ACLSHMEM_NET_LAYER_0), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 3, ACLSHMEM_NET_LAYER_0), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 2, ACLSHMEM_NET_LAYER_1), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 2, ACLSHMEM_NET_LAYER_DEFAULT), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 1, ACLSHMEM_NET_LAYER_2), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_EQ(
        aclshmemx_set_qp_net_layer(
            ACLSHMEM_DATA_OP_UDMA, 1, static_cast<aclshmemx_net_layer_t>(ACLSHMEM_NET_LAYER_3 + 1U)),
        ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_SDMA, 0, ACLSHMEM_NET_LAYER_0), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 5), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 0, ACLSHMEM_NET_LAYER_DEFAULT), ACLSHMEM_SUCCESS);
#else
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 0, ACLSHMEM_NET_LAYER_0), ACLSHMEM_NOT_SUPPORTED);
#endif

    uint32_t qp_num = 0;
    EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &qp_num), ACLSHMEM_SUCCESS);
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
    EXPECT_EQ(qp_num, 5U);
#else
    EXPECT_EQ(qp_num, 3U);
#endif
    EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, nullptr), ACLSHMEM_INVALID_VALUE);

    aclshmemx_net_layer_t net_layer = ACLSHMEM_NET_LAYER_3;
    EXPECT_EQ(aclshmemx_get_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 1, 0, &net_layer), ACLSHMEM_NOT_INITED);
    EXPECT_EQ(net_layer, ACLSHMEM_NET_LAYER_3);
    EXPECT_EQ(aclshmemx_get_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 1, 0, nullptr), ACLSHMEM_INVALID_VALUE);
    EXPECT_EQ(aclshmemx_get_qp_net_layer(ACLSHMEM_DATA_OP_SDMA, 1, 0, &net_layer), ACLSHMEM_NOT_SUPPORTED);

    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1), ACLSHMEM_SUCCESS);
}

TEST(TestInitAPI, TestShmemInit)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_init, local_mem_size, process_count);
}

TEST(TestInitAPI, TestQpReconfigurationAfterLastFinalize)
{
    constexpr int process_count = 1;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_qp_reconfiguration_after_last_finalize, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemInitHugePool)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 38 * 1024UL * 1024UL * 1024;
    test_mutil_task(test_shmem_init_huge_pool, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemInitErrorInvalidRankId)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_init_invalid_rank_id, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemInitErrorInvalidNRanks)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_init_invalid_n_ranks, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemInitErrorRankIdOversize)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_init_rank_id_over_size, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemInitErrorZeroMem)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 0;
    test_mutil_task(test_aclshmem_init_zero_mem, local_mem_size, process_count);
}

TEST(TestInitAPI, TestInfoGetVersion)
{
    int major = 0;
    int minor = 0;
    aclshmem_info_get_version(&major, &minor);
    EXPECT_EQ(major, ACLSHMEM_MAJOR_VERSION);
    EXPECT_EQ(minor, ACLSHMEM_MINOR_VERSION);
}

TEST(TestInitAPI, TestInfoGetVersionNull)
{
    int major = 0;
    aclshmem_info_get_version(&major, nullptr);
    EXPECT_EQ(major, 0);
}

TEST(TestInitAPI, TestInfoGetName)
{
    char name[256];
    aclshmem_info_get_name(name);
    EXPECT_TRUE(strlen(name) > 0);

    std::string expect = "ACLSHMEM v" + std::to_string(ACLSHMEM_VENDOR_MAJOR_VER) + "." +
                         std::to_string(ACLSHMEM_VENDOR_MINOR_VER) + "." +
                         std::to_string(ACLSHMEM_VENDOR_PATCH_VER).c_str();
    for (size_t i = 0; i < expect.length(); i++) {
        EXPECT_EQ(expect[i], name[i]);
    }
}

TEST(TestInitAPI, TestInfoGetNameNull)
{
    char* input = nullptr;
    aclshmem_info_get_name(input);
    EXPECT_EQ(input, nullptr);
}

TEST(TestInitAPI, TestShmemSetLogLevel)
{
    auto ret = aclshmemx_set_log_level(aclshmem_log::DEBUG_LEVEL);
    EXPECT_EQ(ret, 0);

    char* original_log_level = NULL;
    const char* env_val = getenv("SHMEM_LOG_LEVEL");
    if (env_val != NULL) {
        original_log_level = strdup(env_val);
    }

    setenv("SHMEM_LOG_LEVEL", "DEBUG", 1);
    EXPECT_EQ(aclshmemx_set_log_level(-1), 0);

    setenv("SHMEM_LOG_LEVEL", "INFO", 1);
    EXPECT_EQ(aclshmemx_set_log_level(-1), 0);

    setenv("SHMEM_LOG_LEVEL", "WARN", 1);
    EXPECT_EQ(aclshmemx_set_log_level(-1), 0);

    setenv("SHMEM_LOG_LEVEL", "ERROR", 1);
    EXPECT_EQ(aclshmemx_set_log_level(-1), 0);

    setenv("SHMEM_LOG_LEVEL", "FATAL", 1);
    EXPECT_EQ(aclshmemx_set_log_level(-1), 0);

    unsetenv("SHMEM_LOG_LEVEL");
    if (original_log_level != NULL) {
        setenv("SHMEM_LOG_LEVEL", original_log_level, 1);
        free(original_log_level);
        original_log_level = NULL;
    }
}

TEST(TestExceptionReportAPI, TestReportNoPending)
{
    EXPECT_FALSE(aclshmemi_exception_report_pending());
    EXPECT_EQ(aclshmemx_report_exception(), ACLSHMEM_SUCCESS);
}

TEST(TestExceptionReportAPI, TestEnableReport)
{
    EXPECT_EQ(aclshmemx_enable_exception_report(nullptr, ACLSHMEMX_EXCEPTION_REPORT_INFO), ACLSHMEM_SUCCESS);
    EXPECT_FALSE(aclshmemi_exception_report_pending());
    aclshmemi_exception_report_finalize();

    EXPECT_EQ(
        aclshmemx_enable_exception_report(shm::exception_report_test_callback, ACLSHMEMX_EXCEPTION_REPORT_DEBUG),
        ACLSHMEM_SUCCESS);
    EXPECT_FALSE(aclshmemi_exception_report_pending());
    aclshmemi_exception_report_finalize();

    EXPECT_EQ(
        aclshmemx_enable_exception_report(
            nullptr, static_cast<aclshmemx_exception_report_level_t>(ACLSHMEMX_EXCEPTION_REPORT_DEBUG + 1)),
        ACLSHMEM_INVALID_PARAM);
}

TEST(TestExceptionReportAPI, TestReportSnapshotWatermark)
{
    aclshmemi_exception_report_finalize();
    EXPECT_FALSE(aclshmemi_exception_report_record_snapshot(1, 2, 3, 4, 5));
    EXPECT_FALSE(aclshmemi_exception_report_pending());

    EXPECT_EQ(aclshmemx_enable_exception_report(nullptr, ACLSHMEMX_EXCEPTION_REPORT_INFO), ACLSHMEM_SUCCESS);
    EXPECT_TRUE(aclshmemi_exception_report_record_snapshot(10, 20, 30, 40, 50));
    EXPECT_TRUE(aclshmemi_exception_report_pending());
    EXPECT_EQ(aclshmemx_report_exception(), ACLSHMEM_SUCCESS);
    EXPECT_FALSE(aclshmemi_exception_report_pending());

    EXPECT_TRUE(aclshmemi_exception_report_record_snapshot(11, 21, 31, 41, 51));
    EXPECT_TRUE(aclshmemi_exception_report_pending());
    aclshmemi_exception_report_finalize();
}

TEST(TestExceptionReportAPI, TestReportKeepsUdmaReporterForCompositeMasks)
{
    aclshmemi_exception_report_finalize();
    const int old_npes = g_state.npes;
    g_state.npes = 2;

    const data_op_engine_type_t masks_with_udma[] = {
        ACLSHMEM_DATA_OP_UDMA,
        static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_SDMA),
        static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_ROCE),
        static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_SDMA | ACLSHMEM_DATA_OP_ROCE),
    };

    for (auto mask : masks_with_udma) {
        EXPECT_EQ(aclshmemi_exception_report_apply_deferred_config(mask), ACLSHMEM_SUCCESS);
        aclshmemi_exception_report_context_t context{};
        aclshmemi_exception_report_save_context(context);
        EXPECT_EQ(context.enabled_engines, 0U);
        aclshmemi_exception_report_finalize();
    }

    EXPECT_EQ(aclshmemx_enable_exception_report(nullptr, ACLSHMEMX_EXCEPTION_REPORT_INFO), ACLSHMEM_SUCCESS);
    EXPECT_EQ(
        aclshmemi_exception_report_apply_deferred_config(
            static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_ROCE)),
        ACLSHMEM_SUCCESS);
    aclshmemi_exception_report_context_t context{};
    aclshmemi_exception_report_save_context(context);
    EXPECT_EQ(context.enabled_engines, 0U);
    aclshmemi_exception_report_finalize();

    EXPECT_EQ(aclshmemx_enable_exception_report(nullptr, ACLSHMEMX_EXCEPTION_REPORT_DEBUG), ACLSHMEM_SUCCESS);
    for (auto mask : masks_with_udma) {
        EXPECT_EQ(aclshmemi_exception_report_apply_deferred_config(mask), ACLSHMEM_SUCCESS);
        aclshmemi_exception_report_context_t debug_context{};
        aclshmemi_exception_report_save_context(debug_context);
        EXPECT_EQ(debug_context.enabled_engines, static_cast<uint32_t>(ACLSHMEM_DATA_OP_UDMA));
    }
    aclshmemi_exception_report_finalize();

    EXPECT_EQ(aclshmemx_enable_exception_report(nullptr, ACLSHMEMX_EXCEPTION_REPORT_DEBUG), ACLSHMEM_SUCCESS);
    EXPECT_EQ(
        aclshmemi_exception_report_apply_deferred_config(
            static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_SDMA | ACLSHMEM_DATA_OP_ROCE)),
        ACLSHMEM_SUCCESS);
    aclshmemi_exception_report_context_t debug_context{};
    aclshmemi_exception_report_save_context(debug_context);
    EXPECT_EQ(debug_context.enabled_engines, 0U);

    g_state.npes = old_npes;
    aclshmemi_exception_report_finalize();
}

TEST(TestExceptionReportAPI, TestReportRecomputesUdmaReporterAfterLateDebugEnable)
{
    aclshmemi_exception_report_finalize();
    const int old_npes = g_state.npes;
    g_state.npes = 2;

    const auto requested_engines = static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_ROCE);
    EXPECT_EQ(aclshmemi_exception_report_apply_deferred_config(requested_engines), ACLSHMEM_SUCCESS);
    aclshmemi_exception_report_context_t context{};
    aclshmemi_exception_report_save_context(context);
    EXPECT_EQ(context.requested_engines, static_cast<uint32_t>(requested_engines));
    EXPECT_EQ(context.enabled_engines, 0U);

    EXPECT_EQ(aclshmemx_enable_exception_report(nullptr, ACLSHMEMX_EXCEPTION_REPORT_DEBUG), ACLSHMEM_SUCCESS);
    aclshmemi_exception_report_context_t debug_context{};
    aclshmemi_exception_report_save_context(debug_context);
    EXPECT_EQ(debug_context.requested_engines, static_cast<uint32_t>(requested_engines));
    EXPECT_EQ(debug_context.enabled_engines, static_cast<uint32_t>(ACLSHMEM_DATA_OP_UDMA));

    g_state.npes = old_npes;
    aclshmemi_exception_report_finalize();
}

TEST(TestExceptionReportAPI, TestReportSkipsUdmaReporterForSinglePeDebug)
{
    aclshmemi_exception_report_finalize();
    const int old_npes = g_state.npes;
    g_state.npes = 1;

    EXPECT_EQ(aclshmemx_enable_exception_report(nullptr, ACLSHMEMX_EXCEPTION_REPORT_DEBUG), ACLSHMEM_SUCCESS);
    EXPECT_EQ(
        aclshmemi_exception_report_apply_deferred_config(
            static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_ROCE)),
        ACLSHMEM_SUCCESS);
    aclshmemi_exception_report_context_t context{};
    aclshmemi_exception_report_save_context(context);
    EXPECT_EQ(context.enabled_engines, 0U);

    g_state.npes = old_npes;
    aclshmemi_exception_report_finalize();
}

TEST(TestExceptionReportAPI, TestReportSavesAndRestoresUdmaInfoAddress)
{
    aclshmemi_exception_report_finalize();

    constexpr uint64_t udma_info_address = 0x12345000ULL;
    aclshmemi_exception_report_set_udma_info_address(udma_info_address);
    aclshmemi_exception_report_context_t context{};
    aclshmemi_exception_report_save_context(context);
    EXPECT_EQ(context.udma_info_address, udma_info_address);

    aclshmemi_exception_report_set_udma_info_address(0);
    EXPECT_EQ(aclshmemi_exception_report_udma_info_address(), 0U);

    aclshmemi_exception_report_restore_context(context);
    EXPECT_EQ(aclshmemi_exception_report_udma_info_address(), udma_info_address);

    aclshmemi_exception_report_finalize();
}

TEST(TestInitAPI, TestShmemInitAlias)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_shmem_init, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemExternLog)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_extern_logger, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemRepeatInit)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_repeatedly_init, local_mem_size, process_count);
}

void test_delayed_pe_shmem_init(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    alarm(600);
    const int device_id = rank_id % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device_id), ACL_SUCCESS);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attributes{};
    ASSERT_EQ(test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes), ACLSHMEM_SUCCESS);

    attributes.option_attr.shm_init_timeout = 180;
    attributes.option_attr.control_operation_timeout = 180;
    if (rank_id == 1) {
        std::this_thread::sleep_for(std::chrono::seconds(100));
    }
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device_id), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
    alarm(0);
}

TEST(TestInitAPI, TestShmemInitWithDelayedPe)
{
    if (test_gnpu_num < 2 || test_first_rank != 0 || test_global_ranks != test_gnpu_num) {
        GTEST_SKIP() << "At least two local PEs on a single host required";
    }
    test_mutil_task(test_delayed_pe_shmem_init, 1024UL * 1024UL * 1024, test_gnpu_num);
}

void test_shmem_get_uniqueid_and_init(int rank_id, int n_ranks, uint64_t local_mem_size, aclshmemx_uniqueid_t& uid)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;

    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);

    aclshmemx_init_attr_t attr;
    int ret = aclshmemx_set_attr_uniqueid_args(rank_id, n_ranks, (int64_t)local_mem_size, &uid, &attr);
    EXPECT_EQ(ret, ACLSHMEM_SUCCESS);

    EXPECT_EQ(attr.my_pe, rank_id);
    EXPECT_EQ(attr.n_pes, n_ranks);
    EXPECT_EQ(attr.local_mem_size, local_mem_size);
    EXPECT_NE(attr.comm_args, nullptr);

    ret = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
    EXPECT_EQ(ret, ACLSHMEM_SUCCESS);

    EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

TEST(TestInitAPI, TestShmemGetUniqueIdAndInit)
{
    const uint64_t local_mem_size = 64UL * 1024UL * 1024UL;
    const int process_count = test_gnpu_num;

    test_mutil_task_with_uid(test_shmem_get_uniqueid_and_init, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemInvalidIP)
{
    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_init_invalid_ip, local_mem_size, 1);
}

TEST(TestInitAPI, TestShmemCantAccess)
{
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;

    const char* worker_rank = std::getenv(cant_access_worker_rank_env);
    if (worker_rank != nullptr) {
        if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
            ADD_FAILURE() << "restore worker stdout failed: " << std::strerror(errno);
        }
        const int rank_id = std::atoi(worker_rank);
        if (rank_id < 0 || rank_id >= test_global_ranks) {
            ADD_FAILURE() << "invalid worker rank " << rank_id;
        } else {
            test_aclshmem_init_cant_access(rank_id, test_global_ranks, local_mem_size);
        }
        // The parent test process owns HBM leak checking, so the worker must not return to main.
        const bool failed = ::testing::Test::HasFailure();
        raise(failed ? SIGUSR2 : SIGUSR1);
        _exit(failed ? EXIT_FAILURE : cant_access_worker_success_exit_code);
    }

    const int process_count = test_gnpu_num;
    std::vector<std::string> visible_devices;
    const char* original_visible_devices = std::getenv("ASCEND_RT_VISIBLE_DEVICES");
    if (original_visible_devices != nullptr && original_visible_devices[0] != '\0') {
        visible_devices = split_env(original_visible_devices, ',');
        if (visible_devices.size() < static_cast<size_t>(process_count)) {
            GTEST_SKIP() << "ASCEND_RT_VISIBLE_DEVICES contains " << visible_devices.size()
                         << " devices, but the test requires " << process_count;
        }
        for (int i = 0; i < process_count; ++i) {
            if (visible_devices[static_cast<size_t>(i)].empty()) {
                GTEST_SKIP() << "ASCEND_RT_VISIBLE_DEVICES contains an empty device entry at index " << i;
            }
        }
    }

    const std::string global_ranks_arg = std::to_string(test_global_ranks);
    // An empty card range prevents the worker's pre-test HBM check from sampling any device.
    const std::string worker_gnpu_num_arg = "0";
    const std::string first_rank_arg = std::to_string(test_first_rank);
    const std::string first_npu_arg = std::to_string(test_first_npu);
    std::vector<pid_t> pids;
    pids.reserve(static_cast<size_t>(process_count));

    for (int i = 0; i < process_count; ++i) {
        const int rank_id = i + test_first_rank;
        const std::string rank_arg = std::to_string(rank_id);
        const std::string visible_device = visible_devices.empty() ?
                                               std::to_string(rank_id % test_gnpu_num + test_first_npu) :
                                               visible_devices[static_cast<size_t>(i)];

        pid_t pid = -1;
        {
            ScopedEnv visible_device_env("ASCEND_RT_VISIBLE_DEVICES", visible_device.c_str());
            ScopedEnv worker_rank_env(cant_access_worker_rank_env, rank_arg.c_str());
            ScopedEnv gtest_output_env("GTEST_OUTPUT", "");
            ScopedEnv gtest_shard_index_env("GTEST_SHARD_INDEX", "");
            ScopedEnv gtest_total_shards_env("GTEST_TOTAL_SHARDS", "");
            // Empty shard values are invalid integers, so remove them after ScopedEnv saves the originals.
            unsetenv("GTEST_SHARD_INDEX");
            unsetenv("GTEST_TOTAL_SHARDS");
            pid = fork();
            if (pid == 0) {
                const int null_fd = open("/dev/null", O_WRONLY);
                if (null_fd < 0 || dup2(null_fd, STDOUT_FILENO) < 0) {
                    if (null_fd >= 0) {
                        close(null_fd);
                    }
                    _exit(127);
                }
                close(null_fd);
                execl(
                    "/proc/self/exe", "/proc/self/exe", global_ranks_arg.c_str(), test_global_ipport,
                    worker_gnpu_num_arg.c_str(), first_rank_arg.c_str(), first_npu_arg.c_str(),
                    "--gtest_filter=TestInitAPI.TestShmemCantAccess", "--gtest_repeat=1", "--gtest_shuffle=0",
                    "--gtest_brief=1", static_cast<char*>(nullptr));
                _exit(127);
            }
        }

        if (pid < 0) {
            ADD_FAILURE() << "fork worker " << i << " failed: " << std::strerror(errno);
            terminate_cant_access_workers(pids);
            return;
        }
        pids.push_back(pid);
    }

    for (size_t i = 0; i < pids.size(); ++i) {
        int status = 0;
        pid_t wait_status;
        do {
            wait_status = waitpid(pids[i], &status, 0);
        } while (wait_status < 0 && errno == EINTR);

        if (wait_status < 0) {
            ADD_FAILURE() << "waitpid worker " << i << " failed: " << std::strerror(errno);
        } else if (WIFSIGNALED(status)) {
            if (WTERMSIG(status) != SIGUSR1) {
                ADD_FAILURE() << "worker " << i << " terminated by signal " << WTERMSIG(status);
            }
        } else if (!WIFEXITED(status) || WEXITSTATUS(status) != cant_access_worker_success_exit_code) {
            ADD_FAILURE() << "worker " << i << " exited with status " << (WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        }
    }
}

TEST(TestInitAPI, TestShmemMultiInstanceSingle)
{
    // 多实例默认模式所需环境变量，作用域结束自动还原
    ScopedEnv env_port("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());

    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_multi_instance_single, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemMultiInstanceMalloc)
{
    ScopedEnv env_port("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());

    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_multi_instance_malloc, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemMultiInstanceOverlap)
{
    ScopedEnv env_port("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());

    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_multi_instance_overlap, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemMultiInstanceInvalidId)
{
    ScopedEnv env_port("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());

    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmem_multi_instance_invalid_id, local_mem_size, process_count);
}

TEST(TestInitAPI, AbortPreservesOtherLiveInstance)
{
    if (test_gnpu_num < 2 || test_global_ranks != test_gnpu_num || test_first_rank != 0) {
        GTEST_SKIP() << "Requires all ranks on one host and at least two devices";
    }
    ScopedEnv env_port("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());
    test_mutil_task(
        [](int rank, int ranks, uint64_t bytes) {
            const int device = test_first_npu + rank;
            ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
            ASSERT_EQ(aclrtSetDevice(device), ACL_SUCCESS);
            ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);

            aclshmemx_init_attr_t world{};
            ASSERT_EQ(test_set_attr(rank, ranks, bytes, test_global_ipport, &world), ACLSHMEM_SUCCESS);
            world.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
            ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &world), ACLSHMEM_SUCCESS);
            ASSERT_EQ(aclshmem_team_n_pes(ACLSHMEM_TEAM_WORLD), ranks);

            constexpr uint64_t target = 2;
            std::vector<int> members;
            for (int pe = 0; pe < ranks; ++pe) {
                members.push_back(pe);
            }
            aclshmemx_init_attr_t other{};
            bool joined = false;
            ASSERT_EQ(multi_instance_init(rank, bytes, target, members, other, joined), ACLSHMEM_SUCCESS);
            ASSERT_TRUE(joined);

            // Explicitly select the abort target from the default context.
            ASSERT_EQ(aclshmemx_instance_ctx_set(0), ACLSHMEM_SUCCESS);
            ASSERT_EQ(aclshmemx_instance_ctx_set(target), ACLSHMEM_SUCCESS);
            ASSERT_EQ(aclshmemx_abort(), ACLSHMEM_SUCCESS);
            EXPECT_EQ(aclshmemx_instance_ctx_get()->id, 0U);
            EXPECT_NE(aclshmemx_instance_ctx_set(target), ACLSHMEM_SUCCESS);
            EXPECT_EQ(aclshmem_team_n_pes(ACLSHMEM_TEAM_WORLD), ranks);
            EXPECT_EQ(aclshmem_team_my_pe(ACLSHMEM_TEAM_WORLD), rank);
            void* ptr = aclshmem_malloc(1024);
            ASSERT_NE(ptr, nullptr);
            aclshmem_free(ptr);
            ASSERT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);

            EXPECT_EQ(aclrtResetDevice(device), ACL_SUCCESS);
            EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
        },
        256UL * 1024UL * 1024UL, test_gnpu_num);
}

void test_aclshmemx_finalize_active(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
#if defined(ACLSHMEM_RDMA_V2_SUPPORT)
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, 4), ACLSHMEM_SUCCESS);
#else
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, 1), ACLSHMEM_NOT_SUPPORTED);
#endif
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 4), ACLSHMEM_SUCCESS);

    uint64_t INSTANCE_ID = 1;
    aclshmemx_init_attr_t attr;
    std::vector<int> dev_list;
    for (int i = 0; i < n_ranks; ++i)
        dev_list.push_back(i);

    bool joined = false;
    int ret = multi_instance_init(rank_id, local_mem_size, INSTANCE_ID, dev_list, attr, joined);
    EXPECT_EQ(ret, ACLSHMEM_SUCCESS);

    if (joined) {
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_IS_INITIALIZED);
        EXPECT_EQ(attr.instance_id, INSTANCE_ID);
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, 2), ACLSHMEM_NOT_SUPPORTED);
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_NOT_SUPPORTED);

        EXPECT_EQ(aclshmemx_finalize(INSTANCE_ID), ACLSHMEM_SUCCESS);
#if defined(ACLSHMEM_RDMA_V2_SUPPORT)
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, 2), ACLSHMEM_SUCCESS);
#else
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, 1), ACLSHMEM_NOT_SUPPORTED);
#endif
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_SUCCESS);
    }

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

void test_aclshmemx_finalize_nonactive(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    if (n_ranks <= 1) {
        return;
    }

    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    uint64_t INSTANCE_ID2 = 2;
    aclshmemx_init_attr_t inst2_attr;
    std::vector<int> inst2_dev = {0, n_ranks - 1};
    bool joined2 = false;
    int ret2 = multi_instance_init(rank_id, local_mem_size, INSTANCE_ID2, inst2_dev, inst2_attr, joined2);
    EXPECT_EQ(ret2, ACLSHMEM_SUCCESS);

    uint64_t INSTANCE_ID4 = 4;
    aclshmemx_init_attr_t inst4_attr;
    std::vector<int> inst4_dev = {n_ranks - 2, n_ranks - 1};
    bool joined4 = false;
    int ret4 = multi_instance_init(rank_id, local_mem_size, INSTANCE_ID4, inst4_dev, inst4_attr, joined4);
    EXPECT_EQ(ret4, ACLSHMEM_SUCCESS);

    if (joined2 && joined4) {
        int status = aclshmemx_instance_ctx_set(INSTANCE_ID2);
        EXPECT_EQ(status, ACLSHMEM_SUCCESS);

        void* ptr = aclshmem_malloc(1024);
        EXPECT_NE(ptr, nullptr);
        aclshmem_free(ptr);

        // 当前活动实例为 INSTANCE_ID2，直接释放非活跃实例 INSTANCE_ID4
        EXPECT_EQ(aclshmemx_finalize(INSTANCE_ID4), ACLSHMEM_SUCCESS);
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_NOT_SUPPORTED);

        // 活动实例 INSTANCE_ID2 不受影响
        EXPECT_EQ(aclshmemx_instance_ctx_set(INSTANCE_ID2), ACLSHMEM_SUCCESS);

        ptr = aclshmem_malloc(1024);
        EXPECT_NE(ptr, nullptr);
        aclshmem_free(ptr);

        // 释放当前活动实例
        EXPECT_EQ(aclshmemx_finalize(INSTANCE_ID2), ACLSHMEM_SUCCESS);
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_SUCCESS);
    }

    if (joined2 && !joined4) {
        EXPECT_EQ(aclshmemx_finalize(INSTANCE_ID2), ACLSHMEM_SUCCESS);
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_SUCCESS);
    }

    if (joined4 && !joined2) {
        EXPECT_EQ(aclshmemx_finalize(INSTANCE_ID4), ACLSHMEM_SUCCESS);
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_SUCCESS);
    }

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

void test_aclshmemx_finalize_nonexist(int rank_id, int n_ranks, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    uint64_t INSTANCE_ID = 1;
    aclshmemx_init_attr_t attr;
    std::vector<int> dev_list;
    for (int i = 0; i < n_ranks; ++i)
        dev_list.push_back(i);

    bool joined = false;
    int ret = multi_instance_init(rank_id, local_mem_size, INSTANCE_ID, dev_list, attr, joined);
    EXPECT_EQ(ret, ACLSHMEM_SUCCESS);

    if (joined) {
        EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_IS_INITIALIZED);

        // 释放不存在的 instance_id，应返回错误且不影响当前活动实例
        EXPECT_NE(aclshmemx_finalize(999), ACLSHMEM_SUCCESS);
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_NOT_SUPPORTED);

        // 当前活动实例仍可正常操作
        void* ptr = aclshmem_malloc(1024);
        EXPECT_NE(ptr, nullptr);
        aclshmem_free(ptr);

        // 正常释放当前实例
        EXPECT_EQ(aclshmemx_finalize(INSTANCE_ID), ACLSHMEM_SUCCESS);
        EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_SUCCESS);
    }

    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

TEST(TestInitAPI, TestShmemxFinalizeActive)
{
    ScopedEnv env_port("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());

    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmemx_finalize_active, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemxFinalizeNonactive)
{
    ScopedEnv env_port("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());

    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmemx_finalize_nonactive, local_mem_size, process_count);
}

TEST(TestInitAPI, TestShmemxFinalizeNonexist)
{
    ScopedEnv env_port("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());

    const int process_count = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    test_mutil_task(test_aclshmemx_finalize_nonexist, local_mem_size, process_count);
}

#if defined(ACLSHMEM_UT_ASCEND950) && !defined(ACLSHMEM_RELAY_SUPPORT)
static void TestSingleRankInvalidUdmaBitmap(int rank, int ranks, uint64_t local_mem_size)
{
    const int device = rank % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), 0);
    ASSERT_EQ(aclrtSetDevice(device), 0);
    ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);

    aclshmemx_init_attr_t attr{};
    ASSERT_EQ(test_set_attr(rank, ranks, local_mem_size, test_global_ipport, &attr), ACLSHMEM_SUCCESS);
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
    attr.runtime_config.udma_qp_num = 4;
    const uint64_t words[] = {1, rank == 0 ? 1ULL : 0ULL};
    aclshmem_udma_qp_config_t config{};
    config.peer_count = 2;
    config.words_per_peer = 1;
    config.qp_bitmap = words;
    attr.runtime_config.udma_qp_config = &config;

    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), ACLSHMEM_INVALID_VALUE);
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(30));
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_NOT_INITIALIZED);
    EXPECT_EQ(aclrtResetDevice(device), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

TEST(TestInitAPI, TestRuntimeConfigRejectsSingleRankInvalidUdmaBitmapCollectively)
{
    if (test_global_ranks != 2 || test_gnpu_num < 2 || test_first_rank != 0) {
        GTEST_SKIP() << "Requires two local ranks starting at PE 0";
    }
    test_mutil_task(TestSingleRankInvalidUdmaBitmap, 64UL * 1024 * 1024, 2);
}
#endif

namespace {
int g_custom_stop_listening_calls = 0;
void* g_custom_stop_listening_state = nullptr;

int CustomStopListeningHook(aclshmemi_bootstrap_handle_t* handle)
{
    ++g_custom_stop_listening_calls;
    g_custom_stop_listening_state = handle != nullptr ? handle->bootstrap_state : nullptr;
    return ACLSHMEM_SUCCESS;
}
} // namespace

TEST(TestInitAPI, GetUniqueIdPreservesActiveBootstrapStopHook)
{
    const aclshmemi_bootstrap_handle_t saved_handle = g_boot_handle;
    void* const saved_plugin_hdl = plugin_hdl;
    const aclshmemi_bootstrap_hook_t saved_stop_hook = g_boot_stop_listening_hook;

    int sentinel_state = 42;
    g_custom_stop_listening_calls = 0;
    g_custom_stop_listening_state = nullptr;
    g_boot_handle = aclshmemi_bootstrap_handle_t{};
    g_boot_handle.is_bootstraped = true;
    g_boot_handle.bootstrap_state = &sentinel_state;
    g_boot_stop_listening_hook = CustomStopListeningHook;
    plugin_hdl = nullptr;

    aclshmemx_uniqueid_t uid{};
    const int32_t uid_ret = aclshmemx_get_uniqueid(&uid);
    EXPECT_EQ(uid_ret, ACLSHMEM_SUCCESS);
    EXPECT_EQ(plugin_hdl, nullptr);
    EXPECT_EQ(g_boot_handle.pre_init_ops, nullptr);
    EXPECT_EQ(g_boot_handle.bootstrap_state, &sentinel_state);
    EXPECT_EQ(aclshmemi_bootstrap_stop_listening(), ACLSHMEM_SUCCESS);
    EXPECT_EQ(g_custom_stop_listening_calls, 1);
    EXPECT_EQ(g_custom_stop_listening_state, &sentinel_state);

    g_boot_handle = saved_handle;
    plugin_hdl = saved_plugin_hdl;
    g_boot_stop_listening_hook = saved_stop_hook;
}

static_assert(ACLSHMEMX_RESUME_KEEP_LINK == 0U && ACLSHMEMX_RESUME_RECONNECT == 1U, "Resume ABI");

TEST(TestInitAPI, ReconnectBeforeInit) { EXPECT_EQ(aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT), ACLSHMEM_NOT_INITED); }

TEST(TestInitAPI, ReconnectRejectsSdmaBeforeRetirement)
{
    if (test_global_ranks != 2 || test_gnpu_num < 2 || test_first_rank != 0) {
        GTEST_SKIP() << "Requires two local PEs";
    }
    auto reject_sdma = [](int rank, int count, uint64_t size, data_op_engine_type_t engine) {
        const int device = rank % test_gnpu_num + test_first_npu;
        aclrtStream stream{};
        ASSERT_EQ(aclInit(nullptr), 0);
        ASSERT_EQ(aclrtSetDevice(device), 0);
        ASSERT_EQ(aclrtCreateStream(&stream), 0);
        ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), 0);
        aclshmemx_init_attr_t attr{};
        ASSERT_EQ(test_set_attr(rank, count, size, test_global_ipport, &attr), 0);
        attr.option_attr.data_op_engine_type = engine;
        ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), 0);
        auto* heap = g_state.heap_base;
        const auto workspace = g_state.sdma_workspace_addr;
        ASSERT_NE(heap, nullptr);
        ASSERT_NE(workspace, 0U);
        EXPECT_EQ(aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT), ACLSHMEM_NOT_SUPPORTED);
        EXPECT_EQ(g_state.heap_base, heap);
        EXPECT_EQ(g_state.sdma_workspace_addr, workspace);
        EXPECT_EQ(aclshmemi_control_barrier_all(), 0);
        test_finalize(stream, device);
    };
    for (auto engine :
         {ACLSHMEM_DATA_OP_SDMA, static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_SDMA | ACLSHMEM_DATA_OP_MTE)}) {
        test_mutil_task(
            [reject_sdma, engine](int rank, int count, uint64_t size) { reject_sdma(rank, count, size, engine); },
            64UL * 1024 * 1024, 2);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
    }
}

static void TestReconnectReplay(int rank, int count, uint64_t size, data_op_engine_type_t engine)
{
    const int device = rank % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), 0);
    ASSERT_EQ(aclrtSetDevice(device), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    aclshmemx_init_attr_t attr{};
    ASSERT_EQ(test_set_attr(rank, count, size, test_global_ipport, &attr), 0);
    attr.option_attr.data_op_engine_type = engine;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), 0);
    ASSERT_EQ(aclshmemx_instance_ctx_set(0), 0);
    aclshmem_team_t team = ACLSHMEM_TEAM_INVALID;
    ASSERT_EQ(aclshmem_team_split_strided(ACLSHMEM_TEAM_WORLD, 0, 1, count, &team), 0);
    ASSERT_NE(team, ACLSHMEM_TEAM_INVALID);
    auto* heap = g_state.heap_base;
    aclrtStream stream{};
    ASSERT_EQ(aclrtCreateStream(&stream), 0);
    uint32_t* sync_result = nullptr;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&sync_result), 2 * sizeof(uint32_t), ACL_MEM_MALLOC_NORMAL_ONLY), 0);
    void* block = aclshmem_malloc(sizeof(int));
    ASSERT_NE(block, nullptr);
    ASSERT_EQ(aclrtMemcpy(block, sizeof(rank), &rank, sizeof(rank), ACL_MEMCPY_HOST_TO_DEVICE), 0);
    // Each call is one complete rebuild; a later fault is recovered by another call.
    constexpr int recoveries = 3;
    for (int round = 1; round <= recoveries; ++round) {
        ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
        ASSERT_EQ(aclrtMemset(reinterpret_cast<void*>(g_state.sync_pool), SYNC_POOL_SIZE, 0x5a, SYNC_POOL_SIZE), 0);
        ASSERT_EQ(
            aclrtMemset(reinterpret_cast<void*>(g_state.sync_counter), SYNC_COUNTERS_SIZE, 0x5a, SYNC_COUNTERS_SIZE),
            0);
        const auto begin = std::chrono::steady_clock::now();
        const int result = aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT);
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        std::printf(
            "RECONNECT_TIMING rank=%d round=%d ms=%.3f result=%d engines=%d\n", rank, round, elapsed_ms, result,
            static_cast<int>(engine));
        std::fflush(stdout);
        ASSERT_EQ(result, 0);
        EXPECT_EQ(g_state.heap_base, heap);
        EXPECT_EQ(aclshmem_team_n_pes(team), count);
        EXPECT_EQ(aclshmem_team_my_pe(team), rank);

        std::vector<uint8_t> pool(SYNC_POOL_SIZE);
        std::vector<uint8_t> counters(SYNC_COUNTERS_SIZE);
        ASSERT_EQ(
            aclrtMemcpy(
                pool.data(), pool.size(), reinterpret_cast<void*>(g_state.sync_pool), pool.size(),
                ACL_MEMCPY_DEVICE_TO_HOST),
            0);
        ASSERT_EQ(
            aclrtMemcpy(
                counters.data(), counters.size(), reinterpret_cast<void*>(g_state.sync_counter), counters.size(),
                ACL_MEMCPY_DEVICE_TO_HOST),
            0);
        ASSERT_TRUE(std::all_of(pool.begin(), pool.end(), [](uint8_t value) { return value == 0; }));
        ASSERT_TRUE(std::all_of(counters.begin(), counters.end(), [](uint8_t value) { return value == 0; }));

        ASSERT_EQ(aclrtMemset(sync_result, 2 * sizeof(uint32_t), 0, 2 * sizeof(uint32_t)), 0);
        ASSERT_EQ(aclshmemi_control_barrier_all(), 0);
        for (int iteration = 0; iteration < 2; ++iteration) {
            test_reconnect_team_sync(stream, team, sync_result + iteration, util_get_ffts_config());
        }
        ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(stream, 30000), 0);
        uint32_t results[2] = {};
        ASSERT_EQ(aclrtMemcpy(results, sizeof(results), sync_result, sizeof(results), ACL_MEMCPY_DEVICE_TO_HOST), 0);
        EXPECT_EQ(results[0], 1U);
        EXPECT_EQ(results[1], 1U);

        int value = -1;
        ASSERT_EQ(aclrtMemcpy(&value, sizeof(value), block, sizeof(value), ACL_MEMCPY_DEVICE_TO_HOST), 0);
        EXPECT_EQ(value, rank);
    }
    aclshmem_free(block);
    ASSERT_EQ(aclrtFree(sync_result), 0);
    ASSERT_EQ(aclrtDestroyStream(stream), 0);
    aclshmem_team_destroy(team);
    EXPECT_EQ(aclshmemx_resume(ACLSHMEMX_RESUME_KEEP_LINK), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_EQ(aclshmem_finalize(), 0);
    EXPECT_EQ(aclrtResetDevice(device), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

TEST(TestInitAPI, ReconnectReplay)
{
    if (test_global_ranks != 2 || test_gnpu_num < 2 || test_first_rank != 0) {
        GTEST_SKIP() << "Requires two local PEs";
    }
    test_mutil_task(
        [](int rank, int count, uint64_t size) { TestReconnectReplay(rank, count, size, ACLSHMEM_DATA_OP_MTE); },
        64UL * 1024 * 1024, 2);
}

TEST(ResumeReconnect, MultipleInstances)
{
    if (test_global_ranks != 2 || test_gnpu_num < 2 || test_first_rank != 0) {
        GTEST_SKIP() << "Requires two local PEs";
    }
    ScopedEnv ports("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());
    test_mutil_task(
        [](int rank, int count, uint64_t size) {
            const int device = rank % test_gnpu_num + test_first_npu;
            ASSERT_EQ(aclInit(nullptr), 0);
            ASSERT_EQ(aclrtSetDevice(device), 0);
            ASSERT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), 0);
            void* heaps[2]{};
            for (uint64_t id : {1U, 2U}) {
                aclshmemx_init_attr_t attr{};
                ASSERT_EQ(test_set_attr(rank, count, size, "tcp://127.0.0.1:0", &attr), 0);
                attr.instance_id = id;
                attr.comm_args = nullptr;
#if defined(ACLSHMEM_SOC_950) && !defined(ACLSHMEM_RELAY_SUPPORT)
                if (id == 2) {
                    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
                    attr.runtime_config.udma_qp_num = 2;
                }
#endif
                ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), 0);
                ASSERT_EQ(aclshmemx_instance_ctx_set(id), 0);
                heaps[id - 1] = g_state.heap_base;
            }
            for (uint64_t id : {1U, 2U, 1U}) {
                ASSERT_EQ(aclshmemx_instance_ctx_set(id), 0);
                ASSERT_EQ(aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT), 0);
                EXPECT_EQ(g_state.heap_base, heaps[id - 1]);
            }
            ASSERT_EQ(aclshmemx_finalize(2), 0);
            ASSERT_EQ(aclshmemx_finalize(1), 0);
            EXPECT_EQ(aclrtResetDevice(device), 0);
            EXPECT_EQ(aclFinalize(), 0);
        },
        64UL * 1024 * 1024, 2);
}
