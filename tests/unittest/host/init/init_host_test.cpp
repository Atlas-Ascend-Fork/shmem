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
#include <iostream>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <netinet/in.h>
#include <errno.h>
#include <unistd.h>
#include <algorithm>
#include <gtest/gtest.h>
#include "shmemi_host_common.h"
#include "utils/exception/shmem_exception_report.h"
#include "utils/under_api/dl_hcomm_api.h"
#include "host/init/shmem_host_init.h"
#include "host/shmem_host_def.h"
#include "init/shmemi_init.h"
#include "unittest_main_test.h"
#include "unittest/recovery_kernel.h"
#include "unittest/utils/scope_env.h"
namespace shm {
constexpr uint32_t timeout = 50;
void logger_test_example(int level, const char* msg)
{
    // do print here
}

void exception_report_test_callback(void* exception_info) { (void)exception_info; }
} // namespace shm

static_assert(sizeof(aclshmem_init_optional_attr_t) == 24, "Unexpected init optional attr ABI change");
static_assert(
    offsetof(aclshmem_runtime_config_t, sync_timeout_us) == 60, "Timeout must consume the final reserved slot");
static_assert(sizeof(aclshmem_runtime_config_t) == 64, "Unexpected runtime config ABI change");
static_assert(sizeof(aclshmemx_init_attr_t) == 184, "Unexpected init attr ABI change");
static_assert(sizeof(aclshmemx_net_layer_t) == sizeof(uint32_t), "Unexpected netLayer ABI width");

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

void test_qp_reconfiguration_after_last_finalize(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), ACL_SUCCESS);
    EXPECT_EQ(aclrtSetDevice(device_id), ACL_SUCCESS);
    EXPECT_EQ(aclshmemx_set_conf_store_tls(false, nullptr, 0), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 2), ACLSHMEM_SUCCESS);

    aclshmemx_init_attr_t attributes;
#ifdef ACLSHMEM_MULTI_LINK_SUPPORT
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 0, ACLSHMEM_NET_LAYER_0), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 1, ACLSHMEM_NET_LAYER_1), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1), ACLSHMEM_INVALID_VALUE);
    uint32_t configured_qp_num = 0;
    EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &configured_qp_num), ACLSHMEM_SUCCESS);
    EXPECT_EQ(configured_qp_num, 2U);
#endif
    test_set_attr(0, 1, local_mem_size, test_global_ipport, &attributes);
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 4), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 0, ACLSHMEM_NET_LAYER_0), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_EQ(aclshmem_finalize(), ACLSHMEM_SUCCESS);

    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 4), ACLSHMEM_SUCCESS);
    test_set_attr(0, 1, local_mem_size, test_global_ipport, &attributes);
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
    aclshmemx_init_attr_t attributes;
    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    EXPECT_EQ(status, ACLSHMEM_SUCCESS);
    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    EXPECT_EQ(status, ACLSHMEM_INNER_ERROR);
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

// 纯布局回归：值初始化的 attr 自动带格式 2 version 与全 DEFAULT runtime_config。
TEST(TestInitAPI, TestRuntimeConfigAttrVersionDefault)
{
    aclshmemx_init_attr_t attr{};
    EXPECT_EQ(attr.option_attr.version, (2 << 16) + 184);
    EXPECT_EQ(attr.runtime_config.udma_shared_jetty, ACLSHMEM_CONFIG_DEFAULT);
    EXPECT_EQ(attr.runtime_config.sync_timeout_us, 0U);
    EXPECT_TRUE(std::all_of(
        attr.runtime_config.reserved, attr.runtime_config.reserved + 14, [](uint32_t value) { return value == 0; }));
}

// 解码拒绝：未知 version（格式号 >2、格式 2 但尺寸不符、负数、垃圾值）。校验发生在 bootstrap
// 之前，回环地址不会被触碰；设备操作放在 fork 子进程中按公式选卡，避免主进程执行 aclrt 接口
// 后毒害后续子进程的 setdevice（issue #276）。
void test_runtime_config_rejects_unknown_version(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    for (int32_t bad_version : {0x00030000, (2 << 16) + 24, -1, 0x7FFFFFFF}) {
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

// 解码拒绝：格式 2 下 reserved 必须全零。
void test_runtime_config_rejects_non_zero_reserved(int rank_id, int /*n_ranks*/, uint64_t local_mem_size)
{
    uint32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(aclInit(nullptr), 0);
    EXPECT_EQ(aclrtSetDevice(device_id), 0);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);

    for (int slot : {0, 13}) {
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

    for (int32_t legacy_version : {0, (1 << 16) + 24, (1 << 16) + 120, (1 << 16) + 184}) {
        aclshmemx_init_attr_t attr{};
        test_set_attr(rank_id, 1, local_mem_size, test_global_ipport, &attr);
        attr.option_attr.version = legacy_version;
        attr.runtime_config.sync_timeout_us = UINT32_MAX; // Legacy layouts must not read the tail.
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

// 格式 2 + 显式 DISABLED：格式 2 接受路径（DEFAULT 全链路由存量 UT 隐式覆盖）。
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
    test_set_attr(rank_id, 1, local_mem_size, "tcp://127.0.0.1:0", &attr1);
    attr1.instance_id = 1;
    attr1.comm_args = nullptr;
    attr1.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_ENABLED;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr1), ACLSHMEM_SUCCESS);

    // 实例 2：显式 DISABLED 与冻结值冲突。
    aclshmemx_init_attr_t attr2{};
    test_set_attr(rank_id, 1, local_mem_size, "tcp://127.0.0.1:0", &attr2);
    attr2.instance_id = 2;
    attr2.comm_args = nullptr;
    attr2.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DISABLED;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr2), ACLSHMEM_NOT_SUPPORTED);
    EXPECT_EQ(aclshmemx_instance_ctx_get()->id, 1U);
    EXPECT_EQ(aclshmemx_init_status(), ACLSHMEM_STATUS_IS_INITIALIZED);
    EXPECT_EQ(aclshmemx_instance_ctx_set(2), ACLSHMEM_INNER_ERROR);

    // 实例 2 重试：匹配的 ENABLED（或 DEFAULT）成功。用全新 attr：上次 init 把 ip_port 原地
    // 改写成了实例端口，复用会因非零端口报 INVALID_VALUE。
    aclshmemx_init_attr_t attr2_retry{};
    test_set_attr(rank_id, 1, local_mem_size, "tcp://127.0.0.1:0", &attr2_retry);
    attr2_retry.instance_id = 2;
    attr2_retry.comm_args = nullptr;
    attr2_retry.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_ENABLED;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr2_retry), ACLSHMEM_SUCCESS);

    EXPECT_EQ(aclshmemx_finalize(2), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_finalize(1), ACLSHMEM_SUCCESS);

    // 最后一个实例 finalize 后配置复位：单实例显式 DISABLED 重新可用。
    aclshmemx_init_attr_t attr3{};
    test_set_attr(rank_id, 1, local_mem_size, test_global_ipport, &attr3);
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

// Exercise the dev setter together with new attrs and a legacy-sized object at a guard page.
void test_runtime_config_legacy_setter_compatibility(int rank_id, int, uint64_t local_mem_size)
{
    alarm(90);
    const int device_id = rank_id % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(device_id), ACL_SUCCESS);
    aclshmemx_set_conf_store_tls(false, nullptr, 0);
    const bool apis = shm::DlHcommApi::LoadLibrary() == ACLSHMEM_SUCCESS && shm::DlHcommApi::HasChannelConfigApis();

    ASSERT_EQ(aclshmemx_set_shared_jetty(ACLSHMEM_DATA_OP_UDMA, true), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t disabled{};
    test_set_attr(rank_id, 1, local_mem_size, test_global_ipport, &disabled);
    disabled.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DISABLED;
    ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &disabled), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemx_set_shared_jetty(ACLSHMEM_DATA_OP_UDMA, true), ACLSHMEM_NOT_SUPPORTED);
    aclshmemx_init_attr_t conflicting{};
    test_set_attr(rank_id, 1, local_mem_size, "tcp://127.0.0.1:0", &conflicting);
    conflicting.instance_id = 1;
    conflicting.comm_args = nullptr;
    conflicting.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_ENABLED;
    EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &conflicting), ACLSHMEM_NOT_SUPPORTED);
    ASSERT_EQ(aclshmemx_finalize(0), ACLSHMEM_SUCCESS);

    ASSERT_EQ(aclshmemx_set_shared_jetty(ACLSHMEM_DATA_OP_UDMA, true), ACLSHMEM_SUCCESS);
    aclshmemx_init_attr_t attr{};
    test_set_attr(rank_id, 1, local_mem_size, test_global_ipport, &attr);
    attr.option_attr.version = (1 << 16) + 24; // Old header's default marker.
    constexpr size_t legacy_size = offsetof(aclshmemx_init_attr_t, runtime_config);
    static_assert(legacy_size == 120, "Legacy prefix must remain unchanged");
    const auto page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    void* pages = mmap(nullptr, 2 * page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(pages, MAP_FAILED);
    ASSERT_EQ(mprotect(static_cast<char*>(pages) + page_size, page_size, PROT_NONE), 0);
    auto* legacy = reinterpret_cast<aclshmemx_init_attr_t*>(static_cast<char*>(pages) + page_size - legacy_size);
    std::memcpy(legacy, &attr, legacy_size);
    const auto status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, legacy);
    EXPECT_EQ(status, apis ? ACLSHMEM_SUCCESS : ACLSHMEM_NOT_SUPPORTED);
    if (status == ACLSHMEM_SUCCESS) {
        // DEFAULT must inherit the old setter: an explicit disable now conflicts with the frozen enable.
        aclshmemx_init_attr_t second{};
        test_set_attr(rank_id, 1, local_mem_size, "tcp://127.0.0.1:0", &second);
        second.instance_id = 1;
        second.comm_args = nullptr;
        ASSERT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &second), ACLSHMEM_SUCCESS);
        EXPECT_EQ(aclshmemx_set_shared_jetty(ACLSHMEM_DATA_OP_UDMA, false), ACLSHMEM_NOT_SUPPORTED);
        second.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DISABLED;
        second.instance_id = 2;
        std::strcpy(second.ip_port, "tcp://127.0.0.1:0");
        EXPECT_EQ(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &second), ACLSHMEM_NOT_SUPPORTED);
        ASSERT_EQ(aclshmemx_finalize(1), ACLSHMEM_SUCCESS);
        EXPECT_EQ(aclshmemx_set_shared_jetty(ACLSHMEM_DATA_OP_UDMA, false), ACLSHMEM_NOT_SUPPORTED);
        ASSERT_EQ(aclshmemx_finalize(0), ACLSHMEM_SUCCESS);
    }
    EXPECT_EQ(munmap(pages, 2 * page_size), 0);
    EXPECT_EQ(aclshmemx_set_shared_jetty(ACLSHMEM_DATA_OP_UDMA, false), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclrtResetDevice(device_id), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
    alarm(0);
}

TEST(TestInitAPI, TestRuntimeConfigLegacySetterCompatibility)
{
    ScopedEnv ports("SHMEM_INSTANCE_PORT_RANGE", get_multi_instance_port_range().c_str());
    test_mutil_task(test_runtime_config_legacy_setter_compatibility, 64ULL << 20, 1);
}

TEST(TestInitAPI, TestSetQpNetLayerAndGetQpNumBeforeInit)
{
    EXPECT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 3), ACLSHMEM_SUCCESS);
#ifdef ACLSHMEM_MULTI_LINK_SUPPORT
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
#else
    EXPECT_EQ(aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 0, ACLSHMEM_NET_LAYER_0), ACLSHMEM_NOT_SUPPORTED);
#endif

    uint32_t qp_num = 0;
    EXPECT_EQ(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &qp_num), ACLSHMEM_SUCCESS);
#ifdef ACLSHMEM_MULTI_LINK_SUPPORT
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
