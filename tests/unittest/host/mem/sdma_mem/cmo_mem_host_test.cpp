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
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <cstring>

#include "acl/acl.h"
#include "shmemi_host_common.h"
#include "unittest/sdma_kernel.h"
#include "unittest_main_test.h"

// SDMA QP 接口 kernel（cmo_pretech）以 block_dim=1 启动（每 block 2 个 AIV），AIV 用 GetBlockIdx()
// （AIV 级全局索引 0~1）作为 qp_idx，须在初始化前按 block 数 × 每 block AIV 数创建 QP；
// 不带 QP 的接口（cmo_pretech_noqp）固定使用 QP 0，单核执行，无此要求。
constexpr uint32_t SDMA_UT_BLOCK_DIM = 1;
constexpr uint32_t SDMA_UT_AIVS_PER_BLOCK = 2;
constexpr uint32_t SDMA_UT_QP_NUM = SDMA_UT_BLOCK_DIM * SDMA_UT_AIVS_PER_BLOCK;

static void test_cmo_function(aclrtStream stream, uint32_t pe, uint32_t npes)
{
    uint32_t n_blocks = 20;
    uint32_t aiv_num = n_blocks * 2;
    uint32_t copypad_size = 64 * 1024;
    uint32_t copypad_times = 32;

    uint32_t src_size = aiv_num * copypad_size * copypad_times;
    uint32_t res_size = sizeof(uint32_t) * aiv_num;

    void* src_ptr;
    void* res_ptr;
    void* res_host;

    uint32_t no_prefetch_cycles = 0;
    uint32_t host_prefetch_cycles = 0;
    uint32_t device_prefetch_cycles = 0;

    // no prefetch
    ASSERT_EQ(aclrtMalloc((void**)&(src_ptr), src_size, ACL_MEM_MALLOC_HUGE_FIRST), 0);
    ASSERT_EQ(aclrtMalloc((void**)&(res_ptr), res_size, ACL_MEM_MALLOC_HUGE_FIRST), 0);
    aclrtMallocHost((void**)(&res_host), res_size);
    copy_perf_kernel(n_blocks, stream, (uint8_t*)src_ptr, (uint8_t*)res_ptr, copypad_size, copypad_times);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclrtMemcpy(res_host, res_size, res_ptr, res_size, ACL_MEMCPY_DEVICE_TO_HOST);
    for (int32_t i = 0; i < aiv_num; i++) {
        no_prefetch_cycles += ((uint32_t*)res_host)[i];
    }
    std::cout << "[TEST] no_prefetch_cycles: " << no_prefetch_cycles << std::endl;
    ASSERT_EQ(aclrtFree(src_ptr), 0);
    ASSERT_EQ(aclrtFree(res_ptr), 0);
    ASSERT_EQ(aclrtFree(res_host), 0);

    // host prefetch
    ASSERT_EQ(aclrtMalloc((void**)&(src_ptr), src_size, ACL_MEM_MALLOC_HUGE_FIRST), 0);
    ASSERT_EQ(aclrtMalloc((void**)&(res_ptr), res_size, ACL_MEM_MALLOC_HUGE_FIRST), 0);
    aclrtMallocHost((void**)(&res_host), res_size);
    ASSERT_EQ(aclrtCmoAsync(src_ptr, src_size, ACL_RT_CMO_TYPE_PREFETCH, stream), 0); // aclrtCmoAsync
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    copy_perf_kernel(n_blocks, stream, (uint8_t*)src_ptr, (uint8_t*)res_ptr, copypad_size, copypad_times);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclrtMemcpy(res_host, res_size, res_ptr, res_size, ACL_MEMCPY_DEVICE_TO_HOST);
    for (int32_t i = 0; i < aiv_num; i++) {
        host_prefetch_cycles += ((uint32_t*)res_host)[i];
    }
    std::cout << "[TEST] host_prefetch_cycles: " << host_prefetch_cycles << std::endl;
    ASSERT_EQ(aclrtFree(src_ptr), 0);
    ASSERT_EQ(aclrtFree(res_ptr), 0);
    ASSERT_EQ(aclrtFree(res_host), 0);

    // device prefetch
    ASSERT_EQ(aclrtMalloc((void**)&(src_ptr), src_size, ACL_MEM_MALLOC_HUGE_FIRST), 0);
    ASSERT_EQ(aclrtMalloc((void**)&(res_ptr), res_size, ACL_MEM_MALLOC_HUGE_FIRST), 0);
    aclrtMallocHost((void**)(&res_host), res_size);
    cmo_pretech_kernel((uint8_t*)src_ptr, src_size, stream);      // cmo_pretech_kernel（QP接口）
    cmo_pretech_noqp_kernel((uint8_t*)src_ptr, src_size, stream); // 不带QP的CMO接口，固定使用QP 0
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    copy_perf_kernel(n_blocks, stream, (uint8_t*)src_ptr, (uint8_t*)res_ptr, copypad_size, copypad_times);
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    aclrtMemcpy(res_host, res_size, res_ptr, res_size, ACL_MEMCPY_DEVICE_TO_HOST);
    for (int32_t i = 0; i < aiv_num; i++) {
        device_prefetch_cycles += ((uint32_t*)res_host)[i];
    }
    std::cout << "[TEST] device_prefetch_cycles: " << device_prefetch_cycles << std::endl;
    ASSERT_EQ(aclrtFree(src_ptr), 0);
    ASSERT_EQ(aclrtFree(res_ptr), 0);
    ASSERT_EQ(aclrtFree(res_host), 0);

    // Compare read performance after device and host prefetch, allowing for measurement variability.
    ASSERT_GE(static_cast<double>(host_prefetch_cycles), 0.75 * static_cast<double>(device_prefetch_cycles));

    // Verify that device prefetch improves read performance over no prefetch.
    ASSERT_GE(static_cast<double>(no_prefetch_cycles), 1.5 * static_cast<double>(device_prefetch_cycles));
}

void test_aclshmem_cmo_mem(int pe, int npes, uint64_t local_mem_size)
{
    int32_t device_id = pe % test_gnpu_num + test_first_npu;
    ASSERT_EQ(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_SDMA, SDMA_UT_QP_NUM), 0);
    aclrtStream stream;
    auto status = test_sdma_init(pe, npes, local_mem_size, &stream);
    if (status != 0) {
        return;
    }
    ASSERT_NE(stream, nullptr);

    test_cmo_function(stream, pe, npes);
#if defined(ACLSHMEM_SOC_950)
    ASSERT_EQ(aclrtSynchronizeStream(stream), 0);
    EXPECT_EQ(aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT), ACLSHMEM_NOT_SUPPORTED);
#endif

    test_finalize(stream, device_id);
}

TEST(TestMemApi, TestShmemCMOMem)
{
    const int processCount = test_gnpu_num;
    uint64_t local_mem_size = 1024UL * 1024UL * 64;
    test_mutil_task(test_aclshmem_cmo_mem, local_mem_size, processCount);
}
