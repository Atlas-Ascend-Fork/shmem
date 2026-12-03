/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "shmem.h"
#include "unittest/utils/roce_sync_timeout_kernel.h"

extern "C" ACLSHMEM_GLOBAL_VECTOR void roce_sync_timeout_kernel(
    uint64_t config, roce_sync_timeout_fault_t fault, uint32_t iterations, GM_ADDR output)
{
    util_set_ffts_config(config);
    if (fault == roce_sync_timeout_fault_t::MISSING_PE && aclshmem_my_pe() == 1)
        return;
    auto result =
        reinterpret_cast<__gm__ uint64_t*>(output + AscendC::GetBlockIdx() * ROCE_SYNC_TIMEOUT_TEST_SLOT_BYTES);
    for (uint32_t i = 0; i < iterations; ++i) {
        aclshmemx_roce_sync_all();
    }
    result[0] = iterations;
    dcci_entire_cache();
}

extern "C" [[bisheng::core_ratio(1, 2)]] ACLSHMEM_GLOBAL void public_roce_sync_timeout_kernel(
    uint64_t config, roce_sync_timeout_fault_t fault, uint32_t iterations, GM_ADDR output)
{
    util_set_ffts_config(config);
    if (fault == roce_sync_timeout_fault_t::MISSING_PE && aclshmem_my_pe() == 1)
        return;
    for (uint32_t i = 0; i < iterations; ++i) {
        aclshmem_sync_all();
    }
    if ASCEND_IS_AIV {
        if (AscendC::GetBlockIdx() == 0) {
            *reinterpret_cast<__gm__ uint64_t*>(output) = iterations;
            dcci_entire_cache();
        }
    }
}

__attribute__((visibility("default"))) void roce_sync_timeout_do(
    uint32_t blocks, void* stream, uint64_t config, roce_sync_timeout_mode_t mode, roce_sync_timeout_fault_t fault,
    uint32_t iterations, uint8_t* output)
{
    if (mode == roce_sync_timeout_mode_t::PUBLIC) {
        public_roce_sync_timeout_kernel<<<blocks, nullptr, stream>>>(config, fault, iterations, output);
    } else {
        roce_sync_timeout_kernel<<<blocks, nullptr, stream>>>(config, fault, iterations, output);
    }
}
