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
#include "unittest/pcie_host_heap_kernel.h"
#include "kernel_operator.h"
#include "shmem.h"

extern "C" ACLSHMEM_GLOBAL_VECTOR void pcie_host_heap_mte(
    GM_ADDR host, GM_ADDR hbm, GM_ADDR translated, uint32_t bytes, int peer, uint32_t put)
{
    constexpr uint32_t ub_bytes = 4096;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buffer;
    pipe.InitBuffer(buffer, ub_bytes);
    auto scratch = reinterpret_cast<__ubuf__ uint8_t*>(buffer.Get<uint8_t>().GetPhyAddr());
    *reinterpret_cast<__gm__ uint64_t*>(translated) = reinterpret_cast<uint64_t>(aclshmem_ptr(host, peer));
    if (put != 0) {
        aclshmemx_mte_put_nbi<uint8_t>(host, hbm, scratch, ub_bytes, bytes, peer, 0);
    } else {
        aclshmemx_mte_get_nbi<uint8_t>(hbm, host, scratch, ub_bytes, bytes, peer, 0);
    }
    aclshmemx_mte_quiet();
}

void pcie_host_heap_transfer(
    void* stream, uint8_t* host, uint8_t* hbm, uint64_t* translated, uint32_t bytes, int peer, bool put)
{
    pcie_host_heap_mte<<<1, nullptr, stream>>>(
        host, hbm, reinterpret_cast<uint8_t*>(translated), bytes, peer, put ? 1U : 0U);
}
#endif
