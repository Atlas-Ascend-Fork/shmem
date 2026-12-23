/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#define MULTI_INSTANCE
#include "kernel_operator.h"
#include "shmem.h"
#include "unittest/recovery_kernel.h"
constexpr uint64_t MESSAGE_SIZE = 64;
constexpr uint32_t UDMA_ACTION_BATCH_COUNT = 2;
constexpr uint32_t UDMA_ACTION_UB_SIZE = MESSAGE_SIZE * UDMA_ACTION_BATCH_COUNT;

ACLSHMEM_DEVICE GM_ADDR get_instance_action_slot(GM_ADDR gva, int64_t rank, uint32_t batch_idx)
{
    return gva + (rank * UDMA_ACTION_BATCH_COUNT + batch_idx) * MESSAGE_SIZE;
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void InstanceGetAction(GM_ADDR gva, uint64_t id)
{
    aclshmemx_instance_ctx_set(id);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_ACTION_UB_SIZE);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UDMA_ACTION_UB_SIZE, 0);
    __ubuf__ uint8_t* ub_ptr = (__ubuf__ uint8_t*)ubLocal.GetPhyAddr();

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        aclshmemx_submit_state_t state{};
        aclshmemx_defer_t defer_action(state);
        aclshmemx_submit_t submit_action(state);
        for (uint32_t i = 0; i < UDMA_ACTION_BATCH_COUNT; ++i) {
            GM_ADDR dest_addr = get_instance_action_slot(gva, peer, i);
            if (i + 1 == UDMA_ACTION_BATCH_COUNT) {
                aclshmemx_udma_get_nbi<uint8_t, PIPE_MTE3>(
                    dest_addr, dest_addr, ub_ptr, MESSAGE_SIZE, peer, 0, submit_action);
            } else {
                aclshmemx_udma_get_nbi<uint8_t, PIPE_MTE3>(
                    dest_addr, dest_addr, ub_ptr, MESSAGE_SIZE, peer, 0, defer_action);
            }
        }
        aclshmemx_udma_quiet(peer);
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void InstancePutAction(GM_ADDR gva, uint64_t id)
{
    aclshmemx_instance_ctx_set(id);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_ACTION_UB_SIZE);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UDMA_ACTION_UB_SIZE, 0);
    __ubuf__ uint8_t* ub_ptr = (__ubuf__ uint8_t*)ubLocal.GetPhyAddr();

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        aclshmemx_submit_state_t state{};
        aclshmemx_defer_t defer_action(state);
        aclshmemx_submit_t submit_action(state);
        for (uint32_t i = 0; i < UDMA_ACTION_BATCH_COUNT; ++i) {
            GM_ADDR src_addr = get_instance_action_slot(gva, rank, i);
            if (i + 1 == UDMA_ACTION_BATCH_COUNT) {
                aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3>(
                    src_addr, src_addr, ub_ptr, MESSAGE_SIZE, peer, 0, submit_action);
            } else {
                aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3>(
                    src_addr, src_addr, ub_ptr, MESSAGE_SIZE, peer, 0, defer_action);
            }
        }
        aclshmemx_udma_quiet(peer);
    }
}

void test_udma_instance_put(uint32_t blocks, void* stream, uint8_t* gva, uint64_t id)
{
    InstancePutAction<<<blocks, nullptr, stream>>>(gva, id);
}
void test_udma_instance_get(uint32_t blocks, void* stream, uint8_t* gva, uint64_t id)
{
    InstanceGetAction<<<blocks, nullptr, stream>>>(gva, id);
}
