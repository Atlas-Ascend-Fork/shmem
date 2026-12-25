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
#include "unittest/recovery_kernel.h"

extern "C" ACLSHMEM_GLOBAL_VECTOR void ReconnectMteKernel(
    GM_ADDR symmetric, GM_ADDR local, int operation, uint64_t config)
{
    util_set_ffts_config(config);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buffer;
    pipe.InitBuffer(buffer, 256);
    auto tensor = buffer.Get<uint8_t>();
    auto* scratch = (__ubuf__ uint8_t*)tensor.GetPhyAddr();
    const int rank = aclshmem_my_pe();
    const int count = aclshmem_n_pes();
    for (int peer = 0; peer < count; ++peer) {
        if (peer == rank) {
            continue;
        }
        if (operation == 0) {
            aclshmemx_mte_put_nbi<uint8_t>(symmetric + rank * 64, local + rank * 64, scratch, 256, 64, peer, EVENT_ID0);
        } else {
            aclshmemx_mte_get_nbi<uint8_t>(local + peer * 64, symmetric + peer * 64, scratch, 256, 64, peer, EVENT_ID0);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

void test_reconnect_mte(uint32_t blocks, void* stream, uint8_t* symmetric, uint8_t* local, int op, uint64_t config)
{
    ReconnectMteKernel<<<blocks, nullptr, stream>>>(symmetric, local, op, config);
}

extern "C" ACLSHMEM_GLOBAL_VECTOR void ReconnectTeamSyncKernel(aclshmem_team_t team, GM_ADDR result, uint64_t config)
{
    util_set_ffts_config(config);
    aclshmemx_sync_vec(team);
    *reinterpret_cast<__gm__ uint32_t*>(result) = 1;
}

void test_reconnect_team_sync(void* stream, aclshmem_team_t team, uint32_t* result, uint64_t config)
{
    ReconnectTeamSyncKernel<<<1, nullptr, stream>>>(team, reinterpret_cast<uint8_t*>(result), config);
}
