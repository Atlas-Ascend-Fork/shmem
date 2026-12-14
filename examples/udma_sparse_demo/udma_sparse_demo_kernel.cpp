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
#include "udma_sparse_demo_def.h"

// Launch Q blocks. Holes keep their original logical QP number and data offset.
extern "C" __global__ __vector__ void udma_sparse_demo_kernel(
    GM_ADDR symmetric, GM_ADDR local_buffer, GM_ADDR signals, uint32_t qp_num, uint32_t bytes_per_qp, uint64_t qp_mask,
    int32_t self, int32_t peer, int32_t operation, uint32_t iteration)
{
    const uint32_t q = AscendC::GetBlockIdx();
    if ((qp_mask & (uint64_t{1} << q)) == 0) {
        return; // Never submit or quiet an unestablished QP.
    }
    const uint64_t row_bytes = static_cast<uint64_t>(qp_num) * bytes_per_qp;
    // On peer, our row is indexed by self. Locally, the result/source row is indexed by peer.
    const uint64_t remote_offset = static_cast<uint64_t>(self) * row_bytes + q * bytes_per_qp;
    const uint64_t local_offset = static_cast<uint64_t>(peer) * row_bytes + q * bytes_per_qp;
    __gm__ uint8_t* remote = reinterpret_cast<__gm__ uint8_t*>(symmetric) + remote_offset;
    __gm__ uint8_t* local = reinterpret_cast<__gm__ uint8_t*>(local_buffer) + local_offset;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> scratch;
    pipe.InitBuffer(scratch, ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE);
    __ubuf__ uint8_t* wqe_scratch = reinterpret_cast<__ubuf__ uint8_t*>(scratch.Get<uint8_t>().GetPhyAddr());
    if (operation == DEMO_GET) {
        aclshmemx_udma_qp_get_nbi<uint8_t>(local, remote, wqe_scratch, bytes_per_qp, peer, q);
    } else if (operation == DEMO_PUT) {
        aclshmemx_udma_qp_put_nbi<uint8_t>(remote, local, wqe_scratch, bytes_per_qp, peer, q);
    } else {
        const uint64_t signal = SignalValue(self, q, iteration);
        __gm__ uint64_t* target_signal = reinterpret_cast<__gm__ uint64_t*>(signals) + self * qp_num + q;
        aclshmemx_udma_qp_put_signal_nbi<uint8_t>(
            remote, local, bytes_per_qp, target_signal, signal, peer, q, wqe_scratch);
    }
    aclshmemx_udma_qp_quiet(peer, q);
}

void launch_udma_sparse_demo(
    uint32_t qp_num, void* stream, uint8_t* symmetric, uint8_t* local_buffer, uint64_t* signals, uint32_t bytes_per_qp,
    uint64_t qp_mask, int32_t self, int32_t peer, int32_t operation, uint32_t iteration)
{
    udma_sparse_demo_kernel<<<qp_num, nullptr, stream>>>(
        symmetric, local_buffer, reinterpret_cast<uint8_t*>(signals), qp_num, bytes_per_qp, qp_mask, self, peer,
        operation, iteration);
}
