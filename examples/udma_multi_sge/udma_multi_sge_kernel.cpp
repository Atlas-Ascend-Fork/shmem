/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "shmem.h"
#include "udma_multi_sge_kernel.h"

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void udma_multi_sge_kernel(
    GM_ADDR put_dst, GM_ADDR get_src, GM_ADDR signal_dst, GM_ADDR signals, GM_ADDR desc_src, GM_ADDR desc_get,
    GM_ADDR dump)
{
#if ASCENDC_DUMP == 1
    AscendC::InitDump(false, dump, DEBUG_DUMP_SIZE);
#endif
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, 256U);
    __ubuf__ uint8_t* wqe_buf = reinterpret_cast<__ubuf__ uint8_t*>(buf.Get<uint8_t>().GetPhyAddr());

    const uint32_t my_pe = static_cast<uint32_t>(aclshmem_my_pe());
    const uint32_t pe_size = static_cast<uint32_t>(aclshmem_n_pes());
    __gm__ aclshmemx_sge_t* src_sges = reinterpret_cast<__gm__ aclshmemx_sge_t*>(desc_src);
    __gm__ aclshmemx_sge_t* get_sges = reinterpret_cast<__gm__ aclshmemx_sge_t*>(desc_get);
    __gm__ uint64_t* signal_addr = reinterpret_cast<__gm__ uint64_t*>(signals) + my_pe;

    for (uint32_t peer = 0; peer < pe_size; ++peer) {
        if (peer == my_pe) {
            continue;
        }
        const int32_t peer_id = static_cast<int32_t>(peer);

        // Gather: concatenate the local segments into the peer's contiguous slot owned by this PE.
        aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3>(
            put_dst + static_cast<uint64_t>(my_pe) * GATHER_BYTES, src_sges, wqe_buf, SEGMENT_COUNT, peer_id);
        aclshmemx_udma_quiet(peer_id);

        // Scatter: split the peer's contiguous slot into this PE's local destination segments.
        aclshmemx_udma_get_nbi<uint8_t, PIPE_MTE3>(
            get_sges + peer * SEGMENT_COUNT, get_src + static_cast<uint64_t>(peer) * GATHER_BYTES, wqe_buf,
            SEGMENT_COUNT, peer_id);
        aclshmemx_udma_quiet(peer_id);

        // Gather plus remote signal update in one WRITE_WITH_NOTIFY WQE.
        aclshmemx_udma_put_signal_nbi<uint8_t, PIPE_MTE3>(
            signal_dst + static_cast<uint64_t>(my_pe) * GATHER_BYTES, src_sges, SEGMENT_COUNT, signal_addr,
            SIGNAL_VALUE, peer_id, wqe_buf);
        aclshmemx_udma_quiet(peer_id);
    }
}

void launch_udma_multi_sge(
    uint32_t block_dim, void* stream, uint8_t* put_dst, uint8_t* get_src, uint8_t* signal_dst, uint8_t* signals,
    uint8_t* desc_src, uint8_t* desc_get, uint8_t* dump)
{
    udma_multi_sge_kernel<<<block_dim, nullptr, stream>>>(
        put_dst, get_src, signal_dst, signals, desc_src, desc_get, dump);
}
