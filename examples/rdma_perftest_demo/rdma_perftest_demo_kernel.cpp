/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "acl/acl.h"
#include "shmem.h"

constexpr uint32_t MAGIC_VAL = 10;
constexpr uint32_t WARMUP_MESSAGE_LENGTH = 32;

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void rdma_highlevel_put_pingpong_latency(
    uint64_t fftsConfig, GM_ADDR gva, int message_length)
{
    util_set_ffts_config(fftsConfig);
    if (AscendC::GetSubBlockIdx() != 0) {
        return;
    }
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UB_ALIGN_SIZE);
    AscendC::LocalTensor<uint32_t> ubLocalRead = buf.GetWithOffset<uint32_t>(UB_ALIGN_SIZE / sizeof(uint32_t), 0);

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    uint32_t peer;

    // Warm up
    GM_ADDR warm_addr = gva + rank_size * message_length + WARMUP_MESSAGE_LENGTH * (rank + 1);
    if (rank == 0) {
        peer = 1;
        aclshmem_uint8_put_nbi(warm_addr, warm_addr, WARMUP_MESSAGE_LENGTH, peer);
        while (*(__gm__ uint32_t*)(gva + rank_size * message_length + WARMUP_MESSAGE_LENGTH * (peer + 1)) !=
               peer + MAGIC_VAL) {
            dcci_cachelines(gva + rank_size * message_length + WARMUP_MESSAGE_LENGTH * (peer + 1), sizeof(uint32_t));
            AscendC::GetSystemCycle();
        }
    } else {
        peer = 0;
        while (*(__gm__ uint32_t*)(gva + rank_size * message_length + WARMUP_MESSAGE_LENGTH * (peer + 1)) !=
               peer + MAGIC_VAL) {
            dcci_cachelines(gva + rank_size * message_length + WARMUP_MESSAGE_LENGTH * (peer + 1), sizeof(uint32_t));
            AscendC::GetSystemCycle();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        aclshmem_uint8_put_nbi(warm_addr, warm_addr, WARMUP_MESSAGE_LENGTH, peer);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    // Actual test
    GM_ADDR src_addr = gva + rank * message_length;
    if (rank == 0) {
        peer = 1;
        int64_t start = AscendC::GetSystemCycle();
        aclshmem_uint8_put_nbi(src_addr, src_addr, message_length, peer);
        while (*(__gm__ uint32_t*)(gva + message_length * 2 - 8) != peer + MAGIC_VAL) {
            dcci_cachelines(gva + message_length * 2 - 8, 8);
            AscendC::GetSystemCycle();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        int64_t end = AscendC::GetSystemCycle();
        *(__gm__ int64_t*)(gva + message_length * 2) = end - start;
    } else {
        peer = 0;
        while (*(__gm__ uint32_t*)(gva + message_length * 1 - 8) != peer + MAGIC_VAL) {
            dcci_cachelines(gva + message_length * 1 - 8, 8);
            AscendC::GetSystemCycle();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        aclshmem_uint8_put_nbi(src_addr, src_addr, message_length, peer);
    }
}

void rdma_highlevel_put_pingpong_latency_do(
    uint32_t block_dim, void* stream, uint64_t fftsConfig, uint8_t* gva, int message_length)
{
    rdma_highlevel_put_pingpong_latency<<<1, nullptr, stream>>>(fftsConfig, gva, message_length);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void rdma_postsend_cost(
    uint64_t fftsConfig, GM_ADDR gva, int message_length)
{
    util_set_ffts_config(fftsConfig);
    if (AscendC::GetSubBlockIdx() != 0) {
        return;
    }
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    // aclshmemx_roce_put_nbi requires at least 128 B of staging from the pointer it
    // receives (public contract in shmem_device_rdma.h). The staging area therefore
    // starts at offset 0; the small scratch tensors sit above it, so the pointer handed
    // to the engine keeps the full 128 B instead of the former 96 B tail.
    constexpr uint32_t roce_staging_bytes = 128;
    pipe.InitBuffer(buf, roce_staging_bytes + UB_ALIGN_SIZE_64 * 2);
    AscendC::LocalTensor<uint8_t> ubStaging = buf.GetWithOffset<uint8_t>(roce_staging_bytes, 0);
    AscendC::LocalTensor<uint32_t> ubLocal32 =
        buf.GetWithOffset<uint32_t>(UB_ALIGN_SIZE / sizeof(uint32_t), roce_staging_bytes);
    AscendC::LocalTensor<uint64_t> ubLocal64 =
        buf.GetWithOffset<uint64_t>(UB_ALIGN_SIZE / sizeof(uint64_t), roce_staging_bytes + UB_ALIGN_SIZE);

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    uint32_t peer;

    // Actual test
    GM_ADDR src_addr = gva + rank * message_length;

    if (rank == 0) {
        peer = 1;
        int64_t start = AscendC::GetSystemCycle();
        for (uint32_t i = 0; i < 500; i++) {
            aclshmemx_roce_put_nbi(
                src_addr, src_addr, (__ubuf__ uint8_t*)ubStaging.GetPhyAddr(), message_length, peer, 0);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        int64_t end = AscendC::GetSystemCycle();
        *(__gm__ int64_t*)(gva + message_length * 2) = end - start;
    }
}

void rdma_postsend_cost_do(uint32_t block_dim, void* stream, uint64_t fftsConfig, uint8_t* gva, int message_length)
{
    rdma_postsend_cost<<<1, nullptr, stream>>>(fftsConfig, gva, message_length);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void rdma_highlevel_put_bw(
    uint64_t fftsConfig, GM_ADDR gva, int message_length)
{
    util_set_ffts_config(fftsConfig);
    if (AscendC::GetSubBlockIdx() != 0) {
        return;
    }
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UB_ALIGN_SIZE * 2);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UB_ALIGN_SIZE_64, 0);

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    uint32_t peer;

    // Actual test
    GM_ADDR src_addr = gva + rank * message_length;
    if (rank == 0) {
        peer = 1;
        int64_t start = AscendC::GetSystemCycle();
        for (int i = 0; i < 10000; i++) {
            aclshmem_uint8_put_nbi(src_addr, src_addr, message_length, peer);
        }
        aclshmemx_roce_quiet(peer, (__ubuf__ uint8_t*)ubLocal.GetPhyAddr(), 0);
        aclshmem_uint8_put_nbi(gva + rank_size * message_length + 8, src_addr, sizeof(uint32_t), peer);
        while (*(__gm__ uint32_t*)(gva + message_length * rank_size + 16) != peer + MAGIC_VAL) {
            dcci_cachelines(gva + message_length * rank_size + 16, 8);
            AscendC::GetSystemCycle();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        int64_t end = AscendC::GetSystemCycle();
        *(__gm__ int64_t*)(gva + message_length * rank_size) = end - start;
    } else {
        peer = 0;
        while (*(__gm__ uint32_t*)(gva + rank_size * message_length + 8) != peer + MAGIC_VAL) {
            dcci_cachelines(gva + rank_size * message_length + 8, 8);
            AscendC::GetSystemCycle();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        aclshmem_uint8_put_nbi(gva + message_length * rank_size + 16, src_addr, sizeof(uint32_t), peer);
    }
}

void rdma_highlevel_put_bw_do(uint32_t block_dim, void* stream, uint64_t fftsConfig, uint8_t* gva, int message_length)
{
    rdma_highlevel_put_bw<<<1, nullptr, stream>>>(fftsConfig, gva, message_length);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void rdma_mte_put_bw(
    uint64_t fftsConfig, GM_ADDR gva, int message_length, int64_t iter)
{
    util_set_ffts_config(fftsConfig);
    AscendC::LocalTensor<uint32_t> ubLocal;
    ubLocal.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ubLocal.address_.bufferAddr = reinterpret_cast<uint64_t>(ACLSHMEM_INTERNAL_UB_BUF_START_ADDR);
    ubLocal.address_.dataLen = UB_ALIGN_SIZE_64 * 2;

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    uint32_t peer;

    // RoCE barrier_all is a WORLD collective: only block 0 issues it, then both
    // AIV blocks rendezvous locally. Calling it from both blocks would make two
    // AIVs of the same PE race on the same RoCE team counters.
    if (AscendC::GetBlockIdx() == 0) {
        aclshmemx_roce_barrier_all();
    }
    AscendC::SyncAll<true>();

    // Core 0, RDMA
    if (AscendC::GetBlockIdx() == 0) {
        GM_ADDR src_addr = gva + rank * message_length;
        if (rank == 0) {
            peer = 1;
            int64_t start = AscendC::GetSystemCycle();
            for (int i = 0; i < 10000; i++) {
                aclshmemx_roce_put_nbi(
                    src_addr, src_addr, (__ubuf__ uint8_t*)ubLocal.GetPhyAddr(), message_length, peer, 0);
            }
            aclshmemx_roce_quiet(peer, (__ubuf__ uint8_t*)ubLocal.GetPhyAddr(), 0);
            aclshmemx_roce_put_nbi(
                gva + rank_size * message_length * 2 + 8, src_addr, (__ubuf__ uint8_t*)ubLocal.GetPhyAddr(),
                sizeof(int64_t), peer, 0);
            while (*(__gm__ int64_t*)(gva + message_length * rank_size * 2 + 16) != peer + MAGIC_VAL + iter) {
                dcci_cachelines(gva + message_length * rank_size * 2 + 16, 8);
                AscendC::GetSystemCycle();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            int64_t end = AscendC::GetSystemCycle();
            *(__gm__ int64_t*)(gva + message_length * rank_size * 2) = end - start;
        } else {
            peer = 0;
            while (*(__gm__ int64_t*)(gva + rank_size * message_length * 2 + 8) != peer + MAGIC_VAL + iter) {
                dcci_cachelines(gva + rank_size * message_length * 2 + 8, 8);
                AscendC::GetSystemCycle();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            aclshmemx_roce_put_nbi(
                gva + rank_size * message_length * 2 + 16, src_addr, (__ubuf__ uint8_t*)ubLocal.GetPhyAddr(),
                sizeof(int64_t), peer, 0);
        }
    } else { // core 1, MTE
        GM_ADDR src_addr = gva + (rank + rank_size) * message_length;
        // Force the MTE engine and provide the sample-owned UB buffer explicitly;
        // the high-level putmem API would follow data_op_engine_type (ROCE here).
        // Staging is 16 KiB (the engine's previous default): 128 B is only the
        // public-API minimum, and using it would split a 128 KiB message into
        // 1024 chunks and change the benchmark.
        AscendC::TPipe mtePipe;
        AscendC::TBuf<AscendC::TPosition::VECOUT> mteBuf;
        mtePipe.InitBuffer(mteBuf, 16 * 1024);
        AscendC::LocalTensor<uint8_t> mteUb = mteBuf.GetWithOffset<uint8_t>(16 * 1024, 0);
        auto* ub_buf = (__ubuf__ uint8_t*)mteUb.GetPhyAddr();
        constexpr uint32_t ub_buf_bytes = 16 * 1024;
        if (rank == 0) {
            peer = 1;
            int64_t start = AscendC::GetSystemCycle();
            for (int i = 0; i < 10000; i++) {
                aclshmemx_mte_put_nbi(src_addr, src_addr, ub_buf, ub_buf_bytes, message_length, peer, 0);
            }
            aclshmemx_mte_quiet();
            AscendC::PipeBarrier<PIPE_ALL>();
            aclshmemx_mte_put_nbi(
                gva + rank_size * message_length * 2 + 24, src_addr, ub_buf, ub_buf_bytes, sizeof(uint32_t), peer, 0);
            while (*(__gm__ uint32_t*)(gva + message_length * rank_size * 2 + 32) != peer + MAGIC_VAL + iter) {
                dcci_cachelines(gva + message_length * rank_size * 2 + 32, 8);
                AscendC::GetSystemCycle();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            int64_t end = AscendC::GetSystemCycle();
            *(__gm__ int64_t*)(gva + message_length * rank_size * 2 + 48) = end - start;
        } else {
            peer = 0;
            while (*(__gm__ uint32_t*)(gva + rank_size * message_length * 2 + 24) != peer + MAGIC_VAL + iter) {
                dcci_cachelines(gva + rank_size * message_length * 2 + 24, 8);
                AscendC::GetSystemCycle();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            aclshmemx_mte_put_nbi(
                gva + rank_size * message_length * 2 + 32, src_addr, ub_buf, ub_buf_bytes, sizeof(uint32_t), peer, 0);
        }
    }
}

void rdma_mte_put_bw_do(
    uint32_t block_dim, void* stream, uint64_t fftsConfig, uint8_t* gva, int message_length, int64_t iter)
{
    rdma_mte_put_bw<<<2, nullptr, stream>>>(fftsConfig, gva, message_length, iter);
}
