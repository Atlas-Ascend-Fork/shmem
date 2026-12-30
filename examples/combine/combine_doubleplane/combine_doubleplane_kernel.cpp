/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "combine_kernel.h"
#include "kernel_operator.h"
#include "acl/acl.h"
#include "shmem.h"
#include "mstx_example_report.h"
#include "utils/prof/shmemi_prof.h"

#include <type_traits>

#undef inline
#include "opdev/fp16_t.h"
#define inline inline attribute((always_inline))

using namespace AscendC;

using fp16_t = op::fp16_t;

constexpr int64_t UB_DMA_MAX_SIZE = 190 * 1024;
constexpr uint32_t DIRECT_UB_OFFSET = 64;
constexpr uint32_t SDMA_UB_SIZE = 64;
constexpr uint32_t SDMA_UB_OFFSET = 191 * 1024;
constexpr uint32_t DIRECT_EVENT_ID = EVENT_ID1;
constexpr uint32_t SDMA_EVENT_ID = EVENT_ID0;
constexpr int64_t SDMA_ISSUE_LIMIT = 256;
constexpr uint64_t MIN_SDMA_BYTES = 2 * 1024 * 1024;
constexpr int64_t COMBINE_ASSIST_FIELDS = 3;
constexpr int64_t COMBINE_ALIGN_BYTES = 32;
constexpr int64_t COMBINE_STATUS_SLOT_BYTES = 64;
constexpr int64_t COMBINE_SLOT_INT32 = COMBINE_STATUS_SLOT_BYTES / static_cast<int64_t>(sizeof(int32_t));
constexpr int32_t COMBINE_STATUS_READY = 1;

#if defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
constexpr uint64_t COMBINE_CYCLES_PER_US = 50;
#else
constexpr uint64_t COMBINE_CYCLES_PER_US = 1000;
#endif
constexpr uint64_t COMBINE_STATUS_WAIT_TIMEOUT_CYCLES = 60ULL * 1000 * 1000 * COMBINE_CYCLES_PER_US;

ACLSHMEM_DEVICE int64_t CombineAlignUp(int64_t value, int64_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

ACLSHMEM_DEVICE bool CombineUseSdma(
    int64_t peer_rank, int64_t my_rank, int64_t token_count, int h, int64_t elem_size, uint64_t threshold_num,
    uint64_t threshold_den)
{
    if (peer_rank == my_rank || token_count <= 0 || threshold_den == 0) {
        return false;
    }
    const uint64_t bytes =
        static_cast<uint64_t>(token_count) * static_cast<uint64_t>(h) * static_cast<uint64_t>(elem_size);
    if (bytes < MIN_SDMA_BYTES) {
        return false;
    }
    return bytes * threshold_den > threshold_num;
}

ACLSHMEM_DEVICE int64_t CombineSegmentBegin(__gm__ int32_t* ep_recv_count, int64_t segment)
{
    return (segment == 0) ? 0 : ep_recv_count[segment - 1];
}

ACLSHMEM_DEVICE int64_t CombineSegmentEnd(__gm__ int32_t* ep_recv_count, int64_t segment)
{
    return ep_recv_count[segment];
}

ACLSHMEM_DEVICE uint64_t CombineThresholdDen(int64_t pe_size, int64_t local_expert_num)
{
    const int64_t remote_rank_num = pe_size > 1 ? pe_size - 1 : 1;
    return static_cast<uint64_t>(remote_rank_num) * static_cast<uint64_t>(local_expert_num);
}

ACLSHMEM_DEVICE uint64_t CombineThresholdNum(
    __gm__ int32_t* ep_recv_count, int64_t my_rank, int64_t pe_size, int64_t local_expert_num, int h, int64_t elem_size)
{
    uint64_t remote_tokens = 0;
    for (int64_t local_expert = 0; local_expert < local_expert_num; ++local_expert) {
        for (int64_t src_rank = 0; src_rank < pe_size; ++src_rank) {
            const int64_t segment = local_expert * pe_size + src_rank;
            const int64_t begin = CombineSegmentBegin(ep_recv_count, segment);
            const int64_t end = CombineSegmentEnd(ep_recv_count, segment);
            if (src_rank != my_rank) {
                remote_tokens += static_cast<uint64_t>(end - begin);
            }
        }
    }
    return remote_tokens * static_cast<uint64_t>(h) * static_cast<uint64_t>(elem_size);
}

ACLSHMEM_DEVICE bool CombineWaitStatus(__gm__ int32_t* status_addr, int64_t rank, int64_t slot)
{
    AscendC::GlobalTensor<int32_t> status_tensor;
    status_tensor.SetGlobalBuffer(status_addr);
    EXAMPLE_MSTX_FUSE_SCOPE_START();
    const uint64_t start_cycles = static_cast<uint64_t>(AscendC::GetSystemCycle());
    while (static_cast<uint64_t>(AscendC::GetSystemCycle()) - start_cycles < COMBINE_STATUS_WAIT_TIMEOUT_CYCLES) {
        dcci_cacheline(reinterpret_cast<__gm__ uint8_t*>(status_addr));
        // Prevent the compiler from hoisting or reusing the remotely updated status load.
        __asm__ __volatile__("" ::: "memory");
        if (status_tensor.GetValue(0) == COMBINE_STATUS_READY) {
            EXAMPLE_MSTX_FUSE_SCOPE_END();
            EXAMPLE_MSTX_SIGNAL_WAIT_REPORT(status_addr, ACLSHMEM_CMP_EQ, COMBINE_STATUS_READY);
            return true;
        }
    }
    EXAMPLE_MSTX_FUSE_SCOPE_END();
    // Public AscendC error path: report and abort the kernel (no SHMEM internal helper).
    AscendC::printf("combine READY wait timeout: rank=%d slot=%d\n", static_cast<int>(rank), static_cast<int>(slot));
    trap();
    return false;
}

template <typename T>
ACLSHMEM_DEVICE void combine_classic(
    uint64_t fftsAddr, __gm__ T* expand_x, __gm__ int32_t* assist_info_for_combine, __gm__ int32_t* ep_recv_count,
    __gm__ int32_t* expert_ids, __gm__ float* expert_scales, __gm__ T* x_out, __gm__ uint8_t* shmem_window, int bs,
    int h, int k, int moe_expert_num, int magic, int perf_mode, int full_frame_id, int comm_frame_id, int warmup_count,
    int loop_count)
{
    (void)warmup_count;
    (void)loop_count;
    util_set_ffts_config(fftsAddr);

    const int64_t aiv_index = GetBlockIdx();
    const int64_t my_rank = aclshmem_my_pe();
    const int64_t pe_size = aclshmem_n_pes();
    const bool active_core = aiv_index < pe_size;
    const int64_t local_expert_num = moe_expert_num / pe_size;
    const int64_t slot_num = bs * k;
    const int64_t data_stride =
        CombineAlignUp(h * static_cast<int64_t>(sizeof(T)), COMBINE_ALIGN_BYTES) / static_cast<int64_t>(sizeof(T));
    const int64_t data_bytes =
        CombineAlignUp(slot_num * data_stride * static_cast<int64_t>(sizeof(T)), COMBINE_STATUS_SLOT_BYTES);

    __gm__ T* data_base = (__gm__ T*)shmem_window;
    __gm__ int32_t* status_base = (__gm__ int32_t*)(shmem_window + data_bytes);
    __ubuf__ T* direct_tmp = (__ubuf__ T*)(static_cast<uint64_t>(DIRECT_UB_OFFSET));
    __ubuf__ T* sdma_tmp = (__ubuf__ T*)(static_cast<uint64_t>(SDMA_UB_OFFSET));

    // Stage 1: send expert outputs back to the original token owner using dispatch assist metadata.
    if (perf_mode != 0) {
        SHMEMI_PROF_START(full_frame_id);
        SHMEMI_PROF_START(comm_frame_id);
    }
    if (active_core) {
        const int64_t target_src_rank = aiv_index;
        const uint64_t threshold_num =
            CombineThresholdNum(ep_recv_count, my_rank, pe_size, local_expert_num, h, static_cast<int64_t>(sizeof(T)));
        const uint64_t threshold_den = CombineThresholdDen(pe_size, local_expert_num);
        bool has_sdma = false;
        int64_t sdma_outstanding = 0;

        for (int64_t local_expert = 0; local_expert < local_expert_num; ++local_expert) {
            const int64_t segment = local_expert * pe_size + target_src_rank;
            const int64_t begin = CombineSegmentBegin(ep_recv_count, segment);
            const int64_t end = CombineSegmentEnd(ep_recv_count, segment);
            const int64_t token_count = end - begin;
            const bool use_sdma = CombineUseSdma(
                target_src_rank, my_rank, token_count, h, static_cast<int64_t>(sizeof(T)), threshold_num,
                threshold_den);
            if (!use_sdma) {
                continue;
            }

            has_sdma = true;

            for (int64_t i = begin; i < end; ++i) {
                const int32_t token_id = assist_info_for_combine[i * COMBINE_ASSIST_FIELDS + 1];
                const int32_t topk_id = assist_info_for_combine[i * COMBINE_ASSIST_FIELDS + 2];
                const int64_t slot = token_id * k + topk_id;

                aclshmemx_sdma_qp_put_nbi(
                    data_base + slot * data_stride, expand_x + i * h, sdma_tmp, SDMA_UB_SIZE, h, target_src_rank,
                    aiv_index, SDMA_EVENT_ID);
                ++sdma_outstanding;
                if (sdma_outstanding >= SDMA_ISSUE_LIMIT) {
                    aclshmemx_sdma_qp_quiet(sdma_tmp, SDMA_UB_SIZE, aiv_index, SDMA_EVENT_ID);
                    sdma_outstanding = 0;
                }
            }
        }

        for (int64_t local_expert = 0; local_expert < local_expert_num; ++local_expert) {
            const int64_t segment = local_expert * pe_size + target_src_rank;
            const int64_t begin = CombineSegmentBegin(ep_recv_count, segment);
            const int64_t end = CombineSegmentEnd(ep_recv_count, segment);
            const int64_t token_count = end - begin;
            const bool use_sdma = CombineUseSdma(
                target_src_rank, my_rank, token_count, h, static_cast<int64_t>(sizeof(T)), threshold_num,
                threshold_den);
            if (use_sdma) {
                continue;
            }

            for (int64_t i = begin; i < end; ++i) {
                const int32_t token_id = assist_info_for_combine[i * COMBINE_ASSIST_FIELDS + 1];
                const int32_t topk_id = assist_info_for_combine[i * COMBINE_ASSIST_FIELDS + 2];
                const int64_t slot = token_id * k + topk_id;

                aclshmemx_mte_put_nbi(
                    data_base + slot * data_stride, expand_x + i * h, direct_tmp, UB_DMA_MAX_SIZE, h, target_src_rank,
                    DIRECT_EVENT_ID);
                AscendC::PipeBarrier<PIPE_ALL>();
                // Publish READY through the signal API so sanitizer can pair this SET with the receiver WAIT.
                aclshmemx_signal_op(
                    status_base + slot * COMBINE_SLOT_INT32, COMBINE_STATUS_READY, ACLSHMEM_SIGNAL_SET,
                    target_src_rank);
                const int32_t expert_id = expert_ids[slot];
                if (target_src_rank == my_rank && expert_id >= 0 && expert_id < moe_expert_num &&
                    expert_id / local_expert_num == my_rank) {
                    EXAMPLE_MSTX_CROSS_CORE_SET_FLAG_REPORT(static_cast<int32_t>(magic + slot), -1, true);
                }
            }
        }

        if (has_sdma && sdma_outstanding > 0) {
            aclshmemx_sdma_qp_quiet(sdma_tmp, SDMA_UB_SIZE, aiv_index, SDMA_EVENT_ID);
        }

        for (int64_t local_expert = 0; local_expert < local_expert_num; ++local_expert) {
            const int64_t segment = local_expert * pe_size + target_src_rank;
            const int64_t begin = CombineSegmentBegin(ep_recv_count, segment);
            const int64_t end = CombineSegmentEnd(ep_recv_count, segment);
            const int64_t token_count = end - begin;
            const bool use_sdma = CombineUseSdma(
                target_src_rank, my_rank, token_count, h, static_cast<int64_t>(sizeof(T)), threshold_num,
                threshold_den);
            if (!use_sdma) {
                continue;
            }

            for (int64_t i = begin; i < end; ++i) {
                const int32_t token_id = assist_info_for_combine[i * COMBINE_ASSIST_FIELDS + 1];
                const int32_t topk_id = assist_info_for_combine[i * COMBINE_ASSIST_FIELDS + 2];
                const int64_t slot = token_id * k + topk_id;

                aclshmemx_signal_op(
                    status_base + slot * COMBINE_SLOT_INT32, COMBINE_STATUS_READY, ACLSHMEM_SIGNAL_SET,
                    target_src_rank);
                const int32_t expert_id = expert_ids[slot];
                if (target_src_rank == my_rank && expert_id >= 0 && expert_id < moe_expert_num &&
                    expert_id / local_expert_num == my_rank) {
                    EXAMPLE_MSTX_CROSS_CORE_SET_FLAG_REPORT(static_cast<int32_t>(magic + slot), -1, true);
                }
            }
        }

        (void)threshold_num;
        (void)threshold_den;
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    if (perf_mode != 0) {
        SHMEMI_PROF_END(comm_frame_id);
    }
    // Match dispatch's stage boundary: all AIVs must finish publishing payload
    // and READY signals before any AIV starts waiting on the receive window.
    AscendC::SyncAll<true>();

    // Stage 2: wait for every topK result of each local token and reduce with expert_scales.
    for (int64_t token_id = aiv_index; token_id < bs; token_id += GetBlockNum()) {
        for (int64_t topk_id = 0; topk_id < k; ++topk_id) {
            const int64_t slot = token_id * k + topk_id;
            if (!CombineWaitStatus(status_base + slot * COMBINE_SLOT_INT32, my_rank, slot)) {
                return;
            }
            const int32_t expert_id = expert_ids[slot];
            if (expert_id >= 0 && expert_id < moe_expert_num && expert_id / local_expert_num == my_rank) {
                EXAMPLE_MSTX_CROSS_CORE_WAIT_FLAG_REPORT(static_cast<int32_t>(magic + slot), -1, true);
            }
        }

        for (int64_t j = 0; j < h; ++j) {
            float acc = 0.0F;
            for (int64_t topk_id = 0; topk_id < k; ++topk_id) {
                const int64_t slot = token_id * k + topk_id;
                const int32_t expert_id = expert_ids[slot];
                if (expert_id >= 0 && expert_id < moe_expert_num) {
                    acc += static_cast<float>(data_base[slot * data_stride + j]) * expert_scales[slot];
                }
            }
            x_out[token_id * h + j] = static_cast<T>(acc);
        }

        for (int64_t topk_id = 0; topk_id < k; ++topk_id) {
            const int64_t slot = token_id * k + topk_id;
            status_base[slot * COMBINE_SLOT_INT32] = 0;
        }
    }

    AscendC::SyncAll<true>();
    if (perf_mode != 0) {
        SHMEMI_PROF_END(full_frame_id);
    }
}

#define COMBINE_FUNC_DEF(type)                                                                                \
    extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void ShmemCombine_##type(                  \
        uint64_t fftsAddr, GM_ADDR expand_x, GM_ADDR assist_info_for_combine, GM_ADDR ep_recv_count,          \
        GM_ADDR expert_ids, GM_ADDR expert_scales, GM_ADDR x_out, GM_ADDR shmem_window, int bs, int h, int k, \
        int moe_expert_num, int magic, int perf_mode, int full_frame_id, int comm_frame_id, int warmup_count, \
        int loop_count)                                                                                       \
    {                                                                                                         \
        combine_classic<type>(                                                                                \
            fftsAddr, (__gm__ type*)expand_x, (__gm__ int32_t*)assist_info_for_combine,                       \
            (__gm__ int32_t*)ep_recv_count, (__gm__ int32_t*)expert_ids, (__gm__ float*)expert_scales,        \
            (__gm__ type*)x_out, (__gm__ uint8_t*)shmem_window, bs, h, k, moe_expert_num, magic, perf_mode,   \
            full_frame_id, comm_frame_id, warmup_count, loop_count);                                          \
    }

COMBINE_FUNC_DEF(int32_t);
COMBINE_FUNC_DEF(float16_t);

template <class T>
void combine_demo(
    uint32_t block_dim, void* stream, uint64_t fftsAddr, uint8_t* expand_x, int32_t* assist_info_for_combine,
    int32_t* ep_recv_count, int32_t* expert_ids, float* expert_scales, uint8_t* x_out, uint8_t* shmem_window, int bs,
    int h, int k, int moe_expert_num, int magic, int perf_mode, int full_frame_id, int comm_frame_id, int warmup_count,
    int loop_count)
{
    if (std::is_same<T, int32_t>::value || std::is_same<T, int>::value) {
        ShmemCombine_int32_t<<<block_dim, nullptr, stream>>>(
            fftsAddr, expand_x, reinterpret_cast<uint8_t*>(assist_info_for_combine),
            reinterpret_cast<uint8_t*>(ep_recv_count), reinterpret_cast<uint8_t*>(expert_ids),
            reinterpret_cast<uint8_t*>(expert_scales), x_out, shmem_window, bs, h, k, moe_expert_num, magic, perf_mode,
            full_frame_id, comm_frame_id, warmup_count, loop_count);
    } else if (std::is_same<T, fp16_t>::value) {
        ShmemCombine_float16_t<<<block_dim, nullptr, stream>>>(
            fftsAddr, expand_x, reinterpret_cast<uint8_t*>(assist_info_for_combine),
            reinterpret_cast<uint8_t*>(ep_recv_count), reinterpret_cast<uint8_t*>(expert_ids),
            reinterpret_cast<uint8_t*>(expert_scales), x_out, shmem_window, bs, h, k, moe_expert_num, magic, perf_mode,
            full_frame_id, comm_frame_id, warmup_count, loop_count);
    }
}

template void combine_demo<int32_t>(
    uint32_t block_dim, void* stream, uint64_t fftsAddr, uint8_t* expand_x, int32_t* assist_info_for_combine,
    int32_t* ep_recv_count, int32_t* expert_ids, float* expert_scales, uint8_t* x_out, uint8_t* shmem_window, int bs,
    int h, int k, int moe_expert_num, int magic, int perf_mode, int full_frame_id, int comm_frame_id, int warmup_count,
    int loop_count);
template void combine_demo<fp16_t>(
    uint32_t block_dim, void* stream, uint64_t fftsAddr, uint8_t* expand_x, int32_t* assist_info_for_combine,
    int32_t* ep_recv_count, int32_t* expert_ids, float* expert_scales, uint8_t* x_out, uint8_t* shmem_window, int bs,
    int h, int k, int moe_expert_num, int magic, int perf_mode, int full_frame_id, int comm_frame_id, int warmup_count,
    int loop_count);
