/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "alltoall_kernel.h"
#include "../../common/team_rma.h"

template <typename T, aclshmem_benchmark_backend_t B, bool IS_PUT>
struct alltoall_batch_t {
    GM_ADDR dst;
    GM_ADDR src;
    team_phase_sync_t<B> sync;
    uint32_t pe;
    uint32_t pe_count;
    uint32_t core_index;
    uint32_t core_count;
    AlltoallParams params;

    struct edge_t {
        uint32_t peer;
        uint32_t elements;
        uint64_t tx_offset_bytes;
        uint64_t rx_offset_bytes;
    };

    __aicore__ inline edge_t edge_for(uint32_t distance) const
    {
        const uint32_t peer = IS_PUT ? (pe + distance) % pe_count : (pe + pe_count - distance) % pe_count;
        const uint32_t source = IS_PUT ? pe : peer;
        const uint32_t destination = IS_PUT ? peer : pe;
        const uint32_t tx_slot = destination < source ? destination : destination - 1;
        const uint32_t rx_slot = source < destination ? source : source - 1;
        // Get reverses the issuer, not the assignment of remainders to the source's TX slots.
        return {
            peer, params.base_elements + (tx_slot < params.extra_slots), tx_slot * params.slot_stride_bytes,
            rx_slot * params.slot_stride_bytes};
    }

    __aicore__ inline bool has_work() const
    {
        for (uint32_t start = 1; start < pe_count; start += params.peer_concurrency) {
            const uint32_t end = start + params.peer_concurrency;
            for (uint32_t d = start + core_index; d < end && d < pe_count; d += core_count) {
                if (edge_for(d).elements != 0) {
                    return true;
                }
            }
        }
        return false;
    }

    __aicore__ inline void run(uint32_t rounds) const
    {
        auto* ub = reinterpret_cast<__ubuf__ T*>(sync.scratch);
        for (uint32_t r = 0; r < rounds; ++r) {
            for (uint32_t start = 1; start < pe_count; start += params.peer_concurrency) {
                const uint32_t end = start + params.peer_concurrency;
                for (uint32_t d = start + core_index; d < end && d < pe_count; d += core_count) {
                    const auto edge = edge_for(d);
                    team_transfer_peer<T, B, IS_PUT>(
                        reinterpret_cast<__gm__ T*>(dst + edge.rx_offset_bytes),
                        reinterpret_cast<__gm__ T*>(src + edge.tx_offset_bytes), ub, params.ub_capacity_bytes,
                        edge.elements, edge.peer, core_index);
                }
                // Even idle cores join every group, including the last one before the timer stops.
                sync.wait();
            }
        }
    }
};

template <typename T, aclshmem_benchmark_backend_t B, bool IS_PUT>
__aicore__ inline void run_alltoall_phase(
    uint64_t ffts_addr, GM_ADDR dst, GM_ADDR src, AlltoallParams params, GM_ADDR duration, GM_ADDR core_durations,
    uint32_t warmup, uint32_t rounds)
{
    util_set_ffts_config(ffts_addr);
    const uint32_t pe = static_cast<uint32_t>(aclshmem_my_pe());
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buffer;
    pipe.InitBuffer(buffer, params.ub_capacity_bytes);
    auto scratch = buffer.GetWithOffset<uint8_t>(params.ub_capacity_bytes, 0);
    const uint32_t pe_count = static_cast<uint32_t>(aclshmem_n_pes());
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(scratch.GetPhyAddr());
    const uint32_t core = AscendC::GetBlockIdx();
    const uint32_t core_count = static_cast<uint32_t>(AscendC::GetBlockNum());
    const alltoall_batch_t<T, B, IS_PUT> batch{dst, src, {ub}, pe, pe_count, core, core_count, params};
    run_team_phase<B, /*SYNC_IN_BATCH=*/true>(batch, duration, core_durations, warmup, rounds, 0, true);
}

template <typename T, aclshmem_benchmark_backend_t B, bool IS_PUT>
ACLSHMEM_GLOBAL_VECTOR void alltoall_correctness_kernel(
    uint64_t ffts_addr, GM_ADDR dst, GM_ADDR src, AlltoallParams params)
{
    run_alltoall_phase<T, B, IS_PUT>(ffts_addr, dst, src, params, nullptr, nullptr, 0, 1);
}

template <typename T, aclshmem_benchmark_backend_t B, bool IS_PUT>
ACLSHMEM_GLOBAL_VECTOR void alltoall_measurement_kernel(
    uint64_t ffts_addr, GM_ADDR dst, GM_ADDR src, AlltoallParams params, GM_ADDR duration, GM_ADDR core_durations,
    uint32_t warmup, uint32_t rounds)
{
    run_alltoall_phase<T, B, IS_PUT>(ffts_addr, dst, src, params, duration, core_durations, warmup, rounds);
}

extern "C" int launch_alltoall_correctness(const alltoall_launch_t& args)
{
    return dispatch_team_kernel(args, [&](auto operation, auto element) {
        using Rma = decltype(operation);
        alltoall_correctness_kernel<decltype(element), Rma::backend, Rma::is_put>
            <<<args.core_count, nullptr, args.stream>>>(args.ffts_addr, args.dst, args.src, args.params);
    });
}

extern "C" int launch_alltoall_measurement(
    const alltoall_launch_t& args, uint8_t* duration, uint8_t* core_durations, uint32_t warmup, uint32_t rounds)
{
    return dispatch_team_kernel(args, [&](auto operation, auto element) {
        using Rma = decltype(operation);
        alltoall_measurement_kernel<decltype(element), Rma::backend, Rma::is_put>
            <<<args.core_count, nullptr, args.stream>>>(
                args.ffts_addr, args.dst, args.src, args.params, duration, core_durations, warmup, rounds);
    });
}
