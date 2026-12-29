/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "incast_kernel.h"
#include "../../common/team_rma.h"

template <typename T, aclshmem_benchmark_backend_t B, bool IS_PUT>
struct incast_batch_t {
    GM_ADDR dst;
    __gm__ T* src;
    team_phase_sync_t<B> sync;
    uint32_t pe;
    uint32_t edge_count;
    uint32_t core_index;
    uint32_t core_count;
    IncastParams params;

    __aicore__ inline bool has_work() const { return core_index < edge_count; }

    __aicore__ inline void run(uint32_t rounds) const
    {
        if (!has_work()) {
            return;
        }
        auto* ub = reinterpret_cast<__ubuf__ T*>(sync.scratch);
        for (uint32_t r = 0; r < rounds; ++r) {
            for (uint32_t edge = core_index; edge < edge_count; edge += core_count) {
                const uint32_t slot = IS_PUT ? pe - (pe > params.root) : edge;
                const uint32_t peer = IS_PUT ? params.root : edge + (edge >= params.root);
                auto* slot_dst = reinterpret_cast<__gm__ T*>(dst + slot * params.slot_stride_bytes);
                team_transfer_peer<T, B, IS_PUT>(
                    slot_dst, src, ub, params.ub_capacity_bytes, params.element_count, peer, core_index);
            }
        }
    }
};

template <typename T, aclshmem_benchmark_backend_t B, bool IS_PUT>
__aicore__ inline void run_incast_phase(
    uint64_t ffts_addr, GM_ADDR dst, GM_ADDR src, IncastParams params, GM_ADDR duration, GM_ADDR core_durations,
    uint32_t warmup, uint32_t rounds)
{
    util_set_ffts_config(ffts_addr);
    const uint32_t pe = static_cast<uint32_t>(aclshmem_my_pe());
    const uint32_t edge_count = IS_PUT ? 1 : static_cast<uint32_t>(aclshmem_n_pes()) - 1;
    const uint32_t core_index = AscendC::GetBlockIdx();
    const uint32_t core_count = static_cast<uint32_t>(AscendC::GetBlockNum());
    const bool is_root = pe == params.root;
    const bool is_issuer = IS_PUT ? !is_root : is_root;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buffer;
    pipe.InitBuffer(buffer, params.ub_capacity_bytes);
    auto scratch = buffer.GetWithOffset<uint8_t>(params.ub_capacity_bytes, 0);
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(scratch.GetPhyAddr());
    const incast_batch_t<T, B, IS_PUT> batch{
        dst, reinterpret_cast<__gm__ T*>(src), {ub}, pe, is_issuer ? edge_count : 0, core_index, core_count, params};
    run_team_phase<B>(batch, duration, core_durations, warmup, rounds, params.root, IS_PUT);
}

template <typename T, aclshmem_benchmark_backend_t B, bool IS_PUT>
ACLSHMEM_GLOBAL_VECTOR void incast_correctness_kernel(uint64_t ffts_addr, GM_ADDR dst, GM_ADDR src, IncastParams params)
{
    run_incast_phase<T, B, IS_PUT>(ffts_addr, dst, src, params, nullptr, nullptr, 0, 1);
}

template <typename T, aclshmem_benchmark_backend_t B, bool IS_PUT>
ACLSHMEM_GLOBAL_VECTOR void incast_measurement_kernel(
    uint64_t ffts_addr, GM_ADDR dst, GM_ADDR src, IncastParams params, GM_ADDR duration, GM_ADDR core_durations,
    uint32_t warmup, uint32_t rounds)
{
    run_incast_phase<T, B, IS_PUT>(ffts_addr, dst, src, params, duration, core_durations, warmup, rounds);
}

extern "C" int launch_incast_correctness(const incast_launch_t& args)
{
    return dispatch_team_kernel(args, [&](auto operation, auto element) {
        using Rma = decltype(operation);
        incast_correctness_kernel<decltype(element), Rma::backend, Rma::is_put>
            <<<args.core_count, nullptr, args.stream>>>(args.ffts_addr, args.dst, args.src, args.params);
    });
}

extern "C" int launch_incast_measurement(
    const incast_launch_t& args, uint8_t* duration, uint8_t* core_durations, uint32_t warmup, uint32_t rounds)
{
    return dispatch_team_kernel(args, [&](auto operation, auto element) {
        using Rma = decltype(operation);
        incast_measurement_kernel<decltype(element), Rma::backend, Rma::is_put>
            <<<args.core_count, nullptr, args.stream>>>(
                args.ffts_addr, args.dst, args.src, args.params, duration, core_durations, warmup, rounds);
    });
}
