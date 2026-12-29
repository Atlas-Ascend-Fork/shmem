/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_P2P_MEASUREMENT_KERNEL_H
#define SHMEMI_BENCHMARK_P2P_MEASUREMENT_KERNEL_H

#include "acl/acl.h"
#include "p2p_kernel.h"
#include "p2p_runner.h"
#include "../../adapter/adapter_rma_base.h"

__aicore__ inline void p2p_publish_cache_line(__gm__ int64_t* slot)
{
    AscendC::GlobalTensor<int64_t> line;
    line.SetGlobalBuffer(slot);
    AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(
        line);
}

template <class Channel, typename T>
__aicore__ inline void p2p_publish_result(
    const p2p_batch_t<T>& batch, __gm__ int64_t* durations, int64_t cycles, uint32_t pe, uint32_t cores,
    bool is_bidirectional, uint32_t core)
{
    constexpr auto backend = Channel::backend;
    using Options = typename Channel::options_t;
    __gm__ int64_t* own_slot = durations + (pe * cores + core) * ACLSHMEM_BENCHMARK_DURATION_STRIDE;
    *own_slot = cycles;
    p2p_publish_cache_line(own_slot);
    p2p_phase_sync<backend>();
    if (is_bidirectional) {
        if (pe == 0) {
            __gm__ int64_t* peer_slot = durations + (batch.peer * cores + core) * ACLSHMEM_BENCHMARK_DURATION_STRIDE;
            p2p_publish_cache_line(peer_slot);
            auto* workspace = batch.ub;
            uint32_t capacity = batch.ub_capacity_bytes;
            uint32_t qp = batch.qp_index;
            uint32_t event = batch.sync_id;
            if constexpr (Channel::uses_qp_plan) {
                const auto& request = batch.qp_requests[0];
                workspace = request.ub;
                capacity = request.ub_capacity_bytes;
                qp = request.qp_index;
                event = request.sync_id;
            }
            auto* ub = reinterpret_cast<__ubuf__ int64_t*>(workspace);
            aclshmem_benchmark_get<int64_t, backend, Options>(
                peer_slot, peer_slot, ub, capacity, 1, batch.peer, qp, event);
            aclshmem_benchmark_quiet<int64_t, backend, Options>(ub, capacity, batch.peer, qp, event);
        }
        p2p_phase_sync<backend>(); // Keep remote slots alive until PE0's get completes.
    }
}

template <typename T, class Shape, class Submit, class Channel>
ACLSHMEM_GLOBAL_VECTOR void p2p_measurement_kernel(
    uint64_t ffts_addr, GM_ADDR src_gva, GM_ADDR dst_gva, uint64_t payload_bytes, uint64_t core_offset_bytes,
    uint64_t slot_stride_bytes, GM_ADDR signals, GM_ADDR durations, uint32_t cores, uint32_t peer,
    uint32_t ub_capacity_bytes, uint32_t is_bidirectional, uint32_t sync_id, uint32_t relay_pe, uint32_t is_l2_enabled,
    uint32_t repeat, uint32_t length, uint32_t src_ld, uint32_t dst_ld, uint32_t full_batches, uint32_t window_rounds,
    uint32_t tail_rounds, uint32_t warmup_rounds, uint32_t qp_per_peer, GM_ADDR qp_map)
{
    util_set_ffts_config(ffts_addr);
    const p2p_transfer_params_t transfer{
        reinterpret_cast<uint64_t>(src_gva),
        reinterpret_cast<uint64_t>(dst_gva),
        payload_bytes,
        core_offset_bytes,
        slot_stride_bytes,
        reinterpret_cast<uint64_t>(signals),
        cores,
        peer,
        ub_capacity_bytes,
        is_bidirectional,
        sync_id,
        relay_pe,
        is_l2_enabled,
        {repeat, length, src_ld, dst_ld},
        reinterpret_cast<uint64_t>(qp_map),
        qp_per_peer};
    const p2p_batch_schedule_t schedule{full_batches, window_rounds, tail_rounds};
    const uint32_t pe = static_cast<uint32_t>(aclshmem_my_pe());
    const uint32_t core = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t ub_bytes = transfer.ub_capacity_bytes;
    const bool is_bidir = transfer.is_bidirectional != 0;
    const bool is_issuer = is_bidir || pe == 0;
    auto* duration_out = reinterpret_cast<__gm__ int64_t*>(durations);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buffer;
    pipe.InitBuffer(buffer, ub_bytes);
    auto local = buffer.GetWithOffset<uint8_t>(ub_bytes, 0);
    p2p_qp_request_storage_t<T, Channel::uses_qp_plan, Channel::backend> storage;
    p2p_batch_t<T> batch{};
    if constexpr (Channel::uses_qp_plan) {
        batch.qp_requests = storage.requests;
    }
    init_batch<T, Channel>(batch, transfer, reinterpret_cast<__ubuf__ T*>(local.GetPhyAddr()), core);

    const int64_t cycles = p2p_run_measurement<Shape, Submit, Channel, Channel::measurement_uses_slots>(
        batch, pe, is_issuer, warmup_rounds, schedule);
    p2p_publish_result<Channel>(batch, duration_out, cycles, pe, cores, is_bidir, core);
}

template <typename T, class Shape, class Submit, class Channel>
inline int launch_p2p_kernel(const p2p_measurement_args_t& args)
{
    const auto& transfer = args.transfer;
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    p2p_measurement_kernel<T, Shape, Submit, Channel><<<args.transfer.cores, nullptr, args.stream>>>(
        args.ffts_addr, reinterpret_cast<uint8_t*>(transfer.src_addr), reinterpret_cast<uint8_t*>(transfer.dst_addr),
        transfer.payload_bytes, transfer.core_offset_bytes, transfer.slot_stride_bytes,
        reinterpret_cast<uint8_t*>(transfer.signals_addr), reinterpret_cast<uint8_t*>(args.durations_addr),
        transfer.cores, transfer.peer, transfer.ub_capacity_bytes, transfer.is_bidirectional, transfer.sync_id,
        transfer.relay_pe, transfer.is_l2_enabled, transfer.layout.repeat, transfer.layout.length,
        transfer.layout.src_ld, transfer.layout.dst_ld, static_cast<uint32_t>(args.schedule.full_batches),
        args.schedule.window_rounds, args.schedule.tail_rounds, args.warmup_rounds, transfer.qp_per_peer,
        reinterpret_cast<uint8_t*>(transfer.qp_map_addr));
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

#endif
