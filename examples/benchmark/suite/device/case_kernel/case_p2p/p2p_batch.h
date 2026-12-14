/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_P2P_BATCH_H
#define SHMEMI_BENCHMARK_P2P_BATCH_H

#include "device/shmem_def.h"
#include "../../../p2p_contiguous_layout.h"
#include "../../../p2p_qp_layout.h"
#include "p2p_kernel.h"

// Both phases use the first VECOUT TBuf at offset zero. On the supported CANN targets its UB start
// is 64-byte aligned for SDMA. The Device header defines the byte offset of the reserved workspace.
static_assert(P2P_MTE_USER_UB_BYTES == ACLSHMEM_INTERNAL_UB_BUF_START_ADDR, "SHMEM barrier workspace boundary");

template <typename T>
struct p2p_qp_request_t {
    __gm__ T* src{};
    __gm__ T* dst{};
    uint64_t offset_elements{}; // Physical element offset from the current slot base.
    uint32_t element_count{};
    uint32_t qp_index{};
    __ubuf__ T* ub{};
    uint32_t ub_capacity_bytes{};
    uint32_t sync_id{};
};

template <typename T, bool USES_QP_PLAN, aclshmem_benchmark_backend_t B>
struct p2p_qp_request_storage_t {};

template <typename T, aclshmem_benchmark_backend_t B>
struct p2p_qp_request_storage_t<T, true, B> {
    p2p_qp_request_t<T> requests[p2p_qp_plan_capacity(B)];
};

// Device-local state. The kernel owns the pipe and the UB allocation.
template <typename T>
struct p2p_batch_t {
    __gm__ T* src_base{};
    __gm__ T* dst_base{};
    __gm__ T* src{};
    __gm__ T* dst{};
    __ubuf__ T* ub{};
    uint32_t ub_capacity_bytes{};
    uint32_t element_count{};
    non_contiguous_copy_param layout{};
    uint32_t peer{}, qp_index{}, sync_id{};
    uint32_t batch_rounds{}, slot_start{};
    uint64_t first_epoch{}, slot_stride_bytes{};
    __gm__ uint64_t* signals{};
    __gm__ uint64_t* signal_addr{};
    uint64_t signal_value{};
    bool is_l2_enabled{};
    uint32_t relay_pe{};
    p2p_qp_request_t<T>* qp_requests{};
    uint32_t qp_count{};
};

template <typename T>
__aicore__ inline void init_core_slice(
    p2p_batch_t<T>& batch, __gm__ T* dst, __gm__ T* src, uint64_t payload_bytes, uint32_t cores, uint32_t core,
    uint64_t core_gap_bytes)
{
    const auto slice = p2p_contiguous_slice(payload_bytes / sizeof(T), cores, core, core_gap_bytes / sizeof(T));
    batch.src_base = src + slice.buffer_offset_elements;
    batch.dst_base = dst + slice.buffer_offset_elements;
    batch.element_count = slice.payload.element_count;
    batch.src = batch.src_base;
    batch.dst = batch.dst_base;
}

template <typename T, class Channel>
__aicore__ inline void init_batch(
    p2p_batch_t<T>& batch, const p2p_transfer_params_t& transfer, __ubuf__ T* ub, uint32_t core)
{
    auto* dst = reinterpret_cast<__gm__ T*>(transfer.dst_addr);
    auto* src = reinterpret_cast<__gm__ T*>(transfer.src_addr);
    if constexpr (Channel::uses_qp_plan) {
        batch.src = batch.src_base = src;
        batch.dst = batch.dst_base = dst;
        const auto* offsets = reinterpret_cast<__gm__ const uint32_t*>(transfer.qp_map_addr);
        const auto* qp_ids = offsets + transfer.cores + 1;
        const uint32_t first = offsets[core];
        batch.qp_count = offsets[core + 1] - first;
        const uint32_t stride = p2p_qp_workspace_stride(transfer.ub_capacity_bytes, batch.qp_count);
        for (uint32_t j = 0; j < batch.qp_count; ++j) {
            const uint32_t slice_index = first + j;
            const auto slice = p2p_qp_physical_slice(
                transfer.payload_bytes / sizeof(T), transfer.qp_per_peer, slice_index, core,
                transfer.core_offset_bytes / sizeof(T));
            const uint64_t offset = slice.buffer_offset_elements;
            auto* workspace = reinterpret_cast<__ubuf__ uint8_t*>(ub) + j * stride;
            batch.qp_requests[j] = {
                src + offset,
                dst + offset,
                offset,
                slice.payload.element_count,
                qp_ids[slice_index],
                reinterpret_cast<__ubuf__ T*>(workspace),
                stride,
                EVENT_ID0};
        }
        batch.qp_index = batch.qp_requests[0].qp_index;
    } else {
        init_core_slice(batch, dst, src, transfer.payload_bytes, transfer.cores, core, transfer.core_offset_bytes);
        batch.qp_index = Channel::backend == aclshmem_benchmark_backend_t::MTE ? 0 : core;
    }
    batch.ub = ub;
    batch.ub_capacity_bytes = transfer.ub_capacity_bytes;
    batch.peer = transfer.peer;
    batch.sync_id = transfer.sync_id;
    batch.layout = {transfer.layout.repeat, transfer.layout.length, transfer.layout.src_ld, transfer.layout.dst_ld};
    batch.slot_stride_bytes = transfer.slot_stride_bytes;
    batch.signals = reinterpret_cast<__gm__ uint64_t*>(transfer.signals_addr);
    batch.is_l2_enabled = transfer.is_l2_enabled != 0;
    batch.relay_pe = transfer.relay_pe;
}

template <bool HAS_SIGNAL, bool USES_QP_PLAN, typename T>
__aicore__ inline void p2p_select_request(p2p_batch_t<T>& batch, uint32_t request_index)
{
    const uint32_t slot = batch.slot_start + request_index;
    const uint64_t offset_elements = slot * (batch.slot_stride_bytes / sizeof(T));
    batch.src = batch.src_base + offset_elements;
    batch.dst = batch.dst_base + offset_elements;
    if constexpr (USES_QP_PLAN) {
        for (uint32_t j = 0; j < batch.qp_count; ++j) {
            auto& req = batch.qp_requests[j];
            req.src = batch.src + req.offset_elements;
            req.dst = batch.dst + req.offset_elements;
        }
    }
    if constexpr (HAS_SIGNAL) {
        batch.signal_addr = batch.signals + slot;
        batch.signal_value = P2P_SIGNAL_BASE + batch.first_epoch + request_index;
    }
}

#endif
