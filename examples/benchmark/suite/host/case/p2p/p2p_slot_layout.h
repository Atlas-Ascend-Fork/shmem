/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_P2P_SLOT_LAYOUT_H
#define SHMEMI_BENCHMARK_P2P_SLOT_LAYOUT_H

#include <algorithm>
#include "../../common/buffer_layout.h"

// Bytes reserved before slotted payloads and after the signal region for correctness readback.
constexpr uint64_t ACLSHMEM_BENCHMARK_P2P_SLOT_GUARD_BYTES = 64;

struct p2p_slot_layout_t {
    uint64_t slot_stride_bytes;
    uint64_t signal_offset_bytes;
    shmem_benchmark::BufferLayout allocation;
};

inline uint64_t p2p_checked_extent(uint64_t count, uint64_t stride_bytes, uint64_t prefix_bytes)
{
    if (stride_bytes != 0 && count > (UINT64_MAX - prefix_bytes) / stride_bytes) {
        throw std::invalid_argument("P2P byte extent overflows uint64");
    }
    return prefix_bytes + count * stride_bytes;
}

inline p2p_slot_layout_t p2p_slot_layout(
    uint32_t capacity, uint64_t src_bytes, uint64_t dst_bytes, uint64_t duration_bytes, bool has_slots, bool has_signal)
{
    constexpr auto line = ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES;
    const uint64_t stride_bytes = has_slots ? shmem_benchmark::align_buffer_bytes(
                                                  p2p_checked_extent(1, std::max(src_bytes, dst_bytes), 1), line) :
                                              0;
    uint64_t signal_offset_bytes = 0;
    if (has_slots) {
        src_bytes = dst_bytes = p2p_checked_extent(capacity, stride_bytes, ACLSHMEM_BENCHMARK_P2P_SLOT_GUARD_BYTES);
        if (has_signal) {
            signal_offset_bytes = dst_bytes;
            const uint64_t guarded_bytes = p2p_checked_extent(1, ACLSHMEM_BENCHMARK_P2P_SLOT_GUARD_BYTES, dst_bytes);
            dst_bytes = p2p_checked_extent(capacity, sizeof(uint64_t), guarded_bytes);
        }
    }
    return {stride_bytes, signal_offset_bytes, shmem_benchmark::plan_buffers({dst_bytes, src_bytes, duration_bytes})};
}

#endif
