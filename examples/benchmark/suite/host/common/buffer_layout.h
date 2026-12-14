/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_HOST_BUFFER_LAYOUT_H
#define SHMEMI_BENCHMARK_HOST_BUFFER_LAYOUT_H

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include "../../device/benchmark_types.h"
#include "host_device/shmem_common_types.h"

namespace shmem_benchmark {

// Byte lengths of the three GM regions in the symmetric arena.
struct region_sizes_t {
    uint64_t dst_bytes;
    uint64_t src_bytes;
    uint64_t duration_bytes;
};

// Region offsets are relative to the arena base.
struct BufferLayout {
    region_sizes_t sizes;
    uint64_t src_offset_bytes;
    uint64_t duration_offset_bytes;
    uint64_t total_bytes;
    uint64_t heap_bytes;
};

// Benchmark rounds every symmetric heap request to a 1 GiB increment before initialization.
constexpr unsigned long long HEAP_ALIGNMENT_BYTES = 1ULL << 30;
inline uint64_t align_buffer_bytes(uint64_t bytes, uint64_t alignment_bytes)
{
    if (alignment_bytes == 0 || bytes > UINT64_MAX - (alignment_bytes - 1)) {
        throw std::invalid_argument("buffer alignment exceeds uint64");
    }
    return (bytes + alignment_bytes - 1) / alignment_bytes * alignment_bytes;
}

inline BufferLayout plan_buffers(region_sizes_t sizes)
{
    constexpr uint64_t duration_slot_bytes = ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES;
    const uint64_t src_offset_bytes = align_buffer_bytes(sizes.dst_bytes, duration_slot_bytes);
    if (src_offset_bytes > ACLSHMEM_MAX_LOCAL_SIZE || sizes.src_bytes > ACLSHMEM_MAX_LOCAL_SIZE - src_offset_bytes) {
        throw std::invalid_argument("symmetric source or destination exceeds the SHMEM heap limit");
    }
    const uint64_t duration_offset_bytes = align_buffer_bytes(src_offset_bytes + sizes.src_bytes, duration_slot_bytes);
    if (duration_offset_bytes > ACLSHMEM_MAX_LOCAL_SIZE ||
        sizes.duration_bytes > ACLSHMEM_MAX_LOCAL_SIZE - duration_offset_bytes) {
        throw std::invalid_argument("symmetric timing region exceeds the SHMEM heap limit");
    }
    const uint64_t total_bytes = duration_offset_bytes + sizes.duration_bytes;
    return {
        sizes, src_offset_bytes, duration_offset_bytes, total_bytes,
        align_buffer_bytes(total_bytes, HEAP_ALIGNMENT_BYTES)};
}

} // namespace shmem_benchmark
#endif
