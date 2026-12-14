/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_P2P_CONTIGUOUS_LAYOUT_H
#define SHMEMI_BENCHMARK_P2P_CONTIGUOUS_LAYOUT_H

#include "device/common/transfer_slice.h"

// Validate each owner's request before split_transfer narrows its element count.
// The old physical layout includes one gap after the last core as well.
inline bool p2p_contiguous_span(
    uint64_t payload_bytes, uint32_t element_bytes, uint32_t cores, uint64_t core_gap_bytes, uint64_t& span_bytes)
{
    if (element_bytes == 0 || cores == 0 || payload_bytes % element_bytes != 0 || core_gap_bytes % element_bytes != 0) {
        return false;
    }
    const uint64_t total_elements = payload_bytes / element_bytes;
    const uint64_t remainder = total_elements % cores;
    const uint64_t max_core_elements = total_elements / cores + (remainder != 0);
    if (total_elements < cores || (core_gap_bytes != 0 && remainder != 0) ||
        max_core_elements > UINT32_MAX / element_bytes || core_gap_bytes > (UINT64_MAX - payload_bytes) / cores) {
        return false;
    }
    span_bytes = payload_bytes + cores * core_gap_bytes;
    return true;
}

struct p2p_contiguous_slice_t {
    transfer_slice_t payload;
    uint64_t buffer_offset_elements;
};

// Host fill/verify and the AIV receive the same prevalidated geometry, in elements.
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
__aicore__
#endif
    inline p2p_contiguous_slice_t
    p2p_contiguous_slice(uint64_t total_elements, uint32_t cores, uint32_t core, uint64_t gap_elements)
{
    const auto payload = split_transfer(total_elements, cores, core);
    return {payload, payload.offset_elements + core * gap_elements};
}

#endif
