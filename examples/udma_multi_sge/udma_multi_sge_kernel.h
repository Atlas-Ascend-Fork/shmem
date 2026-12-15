/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef UDMA_MULTI_SGE_KERNEL_H
#define UDMA_MULTI_SGE_KERNEL_H

#include <cstdint>

// Host/kernel layout contract: every PE owns SEGMENT_COUNT local segments of different byte
// lengths, separated by gaps so the local layout is genuinely non-contiguous.
constexpr uint32_t SEGMENT_COUNT = 3;
constexpr uint32_t SEGMENT_STRIDE = 64;
constexpr uint32_t SEGMENT_LENGTHS[SEGMENT_COUNT] = {32, 16, 24}; // byte lengths
constexpr uint32_t GATHER_BYTES = 32 + 16 + 24;                   // concatenation of all segments
constexpr uint32_t SCATTER_SPAN = SEGMENT_COUNT * SEGMENT_STRIDE;
constexpr uint64_t SIGNAL_VALUE = 1000ULL;
constexpr uint8_t GUARD_BYTE = 0xEE;
constexpr uint64_t DEBUG_DUMP_SIZE = 200UL * 1024UL * 1024UL;

static_assert(GATHER_BYTES <= SCATTER_SPAN, "segments must fit inside the scattered span");

void launch_udma_multi_sge(
    uint32_t block_dim, void* stream, uint8_t* put_dst, uint8_t* get_src, uint8_t* signal_dst, uint8_t* signals,
    uint8_t* desc_src, uint8_t* desc_get, uint8_t* dump);

#endif // UDMA_MULTI_SGE_KERNEL_H
