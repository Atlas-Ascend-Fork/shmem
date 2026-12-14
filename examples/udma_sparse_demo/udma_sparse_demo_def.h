/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef UDMA_SPARSE_DEMO_DEF_H
#define UDMA_SPARSE_DEMO_DEF_H

#include <cstdint>

#if defined(__CCE__)
#define UDMA_SPARSE_DEMO_HOST_DEVICE __forceinline__[host, aicore]
#else
#define UDMA_SPARSE_DEMO_HOST_DEVICE inline
#endif

enum DemoOperation : int32_t {
    DEMO_PUT = 0,
    DEMO_GET = 1,
    DEMO_PUT_SIGNAL = 2,
};

// Bits 63:48 encode the iteration, bits 47:32 the source PE, and bits 31:0 the logical QP.
// Each field is one-based, leaving zero as the value of an untouched signal slot.
UDMA_SPARSE_DEMO_HOST_DEVICE uint64_t SignalValue(int source, uint32_t q, uint32_t iteration)
{
    return (uint64_t{iteration + 1} << 48) | (uint64_t{static_cast<uint32_t>(source + 1)} << 32) | (q + 1);
}

#undef UDMA_SPARSE_DEMO_HOST_DEVICE

void launch_udma_sparse_demo(
    uint32_t qp_num, void* stream, uint8_t* symmetric, uint8_t* local_buffer, uint64_t* signals, uint32_t bytes_per_qp,
    uint64_t qp_mask, int32_t self, int32_t peer, int32_t operation, uint32_t iteration);

#endif
