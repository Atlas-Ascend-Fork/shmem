/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_TRANSFER_SLICE_H
#define SHMEMI_BENCHMARK_TRANSFER_SLICE_H

#include <cstdint>

struct transfer_slice_t {
    uint64_t offset_elements;
    uint32_t element_count;
};

// The first lanes get the remainder. Empty slices are possible for short team edges.
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
__aicore__
#endif
    inline transfer_slice_t
    split_transfer(uint64_t element_count, uint32_t lanes, uint32_t lane)
{
    const uint64_t elements_per_lane = element_count / lanes;
    const uint64_t remainder_elements = element_count % lanes;
    return {
        elements_per_lane * lane + (lane < remainder_elements ? lane : remainder_elements),
        static_cast<uint32_t>(elements_per_lane + (lane < remainder_elements))};
}

#endif
