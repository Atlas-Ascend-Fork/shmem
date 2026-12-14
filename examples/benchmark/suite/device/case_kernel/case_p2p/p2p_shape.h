/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_P2P_SHAPE_H
#define SHMEMI_BENCHMARK_P2P_SHAPE_H

#include "p2p_batch.h"

struct p2p_contiguous_shape_t {
    template <typename T>
    __aicore__ static inline uint32_t get(const p2p_batch_t<T>& batch)
    {
        return batch.element_count;
    }
};

struct p2p_strided_shape_t {
    template <typename T>
    __aicore__ static inline non_contiguous_copy_param get(const p2p_batch_t<T>& batch)
    {
        return batch.layout;
    }
};

#endif
