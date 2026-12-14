/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_DISPATCH_DTYPE_H
#define SHMEMI_BENCHMARK_DISPATCH_DTYPE_H

#include "../benchmark_types.h"

template <typename Launch>
inline int dispatch_benchmark_dtype(aclshmem_benchmark_dtype_t dtype, Launch launch)
{
    using DType = aclshmem_benchmark_dtype_t;
    switch (dtype) {
        case DType::FLOAT:
            return launch(float{});
        case DType::INT8:
            return launch(int8_t{});
        case DType::INT16:
            return launch(int16_t{});
        case DType::INT32:
            return launch(int32_t{});
        case DType::INT64:
            return launch(int64_t{});
        case DType::UINT8:
            return launch(uint8_t{});
        case DType::UINT16:
            return launch(uint16_t{});
        case DType::UINT32:
            return launch(uint32_t{});
        case DType::UINT64:
            return launch(uint64_t{});
        default:
            return -1;
    }
}

#endif
