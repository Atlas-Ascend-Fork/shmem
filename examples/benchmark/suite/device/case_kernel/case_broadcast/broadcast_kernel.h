/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_DEVICE_BROADCAST_H
#define SHMEMI_BENCHMARK_DEVICE_BROADCAST_H

#include "../../benchmark_types.h"

// The root sends the same contiguous payload to every leaf in WORLD.
// Only the Host converts bytes to elements. The kernel receives this struct by value.
struct alignas(8) BroadcastParams {
    uint32_t element_count;
    uint32_t root;
    uint32_t ub_capacity_bytes;
};

struct broadcast_launch_t {
    void* stream;
    uint64_t ffts_addr;
    uint8_t* dst;
    uint8_t* src;
    uint32_t core_count;
    aclshmem_benchmark_backend_t backend;
    aclshmem_benchmark_operation_t op;
    aclshmem_benchmark_dtype_t dtype;
    BroadcastParams params;
};

// Return submission status. The Host must drain the stream before inspecting the result.
extern "C" int launch_broadcast_correctness(const broadcast_launch_t& args);
extern "C" int launch_broadcast_measurement(
    const broadcast_launch_t& args, uint8_t* duration, uint8_t* core_durations, uint32_t warmup, uint32_t rounds);

#endif
