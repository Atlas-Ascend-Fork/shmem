/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SHMEMI_BENCHMARK_ATOMIC_KERNEL_H
#define SHMEMI_BENCHMARK_ATOMIC_KERNEL_H

#include "atomic_cases.h"

namespace shmem_benchmark {
enum class atomic_phase_t : uint32_t { CHECK, WARMUP, MEASURE };

// Passed by value to the device kernel. Counts refer to operations per group and groups per launch.
struct AtomicLaunchArgs {
    atomic_phase_t phase;
    uint32_t batch_element_count;
    uint32_t group_count;
};

// Device-written counters. Timing is in device cycles and populated in the measurement phase.
struct alignas(64) atomic_result_t {
    uint64_t cycles;
    uint64_t completed_groups;
    uint64_t has_old;
    uint64_t last_old_bits;
    uint64_t reserved[4];
};
static_assert(sizeof(atomic_result_t) == 64, "Atomic result occupies one cache line");
} // namespace shmem_benchmark

// Submit work on stream and return the launch status. The caller handles stream completion.
// target is symmetric GM. result points to one aligned atomic_result_t.
extern "C" int launch_aclshmem_benchmark_atomic(
    void* stream, uint64_t ffts_addr, uint8_t* target, uint8_t* result, int32_t peer,
    aclshmem_benchmark_backend_t backend, aclshmem_benchmark_dtype_t dtype, shmem_benchmark::AtomicOp op,
    const shmem_benchmark::AtomicLaunchArgs* args);

#endif
