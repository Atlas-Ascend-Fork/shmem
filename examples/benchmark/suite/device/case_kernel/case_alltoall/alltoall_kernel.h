/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_DEVICE_ALLTOALL_H
#define SHMEMI_BENCHMARK_DEVICE_ALLTOALL_H

#include "../../benchmark_types.h"

enum class alltoall_size_scope_t : uint32_t { PER_MESSAGE, PER_RANK_TOTAL };
enum class alltoall_algorithm_t : uint32_t { PAIRWISE, CONCURRENT_DIRECT };

struct alltoall_case_config_t {
    alltoall_size_scope_t size_scope = alltoall_size_scope_t::PER_MESSAGE;
    alltoall_algorithm_t algorithm = alltoall_algorithm_t::PAIRWISE;
    uint32_t peer_concurrency = 1; // Number of cyclic distances in a global phase.
};

// The source's first extra_slots TX slots each carry one more element.
// Only the Host converts bytes to elements. The kernel receives this struct by value.
struct AlltoallParams {
    uint64_t slot_stride_bytes;
    uint32_t base_elements;
    uint32_t extra_slots;
    uint32_t peer_concurrency;
    uint32_t ub_capacity_bytes;
};

struct alltoall_launch_t {
    void* stream;
    uint64_t ffts_addr;
    uint8_t* dst;
    uint8_t* src;
    uint32_t core_count;
    aclshmem_benchmark_backend_t backend;
    aclshmem_benchmark_operation_t op;
    aclshmem_benchmark_dtype_t dtype;
    AlltoallParams params;
};

// Return submission status. The Host must drain the stream before inspecting the result.
extern "C" int launch_alltoall_correctness(const alltoall_launch_t& args);
extern "C" int launch_alltoall_measurement(
    const alltoall_launch_t& args, uint8_t* duration, uint8_t* core_durations, uint32_t warmup, uint32_t rounds);

#endif
