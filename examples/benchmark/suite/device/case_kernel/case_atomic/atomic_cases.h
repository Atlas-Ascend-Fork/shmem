/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SHMEMI_BENCHMARK_ATOMIC_CASES_H
#define SHMEMI_BENCHMARK_ATOMIC_CASES_H

#include "../../benchmark_types.h"

// The Atomic RDMA build pair is restricted to Ascend950 XSCALE by CMake.
#if defined(ACLSHMEM_SOC_950) && defined(BENCHMARK_HAS_RDMA) && defined(ACLSHMEM_RDMA_V2_SUPPORT)
#define ATOMIC_HAS_XSCALE
#endif

namespace shmem_benchmark {

enum class AtomicOp : uint32_t {
    FETCH,
    SET,
    SWAP,
    COMPARE_SWAP,
    INC,
    ADD,
    FETCH_INC,
    FETCH_ADD,
    AND,
    OR,
    XOR,
    FETCH_AND,
    FETCH_OR,
    FETCH_XOR
};
enum class atomic_mode_t : uint32_t { LATENCY, BATCH };

// Every phase uses the same slot value for PE1 initialization and PE0's CAS comparison.
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
__aicore__
#endif
    constexpr uint64_t
    atomic_initial_value(AtomicOp op, uint64_t slot)
{
    switch (op) {
        case AtomicOp::SET:
        case AtomicOp::SWAP:
        case AtomicOp::COMPARE_SWAP:
            return slot + 2;
        // Every slot must change when AND clears bit 0 or OR sets it.
        case AtomicOp::AND:
        case AtomicOp::FETCH_AND:
            return 2 * slot + 1;
        case AtomicOp::OR:
        case AtomicOp::FETCH_OR:
            return 2 * slot + 2;
        default:
            return slot + 1;
    }
}

inline constexpr uint32_t ATOMIC_OPERAND = 1;

struct atomic_operation_t {
    AtomicOp op;
    const char* name;
    bool returns_old;
    bool is_bitwise;
};

inline constexpr atomic_operation_t ATOMIC_OPERATIONS[] = {
    {AtomicOp::FETCH, "fetch", true, false},
    {AtomicOp::SET, "set", false, false},
    {AtomicOp::SWAP, "swap", true, false},
    {AtomicOp::COMPARE_SWAP, "compare_swap", true, false},
    {AtomicOp::INC, "inc", false, false},
    {AtomicOp::ADD, "add", false, false},
    {AtomicOp::FETCH_INC, "fetch_inc", true, false},
    {AtomicOp::FETCH_ADD, "fetch_add", true, false},
    {AtomicOp::AND, "and", false, true},
    {AtomicOp::OR, "or", false, true},
    {AtomicOp::XOR, "xor", false, true},
    {AtomicOp::FETCH_AND, "fetch_and", true, true},
    {AtomicOp::FETCH_OR, "fetch_or", true, true},
    {AtomicOp::FETCH_XOR, "fetch_xor", true, true},
};

inline constexpr aclshmem_benchmark_backend_t ATOMIC_BACKENDS[] = {
    aclshmem_benchmark_backend_t::MTE, aclshmem_benchmark_backend_t::UDMA, aclshmem_benchmark_backend_t::RDMA};
struct atomic_mode_name_t {
    atomic_mode_t mode;
    const char* name;
};
inline constexpr atomic_mode_name_t ATOMIC_MODES[] = {
    {atomic_mode_t::LATENCY, "latency"}, {atomic_mode_t::BATCH, "batch"}};
struct atomic_dtype_name_t {
    aclshmem_benchmark_dtype_t dtype;
    const char* name;
};
inline constexpr atomic_dtype_name_t ATOMIC_DTYPES[] = {
    {aclshmem_benchmark_dtype_t::UINT32, "uint32"},
    {aclshmem_benchmark_dtype_t::INT32, "int32"},
    {aclshmem_benchmark_dtype_t::UINT64, "uint64"},
    {aclshmem_benchmark_dtype_t::INT64, "int64"}};

constexpr const atomic_operation_t* atomic_operation(AtomicOp op)
{
    for (const auto& operation : ATOMIC_OPERATIONS) {
        if (operation.op == op) {
            return &operation;
        }
    }
    return nullptr;
}

constexpr bool supports_operation(aclshmem_benchmark_backend_t backend, AtomicOp op)
{
    using Backend = aclshmem_benchmark_backend_t;
    const auto* operation = atomic_operation(op);
    return operation != nullptr && ((backend == Backend::MTE && !operation->is_bitwise) || backend == Backend::UDMA ||
                                    backend == Backend::RDMA);
}

// This is the required matrix, independent of the kernels linked into a particular build.
constexpr bool supports_point(
    aclshmem_benchmark_backend_t backend, AtomicOp op, atomic_mode_t mode, aclshmem_benchmark_dtype_t dtype)
{
    using Backend = aclshmem_benchmark_backend_t;
    using Dtype = aclshmem_benchmark_dtype_t;
    if (!supports_operation(backend, op)) {
        return false;
    }
    if (mode == atomic_mode_t::BATCH) {
        return dtype == Dtype::UINT64;
    }
    return mode == atomic_mode_t::LATENCY &&
           (dtype == Dtype::UINT32 || dtype == Dtype::UINT64 ||
            (backend == Backend::RDMA && (dtype == Dtype::INT32 || dtype == Dtype::INT64)));
}

struct atomic_backend_build_t {
    bool is_enabled;
    const char* reason;
};

// The device launcher builds these same backend specializations on Ascend950.
constexpr atomic_backend_build_t compiled_backend(aclshmem_benchmark_backend_t backend)
{
    using Backend = aclshmem_benchmark_backend_t;
    if (backend != Backend::BENCHMARK_BACKEND) {
        return {false, "Backend excluded by the selected build pair"};
    }
    if (backend != Backend::MTE && backend != Backend::UDMA && backend != Backend::RDMA) {
        return {false, "Unsupported Atomic backend"};
    }
#ifndef ACLSHMEM_SOC_950
    return {false, "Atomic requires an Ascend950 build"};
#else
#ifndef ATOMIC_HAS_XSCALE
    if (backend == Backend::RDMA) {
        return {false, "RDMA support is disabled in this build"};
    }
#endif
#ifdef ACLSHMEM_RELAY_SUPPORT
    if (backend == Backend::UDMA) {
        return {false, "UDMA Atomic requires direct UDMA (relay is enabled)"};
    }
#endif
    return {true, ""};
#endif
}

// Completion policy for the linked operations, shared by the kernel and its sample counters.
constexpr bool needs_group_quiet(aclshmem_benchmark_backend_t backend, AtomicOp op)
{
    const auto* operation = atomic_operation(op);
    using Backend = aclshmem_benchmark_backend_t;
    if (operation == nullptr) {
        return false;
    }
    switch (backend) {
        case Backend::MTE:
            return !operation->is_bitwise;
        case Backend::UDMA:
            return op == AtomicOp::INC || op == AtomicOp::ADD;
        case Backend::RDMA:
            return !operation->returns_old;
        default:
            return false;
    }
}

} // namespace shmem_benchmark
#endif
