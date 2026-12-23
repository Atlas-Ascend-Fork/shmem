/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "atomic_kernel.h"

#include "acl/acl.h"
#include "suite/device/adapter/adapter_amo_base.h"
#ifdef BENCHMARK_HAS_MTE
#include "suite/device/adapter/adapter_mte.h"
#endif
#if !defined(ACLSHMEM_RELAY_SUPPORT) && defined(BENCHMARK_HAS_UDMA)
#include "suite/device/adapter/adapter_udma.h"
#endif
#ifdef ATOMIC_HAS_XSCALE
#include "suite/device/adapter/adapter_rdma.h"
#endif
#include <type_traits>

using namespace shmem_benchmark;
namespace {
constexpr auto ATOMIC_MTE_BACKEND = aclshmem_benchmark_backend_t::MTE;
constexpr auto ATOMIC_RDMA_BACKEND = aclshmem_benchmark_backend_t::RDMA;
#ifdef BENCHMARK_HAS_MTE
static_assert(aclshmem_benchmark_has_atomic_v<ATOMIC_MTE_BACKEND>, "MTE Atomic requires an AMO adapter");
#endif
#if !defined(ACLSHMEM_RELAY_SUPPORT) && defined(BENCHMARK_HAS_UDMA)
constexpr auto ATOMIC_UDMA_BACKEND = aclshmem_benchmark_backend_t::UDMA;
static_assert(aclshmem_benchmark_has_atomic_v<ATOMIC_UDMA_BACKEND>, "UDMA Atomic requires an AMO adapter");
static_assert(aclshmem_benchmark_has_atomic_bitwise_v<ATOMIC_UDMA_BACKEND>, "UDMA Atomic requires bitwise AMOs");
#endif
#ifdef ATOMIC_HAS_XSCALE
static_assert(aclshmem_benchmark_has_atomic_v<ATOMIC_RDMA_BACKEND>, "RDMA Atomic requires an AMO adapter");
static_assert(aclshmem_benchmark_has_atomic_bitwise_v<ATOMIC_RDMA_BACKEND>, "RDMA Atomic requires bitwise AMOs");
#endif

// Resolve the Host catalog at compile time before its values are used in AICore code.
template <aclshmem_benchmark_backend_t Backend, AtomicOp Op>
struct AtomicTraits {
    static constexpr bool supported = supports_operation(Backend, Op);
    static constexpr bool returns_old = atomic_operation(Op)->returns_old;
    static constexpr bool requires_quiet = needs_group_quiet(Backend, Op);
};

__aicore__ inline void store_word(__gm__ uint64_t* address, uint64_t value)
{
    AscendC::GlobalTensor<uint64_t> tensor;
    tensor.SetGlobalBuffer(address);
    tensor.SetValue(0, value);
}

template <typename T>
__aicore__ inline void publish_line(__gm__ T* address)
{
    AscendC::GlobalTensor<T> line;
    line.SetGlobalBuffer(address);
    AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(line);
}

template <typename T>
__aicore__ inline uint64_t old_bits(T value)
{
    // A negative int32 contributes its four data bytes to the uint64 result slot.
    if constexpr (sizeof(T) == sizeof(uint32_t)) {
        return static_cast<uint32_t>(value);
    }
    return static_cast<uint64_t>(value);
}

template <aclshmem_benchmark_backend_t Backend, typename T, AtomicOp Op>
__aicore__ inline T issue(__gm__ T* target, uint32_t j, int32_t peer)
{
    constexpr T operand = T(ATOMIC_OPERAND);
    if constexpr (Op == AtomicOp::FETCH) {
        return aclshmem_benchmark_atomic_fetch<T, Backend>(target + j, peer);
    } else if constexpr (Op == AtomicOp::SET) {
        aclshmem_benchmark_atomic_set<T, Backend>(target + j, operand, peer);
    } else if constexpr (Op == AtomicOp::SWAP) {
        return aclshmem_benchmark_atomic_swap<T, Backend>(target + j, operand, peer);
    } else if constexpr (Op == AtomicOp::COMPARE_SWAP) {
        const T compare = static_cast<T>(atomic_initial_value(Op, j));
        return aclshmem_benchmark_atomic_compare_swap<T, Backend>(target + j, compare, operand, peer);
    } else if constexpr (Op == AtomicOp::INC) {
        aclshmem_benchmark_atomic_inc<T, Backend>(target + j, peer);
    } else if constexpr (Op == AtomicOp::ADD) {
        aclshmem_benchmark_atomic_add<T, Backend>(target + j, operand, peer);
    } else if constexpr (Op == AtomicOp::FETCH_INC) {
        return aclshmem_benchmark_atomic_fetch_inc<T, Backend>(target + j, peer);
    } else if constexpr (Op == AtomicOp::FETCH_ADD) {
        return aclshmem_benchmark_atomic_fetch_add<T, Backend>(target + j, operand, peer);
    } else if constexpr (Op == AtomicOp::AND) {
        aclshmem_benchmark_atomic_and<T, Backend>(target + j, ~operand, peer);
    } else if constexpr (Op == AtomicOp::OR) {
        aclshmem_benchmark_atomic_or<T, Backend>(target + j, operand, peer);
    } else if constexpr (Op == AtomicOp::XOR) {
        aclshmem_benchmark_atomic_xor<T, Backend>(target + j, operand, peer);
    } else if constexpr (Op == AtomicOp::FETCH_AND) {
        return aclshmem_benchmark_atomic_fetch_and<T, Backend>(target + j, ~operand, peer);
    } else if constexpr (Op == AtomicOp::FETCH_OR) {
        return aclshmem_benchmark_atomic_fetch_or<T, Backend>(target + j, operand, peer);
    } else {
        static_assert(Op == AtomicOp::FETCH_XOR, "unimplemented Atomic operation");
        return aclshmem_benchmark_atomic_fetch_xor<T, Backend>(target + j, operand, peer);
    }
    return T(0);
}

template <aclshmem_benchmark_backend_t Backend, typename T, AtomicOp Op, atomic_phase_t Phase>
__aicore__ inline void run_groups(
    __gm__ T* target, __gm__ atomic_result_t* result, [[maybe_unused]] __ubuf__ char* ub, int32_t peer,
    const AtomicLaunchArgs& args)
{
    constexpr bool is_fetching_operation = AtomicTraits<Backend, Op>::returns_old;
    constexpr bool measure = Phase == atomic_phase_t::MEASURE;
    T last_old = 0;
    uint32_t completed_group_count = 0;
    const uint64_t start_cycles = measure ? AscendC::GetSystemCycle() : 0;
    for (; completed_group_count < args.group_count; ++completed_group_count) {
        for (uint32_t j = 0; j < args.batch_element_count; ++j) {
            last_old = issue<Backend, T, Op>(target, j, peer);
        }
        if constexpr (AtomicTraits<Backend, Op>::requires_quiet) {
            if constexpr (Backend == ATOMIC_MTE_BACKEND) {
                aclshmemx_mte_quiet();
            }
#if !defined(ACLSHMEM_RELAY_SUPPORT) && defined(BENCHMARK_HAS_UDMA)
            if constexpr (Backend == ATOMIC_UDMA_BACKEND) {
                aclshmemx_udma_quiet(peer);
            }
#endif
#ifdef ATOMIC_HAS_XSCALE
            if constexpr (Backend == ATOMIC_RDMA_BACKEND) {
                aclshmemx_roce_quiet(peer, ub, 0);
            }
#endif
        }
    }
    const uint64_t cycles = measure ? AscendC::GetSystemCycle() - start_cycles : 0;
    store_word(&result->cycles, cycles);
    store_word(&result->completed_groups, completed_group_count);
    store_word(&result->has_old, is_fetching_operation);
    store_word(&result->last_old_bits, old_bits(last_old));
    publish_line(&result->cycles);
}

template <aclshmem_benchmark_backend_t Backend, atomic_phase_t Phase, AtomicOp Op, typename T>
__aicore__ inline void run_if_supported(
    __gm__ T* slots, __gm__ atomic_result_t* counters, __ubuf__ char* ub, int32_t peer, const AtomicLaunchArgs& args)
{
    if constexpr (AtomicTraits<Backend, Op>::supported) {
        run_groups<Backend, T, Op, Phase>(slots, counters, ub, peer, args);
    }
}

template <aclshmem_benchmark_backend_t Backend, typename T, atomic_phase_t Phase>
__aicore__ inline void dispatch_op(
    GM_ADDR target, GM_ADDR result, __ubuf__ char* ub, int32_t peer, AtomicOp op, const AtomicLaunchArgs& args)
{
    auto slots = reinterpret_cast<__gm__ T*>(target);
    auto counters = reinterpret_cast<__gm__ atomic_result_t*>(result);
    switch (op) {
        case AtomicOp::FETCH:
            return run_if_supported<Backend, Phase, AtomicOp::FETCH>(slots, counters, ub, peer, args);
        case AtomicOp::SET:
            return run_if_supported<Backend, Phase, AtomicOp::SET>(slots, counters, ub, peer, args);
        case AtomicOp::SWAP:
            return run_if_supported<Backend, Phase, AtomicOp::SWAP>(slots, counters, ub, peer, args);
        case AtomicOp::COMPARE_SWAP:
            return run_if_supported<Backend, Phase, AtomicOp::COMPARE_SWAP>(slots, counters, ub, peer, args);
        case AtomicOp::INC:
            return run_if_supported<Backend, Phase, AtomicOp::INC>(slots, counters, ub, peer, args);
        case AtomicOp::ADD:
            return run_if_supported<Backend, Phase, AtomicOp::ADD>(slots, counters, ub, peer, args);
        case AtomicOp::FETCH_INC:
            return run_if_supported<Backend, Phase, AtomicOp::FETCH_INC>(slots, counters, ub, peer, args);
        case AtomicOp::FETCH_ADD:
            return run_if_supported<Backend, Phase, AtomicOp::FETCH_ADD>(slots, counters, ub, peer, args);
        case AtomicOp::AND:
            return run_if_supported<Backend, Phase, AtomicOp::AND>(slots, counters, ub, peer, args);
        case AtomicOp::OR:
            return run_if_supported<Backend, Phase, AtomicOp::OR>(slots, counters, ub, peer, args);
        case AtomicOp::XOR:
            return run_if_supported<Backend, Phase, AtomicOp::XOR>(slots, counters, ub, peer, args);
        case AtomicOp::FETCH_AND:
            return run_if_supported<Backend, Phase, AtomicOp::FETCH_AND>(slots, counters, ub, peer, args);
        case AtomicOp::FETCH_OR:
            return run_if_supported<Backend, Phase, AtomicOp::FETCH_OR>(slots, counters, ub, peer, args);
        case AtomicOp::FETCH_XOR:
            return run_if_supported<Backend, Phase, AtomicOp::FETCH_XOR>(slots, counters, ub, peer, args);
    }
}
} // namespace

template <aclshmem_benchmark_backend_t Backend, typename T, atomic_phase_t Phase>
[[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void aclshmem_benchmark_atomic_kernel(
    uint64_t ffts_addr, GM_ADDR target, GM_ADDR result, int32_t peer, AtomicOp op, AtomicLaunchArgs args)
{
    util_set_ffts_config(ffts_addr);
    if (g_coreType != AscendC::AIV || AscendC::GetSubBlockIdx() != 0) {
        return;
    }
#ifdef ATOMIC_HAS_XSCALE
    if constexpr (Backend == ATOMIC_RDMA_BACKEND) {
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECOUT> staging;
        pipe.InitBuffer(staging, ACLSHMEM_RDMA_MTE_STAGING_UB_SIZE);
        auto local = staging.GetWithOffset<uint8_t>(ACLSHMEM_RDMA_MTE_STAGING_UB_SIZE, 0);
        auto* ub = reinterpret_cast<__ubuf__ char*>(local.GetPhyAddr());
        return dispatch_op<Backend, T, Phase>(target, result, ub, peer, op, args);
    }
#endif
    dispatch_op<Backend, T, Phase>(target, result, nullptr, peer, op, args);
}

extern "C" int launch_aclshmem_benchmark_atomic(
    void* stream, uint64_t ffts_addr, uint8_t* target, uint8_t* result, int32_t peer,
    aclshmem_benchmark_backend_t backend, aclshmem_benchmark_dtype_t dtype, AtomicOp op, const AtomicLaunchArgs* args)
{
    if (!stream || !target || !result || !args || args->batch_element_count == 0 || args->group_count == 0) {
        return -1;
    }
    using Dtype = aclshmem_benchmark_dtype_t;
    const auto target_address = reinterpret_cast<uintptr_t>(target);
    const auto element_size_bytes =
        dtype == Dtype::UINT32 || dtype == Dtype::INT32 ? sizeof(uint32_t) : sizeof(uint64_t);
    if (target_address % element_size_bytes != 0 ||
        reinterpret_cast<uintptr_t>(result) % alignof(atomic_result_t) != 0 ||
        args->batch_element_count - 1 > (UINTPTR_MAX - target_address) / element_size_bytes) {
        return -1;
    }
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    auto launch = [&](auto backend_tag, auto element) {
        constexpr auto Backend = decltype(backend_tag)::value;
        using T = decltype(element);
        if (args->phase == atomic_phase_t::CHECK) {
            aclshmem_benchmark_atomic_kernel<Backend, T, atomic_phase_t::CHECK>
                <<<1, nullptr, stream>>>(ffts_addr, target, result, peer, op, *args);
        } else if (args->phase == atomic_phase_t::WARMUP) {
            aclshmem_benchmark_atomic_kernel<Backend, T, atomic_phase_t::WARMUP>
                <<<1, nullptr, stream>>>(ffts_addr, target, result, peer, op, *args);
        } else {
            aclshmem_benchmark_atomic_kernel<Backend, T, atomic_phase_t::MEASURE>
                <<<1, nullptr, stream>>>(ffts_addr, target, result, peer, op, *args);
        }
        return static_cast<int>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    };
    auto dispatch_dtype = [&](auto backend_tag) {
        switch (dtype) {
            case Dtype::UINT32:
                return launch(backend_tag, uint32_t{});
            case Dtype::UINT64:
                return launch(backend_tag, uint64_t{});
            case Dtype::INT32:
                if constexpr (decltype(backend_tag)::value == ATOMIC_RDMA_BACKEND) {
                    return launch(backend_tag, int32_t{});
                }
                break;
            case Dtype::INT64:
                if constexpr (decltype(backend_tag)::value == ATOMIC_RDMA_BACKEND) {
                    return launch(backend_tag, int64_t{});
                }
                break;
            default:
                break;
        }
        return -1;
    };
    switch (backend) {
#ifdef BENCHMARK_HAS_MTE
        case ATOMIC_MTE_BACKEND:
            return dispatch_dtype(std::integral_constant<decltype(backend), ATOMIC_MTE_BACKEND>{});
#endif
#if !defined(ACLSHMEM_RELAY_SUPPORT) && defined(BENCHMARK_HAS_UDMA)
        case ATOMIC_UDMA_BACKEND:
            return dispatch_dtype(std::integral_constant<decltype(backend), ATOMIC_UDMA_BACKEND>{});
#endif
#ifdef ATOMIC_HAS_XSCALE
        case ATOMIC_RDMA_BACKEND:
            return dispatch_dtype(std::integral_constant<decltype(backend), ATOMIC_RDMA_BACKEND>{});
#endif
        default:
            return -1;
    }
}
