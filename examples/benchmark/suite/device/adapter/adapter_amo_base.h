/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_ADAPTER_AMO_BASE_H
#define SHMEMI_BENCHMARK_ADAPTER_AMO_BASE_H

#include "adapter_rma_base.h"

// Backends specialize this type when their atomic calls need default configuration fields.
template <aclshmem_benchmark_backend_t B>
struct aclshmem_benchmark_amo_options {};

template <aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
struct aclshmem_benchmark_amo {
    static constexpr bool supports_atomic = false;
    static constexpr bool supports_atomic_bitwise = false;
};

// These traits describe public API availability, not support for every dtype or SoC.
template <aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
inline constexpr bool aclshmem_benchmark_has_atomic_v = aclshmem_benchmark_amo<B, Options>::supports_atomic;

template <aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
inline constexpr bool aclshmem_benchmark_has_atomic_bitwise_v =
    aclshmem_benchmark_amo<B, Options>::supports_atomic_bitwise;

// Each wrapper delegates to the backend specialization, retaining native return/completion semantics.

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE T aclshmem_benchmark_atomic_fetch(__gm__ T* src, int32_t pe)
{
    return aclshmem_benchmark_amo<B, Options>::template atomic_fetch<T>(src, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_atomic_set(__gm__ T* dst, T value, int32_t pe)
{
    aclshmem_benchmark_amo<B, Options>::template atomic_set<T>(dst, value, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE T aclshmem_benchmark_atomic_compare_swap(__gm__ T* dst, T cond, T value, int32_t pe)
{
    return aclshmem_benchmark_amo<B, Options>::template atomic_compare_swap<T>(dst, cond, value, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE T aclshmem_benchmark_atomic_swap(__gm__ T* dst, T value, int32_t pe)
{
    return aclshmem_benchmark_amo<B, Options>::template atomic_swap<T>(dst, value, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_atomic_inc(__gm__ T* dst, int32_t pe)
{
    aclshmem_benchmark_amo<B, Options>::template atomic_inc<T>(dst, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_atomic_add(__gm__ T* dst, T value, int32_t pe)
{
    aclshmem_benchmark_amo<B, Options>::template atomic_add<T>(dst, value, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE T aclshmem_benchmark_atomic_fetch_inc(__gm__ T* dst, int32_t pe)
{
    return aclshmem_benchmark_amo<B, Options>::template atomic_fetch_inc<T>(dst, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE T aclshmem_benchmark_atomic_fetch_add(__gm__ T* dst, T value, int32_t pe)
{
    return aclshmem_benchmark_amo<B, Options>::template atomic_fetch_add<T>(dst, value, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_atomic_and(__gm__ T* dst, T value, int32_t pe)
{
    aclshmem_benchmark_amo<B, Options>::template atomic_and<T>(dst, value, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_atomic_or(__gm__ T* dst, T value, int32_t pe)
{
    aclshmem_benchmark_amo<B, Options>::template atomic_or<T>(dst, value, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_atomic_xor(__gm__ T* dst, T value, int32_t pe)
{
    aclshmem_benchmark_amo<B, Options>::template atomic_xor<T>(dst, value, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE T aclshmem_benchmark_atomic_fetch_and(__gm__ T* dst, T value, int32_t pe)
{
    return aclshmem_benchmark_amo<B, Options>::template atomic_fetch_and<T>(dst, value, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE T aclshmem_benchmark_atomic_fetch_or(__gm__ T* dst, T value, int32_t pe)
{
    return aclshmem_benchmark_amo<B, Options>::template atomic_fetch_or<T>(dst, value, pe);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_amo_options<B>>
ACLSHMEM_DEVICE T aclshmem_benchmark_atomic_fetch_xor(__gm__ T* dst, T value, int32_t pe)
{
    return aclshmem_benchmark_amo<B, Options>::template atomic_fetch_xor<T>(dst, value, pe);
}

#endif
