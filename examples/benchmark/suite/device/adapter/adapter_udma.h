/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_ADAPTER_UDMA_H
#define SHMEMI_BENCHMARK_ADAPTER_UDMA_H

#include "adapter_rma_base.h"
#include "adapter_amo_base.h"
#include "device/gm2gm/engine/shmem_device_udma.h"

template <pipe_t PIPE = PIPE_MTE3, uint32_t ODR = ACLSHMEMX_UDMA_ODR_NO, uint32_t FENCE = 0>
struct aclshmem_benchmark_udma_rma_options {
    static constexpr pipe_t wqe_pipe = PIPE;
    // CQE roles are fixed by the native API contract; ordering and fence apply to every operation.
    inline static constexpr aclshmemx_udma_op_config_t immediate_config{1U, 0U, FENCE, ODR};
    inline static constexpr aclshmemx_udma_op_config_t defer_config{0U, 0U, FENCE, ODR};
    inline static constexpr aclshmemx_udma_op_config_t submit_config{1U, 0U, FENCE, ODR};
};

template <>
struct aclshmem_benchmark_rma_options<aclshmem_benchmark_backend_t::UDMA> : aclshmem_benchmark_udma_rma_options<> {};

template <uint32_t ODR = ACLSHMEMX_UDMA_ODR_NO, uint32_t FENCE = 0>
struct aclshmem_benchmark_udma_amo_options {
    inline static constexpr aclshmemx_udma_op_config_t config{1U, 0U, FENCE, ODR};
};

template <>
struct aclshmem_benchmark_amo_options<aclshmem_benchmark_backend_t::UDMA> : aclshmem_benchmark_udma_amo_options<> {};

template <typename Options>
struct aclshmem_benchmark_rma<aclshmem_benchmark_backend_t::UDMA, Options> {
    template <typename T>
    static ACLSHMEM_DEVICE void put(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t qp_idx, uint32_t sync_id)
    {
        (void)ub_size;
#if defined(ACLSHMEM_RELAY_SUPPORT)
        (void)qp_idx;
        aclshmemx_udma_put_nbi<T, Options::wqe_pipe, Options::immediate_config>(dst, src, buf, elem_size, pe, sync_id);
#else
        aclshmemx_udma_qp_put_nbi<T, Options::wqe_pipe, Options::immediate_config>(
            dst, src, buf, elem_size, pe, qp_idx, sync_id);
#endif
    }

    template <typename T, typename Action>
    static ACLSHMEM_DEVICE void put(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t qp_idx, uint32_t sync_id, Action action)
    {
        (void)ub_size;
        if constexpr (AscendC::IsSameType<Action, aclshmemx_defer_t>::value) {
#if defined(ACLSHMEM_RELAY_SUPPORT)
            (void)qp_idx;
            aclshmemx_udma_put_nbi<T, Options::wqe_pipe, Options::defer_config>(
                dst, src, buf, elem_size, pe, sync_id, action);
#else
            aclshmemx_udma_qp_put_nbi<T, Options::wqe_pipe, Options::defer_config>(
                dst, src, buf, elem_size, pe, qp_idx, sync_id, action);
#endif
        } else {
#if defined(ACLSHMEM_RELAY_SUPPORT)
            (void)qp_idx;
            aclshmemx_udma_put_nbi<T, Options::wqe_pipe, Options::submit_config>(
                dst, src, buf, elem_size, pe, sync_id, action);
#else
            aclshmemx_udma_qp_put_nbi<T, Options::wqe_pipe, Options::submit_config>(
                dst, src, buf, elem_size, pe, qp_idx, sync_id, action);
#endif
        }
    }

    template <typename T>
    static ACLSHMEM_DEVICE void get(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t qp_idx, uint32_t sync_id)
    {
        (void)ub_size;
#if defined(ACLSHMEM_RELAY_SUPPORT)
        (void)qp_idx;
        aclshmemx_udma_get_nbi<T, Options::wqe_pipe, Options::immediate_config>(dst, src, buf, elem_size, pe, sync_id);
#else
        aclshmemx_udma_qp_get_nbi<T, Options::wqe_pipe, Options::immediate_config>(
            dst, src, buf, elem_size, pe, qp_idx, sync_id);
#endif
    }

    template <typename T, typename Action>
    static ACLSHMEM_DEVICE void get(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t qp_idx, uint32_t sync_id, Action action)
    {
        (void)ub_size;
        if constexpr (AscendC::IsSameType<Action, aclshmemx_defer_t>::value) {
#if defined(ACLSHMEM_RELAY_SUPPORT)
            (void)qp_idx;
            aclshmemx_udma_get_nbi<T, Options::wqe_pipe, Options::defer_config>(
                dst, src, buf, elem_size, pe, sync_id, action);
#else
            aclshmemx_udma_qp_get_nbi<T, Options::wqe_pipe, Options::defer_config>(
                dst, src, buf, elem_size, pe, qp_idx, sync_id, action);
#endif
        } else {
#if defined(ACLSHMEM_RELAY_SUPPORT)
            (void)qp_idx;
            aclshmemx_udma_get_nbi<T, Options::wqe_pipe, Options::submit_config>(
                dst, src, buf, elem_size, pe, sync_id, action);
#else
            aclshmemx_udma_qp_get_nbi<T, Options::wqe_pipe, Options::submit_config>(
                dst, src, buf, elem_size, pe, qp_idx, sync_id, action);
#endif
        }
    }

    template <typename T>
    static ACLSHMEM_DEVICE void relay_put(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t count, uint32_t pe, uint32_t relay_pe,
        uint32_t sync_id)
    {
        (void)ub_size;
        aclshmemx_udma_relay_put_nbi<T, Options::wqe_pipe, Options::immediate_config>(
            dst, src, buf, count, pe, relay_pe, sync_id);
    }

    template <typename T, typename Action>
    static ACLSHMEM_DEVICE void relay_put(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t count, uint32_t pe, uint32_t relay_pe,
        uint32_t sync_id, Action action)
    {
        (void)ub_size;
        if constexpr (AscendC::IsSameType<Action, aclshmemx_defer_t>::value) {
            aclshmemx_udma_relay_put_nbi<T, Options::wqe_pipe, Options::defer_config>(
                dst, src, buf, count, pe, relay_pe, sync_id, action);
        } else {
            aclshmemx_udma_relay_put_nbi<T, Options::wqe_pipe, Options::submit_config>(
                dst, src, buf, count, pe, relay_pe, sync_id, action);
        }
    }

    template <typename T>
    static ACLSHMEM_DEVICE void relay_get(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t count, uint32_t pe, uint32_t relay_pe,
        uint32_t sync_id)
    {
        (void)ub_size;
        aclshmemx_udma_relay_get_nbi<T, Options::wqe_pipe, Options::immediate_config>(
            dst, src, buf, count, pe, relay_pe, sync_id);
    }

    template <typename T, typename Action>
    static ACLSHMEM_DEVICE void relay_get(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t count, uint32_t pe, uint32_t relay_pe,
        uint32_t sync_id, Action action)
    {
        (void)ub_size;
        if constexpr (AscendC::IsSameType<Action, aclshmemx_defer_t>::value) {
            aclshmemx_udma_relay_get_nbi<T, Options::wqe_pipe, Options::defer_config>(
                dst, src, buf, count, pe, relay_pe, sync_id, action);
        } else {
            aclshmemx_udma_relay_get_nbi<T, Options::wqe_pipe, Options::submit_config>(
                dst, src, buf, count, pe, relay_pe, sync_id, action);
        }
    }

    template <typename T>
    static ACLSHMEM_DEVICE void put_signal(
        __gm__ T* dst, __gm__ T* src, __ubuf__ uint8_t* buf, uint32_t ub_size, uint32_t count, __gm__ uint64_t* sig,
        uint64_t signal, uint32_t pe, uint32_t qp_idx, uint32_t sync_id)
    {
        (void)ub_size;
#if defined(ACLSHMEM_RELAY_SUPPORT)
        (void)qp_idx;
        aclshmemx_udma_put_signal_nbi<T, Options::wqe_pipe, Options::immediate_config>(
            dst, src, count, sig, signal, pe, buf, sync_id);
#else
        aclshmemx_udma_qp_put_signal_nbi<T, Options::wqe_pipe, Options::immediate_config>(
            dst, src, count, sig, signal, pe, qp_idx, buf, sync_id);
#endif
    }

    template <typename T>
    static ACLSHMEM_DEVICE void quiet(__ubuf__ T* buf, uint32_t ub_size, uint32_t pe, uint32_t qp_idx, uint32_t sync_id)
    {
        (void)buf;
        (void)ub_size;
        (void)sync_id;
#if defined(ACLSHMEM_RELAY_SUPPORT)
        (void)qp_idx;
        aclshmemx_udma_quiet(pe);
#else
        aclshmemx_udma_qp_quiet(pe, qp_idx);
#endif
    }
};

// Preserve the native atomic API's workspace, queue ownership and completion requirements.
template <typename Options>
struct aclshmem_benchmark_amo<aclshmem_benchmark_backend_t::UDMA, Options> {
    static constexpr bool supports_atomic = true;
    static constexpr bool supports_atomic_bitwise = true;

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch(__gm__ T* src, int32_t pe)
    {
        return aclshmemx_udma_atomic_fetch<T, Options::config>(src, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_set(__gm__ T* dst, T value, int32_t pe)
    {
        aclshmemx_udma_atomic_set<T, Options::config>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_compare_swap(__gm__ T* dst, T cond, T value, int32_t pe)
    {
        return aclshmemx_udma_atomic_compare_swap<T, Options::config>(dst, cond, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_swap(__gm__ T* dst, T value, int32_t pe)
    {
        return aclshmemx_udma_atomic_swap<T, Options::config>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_inc(__gm__ T* dst, int32_t pe)
    {
        aclshmemx_udma_atomic_inc<T, Options::config>(dst, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_add(__gm__ T* dst, T value, int32_t pe)
    {
        aclshmemx_udma_atomic_add<T, Options::config>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch_inc(__gm__ T* dst, int32_t pe)
    {
        return aclshmemx_udma_atomic_fetch_inc<T, Options::config>(dst, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch_add(__gm__ T* dst, T value, int32_t pe)
    {
        return aclshmemx_udma_atomic_fetch_add<T, Options::config>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_and(__gm__ T* dst, T value, int32_t pe)
    {
        aclshmemx_udma_atomic_and<T, Options::config>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_or(__gm__ T* dst, T value, int32_t pe)
    {
        aclshmemx_udma_atomic_or<T, Options::config>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_xor(__gm__ T* dst, T value, int32_t pe)
    {
        aclshmemx_udma_atomic_xor<T, Options::config>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch_and(__gm__ T* dst, T value, int32_t pe)
    {
        return aclshmemx_udma_atomic_fetch_and<T, Options::config>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch_or(__gm__ T* dst, T value, int32_t pe)
    {
        return aclshmemx_udma_atomic_fetch_or<T, Options::config>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch_xor(__gm__ T* dst, T value, int32_t pe)
    {
        return aclshmemx_udma_atomic_fetch_xor<T, Options::config>(dst, value, pe);
    }
};

#endif
