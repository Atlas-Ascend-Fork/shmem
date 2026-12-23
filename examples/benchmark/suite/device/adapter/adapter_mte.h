/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_ADAPTER_MTE_H
#define SHMEMI_BENCHMARK_ADAPTER_MTE_H

#include "adapter_rma_base.h"
#include "adapter_amo_base.h"
#include "device/gm2gm/engine/shmem_device_mte.h"
#include "device/ub2gm/engine/shmem_device_mte.h"

template <typename Options>
struct aclshmem_benchmark_rma<aclshmem_benchmark_backend_t::MTE, Options> {
    template <typename T>
    static ACLSHMEM_DEVICE void put(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t qp_idx, uint32_t sync_id)
    {
        (void)qp_idx; // MTE copies do not use queue pairs.
        aclshmemx_mte_put_nbi(dst, src, buf, ub_size, elem_size, pe, sync_id);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void put(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, const non_contiguous_copy_param& copy_params,
        uint32_t pe, uint32_t qp_idx, uint32_t sync_id)
    {
        (void)qp_idx;
        aclshmemx_mte_put_nbi(dst, src, buf, ub_size, copy_params, pe, sync_id);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void get(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t qp_idx, uint32_t sync_id)
    {
        (void)qp_idx; // MTE copies do not use queue pairs.
        aclshmemx_mte_get_nbi(dst, src, buf, ub_size, elem_size, pe, sync_id);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void get(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, const non_contiguous_copy_param& copy_params,
        uint32_t pe, uint32_t qp_idx, uint32_t sync_id)
    {
        (void)qp_idx;
        aclshmemx_mte_get_nbi(dst, src, buf, ub_size, copy_params, pe, sync_id);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void put_from_ub(
        __gm__ T* dst, __ubuf__ T* src, uint32_t elem_size, uint32_t pe, uint32_t sync_id)
    {
        aclshmemx_mte_put_nbi(dst, src, elem_size, pe, sync_id);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void put_from_ub(
        __gm__ T* dst, __ubuf__ T* src, const non_contiguous_copy_param& copy_params, uint32_t pe, uint32_t sync_id)
    {
        aclshmemx_mte_put_nbi(dst, src, copy_params, pe, sync_id);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void get_to_ub(
        __ubuf__ T* dst, __gm__ T* src, uint32_t elem_size, uint32_t pe, uint32_t sync_id)
    {
        aclshmemx_mte_get_nbi(dst, src, elem_size, pe, sync_id);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void get_to_ub(
        __ubuf__ T* dst, __gm__ T* src, const non_contiguous_copy_param& copy_params, uint32_t pe, uint32_t sync_id)
    {
        aclshmemx_mte_get_nbi(dst, src, copy_params, pe, sync_id);
    }

    static ACLSHMEM_DEVICE void put_l2(
        __gm__ int8_t* dst, __gm__ int8_t* src, __ubuf__ int8_t* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t sync_id, bool enable_l2)
    {
        aclshmemx_mte_put_nbi(dst, src, buf, ub_size, elem_size, pe, sync_id, enable_l2);
    }

    static ACLSHMEM_DEVICE void get_l2(
        __gm__ int8_t* dst, __gm__ int8_t* src, __ubuf__ int8_t* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t sync_id, bool enable_l2)
    {
        aclshmemx_mte_get_nbi(dst, src, buf, ub_size, elem_size, pe, sync_id, enable_l2);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void quiet(__ubuf__ T* buf, uint32_t ub_size, uint32_t pe, uint32_t qp_idx, uint32_t sync_id)
    {
        (void)buf;
        (void)ub_size;
        (void)pe;
        (void)qp_idx;
        (void)sync_id;
        aclshmemx_mte_quiet();
    }
};

// Preserve the native atomic API's workspace, queue ownership and completion requirements.
template <typename Options>
struct aclshmem_benchmark_amo<aclshmem_benchmark_backend_t::MTE, Options> {
    static constexpr bool supports_atomic = true;
    static constexpr bool supports_atomic_bitwise = false;

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch(__gm__ T* src, int32_t pe)
    {
        return aclshmemx_mte_atomic_fetch<T>(src, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_set(__gm__ T* dst, T value, int32_t pe)
    {
        aclshmemx_mte_atomic_set<T>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_compare_swap(__gm__ T* dst, T cond, T value, int32_t pe)
    {
        return aclshmemx_mte_atomic_compare_swap<T>(dst, cond, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_swap(__gm__ T* dst, T value, int32_t pe)
    {
        return aclshmemx_mte_atomic_swap<T>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_inc(__gm__ T* dst, int32_t pe)
    {
        aclshmemx_mte_atomic_inc<T>(dst, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_add(__gm__ T* dst, T value, int32_t pe)
    {
        aclshmemx_mte_atomic_add<T>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch_inc(__gm__ T* dst, int32_t pe)
    {
        return aclshmemx_mte_atomic_fetch_inc<T>(dst, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch_add(__gm__ T* dst, T value, int32_t pe)
    {
        return aclshmemx_mte_atomic_fetch_add<T>(dst, value, pe);
    }
};

#endif
