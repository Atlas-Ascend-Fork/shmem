/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_ADAPTER_RDMA_H
#define SHMEMI_BENCHMARK_ADAPTER_RDMA_H

#include "adapter_rma_base.h"
#include "adapter_amo_base.h"
#include "device/gm2gm/engine/shmem_device_rdma.h"

// XSCALE/HNS_1825 support explicit QPs; IN_DIE only supports QP 0.
template <typename Options>
struct aclshmem_benchmark_rma<aclshmem_benchmark_backend_t::RDMA, Options> {
    template <typename T>
    static ACLSHMEM_DEVICE void put(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t qp_idx, uint32_t sync_id)
    {
        (void)ub_size;
        if constexpr (BENCHMARK_RDMA_EXPLICIT_QP != 0) {
            aclshmemx_roce_qp_put_nbi(dst, src, buf, elem_size, pe, qp_idx, sync_id);
        } else {
            aclshmemx_roce_put_nbi(dst, src, buf, elem_size, pe, sync_id);
        }
    }

    template <typename T, typename Action>
    static ACLSHMEM_DEVICE void put(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t qp_idx, uint32_t sync_id, Action action)
    {
        (void)ub_size;
        if constexpr (BENCHMARK_RDMA_EXPLICIT_QP != 0) {
            aclshmemx_roce_qp_put_nbi(dst, src, buf, elem_size, pe, qp_idx, sync_id, action);
        } else {
            aclshmemx_roce_put_nbi(dst, src, buf, elem_size, pe, sync_id, action);
        }
    }

    template <typename T>
    static ACLSHMEM_DEVICE void get(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t qp_idx, uint32_t sync_id)
    {
        (void)ub_size;
        if constexpr (BENCHMARK_RDMA_EXPLICIT_QP != 0) {
            aclshmemx_roce_qp_get_nbi(dst, src, buf, elem_size, pe, qp_idx, sync_id);
        } else {
            aclshmemx_roce_get_nbi(dst, src, buf, elem_size, pe, sync_id);
        }
    }

    template <typename T, typename Action>
    static ACLSHMEM_DEVICE void get(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t qp_idx, uint32_t sync_id, Action action)
    {
        (void)ub_size;
        if constexpr (BENCHMARK_RDMA_EXPLICIT_QP != 0) {
            aclshmemx_roce_qp_get_nbi(dst, src, buf, elem_size, pe, qp_idx, sync_id, action);
        } else {
            aclshmemx_roce_get_nbi(dst, src, buf, elem_size, pe, sync_id, action);
        }
    }

    template <typename T>
    static ACLSHMEM_DEVICE void quiet(__ubuf__ T* buf, uint32_t ub_size, uint32_t pe, uint32_t qp_idx, uint32_t sync_id)
    {
        (void)ub_size;
        if constexpr (BENCHMARK_RDMA_EXPLICIT_QP != 0) {
            aclshmemx_roce_qp_quiet(pe, qp_idx, buf, sync_id);
        } else {
            aclshmemx_roce_quiet(pe, buf, sync_id);
        }
    }
};

// Preserve the native atomic API's workspace, queue ownership and completion requirements.
template <typename Options>
struct aclshmem_benchmark_amo<aclshmem_benchmark_backend_t::RDMA, Options> {
    static constexpr bool supports_atomic = BENCHMARK_RDMA_EXPLICIT_QP != 0;
    static constexpr bool supports_atomic_bitwise = supports_atomic;

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch(__gm__ T* src, int32_t pe)
    {
        return aclshmemx_roce_atomic_fetch<T>(src, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_set(__gm__ T* dst, T value, int32_t pe)
    {
        aclshmemx_roce_atomic_set<T>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_compare_swap(__gm__ T* dst, T cond, T value, int32_t pe)
    {
        return aclshmemx_roce_atomic_compare_swap<T>(dst, cond, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_swap(__gm__ T* dst, T value, int32_t pe)
    {
        return aclshmemx_roce_atomic_swap<T>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_inc(__gm__ T* dst, int32_t pe)
    {
        aclshmemx_roce_atomic_inc<T>(dst, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_add(__gm__ T* dst, T value, int32_t pe)
    {
        aclshmemx_roce_atomic_add<T>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch_inc(__gm__ T* dst, int32_t pe)
    {
        return aclshmemx_roce_atomic_fetch_inc<T>(dst, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch_add(__gm__ T* dst, T value, int32_t pe)
    {
        return aclshmemx_roce_atomic_fetch_add<T>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_and(__gm__ T* dst, T value, int32_t pe)
    {
        aclshmemx_roce_atomic_and<T>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_or(__gm__ T* dst, T value, int32_t pe)
    {
        aclshmemx_roce_atomic_or<T>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void atomic_xor(__gm__ T* dst, T value, int32_t pe)
    {
        aclshmemx_roce_atomic_xor<T>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch_and(__gm__ T* dst, T value, int32_t pe)
    {
        return aclshmemx_roce_atomic_fetch_and<T>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch_or(__gm__ T* dst, T value, int32_t pe)
    {
        return aclshmemx_roce_atomic_fetch_or<T>(dst, value, pe);
    }

    template <typename T>
    static ACLSHMEM_DEVICE T atomic_fetch_xor(__gm__ T* dst, T value, int32_t pe)
    {
        return aclshmemx_roce_atomic_fetch_xor<T>(dst, value, pe);
    }
};

#endif
