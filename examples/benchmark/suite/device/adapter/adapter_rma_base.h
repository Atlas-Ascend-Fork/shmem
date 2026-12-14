/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_ADAPTER_RMA_BASE_H
#define SHMEMI_BENCHMARK_ADAPTER_RMA_BASE_H

#include "kernel_operator.h"
#include "shmem.h"
#include "device/shmem_def.h"
#include "../benchmark_types.h"

// Backends specialize this type when their RMA calls need default configuration fields.
template <aclshmem_benchmark_backend_t B>
struct aclshmem_benchmark_rma_options {};

enum class ACLSHMEMCMOTYPE : uint32_t;

// Each backend specialization provides the operations it supports.
template <aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
struct aclshmem_benchmark_rma {};

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_put(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe, uint32_t qp_idx,
    uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template put<T>(dst, src, buf, ub_size, elem_size, pe, qp_idx, sync_id);
}

// Keep device-only action types out of signatures parsed by the host compilation pass.
template <
    typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>, typename Action>
ACLSHMEM_DEVICE void aclshmem_benchmark_aggregate_put(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe, uint32_t qp_idx,
    uint32_t sync_id, Action action)
{
    aclshmem_benchmark_rma<B, Options>::template put<T>(dst, src, buf, ub_size, elem_size, pe, qp_idx, sync_id, action);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_get(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe, uint32_t qp_idx,
    uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template get<T>(dst, src, buf, ub_size, elem_size, pe, qp_idx, sync_id);
}

template <
    typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>, typename Action>
ACLSHMEM_DEVICE void aclshmem_benchmark_aggregate_get(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe, uint32_t qp_idx,
    uint32_t sync_id, Action action)
{
    aclshmem_benchmark_rma<B, Options>::template get<T>(dst, src, buf, ub_size, elem_size, pe, qp_idx, sync_id, action);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_quiet(
    __ubuf__ T* buf, uint32_t ub_size, uint32_t pe, uint32_t qp_idx, uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template quiet<T>(buf, ub_size, pe, qp_idx, sync_id);
}

// Layout and address-space variants are supplied only by backends with matching native APIs.
template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_put(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, const non_contiguous_copy_param& copy_params,
    uint32_t pe, uint32_t qp_idx, uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template put<T>(dst, src, buf, ub_size, copy_params, pe, qp_idx, sync_id);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_get(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, const non_contiguous_copy_param& copy_params,
    uint32_t pe, uint32_t qp_idx, uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template get<T>(dst, src, buf, ub_size, copy_params, pe, qp_idx, sync_id);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_put_from_ub(
    __gm__ T* dst, __ubuf__ T* src, uint32_t elem_size, uint32_t pe, uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template put_from_ub<T>(dst, src, elem_size, pe, sync_id);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_put_from_ub(
    __gm__ T* dst, __ubuf__ T* src, const non_contiguous_copy_param& copy_params, uint32_t pe, uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template put_from_ub<T>(dst, src, copy_params, pe, sync_id);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_get_to_ub(
    __ubuf__ T* dst, __gm__ T* src, uint32_t elem_size, uint32_t pe, uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template get_to_ub<T>(dst, src, elem_size, pe, sync_id);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_get_to_ub(
    __ubuf__ T* dst, __gm__ T* src, const non_contiguous_copy_param& copy_params, uint32_t pe, uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template get_to_ub<T>(dst, src, copy_params, pe, sync_id);
}

template <aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_put_l2(
    __gm__ int8_t* dst, __gm__ int8_t* src, __ubuf__ int8_t* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
    uint32_t sync_id, bool enable_l2)
{
    aclshmem_benchmark_rma<B, Options>::put_l2(dst, src, buf, ub_size, elem_size, pe, sync_id, enable_l2);
}

template <aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_get_l2(
    __gm__ int8_t* dst, __gm__ int8_t* src, __ubuf__ int8_t* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
    uint32_t sync_id, bool enable_l2)
{
    aclshmem_benchmark_rma<B, Options>::get_l2(dst, src, buf, ub_size, elem_size, pe, sync_id, enable_l2);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_put_signal(
    __gm__ T* dst, __gm__ T* src, __ubuf__ uint8_t* buf, uint32_t ub_size, uint32_t elem_size,
    __gm__ uint64_t* sig_addr, uint64_t signal, uint32_t pe, uint32_t qp_idx, uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template put_signal<T>(
        dst, src, buf, ub_size, elem_size, sig_addr, signal, pe, qp_idx, sync_id);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_relay_put(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe, uint32_t relay_pe,
    uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template relay_put<T>(dst, src, buf, ub_size, elem_size, pe, relay_pe, sync_id);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_relay_get(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe, uint32_t relay_pe,
    uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template relay_get<T>(dst, src, buf, ub_size, elem_size, pe, relay_pe, sync_id);
}

template <
    typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>, typename Action>
ACLSHMEM_DEVICE void aclshmem_benchmark_aggregate_relay_put(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe, uint32_t relay_pe,
    uint32_t sync_id, Action action)
{
    aclshmem_benchmark_rma<B, Options>::template relay_put<T>(
        dst, src, buf, ub_size, elem_size, pe, relay_pe, sync_id, action);
}

template <
    typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>, typename Action>
ACLSHMEM_DEVICE void aclshmem_benchmark_aggregate_relay_get(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe, uint32_t relay_pe,
    uint32_t sync_id, Action action)
{
    aclshmem_benchmark_rma<B, Options>::template relay_get<T>(
        dst, src, buf, ub_size, elem_size, pe, relay_pe, sync_id, action);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_notify_record(
    __ubuf__ T* buf, uint32_t ub_size, uint32_t qp_idx, uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template notify_record<T>(buf, ub_size, qp_idx, sync_id);
}

template <typename T, aclshmem_benchmark_backend_t B, typename Options = aclshmem_benchmark_rma_options<B>>
ACLSHMEM_DEVICE void aclshmem_benchmark_cmo(
    __gm__ T* src, uint32_t elem_size, ACLSHMEMCMOTYPE cmo_type, __ubuf__ T* buf, uint32_t ub_size, uint32_t qp_idx,
    uint32_t sync_id)
{
    aclshmem_benchmark_rma<B, Options>::template cmo<T>(src, elem_size, cmo_type, buf, ub_size, qp_idx, sync_id);
}

#endif
