/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_ADAPTER_SDMA_H
#define SHMEMI_BENCHMARK_ADAPTER_SDMA_H

#include "adapter_rma_base.h"
#include "device/gm2gm/engine/shmem_device_sdma.h"

template <typename Options>
struct aclshmem_benchmark_rma<aclshmem_benchmark_backend_t::SDMA, Options> {
    template <typename T>
    static ACLSHMEM_DEVICE void put(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t qp_idx, uint32_t sync_id)
    {
        aclshmemx_sdma_qp_put_nbi(dst, src, buf, ub_size, elem_size, pe, qp_idx, sync_id);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void get(
        __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t ub_size, uint32_t elem_size, uint32_t pe,
        uint32_t qp_idx, uint32_t sync_id)
    {
        aclshmemx_sdma_qp_get_nbi(dst, src, buf, ub_size, elem_size, pe, qp_idx, sync_id);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void notify_record(__ubuf__ T* buf, uint32_t ub_size, uint32_t qp_idx, uint32_t sync_id)
    {
        aclshmemx_sdma_qp_notify_record(buf, ub_size, qp_idx, sync_id);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void cmo(
        __gm__ T* src, uint32_t elem_size, ACLSHMEMCMOTYPE cmo_type, __ubuf__ T* buf, uint32_t ub_size, uint32_t qp_idx,
        uint32_t sync_id)
    {
        aclshmemx_cmo_qp_nbi(src, elem_size, cmo_type, buf, ub_size, qp_idx, sync_id);
    }

    template <typename T>
    static ACLSHMEM_DEVICE void quiet(__ubuf__ T* buf, uint32_t ub_size, uint32_t pe, uint32_t qp_idx, uint32_t sync_id)
    {
        (void)pe;
        aclshmemx_sdma_qp_quiet(buf, ub_size, qp_idx, sync_id);
    }
};

#endif
