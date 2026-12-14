/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_TYPES_H
#define SHMEMI_BENCHMARK_TYPES_H

#include <cstdint>

// The shared Host/Launcher enums use fixed 32-bit values in their existing order.
enum class aclshmem_benchmark_backend_t : uint32_t { MTE = 0, SDMA, UDMA, RDMA };

// Keep the dtype order consistent with the existing perftest data types.
enum class aclshmem_benchmark_dtype_t : uint32_t {
    FLOAT = 0,
    INT8,
    INT16,
    INT32,
    INT64,
    UINT8,
    UINT16,
    UINT32,
    UINT64
};

enum class aclshmem_benchmark_operation_t : uint32_t { PUT = 0, GET, BI_PUT, BI_GET };

// One timing value per cache line, so different AIVs never flush the same line.
constexpr uint32_t ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES = 64;
constexpr uint32_t ACLSHMEM_BENCHMARK_DURATION_STRIDE = ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES / sizeof(int64_t);

// Cap user UB before the barrier scratch used by src/device/gm2gm/shmemi_device_cc.h.
// ACLSHMEM_INTERNAL_UB_BUF_START_ADDR in include/device/shmem_def.h gives the byte offset.
constexpr uint32_t ACLSHMEM_BENCHMARK_MTE_USER_UB_BYTES = 188 * 1024;

// SDMA UB address alignment in bytes, per the offset contract in
// include/device/gm2gm/engine/shmem_device_sdma.h.
constexpr uint32_t ACLSHMEM_BENCHMARK_SDMA_UB_ALIGNMENT_BYTES = 64;

// Match ACLSHMEM_MAX_AIV_PER_NPU for SDMA and the host-only ACLSHMEM_MAX_QP_NUM for UDMA/RDMA.
constexpr uint32_t ACLSHMEM_BENCHMARK_SDMA_MAX_QPS = 72;
constexpr uint32_t ACLSHMEM_BENCHMARK_NETWORK_MAX_QPS = 56;

enum class aclshmem_benchmark_mode_t : uint32_t { PLAIN = 0, AGGREGATE };

// Select the UDMA WQE pipe and ordering in the Host launcher.
enum class aclshmem_benchmark_udma_wqe_pipe_t : uint32_t { S = 0, MTE3 };
enum class aclshmem_benchmark_udma_order_t : uint32_t { NO = 0, RO, SO };

// Host/Launcher ABI: WQE pipe, order and fence (0/1), each a 32-bit field.
struct aclshmem_benchmark_udma_selector_t {
    aclshmem_benchmark_udma_wqe_pipe_t wqe_pipe = aclshmem_benchmark_udma_wqe_pipe_t::MTE3;
    aclshmem_benchmark_udma_order_t order = aclshmem_benchmark_udma_order_t::NO;
    uint32_t fence = 0;
};

#endif
