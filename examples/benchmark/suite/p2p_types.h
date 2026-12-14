/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SHMEMI_BENCHMARK_P2P_TYPES_H
#define SHMEMI_BENCHMARK_P2P_TYPES_H

#include "device/benchmark_types.h"

// SHMEM reserves the rest of UB for its barrier workspace.
constexpr uint32_t P2P_MTE_USER_UB_BYTES = ACLSHMEM_BENCHMARK_MTE_USER_UB_BYTES;

// UDMA Put/Get contract in include/device/gm2gm/engine/shmem_device_udma.h, in bytes per owner.
// All supported element sizes divide the request limit.
constexpr uint64_t P2P_UDMA_MAX_REQUEST_BYTES = 256ULL * 1024 * 1024;

constexpr bool p2p_udma_request_fits(uint64_t payload_bytes, uint32_t owners)
{
    return owners != 0 && payload_bytes != 0 && payload_bytes <= P2P_UDMA_MAX_REQUEST_BYTES * owners;
}

// DataCopyExtParams blockCount and byte blockLen, per the CANN 9.1 beta2 reference.
constexpr uint32_t ACLSHMEM_BENCHMARK_MTE_MAX_BLOCK_COUNT = 4095;
constexpr uint32_t ACLSHMEM_BENCHMARK_MTE_MAX_BLOCK_BYTES = 0x1fffff;
// MTE row pitch and staging alignment follow UB_ALIGN_SIZE in include/device/shmem_def.h.
constexpr uint32_t ACLSHMEM_BENCHMARK_MTE_UB_DATABLOCK_BYTES = 32;

// Byte alignment for the native capacity argument, and the ordinary MTE minimum capacity.
constexpr uint32_t ACLSHMEM_BENCHMARK_UB_STAGING_ALIGNMENT_BYTES = 32;
constexpr uint32_t ACLSHMEM_BENCHMARK_MTE_MIN_STAGING_BYTES = 32;
// Ordinary SDMA ub_size contract in include/device/gm2gm/engine/shmem_device_sdma.h.
constexpr uint32_t ACLSHMEM_BENCHMARK_SDMA_MIN_STAGING_BYTES = 64;

// UDMA_SQ_BASKBLK_CNT in src/host_device/shmemi_host_device_constant.h, in WQEBBs.
constexpr uint32_t ACLSHMEM_BENCHMARK_UDMA_SQ_WQEBB_COUNT = 8192 * 4;
// Data-mover staging in src/device/gm2gm/engine/shmem_device_udma.hpp, bytes per MTE3 aggregate op.
constexpr uint64_t ACLSHMEM_BENCHMARK_UDMA_AGGREGATE_STAGING_BYTES_PER_OP = 64;
// Aggregate op limit and UB budget in include/device/gm2gm/engine/shmem_device_rdma.h.
// The XSCALE Device launcher checks the op mirror. IN_DIE also checks its runtime SQ depth.
constexpr uint32_t ACLSHMEM_BENCHMARK_RDMA_AGGREGATE_MAX_OPS = 1023;
constexpr uint64_t ACLSHMEM_BENCHMARK_RDMA_AGGREGATE_HEADER_BYTES = 64;
constexpr uint64_t ACLSHMEM_BENCHMARK_RDMA_AGGREGATE_STAGING_BYTES_PER_OP = 128;

constexpr bool p2p_udma_aggregate_budget_fits(uint32_t depth, uint32_t capacity_bytes)
{
    return depth < ACLSHMEM_BENCHMARK_UDMA_SQ_WQEBB_COUNT &&
           ACLSHMEM_BENCHMARK_UDMA_AGGREGATE_STAGING_BYTES_PER_OP * depth <= capacity_bytes;
}

constexpr bool p2p_rdma_aggregate_budget_fits(uint32_t depth, uint32_t capacity_bytes)
{
    return depth <= ACLSHMEM_BENCHMARK_RDMA_AGGREGATE_MAX_OPS &&
           ACLSHMEM_BENCHMARK_RDMA_AGGREGATE_HEADER_BYTES +
                   ACLSHMEM_BENCHMARK_RDMA_AGGREGATE_STAGING_BYTES_PER_OP * depth <=
               capacity_bytes;
}

// All lengths are in elements. Each of the repeat rows moves length elements.
// src_ld and dst_ld are distances between the starts of consecutive rows.
struct aclshmem_benchmark_p2p_layout_t {
    uint32_t repeat;
    uint32_t length;
    uint32_t src_ld;
    uint32_t dst_ld;
};

// HBM and UB identify the memory of each transfer endpoint.
enum class p2p_memory_t : uint32_t { HBM, UB };
// Contiguous and strided identify the geometry of the payload.
enum class p2p_layout_kind_t : uint32_t { CONTIGUOUS, STRIDED };
// Plain and aggregate select individual or batched submission.
enum class p2p_submit_kind_t : uint32_t { PLAIN, AGGREGATE };
// RMA, MTE L2, PutSignal and Relay select the communication protocol.
enum class p2p_protocol_t : uint32_t { RMA, L2, SIGNAL, RELAY };

// Core count and QPs per peer are independent attributes. Framework admits the valid combinations.
struct p2p_attributes_t {
    p2p_memory_t source_memory = p2p_memory_t::HBM;
    p2p_memory_t destination_memory = p2p_memory_t::HBM;
    p2p_layout_kind_t layout_kind = p2p_layout_kind_t::CONTIGUOUS;
    p2p_submit_kind_t submit_kind = p2p_submit_kind_t::PLAIN;
    p2p_protocol_t protocol = p2p_protocol_t::RMA;
    aclshmem_benchmark_backend_t backend{};
    aclshmem_benchmark_operation_t operation{};
    uint32_t cores = 1;
    uint32_t qp_per_peer = 1;
};

// Enforce the MTE row descriptor limits before using pitches or computing a byte span.
inline bool p2p_strided_spans(
    const aclshmem_benchmark_p2p_layout_t& layout, uint64_t element_bytes, uint64_t& src_bytes, uint64_t& dst_bytes)
{
    if (element_bytes == 0 || layout.repeat == 0 || layout.repeat > ACLSHMEM_BENCHMARK_MTE_MAX_BLOCK_COUNT ||
        layout.length == 0 || layout.length > ACLSHMEM_BENCHMARK_MTE_MAX_BLOCK_BYTES / element_bytes ||
        layout.src_ld < layout.length || layout.dst_ld < layout.length ||
        layout.src_ld - layout.length > UINT32_MAX / element_bytes ||
        layout.dst_ld - layout.length > UINT32_MAX / element_bytes) {
        return false;
    }
    const uint64_t row_bytes = layout.length * element_bytes;
    src_bytes = uint64_t(layout.repeat - 1) * layout.src_ld * element_bytes + row_bytes;
    dst_bytes = uint64_t(layout.repeat - 1) * layout.dst_ld * element_bytes + row_bytes;
    return true;
}

// Nonzero high and low words exercise 64-bit signal SET. Epochs add to this base after logical-range validation.
constexpr uint64_t P2P_SIGNAL_BASE = 0x100000001ULL;

#endif
