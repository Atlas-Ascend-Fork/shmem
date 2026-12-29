/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef UDMA_MEM_KERNEL_H
#define UDMA_MEM_KERNEL_H

#include <cstdint>

// Contiguous acceptance matrix:
// three families x pointer/GlobalTensor x sync/NBI. The host launches this
// matrix once for SIGNAL_SET and once for SIGNAL_ADD.
constexpr uint32_t UDMA_SIGNAL_SLOT_COUNT = 12;
constexpr uint32_t UDMA_SIGNAL_SLOT_BYTES = 512;
constexpr uint32_t UDMA_SIGNAL_PREFIX_BYTES = 32;
constexpr int32_t UDMA_SIGNAL_INITIAL = 17;
constexpr uint8_t UDMA_SIGNAL_GUARD = 0xA5;
constexpr uint32_t UDMA_SIGNAL_COPY_BYTES = 8;

// Six slots: mem, sized and typed, each blocking/NBI, with independent prefix/tail guards.
constexpr uint32_t UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES = 128;
constexpr uint32_t UDMA_HIGHLEVEL_SEMANTICS_PREFIX_BYTES = 32;
constexpr uint32_t UDMA_HIGHLEVEL_GET_SEMANTICS_BYTES = 64;
constexpr uint32_t UDMA_HIGHLEVEL_GET_SEMANTICS_SIZE_NELEMS = 8;
constexpr uint32_t UDMA_HIGHLEVEL_GET_SEMANTICS_REGION_BYTES = UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES * 6;
constexpr uint32_t UDMA_HIGHLEVEL_PUT_SEMANTICS_BYTES = 64;
constexpr uint32_t UDMA_HIGHLEVEL_PUT_SEMANTICS_SIZE_NELEMS = 8;
constexpr uint32_t UDMA_HIGHLEVEL_PUT_SEMANTICS_REGION_BYTES = UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES * 6;
constexpr uint32_t UDMA_HIGHLEVEL_SEMANTICS_TYPED_NELEMS = 8;

// Non-contiguous Tensor signal coverage: four slots exercise sync/NBI and
// SIGNAL_SET/SIGNAL_ADD while leaving row gaps and guard bytes visible.
constexpr uint32_t UDMA_SIGNAL_NONCONTIG_SLOT_COUNT = 4;
constexpr uint32_t UDMA_SIGNAL_NONCONTIG_SLOT_BYTES = 512;
constexpr uint32_t UDMA_SIGNAL_NONCONTIG_PREFIX_BYTES = 32;
constexpr uint32_t UDMA_SIGNAL_NONCONTIG_REPEAT = 4;
constexpr uint32_t UDMA_SIGNAL_NONCONTIG_LENGTH = 64;
constexpr uint32_t UDMA_SIGNAL_NONCONTIG_LD = 128;

constexpr uint32_t UDMA_SIGNAL_SPLIT_PUTMEM = 0;
constexpr uint32_t UDMA_SIGNAL_SPLIT_SIZE = 1;
constexpr uint32_t UDMA_SIGNAL_SPLIT_TYPENAME = 2;
constexpr uint32_t UDMA_SIGNAL_SPLIT_FAMILY_COUNT = 3;

// Multi-SGE data path: four non-uniform, non-zero segments with row gaps; verify both pipes.
constexpr uint32_t UDMA_SGE_SEGMENT_COUNT = 4;
constexpr uint32_t UDMA_SGE_SEGMENT_STRIDE = 32;
constexpr uint32_t UDMA_SGE_SEGMENT_LENGTHS[UDMA_SGE_SEGMENT_COUNT] = {16, 24, 8, 16};
constexpr uint32_t UDMA_SGE_TOTAL_BYTES = UDMA_SGE_SEGMENT_LENGTHS[0] + UDMA_SGE_SEGMENT_LENGTHS[1] +
                                          UDMA_SGE_SEGMENT_LENGTHS[2] + UDMA_SGE_SEGMENT_LENGTHS[3];
static_assert(UDMA_SGE_TOTAL_BYTES == 64U, "multi-SGE test layout changed");
static_assert(
    UDMA_SGE_SEGMENT_LENGTHS[0] > 0U && UDMA_SGE_SEGMENT_LENGTHS[1] > 0U && UDMA_SGE_SEGMENT_LENGTHS[2] > 0U &&
        UDMA_SGE_SEGMENT_LENGTHS[3] > 0U,
    "zero-length SGEs are unsupported");
constexpr uint32_t UDMA_SGE_PIPE_COUNT = 2;
constexpr uint32_t UDMA_SGE_DESC_BYTES = UDMA_SGE_SEGMENT_COUNT * 16U;
constexpr uint32_t UDMA_SGE_LOCAL_SCATTER_BYTES = UDMA_SGE_SEGMENT_COUNT * UDMA_SGE_SEGMENT_STRIDE;
constexpr uint64_t UDMA_SGE_SIGNAL_VALUE = 1000;
constexpr uint8_t UDMA_SGE_FILL_GUARD = 0x5A;
constexpr uint32_t UDMA_SGE_STAGING_UB_BYTES = 256U;

// High-count data path: up to 13 segments (4 WQEBBs) submitted through the public API.
constexpr uint32_t UDMA_SGE_HC_SEGMENT_COUNT = 13;
constexpr uint32_t UDMA_SGE_HC_SEGMENT_BYTES = 16;
constexpr uint32_t UDMA_SGE_HC_STRIDE = 32;
constexpr uint32_t UDMA_SGE_HC_SPAN = UDMA_SGE_HC_SEGMENT_COUNT * UDMA_SGE_HC_STRIDE;
constexpr uint32_t UDMA_SGE_HC_TOTAL_BYTES = UDMA_SGE_HC_SEGMENT_COUNT * UDMA_SGE_HC_SEGMENT_BYTES;
constexpr uint32_t UDMA_SGE_HC_COUNT_CASES = 3;
constexpr uint32_t UDMA_SGE_HC_COUNTS[UDMA_SGE_HC_COUNT_CASES] = {6, 13, 6};
constexpr uint32_t UDMA_SGE_HC_GET_COUNTS[UDMA_SGE_HC_COUNT_CASES] = {1, 5, 6};
constexpr uint32_t UDMA_SGE_HC_PIPE_COUNT = 2;
constexpr uint64_t UDMA_SGE_HC_SIGNAL_BASE = 7000;

// Single source of truth for the SGE test buffer layout, shared by the host test and the kernels.
// The helper must be callable from both host code and __aicore__ kernels.
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
#define UDMA_SGE_TEST_LAYOUT_FUNC __attribute__((always_inline)) __aicore__ inline
#else
#define UDMA_SGE_TEST_LAYOUT_FUNC inline
#endif

UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_desc_src_offset() { return 0U; }
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_desc_get_offset(uint32_t n_ranks)
{
    (void)n_ranks;
    return 128U;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_local_src_offset(uint32_t n_ranks)
{
    return udma_sge_desc_get_offset(n_ranks) +
           static_cast<uint64_t>(n_ranks) * UDMA_SGE_PIPE_COUNT * UDMA_SGE_DESC_BYTES;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_local_get_offset(uint32_t n_ranks)
{
    return udma_sge_local_src_offset(n_ranks) + UDMA_SGE_LOCAL_SCATTER_BYTES;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_remote_put_offset(uint32_t n_ranks)
{
    return udma_sge_local_get_offset(n_ranks) +
           static_cast<uint64_t>(n_ranks) * UDMA_SGE_PIPE_COUNT * UDMA_SGE_LOCAL_SCATTER_BYTES;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_remote_get_offset(uint32_t n_ranks)
{
    return udma_sge_remote_put_offset(n_ranks) +
           static_cast<uint64_t>(n_ranks) * UDMA_SGE_PIPE_COUNT * UDMA_SGE_TOTAL_BYTES;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_signal_dst_offset(uint32_t n_ranks)
{
    return udma_sge_remote_get_offset(n_ranks) + static_cast<uint64_t>(n_ranks) * UDMA_SGE_TOTAL_BYTES;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_buffer_bytes(uint32_t n_ranks)
{
    return udma_sge_signal_dst_offset(n_ranks) +
           static_cast<uint64_t>(n_ranks) * UDMA_SGE_PIPE_COUNT * UDMA_SGE_TOTAL_BYTES + UDMA_SGE_TOTAL_BYTES;
}

UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_hc_desc_offset() { return 0U; }
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_hc_local_src_offset() { return 256U; }
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_hc_remote_put_offset()
{
    return udma_sge_hc_local_src_offset() + UDMA_SGE_HC_SPAN;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_hc_stress_dst_offset(uint32_t n_ranks)
{
    return udma_sge_hc_remote_put_offset() +
           static_cast<uint64_t>(n_ranks) * UDMA_SGE_HC_COUNT_CASES * UDMA_SGE_HC_PIPE_COUNT * UDMA_SGE_HC_TOTAL_BYTES;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_hc_desc_get_offset(uint32_t n_ranks)
{
    return udma_sge_hc_stress_dst_offset(n_ranks) + static_cast<uint64_t>(n_ranks) * UDMA_SGE_HC_TOTAL_BYTES +
           UDMA_SGE_HC_TOTAL_BYTES;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_hc_local_get_offset(uint32_t n_ranks)
{
    return udma_sge_hc_desc_get_offset(n_ranks) + static_cast<uint64_t>(n_ranks) * UDMA_SGE_HC_COUNT_CASES *
                                                      UDMA_SGE_HC_PIPE_COUNT * UDMA_SGE_HC_SEGMENT_COUNT * 16U;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_hc_remote_get_offset(uint32_t n_ranks)
{
    return udma_sge_hc_local_get_offset(n_ranks) +
           static_cast<uint64_t>(n_ranks) * UDMA_SGE_HC_COUNT_CASES * UDMA_SGE_HC_PIPE_COUNT * UDMA_SGE_HC_SPAN;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_hc_signal_dst_offset(uint32_t n_ranks)
{
    return udma_sge_hc_remote_get_offset(n_ranks) + static_cast<uint64_t>(n_ranks) * UDMA_SGE_HC_TOTAL_BYTES;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_hc_signal_word_offset(uint32_t n_ranks)
{
    return udma_sge_hc_signal_dst_offset(n_ranks) +
           static_cast<uint64_t>(n_ranks) * UDMA_SGE_HC_COUNT_CASES * UDMA_SGE_HC_PIPE_COUNT * UDMA_SGE_HC_TOTAL_BYTES;
}
UDMA_SGE_TEST_LAYOUT_FUNC uint64_t udma_sge_hc_buffer_bytes(uint32_t n_ranks)
{
    return udma_sge_hc_signal_word_offset(n_ranks) +
           static_cast<uint64_t>(n_ranks) * UDMA_SGE_HC_COUNT_CASES * UDMA_SGE_HC_PIPE_COUNT * sizeof(uint64_t);
}
constexpr uint32_t UDMA_SGE_STRESS_ITERATIONS = 8200; // 8200 x 4 WQEBB > UDMA_SQ_BASKBLK_CNT

// UDMA get-reduce data path: each PE owns one source slot plus three destination slots
// (ADD/MAX/MIN) per peer, so every (reader, peer) reduction is verified independently.
constexpr uint32_t UDMA_GET_REDUCE_SLOT_BYTES = 64;
constexpr uint32_t UDMA_GET_REDUCE_ELEMS = UDMA_GET_REDUCE_SLOT_BYTES / sizeof(int32_t);
constexpr uint32_t UDMA_GET_REDUCE_OP_ADD = 0;
constexpr uint32_t UDMA_GET_REDUCE_OP_MAX = 1;
constexpr uint32_t UDMA_GET_REDUCE_OP_MIN = 2;
constexpr uint32_t UDMA_GET_REDUCE_OPS_PER_PEER = 3;
constexpr uint32_t UDMA_GET_REDUCE_TYPE_COUNT = 6;
constexpr uint32_t UDMA_GET_REDUCE_BOUNDARY_SLOT_BYTES = 64;
constexpr uint32_t UDMA_GET_REDUCE_BOUNDARY_ELEMS = UDMA_GET_REDUCE_BOUNDARY_SLOT_BYTES / sizeof(int32_t);
constexpr uint32_t UDMA_GET_REDUCE_BOUNDARY_REGIONS_PER_PE = 4;

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
#define UDMA_REDUCE_TEST_LAYOUT_FUNC __attribute__((always_inline)) __aicore__ inline
#else
#define UDMA_REDUCE_TEST_LAYOUT_FUNC inline
#endif

UDMA_REDUCE_TEST_LAYOUT_FUNC uint64_t udma_get_reduce_region_bytes(uint32_t n_ranks)
{
    return (1U + static_cast<uint64_t>(n_ranks) * UDMA_GET_REDUCE_OPS_PER_PEER) * UDMA_GET_REDUCE_SLOT_BYTES;
}
UDMA_REDUCE_TEST_LAYOUT_FUNC uint64_t udma_get_reduce_src_offset(uint32_t pe, uint32_t n_ranks)
{
    return static_cast<uint64_t>(pe) * udma_get_reduce_region_bytes(n_ranks);
}
UDMA_REDUCE_TEST_LAYOUT_FUNC uint64_t
udma_get_reduce_dst_offset(uint32_t my_pe, uint32_t peer, uint32_t op, uint32_t n_ranks)
{
    return static_cast<uint64_t>(my_pe) * udma_get_reduce_region_bytes(n_ranks) +
           (1U + static_cast<uint64_t>(peer) * UDMA_GET_REDUCE_OPS_PER_PEER + op) * UDMA_GET_REDUCE_SLOT_BYTES;
}
UDMA_REDUCE_TEST_LAYOUT_FUNC uint64_t udma_get_reduce_buffer_bytes(uint32_t n_ranks)
{
    return static_cast<uint64_t>(n_ranks) * udma_get_reduce_region_bytes(n_ranks);
}

UDMA_REDUCE_TEST_LAYOUT_FUNC uint64_t udma_get_reduce_type_region_bytes(uint32_t n_ranks)
{
    return static_cast<uint64_t>(UDMA_GET_REDUCE_TYPE_COUNT) * (1U + n_ranks) * UDMA_GET_REDUCE_SLOT_BYTES;
}
UDMA_REDUCE_TEST_LAYOUT_FUNC uint64_t udma_get_reduce_type_src_offset(uint32_t pe, uint32_t type_idx, uint32_t n_ranks)
{
    return static_cast<uint64_t>(pe) * udma_get_reduce_type_region_bytes(n_ranks) +
           static_cast<uint64_t>(type_idx) * UDMA_GET_REDUCE_SLOT_BYTES;
}
UDMA_REDUCE_TEST_LAYOUT_FUNC uint64_t
udma_get_reduce_type_dst_offset(uint32_t my_pe, uint32_t peer, uint32_t type_idx, uint32_t n_ranks)
{
    return static_cast<uint64_t>(my_pe) * udma_get_reduce_type_region_bytes(n_ranks) +
           (static_cast<uint64_t>(UDMA_GET_REDUCE_TYPE_COUNT) * (1U + peer) + type_idx) * UDMA_GET_REDUCE_SLOT_BYTES;
}
UDMA_REDUCE_TEST_LAYOUT_FUNC uint64_t udma_get_reduce_type_buffer_bytes(uint32_t n_ranks)
{
    return static_cast<uint64_t>(n_ranks) * udma_get_reduce_type_region_bytes(n_ranks);
}

UDMA_REDUCE_TEST_LAYOUT_FUNC uint64_t udma_get_reduce_boundary_region_bytes()
{
    return static_cast<uint64_t>(UDMA_GET_REDUCE_BOUNDARY_REGIONS_PER_PE) * UDMA_GET_REDUCE_BOUNDARY_SLOT_BYTES;
}
UDMA_REDUCE_TEST_LAYOUT_FUNC uint64_t udma_get_reduce_boundary_src_offset(uint32_t pe)
{
    return static_cast<uint64_t>(pe) * udma_get_reduce_boundary_region_bytes();
}
UDMA_REDUCE_TEST_LAYOUT_FUNC uint64_t udma_get_reduce_boundary_dst_offset(uint32_t pe, uint32_t op)
{
    return static_cast<uint64_t>(pe) * udma_get_reduce_boundary_region_bytes() +
           (1U + op) * UDMA_GET_REDUCE_BOUNDARY_SLOT_BYTES;
}
UDMA_REDUCE_TEST_LAYOUT_FUNC uint64_t udma_get_reduce_boundary_buffer_bytes(uint32_t n_ranks)
{
    return static_cast<uint64_t>(n_ranks) * udma_get_reduce_boundary_region_bytes();
}

#define UDMA_SIGNAL_ACCEPTANCE_SLOT_IS_NBI(SLOT) ((SLOT) % 2 == 1)
void test_udma_put(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_get(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_op_config_put_get(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_put_action_pointer(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_put_action_tensor(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_get_action_pointer(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_get_action_tensor(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_op_config_action_pointer(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_put_signal(uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr);
void test_udma_put_sge(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_get_sge(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_put_signal_sge(uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr);
void test_udma_sge_high_count(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_put_sge_stress(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_put_signal_sq_wrap(uint32_t block_dim, void* stream, uint8_t* workspace);
void test_udma_highlevel_put_signal(uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr);
void test_udma_highlevel_put_signal_sync(uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr);
void test_udma_highlevel_put_size_signal(uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr);
void test_udma_highlevel_put_size_signal_sync(uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr);
void test_udma_highlevel_put_signal_overloads(
    uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr, bool use_add);
void test_udma_highlevel_put_signal_noncontiguous_tensor(
    uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr);
void test_udma_highlevel_put_signal_split(
    uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr, uint64_t elem_size, int32_t signal,
    uint32_t family, bool nbi, bool use_tensor);
void test_udma_highlevel_local_rma(uint32_t block_dim, void* stream, uint8_t* symmetric, uint64_t config);
void test_udma_highlevel_get_semantics(
    uint32_t block_dim, void* stream, uint8_t* symmetric, uint8_t* status, uint64_t config);
void test_udma_highlevel_put_semantics(uint32_t block_dim, void* stream, uint8_t* symmetric, uint64_t config);
void test_udma_put_value_reduce(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_put_value_type_coverage(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_get_reduce(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_get_reduce_type_coverage(uint32_t block_dim, void* stream, uint8_t* gva);
void test_udma_get_reduce_boundary(uint32_t block_dim, void* stream, uint8_t* gva);

#endif // UDMA_MEM_KERNEL_H
