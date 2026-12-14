/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_DEVICE_P2P_H
#define SHMEMI_BENCHMARK_DEVICE_P2P_H

#include <cstdint>
#include "../../../p2p_types.h"
#include "../../../p2p_schedule.h"

// Host/Launcher records are translated to the scalar kernel ABI below.
struct p2p_transfer_params_t {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint64_t payload_bytes;
    uint64_t core_offset_bytes;
    uint64_t slot_stride_bytes;
    uint64_t signals_addr;

    uint32_t cores;
    uint32_t peer;
    uint32_t ub_capacity_bytes;
    uint32_t is_bidirectional;
    uint32_t sync_id;
    uint32_t relay_pe;
    uint32_t is_l2_enabled;

    aclshmem_benchmark_p2p_layout_t layout;
    uint64_t qp_map_addr;
    uint32_t qp_per_peer;
};

// The CANN launcher maps the Host records to scalars. There is no Device GM parameter block.
// Both kernels start with FFTS, source and destination addresses, payload bytes, core gap bytes,
// slot stride bytes and the signals address (destination arena base plus signal_offset_bytes).
// Measurement inserts the durations address next. Addresses and these byte counts are 64-bit.
// The following 32-bit scalars are cores, peer, UB bytes, bidirectional flag, sync_id, relay PE,
// L2 flag, layout repeat/length/source pitch/destination pitch (sizes and pitches in elements),
// full batches, window rounds and tail rounds. After first epoch (correctness) or warmup rounds
// (measurement), both kernels take the QP count and the address of the local C+1 uint32_t QP offsets (24/25 total
// scalars).
struct p2p_correctness_args_t {
    void* stream;
    uint64_t ffts_addr;
    p2p_transfer_params_t transfer;
    p2p_batch_schedule_t schedule;
    uint64_t first_epoch;
};

struct p2p_measurement_args_t {
    void* stream;
    uint64_t ffts_addr;
    p2p_transfer_params_t transfer;
    p2p_batch_schedule_t schedule;
    uint64_t durations_addr;
    uint32_t warmup_rounds;
};

static_assert(sizeof(uintptr_t) == 8);

extern "C" int launch_p2p_correctness(
    const p2p_correctness_args_t& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype,
    aclshmem_benchmark_udma_selector_t options = {});

extern "C" int launch_p2p_measurement(
    const p2p_measurement_args_t& args, const p2p_attributes_t& attrs, aclshmem_benchmark_dtype_t dtype,
    aclshmem_benchmark_udma_selector_t options = {});

#endif
