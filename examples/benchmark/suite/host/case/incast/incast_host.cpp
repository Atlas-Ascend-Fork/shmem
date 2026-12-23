/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "incast_host.h"
#include "../../../device/case_kernel/case_incast/incast_kernel.h"
#include "../../common/rooted_team.h"

namespace {
using namespace shmem_benchmark;

bool verify_incast(
    const rooted_team_options_t& opt, const Runtime& rt, const team_buffers_t& buffers, uint64_t slot_stride_bytes)
{
    const bool is_root = rt.pe == opt.root;
    // Only the root receives data. On every other PE all slots must remain empty.
    const uint64_t bytes_per_slot = is_root ? opt.payload_bytes : 0;
    for (int slot = 0; slot < rt.n_pes - 1; ++slot) {
        const int source = is_root ? team_peer_for_slot(slot, opt.root) : NO_TEAM_SOURCE;
        if (!verify_team_slot("incast", opt, buffers, source, slot, bytes_per_slot, slot_stride_bytes)) {
            return false;
        }
    }
    return true;
}

} // namespace

int run_incast(const shmem_benchmark::CommonOptions& common, shmem_benchmark::Arguments& args)
{
    using namespace shmem_benchmark;
    rooted_team_options_t opt{};
    read_rooted_arguments(common, args, opt);
    const auto slot_stride_bytes = align_buffer_bytes(opt.payload_bytes, ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES);
    const uint64_t dst_span_bytes = (opt.n_pes - 1) * slot_stride_bytes;
    Runtime rt;
    team_buffers_t buffers;
    const auto layout = plan_buffers({dst_span_bytes, slot_stride_bytes, ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES});
    if (open_team_runtime("incast", opt, layout, rt, buffers) != 0) {
        return -1;
    }
    const bool is_root = rt.pe == opt.root;
    const bool from_root = opt.op == aclshmem_benchmark_operation_t::GET;
    const bool is_issuer = check_team_peers(
        rt, opt, is_root && !from_root, [&](int peer) { return from_root ? is_root : peer == opt.root; });
    const uint64_t leaves = rt.n_pes - 1;
    const uint64_t payload = leaves * opt.payload_bytes;
    auto result = make_team_result("incast", opt, rt, opt.root, {leaves, payload, payload}, {{"root", opt.root}});
    if (opt.should_verify_destination) {
        result.validation = output::validation("pass", is_root ? leaves : 0, is_root ? payload : 0);
    }

    const incast_launch_t launch{
        rt.stream,
        rt.ffts_addr,
        rt.dst,
        rt.src,
        opt.cores,
        opt.backend,
        opt.op,
        opt.dtype,
        {slot_stride_bytes, static_cast<uint32_t>(opt.payload_bytes / opt.element_size_bytes),
         static_cast<uint32_t>(opt.root), opt.ub_size_bytes}};
    for (opt.epoch = 0; opt.epoch < opt.epoch_count(); ++opt.epoch) {
        prepare_rooted_buffers(opt, !is_root, buffers);
        run_team_epoch(
            opt, rt, buffers, result, opt.root, is_issuer,
            [&](uint8_t* core_durations) {
                if (opt.is_correctness_run()) {
                    return launch_incast_correctness(launch);
                }
                return launch_incast_measurement(launch, rt.duration_buffer, core_durations, opt.warmup, opt.rounds);
            },
            [&] { return verify_incast(opt, rt, buffers, slot_stride_bytes); });
    }
    return close_runtime(rt) == 0 ? 0 : 1;
}
