/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "broadcast_host.h"
#include "../../../device/case_kernel/case_broadcast/broadcast_kernel.h"
#include "../../common/rooted_team.h"

namespace {
using namespace shmem_benchmark;

bool verify_broadcast(const rooted_team_options_t& opt, const team_buffers_t& buffers)
{
    // Broadcast has a single receive slot. The root never receives its own payload.
    constexpr uint32_t RECEIVE_SLOT = 0;
    const bool is_root = opt.pe_id == opt.root;
    const int source = is_root ? NO_TEAM_SOURCE : opt.root;
    const uint64_t received_bytes = is_root ? 0 : opt.payload_bytes;
    return verify_team_slot("broadcast", opt, buffers, source, RECEIVE_SLOT, received_bytes, buffers.dst.size());
}

} // namespace

int run_broadcast(const shmem_benchmark::CommonOptions& common, shmem_benchmark::Arguments& args)
{
    using namespace shmem_benchmark;
    rooted_team_options_t opt{};
    read_rooted_arguments(common, args, opt);
    Runtime rt;
    team_buffers_t buffers;
    const auto slot_bytes = align_buffer_bytes(opt.payload_bytes, ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES);
    const auto layout = plan_buffers({slot_bytes, slot_bytes, ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES});
    if (open_team_runtime("broadcast", opt, layout, rt, buffers) != 0) {
        return -1;
    }
    const bool is_root = rt.pe == opt.root;
    const bool from_root = opt.op == aclshmem_benchmark_operation_t::PUT;
    const bool is_issuer = check_team_peers(
        rt, opt, is_root && !from_root, [&](int peer) { return from_root ? is_root : peer == opt.root; });
    const uint64_t leaves = rt.n_pes - 1;
    auto result = make_team_result(
        "broadcast", opt, rt, opt.root, {leaves, opt.payload_bytes, leaves * opt.payload_bytes}, {{"root", opt.root}});
    if (opt.should_verify_destination) {
        result.validation = output::validation("pass", is_root ? 0 : 1, is_root ? 0 : opt.payload_bytes);
    }

    const broadcast_launch_t launch{
        rt.stream,
        rt.ffts_addr,
        rt.dst,
        rt.src,
        opt.cores,
        opt.backend,
        opt.op,
        opt.dtype,
        {static_cast<uint32_t>(opt.payload_bytes / opt.element_size_bytes), static_cast<uint32_t>(opt.root),
         opt.ub_size_bytes}};
    for (opt.epoch = 0; opt.epoch < opt.epoch_count(); ++opt.epoch) {
        prepare_rooted_buffers(opt, is_root, buffers);
        run_team_epoch(
            opt, rt, buffers, result, opt.root, is_issuer,
            [&](uint8_t* core_durations) {
                if (opt.is_correctness_run()) {
                    return launch_broadcast_correctness(launch);
                }
                return launch_broadcast_measurement(launch, rt.duration_buffer, core_durations, opt.warmup, opt.rounds);
            },
            [&] { return verify_broadcast(opt, buffers); });
    }
    return close_runtime(rt) == 0 ? 0 : 1;
}
