/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "alltoall_host.h"

#include <algorithm>
#include "../../common/rooted_team.h"
#include "../../../device/case_kernel/case_alltoall/alltoall_kernel.h"

namespace {
using namespace shmem_benchmark;

struct alltoall_options_t : team_options_t {
    alltoall_case_config_t config;
};

void read_alltoall_arguments(const CommonOptions& common, Arguments& args, alltoall_options_t& opt)
{
    read_team_arguments(common, args, opt);
    const bool is_pairwise = args.choice("algorithm", "pairwise", "concurrent_direct");
    opt.config.algorithm = is_pairwise ? alltoall_algorithm_t::PAIRWISE : alltoall_algorithm_t::CONCURRENT_DIRECT;
    opt.config.size_scope = args.choice("size-scope", "per_message", "per_rank_total") ?
                                alltoall_size_scope_t::PER_MESSAGE :
                                alltoall_size_scope_t::PER_RANK_TOTAL;
    opt.config.peer_concurrency = args.integer<uint32_t>("peer-concurrency");
    args.finish();
    const uint32_t width = opt.config.peer_concurrency;
    const auto peer_count = static_cast<uint32_t>(opt.n_pes - 1);
    if (width == 0 || width > peer_count || (is_pairwise && width != 1)) {
        const std::string requirement = is_pairwise ?
                                            " must be 1 for pairwise" :
                                            " must be in [1, " + std::to_string(peer_count) + "] for concurrent_direct";
        throw std::invalid_argument("team --peer-concurrency=" + std::to_string(width) + requirement);
    }
}

struct alltoall_layout_t {
    uint64_t slot_stride_bytes;
    uint32_t base_elements;
    uint32_t extra_slots;
    uint64_t bytes_per_round;
    BufferLayout buffers;

    uint64_t edge_bytes(uint32_t tx_slot, size_t element_size_bytes) const
    {
        return (base_elements + (tx_slot < extra_slots)) * element_size_bytes;
    }
};

alltoall_layout_t make_alltoall_layout(const alltoall_options_t& opt)
{
    const uint32_t peer_count = static_cast<uint32_t>(opt.n_pes - 1);
    const auto elements = static_cast<uint32_t>(opt.payload_bytes / opt.element_size_bytes);
    alltoall_layout_t layout{};
    uint64_t per_source_bytes;
    if (opt.config.size_scope == alltoall_size_scope_t::PER_RANK_TOTAL) {
        layout.base_elements = elements / peer_count;
        layout.extra_slots = elements % peer_count;
        per_source_bytes = opt.payload_bytes;
    } else {
        layout.base_elements = elements;
        layout.extra_slots = 0;
        per_source_bytes = opt.payload_bytes * peer_count;
    }

    uint64_t max_edge_bytes = layout.base_elements * opt.element_size_bytes;
    if (layout.extra_slots != 0) {
        max_edge_bytes += opt.element_size_bytes;
    }
    layout.bytes_per_round = opt.n_pes * per_source_bytes;
    validate_team_bytes(opt, max_edge_bytes, layout.bytes_per_round);

    // Even an empty edge occupies a full slot in the symmetric buffers.
    layout.slot_stride_bytes = align_buffer_bytes(max_edge_bytes, ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES);
    const uint64_t buffer_span_bytes = peer_count * layout.slot_stride_bytes;
    layout.buffers = plan_buffers({buffer_span_bytes, buffer_span_bytes, ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES});
    return layout;
}

void prepare_alltoall_buffers(
    const alltoall_options_t& opt, const Runtime& rt, team_buffers_t& buffers, const alltoall_layout_t& layout)
{
    for (int slot = 0; slot < rt.n_pes - 1; ++slot) {
        const int destination = team_peer_for_slot(slot, rt.pe);
        const uint64_t payload_bytes = layout.edge_bytes(slot, opt.element_size_bytes);
        auto* tx_slot = buffers.src.data() + slot * layout.slot_stride_bytes;
        prepare_team_source_slot(opt, tx_slot, payload_bytes, layout.slot_stride_bytes, destination);
    }
}

bool verify_alltoall_buffers(
    const alltoall_options_t& opt, const Runtime& rt, const team_buffers_t& buffers, const alltoall_layout_t& layout,
    output::result_t& result)
{
    uint64_t messages = 0;
    uint64_t bytes = 0;
    for (int slot = 0; slot < rt.n_pes - 1; ++slot) {
        const int source = team_peer_for_slot(slot, rt.pe);
        // Even for GET, the remainder belongs to the sender's TX slot.
        const int tx_slot = rt.pe - (rt.pe > source);
        const uint64_t length = layout.edge_bytes(tx_slot, opt.element_size_bytes);
        if (!verify_team_slot("alltoall", opt, buffers, source, slot, length, layout.slot_stride_bytes, rt.pe)) {
            return false;
        }
        messages += length != 0;
        bytes += length;
    }
    result.validation = output::validation("pass", messages, bytes);
    return true;
}

} // namespace

int run_alltoall(const shmem_benchmark::CommonOptions& common, shmem_benchmark::Arguments& args)
{
    using namespace shmem_benchmark;
    alltoall_options_t opt{};
    read_alltoall_arguments(common, args, opt);
    const auto layout = make_alltoall_layout(opt);
    Runtime rt;
    team_buffers_t buffers;
    if (open_team_runtime("alltoall", opt, layout.buffers, rt, buffers) != 0) {
        return -1;
    }
    const uint32_t active_peers = layout.base_elements ? rt.n_pes - 1 : layout.extra_slots;
    const bool is_put = opt.op == aclshmem_benchmark_operation_t::PUT;
    const bool is_issuer = check_team_peers(rt, opt, rt.pe == 0, [&](int peer) {
        const int source = is_put ? rt.pe : peer;
        const int destination = is_put ? peer : rt.pe;
        const uint32_t tx_slot = destination - (destination > source);
        return tx_slot < active_peers;
    });
    auto result = make_team_result(
        "alltoall", opt, rt, 0, {uint64_t(rt.n_pes) * active_peers, layout.bytes_per_round, layout.bytes_per_round},
        {{"size_scope",
          opt.config.size_scope == alltoall_size_scope_t::PER_RANK_TOTAL ? "per_rank_total" : "per_message"},
         {"algorithm", opt.config.algorithm == alltoall_algorithm_t::PAIRWISE ? "pairwise" : "concurrent_direct"},
         {"peer_concurrency", opt.config.peer_concurrency}});

    const alltoall_launch_t launch{
        rt.stream,
        rt.ffts_addr,
        rt.dst,
        rt.src,
        opt.cores,
        opt.backend,
        opt.op,
        opt.dtype,
        {layout.slot_stride_bytes, layout.base_elements, layout.extra_slots, opt.config.peer_concurrency,
         opt.ub_size_bytes}};
    for (opt.epoch = 0; opt.epoch < opt.epoch_count(); ++opt.epoch) {
        prepare_alltoall_buffers(opt, rt, buffers, layout);
        run_team_epoch(
            opt, rt, buffers, result, 0, is_issuer,
            [&](uint8_t* core_durations) {
                if (opt.is_correctness_run()) {
                    return launch_alltoall_correctness(launch);
                }
                return launch_alltoall_measurement(launch, rt.duration_buffer, core_durations, opt.warmup, opt.rounds);
            },
            [&] { return verify_alltoall_buffers(opt, rt, buffers, layout, result); });
    }
    return close_runtime(rt) == 0 ? 0 : 1;
}
