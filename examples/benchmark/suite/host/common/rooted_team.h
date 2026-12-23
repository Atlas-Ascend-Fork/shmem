/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_ROOTED_TEAM_H
#define SHMEMI_BENCHMARK_ROOTED_TEAM_H

#include <algorithm>
#include <array>
#include <exception>
#include <iostream>
#include <string>
#include <utility>
#include <vector>
#include "shmem.h"
#include "options.h"
#include "result_output.h"
#include "runtime.h"

namespace shmem_benchmark {

struct team_options_t : CommonOptions {
    aclshmem_benchmark_dtype_t dtype;
    size_t element_size_bytes;
    const char* dtype_name;
    aclshmem_benchmark_operation_t op;
    uint64_t payload_bytes;
    uint32_t ub_size_bytes;
    uint32_t cores;
    uint32_t qp_per_peer;
    uint32_t warmup;
    uint32_t rounds;
    uint32_t correctness_epochs;
    uint32_t epoch = 0;
    bool should_verify_destination;

    bool is_correctness_run() const { return correctness_epochs != 0; }

    // A measurement uses one launch containing both warmup and measured rounds.
    uint32_t epoch_count() const { return is_correctness_run() ? correctness_epochs : 1; }
};

struct rooted_team_options_t : team_options_t {
    int root;
};

inline const char* team_operation_name(aclshmem_benchmark_operation_t op)
{
    return op == aclshmem_benchmark_operation_t::PUT ? "put" : "get";
}

// Payload bytes exclude both sentinels, so missing writes and copied padding are visible.
constexpr uint8_t UNUSED_TEAM_SOURCE_BYTE = 255;
constexpr uint8_t EMPTY_TEAM_DESTINATION_BYTE = 0;
constexpr int NO_TEAM_SOURCE = -1;
constexpr uint32_t TEAM_UB_ALIGNMENT_BYTES = 32;

inline uint8_t team_payload_byte(const team_options_t& opt, uint64_t source, uint64_t index, uint64_t destination = 0)
{
    // Rooted transfers omit the destination. Warmup and measurement share epoch zero.
    const uint64_t offset = source + destination * opt.n_pes + opt.epoch;
    return static_cast<uint8_t>(1 + (offset + index) % 254);
}

inline uint32_t team_min_ub_bytes(aclshmem_benchmark_backend_t backend)
{
    using B = aclshmem_benchmark_backend_t;
    switch (backend) {
        case B::RDMA:
            // RoCE WORLD needs strictly more than 128 B, rounded up to a full block.
            return 128 + TEAM_UB_ALIGNMENT_BYTES;
        case B::UDMA:
            return ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE;
        case B::SDMA:
            return ACLSHMEM_BENCHMARK_SDMA_UB_ALIGNMENT_BYTES;
        default:
            return TEAM_UB_ALIGNMENT_BYTES;
    }
}

// Keep the limits that run.sh does not enforce before launching a team.
inline void validate_team_arguments(const team_options_t& opt)
{
    using B = aclshmem_benchmark_backend_t;
    using std::to_string;
    if (opt.n_pes < 2 || opt.n_pes > ACLSHMEM_MAX_PES) {
        throw std::invalid_argument(
            "team --pes=" + to_string(opt.n_pes) + " must be in [2, " + to_string(ACLSHMEM_MAX_PES) + "]");
    }
    if (!opt.payload_bytes || opt.payload_bytes % opt.element_size_bytes) {
        throw std::invalid_argument(
            "team --size=" + to_string(opt.payload_bytes) + " must be a positive multiple of " +
            to_string(opt.element_size_bytes));
    }
    uint32_t max_cores = 1;
    if (opt.backend == B::SDMA) {
        max_cores = ACLSHMEM_BENCHMARK_SDMA_MAX_QPS;
    } else if (std::strcmp(rma_api_variant(opt.backend), "qp") == 0) {
        max_cores = ACLSHMEM_BENCHMARK_NETWORK_MAX_QPS;
    }
    if (!opt.cores || opt.cores > max_cores) {
        throw std::invalid_argument(
            std::string("team backend=") + backend_name(opt.backend) + " --cores=" + to_string(opt.cores) +
            " must be in [1, " + to_string(max_cores) + "]");
    }
    // Explicit QPs are indexed by core. The default API is limited to one core.
    if (opt.qp_per_peer != opt.cores) {
        throw std::invalid_argument(
            "team --qp-per-peer=" + to_string(opt.qp_per_peer) + " must equal --cores=" + to_string(opt.cores));
    }
    const uint32_t min_ub = team_min_ub_bytes(opt.backend);
    if (opt.ub_size_bytes < min_ub || opt.ub_size_bytes % TEAM_UB_ALIGNMENT_BYTES ||
        opt.ub_size_bytes > ACLSHMEM_BENCHMARK_MTE_USER_UB_BYTES) {
        throw std::invalid_argument(
            std::string("team backend=") + backend_name(opt.backend) + " --ub-size=" + to_string(opt.ub_size_bytes) +
            " required_min=" + to_string(min_ub) + " required_max=" + to_string(ACLSHMEM_BENCHMARK_MTE_USER_UB_BYTES) +
            " alignment=" + to_string(TEAM_UB_ALIGNMENT_BYTES));
    }
}

// run.sh does not bound the largest UDMA request or the v1 measurement totals.
inline void validate_team_bytes(const team_options_t& opt, uint64_t max_edge_bytes, uint64_t delivered_bytes)
{
    constexpr uint64_t UDMA_MAX_EDGE_BYTES = 256ULL << 20;
    if (opt.backend == aclshmem_benchmark_backend_t::UDMA && max_edge_bytes > UDMA_MAX_EDGE_BYTES) {
        throw std::invalid_argument("UDMA team max_edge_bytes=" + std::to_string(max_edge_bytes) + " exceeds 256 MiB");
    }
    if (opt.rounds > 1 && delivered_bytes > UINT64_MAX / opt.rounds) {
        throw std::invalid_argument(
            "team accumulated payload exceeds uint64, bytes_per_round=" + std::to_string(delivered_bytes) +
            " iterations=" + std::to_string(opt.rounds));
    }
}

inline void read_team_arguments(const CommonOptions& common, Arguments& args, team_options_t& opt)
{
    static_cast<CommonOptions&>(opt) = common;
    const bool is_put = args.choice("operation", "put", "get");
    opt.op = is_put ? aclshmem_benchmark_operation_t::PUT : aclshmem_benchmark_operation_t::GET;
    if (!decode_dtype(args.take("datatype"), opt.dtype, opt.element_size_bytes, opt.dtype_name)) {
        throw std::invalid_argument("unknown team --datatype");
    }
    opt.payload_bytes = args.integer<uint32_t>("size");
    opt.ub_size_bytes = args.integer<uint32_t>("ub-size");
    opt.rounds = args.integer<uint32_t>("rounds");
    opt.warmup = args.integer<uint32_t>("warmup");
    opt.correctness_epochs = args.integer<uint32_t>("correctness-epochs");
    opt.cores = args.integer<uint32_t>("cores");
    opt.qp_per_peer = args.integer<uint32_t>("qp-per-peer");
    opt.should_verify_destination = !args.has("validate") || args.choice("validate", "full", "none");
    validate_team_arguments(opt);
}

inline void read_rooted_arguments(const CommonOptions& common, Arguments& args, rooted_team_options_t& opt)
{
    read_team_arguments(common, args, opt);
    opt.root = args.integer<int>("root");
    args.finish();
    if (opt.root < 0 || opt.root >= opt.n_pes) {
        throw std::invalid_argument(
            "team --root=" + std::to_string(opt.root) + " outside WORLD --pes=" + std::to_string(opt.n_pes));
    }
    const uint64_t delivered_bytes = (opt.n_pes - 1) * opt.payload_bytes;
    validate_team_bytes(opt, opt.payload_bytes, delivered_bytes);
}

struct team_buffers_t {
    std::vector<uint8_t> src;
    std::vector<uint8_t> dst;
    std::array<int64_t, ACLSHMEM_BENCHMARK_DURATION_STRIDE> durations{};
};

inline int open_team_runtime(
    const char* worker, const team_options_t& opt, const BufferLayout& layout, Runtime& rt, team_buffers_t& buffers)
{
    const bool explicit_qp = std::strcmp(rma_api_variant(opt.backend), "qp") == 0;
    const SessionOptions session{opt, opt.qp_per_peer, explicit_qp, true, opt.cores};
    if (open_runtime(session, layout, rt) != 0) {
        return -1;
    }
#ifndef ACLSHMEM_SOC_950
    if (rt.ffts_addr == 0) {
        abort_runtime(rt, "missing team FFTS address");
    }
#endif
    try {
        buffers.src.resize(layout.sizes.src_bytes);
        if (opt.should_verify_destination) {
            buffers.dst.resize(layout.sizes.dst_bytes);
        }
    } catch (const std::exception& error) {
        std::cerr << "[ERROR] allocating " << worker << " Host buffers: " << error.what() << std::endl;
        abort_runtime(rt, "Host buffer allocation");
    }
    return 0;
}

// Translation checks the symmetric address only. The deployment must supply
// the vector WORLD domain for MTE/SDMA/UDMA, or the required RoCE paths.
template <typename HasEdge>
inline bool check_team_peers(const Runtime& rt, const team_options_t& opt, bool collect, HasEdge has_edge)
{
    bool is_issuer = false;
    for (int peer = 0; peer < rt.n_pes; ++peer) {
        if (peer == rt.pe) {
            continue;
        }
        const bool data_edge = has_edge(peer);
        is_issuer |= data_edge;
        auto* region = opt.op == aclshmem_benchmark_operation_t::PUT ? rt.dst : rt.src;
        // All three regions share one heap mapping. RDMA may need a reverse path only for timing.
        if (opt.backend == aclshmem_benchmark_backend_t::RDMA && !data_edge) {
            if (opt.is_correctness_run() || !collect) {
                continue;
            }
            region = rt.duration_buffer;
        }
        if (!aclshmem_ptr(region, peer)) {
            std::cerr << "[ERROR] backend=" << backend_name(opt.backend) << " pe=" << rt.pe << " peer=" << peer << '\n';
            abort_runtime(rt, "missing team peer mapping");
        }
    }
    return is_issuer;
}

// Incast and AllToAll pack peers in ascending PE order, skipping the local PE.
inline int team_peer_for_slot(int slot, int local_pe) { return slot < local_pe ? slot : slot + 1; }

inline void prepare_team_source_slot(
    const team_options_t& opt, uint8_t* slot, uint64_t payload_bytes, uint64_t stride_bytes, int destination = 0)
{
    for (uint64_t i = 0; i < payload_bytes; ++i) {
        slot[i] = team_payload_byte(opt, opt.pe_id, i, destination);
    }
    // Includes the entire slot for a PE with no data to send or an empty AllToAll edge.
    std::fill(slot + payload_bytes, slot + stride_bytes, UNUSED_TEAM_SOURCE_BYTE);
}

inline void prepare_rooted_buffers(const rooted_team_options_t& opt, bool is_source, team_buffers_t& buffers)
{
    const uint64_t source_bytes = is_source ? opt.payload_bytes : 0;
    prepare_team_source_slot(opt, buffers.src.data(), source_bytes, buffers.src.size());
}

// Annotate only failed correctness calls. The shared helper preserves the
// original native status, emits the v1 failure record and aborts the worker.
inline void require_team_status(
    int code, const Runtime& rt, const char* worker, const team_options_t& opt, const char* stage)
{
    if (code != ACL_SUCCESS && opt.is_correctness_run()) {
        std::cerr << "[ERROR] " << worker << " pe=" << rt.pe << " epoch=" << opt.epoch << " pass=0 stage=" << stage
                  << " ret=" << code << std::endl;
    }
    require_worker_status(code, rt, worker, opt.is_correctness_run(), stage, opt.epoch);
}

inline bool verify_team_source(
    const char* worker, const team_options_t& opt, const Runtime& rt, const team_buffers_t& buffers)
{
    // Preserve the upload image as the oracle without allocating a second full TX span.
    constexpr size_t READBACK_CHUNK_BYTES = 64 * 1024;
    alignas(64) std::array<uint8_t, READBACK_CHUNK_BYTES> chunk;
    for (size_t offset = 0; offset < buffers.src.size(); offset += chunk.size()) {
        const size_t bytes = std::min(chunk.size(), buffers.src.size() - offset);
        const int status = aclrtMemcpy(chunk.data(), chunk.size(), rt.src + offset, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        require_team_status(status, rt, worker, opt, "team source readback");
        const auto mismatch = std::mismatch(chunk.begin(), chunk.begin() + bytes, buffers.src.begin() + offset);
        if (mismatch.first != chunk.begin() + bytes) {
            output::emit_failure(
                "correctness", worker, rt.pe, "fail_validation",
                {{"region", "src"},
                 {"epoch", opt.epoch},
                 {"pass", 0},
                 {"source", rt.pe},
                 {"byte_offset", offset + (mismatch.first - chunk.begin())},
                 {"actual", *mismatch.first},
                 {"expected", *mismatch.second}});
            return false;
        }
    }
    return true;
}

inline bool read_team_timing(
    const team_options_t& opt, const Runtime& rt, const team_buffers_t& buffers, int timer_rank,
    output::result_t& result)
{
    if (!opt.is_correctness_run()) {
        if (rt.pe == timer_rank) {
            const int64_t cycles = buffers.durations[0];
            if (cycles <= 0 || cycles == INT64_MAX) {
                output::emit_failure(
                    "measurement", result.worker.c_str(), rt.pe, "runtime_error",
                    {{"stage", "invalid duration"}, {"epoch", opt.epoch}, {"cycles", cycles}});
                return false;
            }
            const char* scope = result.worker == "alltoall" ? "team_window" : "root_team_window";
            result.timing = output::timing(scope, "single_timing_rank", rt.soc_name, cycles);
            result.details["timing_scope"] = "max_core_duration";
        }
        return true;
    }

    // CHECK never receives the symmetric duration slot. Verify its padding too.
    const auto* bytes = reinterpret_cast<const uint8_t*>(buffers.durations.data());
    for (size_t i = 0; i < rt.sizes.duration_bytes; ++i) {
        if (bytes[i] != 0) {
            output::emit_failure(
                "correctness", result.worker.c_str(), rt.pe, "fail_validation",
                {{"region", "duration"},
                 {"epoch", opt.epoch},
                 {"pass", 0},
                 {"byte_offset", i},
                 {"actual", bytes[i]},
                 {"expected", 0}});
            return false;
        }
    }
    return true;
}

inline bool verify_team_slot(
    const char* worker, const team_options_t& opt, const team_buffers_t& buffers, int source, uint32_t slot_index,
    uint64_t payload_bytes, uint64_t slot_stride_bytes, int pattern_destination = 0)
{
    const auto* received = buffers.dst.data() + slot_index * slot_stride_bytes;
    for (uint64_t i = 0; i < slot_stride_bytes; ++i) {
        // An unused slot and the tail of a partial slot both retain the initial destination byte.
        uint8_t expected = EMPTY_TEAM_DESTINATION_BYTE;
        if (i < payload_bytes) {
            expected = team_payload_byte(opt, source, i, pattern_destination);
        }
        if (received[i] != expected) {
            output::emit_failure(
                opt.is_correctness_run() ? "correctness" : "measurement", worker, opt.pe_id, "fail_validation",
                {{"epoch", opt.epoch},
                 {"pass", 0},
                 {"region", "dst"},
                 {"source", source},
                 {"destination", opt.pe_id},
                 {"slot", slot_index},
                 {"byte_offset", i},
                 {"actual", received[i]},
                 {"expected", expected}});
            return false;
        }
    }
    return true;
}

template <class Launch, class VerifyDestination>
inline void run_team_epoch(
    const team_options_t& opt, const Runtime& rt, team_buffers_t& buffers, output::result_t& result, int timer_rank,
    bool is_issuer, Launch launch, VerifyDestination verify_destination)
{
    const auto* worker = result.worker.c_str();
    require_team_status(
        aclrtMemcpy(rt.src, rt.sizes.src_bytes, buffers.src.data(), rt.sizes.src_bytes, ACL_MEMCPY_HOST_TO_DEVICE), rt,
        worker, opt, "team upload");
    require_team_status(
        aclrtMemset(rt.dst, rt.sizes.dst_bytes, EMPTY_TEAM_DESTINATION_BYTE, rt.sizes.dst_bytes), rt, worker, opt,
        "team destination clear");
    require_team_status(
        aclrtMemset(rt.duration_buffer, rt.sizes.duration_bytes, 0, rt.sizes.duration_bytes), rt, worker, opt,
        "team duration clear");
    void* core_durations = nullptr;
    if (!opt.is_correctness_run() && opt.cores > 1 && is_issuer) {
        const size_t bytes = opt.cores * ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES;
        require_team_status(
            aclrtMalloc(&core_durations, bytes, ACL_MEM_MALLOC_HUGE_FIRST), rt, worker, opt,
            "team local duration allocation");
        require_team_status(aclrtMemset(core_durations, bytes, 0, bytes), rt, worker, opt, "team local duration clear");
    }
    require_team_status(launch(static_cast<uint8_t*>(core_durations)), rt, worker, opt, "team launch");
    auto* destination = opt.should_verify_destination ? buffers.dst.data() : nullptr;
    auto* duration = opt.is_correctness_run() || rt.pe == timer_rank ? buffers.durations.data() : nullptr;
    require_team_status(finish_and_read(rt, destination, duration), rt, worker, opt, "team readback");
    if (core_durations != nullptr) {
        require_team_status(aclrtFree(core_durations), rt, worker, opt, "team local duration free");
    }

    // Preserve first-failure order. Only destination validation is controlled by --validate.
    if (!read_team_timing(opt, rt, buffers, timer_rank, result)) {
        abort_runtime(rt, "team verification");
    }
    if (opt.is_correctness_run() && !verify_team_source(worker, opt, rt, buffers)) {
        abort_runtime(rt, "team verification");
    }
    if (opt.should_verify_destination && !verify_destination()) {
        abort_runtime(rt, "team verification");
    }
    // Device work and readback are complete. Rendezvous before any PE reuses its buffers.
    require_team_status(aclshmem_team_sync(ACLSHMEM_TEAM_WORLD), rt, worker, opt, "team verification sync");
    if (opt.is_correctness_run()) {
        output::emit_correctness(result, opt.epoch);
    } else {
        output::emit_measurement(result);
    }
}

struct team_counts_t {
    uint64_t messages_per_round;
    uint64_t source_bytes_per_round;
    uint64_t delivered_bytes_per_round;
};

inline output::result_t make_team_result(
    const char* worker, const team_options_t& opt, const Runtime& rt, int timer_rank, const team_counts_t& counts,
    output::Json::Object execution)
{
    using Backend = aclshmem_benchmark_backend_t;
    const auto backend = opt.backend;
    const char* qp_scope = "per_peer";
    if (backend == Backend::MTE) {
        qp_scope = "none";
    } else if (backend == Backend::SDMA) {
        qp_scope = "local";
    }
    execution.insert(
        {{"scenario", "gm_contiguous"},
         {"rounds", opt.rounds},
         {"warmup_rounds", opt.warmup},
         {"correctness_epochs", opt.correctness_epochs},
         {"ub_size_bytes", opt.ub_size_bytes},
         {"cores", opt.cores},
         {"qp_count", backend == Backend::MTE ? output::Json(nullptr) : output::Json(opt.qp_per_peer)},
         {"qp_scope", qp_scope},
         {"timer_rank", timer_rank},
         {"api_variant", rma_api_variant(backend)},
         {"sync_api", backend == Backend::RDMA ? "aclshmemx_roce_sync_all" : "aclshmemx_sync_vec_all"}});
    if (backend == Backend::RDMA) {
        execution["rdma_backend"] = compiled_rdma_backend();
    }
    output::result_t result{
        worker,
        rt.pe,
        rt.n_pes,
        backend_name(opt.backend),
        team_operation_name(opt.op),
        opt.dtype_name,
        opt.payload_bytes,
        std::move(execution)};
    if (!opt.should_verify_destination) {
        result.validation = output::validation("not_requested", 0, 0);
    }
    if (!opt.is_correctness_run() && rt.pe == timer_rank) {
        result.counts = output::Json::Object{
            {"scope", "team"},
            {"source", "native_software_accounting"},
            {"interval", "measurement"},
            {"logical_messages", counts.messages_per_round * opt.rounds},
            {"source_payload_bytes", counts.source_bytes_per_round * opt.rounds},
            {"useful_remote_bytes", counts.delivered_bytes_per_round * opt.rounds}};
    }
    return result;
}

} // namespace shmem_benchmark
#endif
