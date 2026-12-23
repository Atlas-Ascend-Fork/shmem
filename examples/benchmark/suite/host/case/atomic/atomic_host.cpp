/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "atomic_host.h"

#include <iostream>
#include <string_view>
#include "../../common/options.h"
#include "../../../device/case_kernel/case_atomic/atomic_cases.h"

#ifdef ACLSHMEM_SOC_950
#include <exception>
#include <iterator>
#include <vector>
#include "host/data_plane/shmem_host_rma.h"
#include "host/data_plane/shmem_host_cc.h"
#include "../../common/result_output.h"
#include "../../common/runtime.h"
#include "../../../device/case_kernel/case_atomic/atomic_kernel.h"
#endif

namespace {
using namespace shmem_benchmark;
using Backend = aclshmem_benchmark_backend_t;

template <typename Row, size_t N>
const Row* read_named(Arguments& args, const char* key, const Row (&rows)[N])
{
    const std::string_view name(args.take(key));
    for (const auto& row : rows) {
        if (name == row.name) {
            return &row;
        }
    }
    throw std::invalid_argument(std::string("unknown --") + key + ": " + std::string(name));
}

struct atomic_point_t : CommonOptions {
    const atomic_operation_t* operation;
    const atomic_mode_name_t* mode;
    const atomic_dtype_name_t* dtype;
    uint32_t batch_element_count;
    uint32_t iterations;
    uint32_t warmup;
    uint32_t correctness_epochs;
};

void parse_point(const CommonOptions& common, Arguments& args, atomic_point_t& point)
{
    static_cast<CommonOptions&>(point) = common;
    point.operation = read_named(args, "atomic-operation", ATOMIC_OPERATIONS);
    point.mode = read_named(args, "atomic-mode", ATOMIC_MODES);
    point.dtype = read_named(args, "datatype", ATOMIC_DTYPES);
    point.batch_element_count = args.integer<uint32_t>("atomic-batch");
    point.iterations = args.integer<uint32_t>("iterations");
    const auto repetitions = args.integer<uint32_t>("repetitions");
    point.warmup = args.integer<uint32_t>("warmup");
    point.correctness_epochs = args.integer<uint32_t>("correctness-epochs");
    args.finish();
    if (point.n_pes != 2) {
        throw std::invalid_argument("Atomic requires --pes 2");
    }
    if (repetitions != 1) {
        throw std::invalid_argument("Atomic requires --repetitions 1 per native task");
    }
    if (point.batch_element_count == 0 || point.iterations == 0) {
        throw std::invalid_argument("Atomic requires positive --atomic-batch and --iterations");
    }
    const auto build = compiled_backend(point.backend);
    if (!build.is_enabled) {
        throw std::invalid_argument(build.reason);
    }
    const auto mode = point.mode->mode;
    if (!supports_point(point.backend, point.operation->op, mode, point.dtype->dtype)) {
        throw std::invalid_argument(
            std::string("unsupported Atomic combination: backend=") + backend_name(point.backend) +
            " operation=" + point.operation->name + " mode=" + point.mode->name + " dtype=" + point.dtype->name);
    }
    if (mode == atomic_mode_t::LATENCY && point.batch_element_count != 1) {
        throw std::invalid_argument("Atomic latency requires --atomic-batch 1");
    }
    if (mode == atomic_mode_t::BATCH && point.iterations != 1) {
        throw std::invalid_argument("Atomic batch requires --iterations 1");
    }
}

#ifdef ACLSHMEM_SOC_950
constexpr int ISSUER_PE = 0;
constexpr int TARGET_PE = 1;
constexpr uint32_t ATOMIC_QPS_PER_PEER = 1;

// Signed and unsigned dtypes of the same width use identical slot bit patterns.
template <typename Word>
struct host_buffers_t {
    std::vector<Word> target;
    atomic_result_t result{};
};

const char* phase_name(atomic_phase_t phase)
{
    if (phase == atomic_phase_t::CHECK) {
        return "check";
    }
    return phase == atomic_phase_t::MEASURE ? "measure" : "warmup";
}

void finish_stage(
    const atomic_point_t& point, const Runtime& rt, const char* phase, const char* step, int status, uint32_t sample)
{
    const bool is_check = point.correctness_epochs != 0;
    const auto epoch = is_check ? output::Json(sample) : output::Json(nullptr);
    if (status != ACL_SUCCESS) {
        output::emit_failure(
            is_check ? "correctness" : "measurement", "atomic", rt.pe, "runtime_error",
            {{"stage", phase}, {"step", step}, {"returncode", status}, {"sample_index", sample}, {"epoch", epoch}});
        std::cerr << "[ERROR] pe=" << rt.pe << " stage=" << phase << " step=" << step << " status=" << status << '\n';
        abort_runtime(rt, step);
    }
    require_worker_status(aclshmem_team_sync(ACLSHMEM_TEAM_WORLD), rt, "atomic", is_check, step, epoch);
}

template <typename Word>
Word initial_value(const atomic_point_t& point, size_t slot)
{
    return static_cast<Word>(atomic_initial_value(point.operation->op, slot));
}

template <typename Word>
void reset_target(const atomic_point_t& point, host_buffers_t<Word>& buffers)
{
    for (uint32_t slot = 0; slot < point.batch_element_count; ++slot) {
        buffers.target[slot] = initial_value<Word>(point, slot);
    }
}

// Compute the PE1 state in closed form. Unsigned Word arithmetic wraps at the target width.
template <typename Word>
Word expected_target_value(const atomic_point_t& point, size_t slot, uint32_t groups)
{
    const Word initial = initial_value<Word>(point, slot);
    if (groups == 0) {
        return initial;
    }

    constexpr Word operand = ATOMIC_OPERAND;
    switch (point.operation->op) {
        case AtomicOp::FETCH:
            return initial;
        case AtomicOp::SET:
        case AtomicOp::SWAP:
        case AtomicOp::COMPARE_SWAP:
            // CAS compares against the initial value, so only the first group replaces it.
            return operand;
        case AtomicOp::INC:
        case AtomicOp::FETCH_INC:
        case AtomicOp::ADD:
        case AtomicOp::FETCH_ADD:
            return initial + groups;
        case AtomicOp::AND:
        case AtomicOp::FETCH_AND:
            return initial & ~operand;
        case AtomicOp::OR:
        case AtomicOp::FETCH_OR:
            return initial | operand;
        case AtomicOp::XOR:
        case AtomicOp::FETCH_XOR:
            return groups % 2 == 0 ? initial : initial ^ operand;
    }
    return 0;
}

template <typename Word>
Word expected_last_old_value(const atomic_point_t& point, size_t slot, uint32_t groups)
{
    // Group K returns the value left by the preceding K - 1 groups.
    if (groups <= 1) {
        return initial_value<Word>(point, slot);
    }
    return expected_target_value<Word>(point, slot, groups - 1);
}

struct verification_context_t {
    const atomic_point_t& point;
    const AtomicLaunchArgs& args;
    int pe;
    uint32_t sample;
};

bool matches(const verification_context_t& ctx, const char* region, size_t slot, uint64_t expected, uint64_t actual)
{
    if (expected == actual) {
        return true;
    }
    const char* phase = phase_name(ctx.args.phase);
    const bool is_check = ctx.point.correctness_epochs != 0;
    std::cerr << "[ERROR] pe=" << ctx.pe << " op=" << ctx.point.operation->name << " stage=" << phase
              << " sample=" << ctx.sample << " region=" << region << " slot=" << slot << " expected=" << expected
              << " actual=" << actual << '\n';
    output::emit_failure(
        is_check ? "correctness" : "measurement", "atomic", ctx.pe, "fail_validation",
        {{"stage", phase},
         {"region", region},
         {"slot", slot},
         {"expected", expected},
         {"actual", actual},
         {"epoch", is_check ? output::Json(ctx.sample) : output::Json(nullptr)},
         {"sample_index", ctx.sample}});
    return false;
}

template <typename Word>
bool verify_kernel_result(const verification_context_t& ctx, const host_buffers_t<Word>& buffers)
{
    const auto& result = buffers.result;
    const bool is_issuer = ctx.pe == ISSUER_PE;
    const uint32_t completed_groups = is_issuer ? ctx.args.group_count : 0;
    if (!matches(ctx, "completed_groups", 0, completed_groups, result.completed_groups)) {
        return false;
    }

    const bool expected_has_old = is_issuer && ctx.point.operation->returns_old;
    const uint32_t last_slot = ctx.args.batch_element_count - 1;
    uint64_t last_old_bits = 0;
    if (expected_has_old) {
        last_old_bits = expected_last_old_value<Word>(ctx.point, last_slot, ctx.args.group_count);
    }
    if (!matches(ctx, "has_old", 0, expected_has_old, result.has_old) ||
        !matches(ctx, "last_old_bits", last_slot, last_old_bits, result.last_old_bits)) {
        return false;
    }
    for (size_t i = 0; i < std::size(result.reserved); ++i) {
        if (!matches(ctx, "reserved", i, 0, result.reserved[i])) {
            return false;
        }
    }

    if (!is_issuer || ctx.args.phase != atomic_phase_t::MEASURE) {
        return matches(ctx, "cycles", 0, 0, result.cycles);
    }
    if (result.cycles > 0 && result.cycles <= INT64_MAX) {
        return true;
    }
    output::emit_failure(
        "measurement", "atomic", ISSUER_PE, "fail_validation",
        {{"stage", "measure"}, {"region", "cycles"}, {"actual", result.cycles}, {"sample_index", ctx.sample}});
    std::cerr << "[ERROR] pe=0 stage=measure invalid cycles=" << result.cycles << '\n';
    return false;
}

template <typename Word>
bool verify_buffers(
    const atomic_point_t& point, const Runtime& rt, const AtomicLaunchArgs& args, const host_buffers_t<Word>& buffers,
    uint32_t sample)
{
    const verification_context_t ctx{point, args, rt.pe, sample};
    if (rt.pe == TARGET_PE) {
        for (uint32_t slot = 0; slot < args.batch_element_count; ++slot) {
            const Word expected = expected_target_value<Word>(point, slot, args.group_count);
            if (!matches(ctx, "target", slot, expected, buffers.target[slot])) {
                return false;
            }
        }
    }
    return verify_kernel_result(ctx, buffers);
}

void report(const atomic_point_t& point, const Runtime& rt, const atomic_result_t& result, uint32_t sample)
{
    const bool requires_group_quiet = needs_group_quiet(point.backend, point.operation->op);
    const char* policy = "mte_group_quiet";
    const char* subbackend = "native";
    if (point.backend == Backend::RDMA) {
        policy = "roce_group_quiet";
        subbackend = "XSCALE";
    } else if (point.backend == Backend::UDMA) {
        policy = "udma_group_quiet";
        subbackend = "direct";
    }
    output::result_t row{
        "atomic",
        rt.pe,
        rt.n_pes,
        backend_name(point.backend),
        point.operation->name,
        point.dtype->name,
        nullptr,
        {{"subbackend", subbackend},
         {"mode", point.mode->name},
         {"api_variant", "default"},
         {"batch", point.batch_element_count},
         {"iterations", point.iterations},
         {"warmup", point.warmup},
         {"repetitions", 1},
         {"peer", TARGET_PE},
         {"correctness_epochs", point.correctness_epochs},
         {"qp_per_peer", ATOMIC_QPS_PER_PEER},
         {"completion_policy", requires_group_quiet ? policy : "primitive_internal"},
         {"api", std::string("aclshmem_benchmark_atomic_") + point.operation->name}}};
    row.validation = output::validation("pass", 0, 0);
    row.details = {
        {"checked_batch_slots", rt.pe == TARGET_PE ? point.batch_element_count : 0},
        {"checked_guard_bytes", 0},
        {"completed_groups", result.completed_groups},
        {"has_old", bool(result.has_old)}};
    if (result.has_old) {
        row.details["last_old_bits"] = result.last_old_bits;
    }
    if (point.correctness_epochs) {
        output::emit_correctness(row, sample);
        return;
    }
    row.details["sample_index"] = sample;
    row.counts = output::Json::Object{
        {"scope", "per_pe"},
        {"interval", "measurement"},
        {"source", "completed_groups"},
        {"atomic_operations", result.completed_groups * point.batch_element_count},
        {"data_rma_calls", 0},
        {"issued_rma_bytes", 0},
        {"quiet_calls", requires_group_quiet ? result.completed_groups : 0},
        {"preload_rma_calls", 0},
        {"sync_calls", 0},
        {"barrier_calls", 0}};
    if (rt.pe == ISSUER_PE) {
        row.timing = output::timing("device_protocol", "atomic_issuer_interval", rt.soc_name, result.cycles);
    }
    output::emit_measurement(row);
}

template <typename Word>
void run_phase(
    const atomic_point_t& point, const Runtime& rt, const AtomicLaunchArgs& args, host_buffers_t<Word>& buffers,
    uint32_t sample)
{
    const char* phase = phase_name(args.phase);
    if (rt.pe == TARGET_PE) {
        reset_target(point, buffers);
    }
    const int upload_status = upload_buffers(rt, nullptr, buffers.target.data());
    // PE1 must finish initializing the target before PE0 issues the first AMO.
    finish_stage(point, rt, phase, "upload", upload_status, sample);

    int launch_status = ACL_SUCCESS;
    if (rt.pe == ISSUER_PE) {
        launch_status = launch_aclshmem_benchmark_atomic(
            rt.stream, rt.ffts_addr, rt.dst, rt.duration_buffer, TARGET_PE, point.backend, point.dtype->dtype,
            point.operation->op, &args);
        // Always drain after submission. A stream error takes precedence because readback would be unsafe.
        const int stream_status = aclrtSynchronizeStream(rt.stream);
        if (stream_status != ACL_SUCCESS) {
            launch_status = stream_status;
        }
    }
    finish_stage(point, rt, phase, "launch/stream", launch_status, sample);

    Word* target = rt.pe == TARGET_PE ? buffers.target.data() : nullptr;
    const int read_status = read_buffers(rt, target, &buffers.result);
    if (read_status == ACL_SUCCESS && !verify_buffers(point, rt, args, buffers, sample)) {
        abort_runtime(rt, "Atomic verification");
    }
    finish_stage(point, rt, phase, "readback", read_status, sample);
}

int configure_backend(const atomic_point_t& point, const Runtime& rt)
{
    if (point.backend == Backend::MTE && rt.pe == ISSUER_PE) {
        if (!aclshmem_ptr(rt.dst, TARGET_PE)) {
            std::cerr << "[ERROR] MTE target on PE1 is not directly accessible from PE0\n";
            return 1;
        }
    }
    if (point.backend == Backend::RDMA) {
        return aclshmemx_set_rdma_config(0, ACLSHMEM_RDMA_MTE_STAGING_UB_SIZE, 0);
    }
    return ACL_SUCCESS;
}

template <typename Word>
int execute_point(const atomic_point_t& point)
{
    const uint64_t target_bytes = static_cast<uint64_t>(point.batch_element_count) * sizeof(Word);
    const auto layout = plan_buffers({target_bytes, 0, sizeof(atomic_result_t)});
    Runtime rt;
    SessionOptions session{point, ATOMIC_QPS_PER_PEER};
    session.is_qp_count_explicit = point.backend != Backend::MTE;
    if (open_runtime(session, layout, rt) != 0) {
        return 1;
    }

    host_buffers_t<Word> buffers;
    int status = configure_backend(point, rt);
    if (status == ACL_SUCCESS) {
        try {
            buffers.target.resize(layout.sizes.dst_bytes / sizeof(Word));
        } catch (const std::exception& error) {
            std::cerr << "[ERROR] Atomic host buffer allocation: " << error.what() << '\n';
            status = 1;
        }
    }
    const bool is_correctness_run = point.correctness_epochs != 0;
    require_worker_status(status, rt, "atomic", is_correctness_run, "Atomic configuration");

    if (!is_correctness_run && point.warmup != 0) {
        const AtomicLaunchArgs warmup{atomic_phase_t::WARMUP, point.batch_element_count, point.warmup};
        run_phase(point, rt, warmup, buffers, /*sample=*/0);
    }

    // A correctness worker reports every epoch. A measurement worker reports one timed sample.
    const auto phase = is_correctness_run ? atomic_phase_t::CHECK : atomic_phase_t::MEASURE;
    const AtomicLaunchArgs launch{phase, point.batch_element_count, point.iterations};
    const uint32_t sample_count = is_correctness_run ? point.correctness_epochs : 1;
    for (uint32_t sample = 0; sample < sample_count; ++sample) {
        run_phase(point, rt, launch, buffers, sample);
        report(point, rt, buffers.result, sample);
    }
    return close_runtime(rt) == 0 ? 0 : 1;
}
#endif
} // namespace

void list_atomic_configs()
{
    using namespace shmem_benchmark;
    for (auto backend : ATOMIC_BACKENDS) {
        const auto build = compiled_backend(backend);
        for (const auto& op : ATOMIC_OPERATIONS) {
            for (const auto& mode : ATOMIC_MODES) {
                for (const auto& dtype : ATOMIC_DTYPES) {
                    if (supports_point(backend, op.op, mode.mode, dtype.dtype)) {
                        std::cout << "ATOMIC_CONFIG {\"backend\":\"" << backend_name(backend) << "\",\"operation\":\""
                                  << op.name << "\",\"mode\":\"" << mode.name << "\",\"dtype\":\"" << dtype.name
                                  << "\",\"compiled\":" << (build.is_enabled ? "true" : "false") << ",\"reason\":\""
                                  << build.reason << "\"}\n";
                    }
                }
            }
        }
    }
}

int run_atomic(const shmem_benchmark::CommonOptions& common, shmem_benchmark::Arguments& args)
{
    atomic_point_t point{};
    parse_point(common, args, point);
#ifdef ACLSHMEM_SOC_950
    using Dtype = aclshmem_benchmark_dtype_t;
    if (point.dtype->dtype == Dtype::INT32 || point.dtype->dtype == Dtype::UINT32) {
        return execute_point<uint32_t>(point);
    }
    return execute_point<uint64_t>(point);
#else
    return 1; // This build has no Atomic kernels.
#endif
}
