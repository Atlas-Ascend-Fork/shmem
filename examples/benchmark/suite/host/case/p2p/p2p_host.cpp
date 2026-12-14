/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "p2p_host.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <new>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "host_device/shmem_common_types.h"
#include "host/data_plane/shmem_host_cc.h"
#include "p2p_slot_layout.h"
#include "../../../p2p_contiguous_layout.h"
#include "../../../p2p_qp_layout.h"
#include "../../../p2p_schedule.h"
#include "../../../device/case_kernel/case_p2p/p2p_kernel.h"
#include "../../../device/common/dispatch_dtype.h"
#include "../../common/result_output.h"
#include "../../common/options.h"
#include "../../common/runtime.h"

namespace {
namespace output = shmem_benchmark::output;
using output::Json;
using shmem_benchmark::align_buffer_bytes;
using shmem_benchmark::Arguments;
using shmem_benchmark::backend_name;
using shmem_benchmark::CommonOptions;
using shmem_benchmark::decode_dtype;
using shmem_benchmark::Runtime;
using Backend = aclshmem_benchmark_backend_t;
using Op = aclshmem_benchmark_operation_t;
using UdmaPipe = aclshmem_benchmark_udma_wqe_pipe_t;
using UdmaOrder = aclshmem_benchmark_udma_order_t;

constexpr uint64_t GUARD_BYTES = ACLSHMEM_BENCHMARK_P2P_SLOT_GUARD_BYTES;
// Value written into the unused source elements between AIV payloads.
constexpr int CORE_SOURCE_GAP_VALUE = 125;

constexpr uint32_t P2P_SYNC_ID = 0;

struct p2p_options_t : CommonOptions {
    p2p_attributes_t attributes{};
    aclshmem_benchmark_dtype_t dtype{};
    size_t element_size_bytes{};
    const char* dtype_name{};
    uint64_t payload_bytes{};
    uint64_t requested_size_bytes{};
    bool per_qp_size{};
    std::vector<uint32_t> qp_offsets;
    std::vector<uint32_t> qp_ids;
    bool multi_qp{};
    uint64_t qp_map_addr{};
    aclshmem_benchmark_p2p_layout_t layout{};
    uint32_t ub_capacity_bytes{};
    uint64_t core_offset_bytes{};
    bool is_l2_enabled{};
    uint32_t relay_pe{};
    std::optional<bool> udma_shared_jetty;
    aclshmem_benchmark_udma_selector_t udma_options{};

    uint64_t logical_rounds{};
    uint32_t warmup_rounds{}, correctness_rounds{}, window_rounds{};
    uint32_t correctness_window{};
    uint32_t aggregate_depth{}, completion_every_requested{};
    uint32_t slot_capacity{};
    uint64_t slot_stride_bytes{}, signal_offset_bytes{};
    uint64_t arena_budget_bytes{};
    const char* measurement_mode{};
    const char* mode_source{};
    bool is_validation_enabled{};
    shmem_benchmark::BufferLayout allocation{};

    bool is_correctness_test() const { return correctness_rounds != 0; }
};

const char* operation_name(aclshmem_benchmark_operation_t op)
{
    switch (op) {
        case aclshmem_benchmark_operation_t::PUT:
            return "put";
        case aclshmem_benchmark_operation_t::GET:
            return "get";
        case aclshmem_benchmark_operation_t::BI_PUT:
            return "bi_put";
        case aclshmem_benchmark_operation_t::BI_GET:
            return "bi_get";
        default:
            return "unknown";
    }
}

bool has_local_ub(const p2p_attributes_t& attributes)
{
    return attributes.source_memory == p2p_memory_t::UB || attributes.destination_memory == p2p_memory_t::UB;
}

bool is_contiguous_gm_rma(const p2p_attributes_t& attributes)
{
    return attributes.protocol == p2p_protocol_t::RMA && attributes.layout_kind == p2p_layout_kind_t::CONTIGUOUS &&
           attributes.source_memory == p2p_memory_t::HBM && attributes.destination_memory == p2p_memory_t::HBM;
}

bool is_put(Op op) { return op == Op::PUT || op == Op::BI_PUT; }

bool is_bidirectional(Op op) { return op == Op::BI_PUT || op == Op::BI_GET; }

uint64_t slot_offset_bytes(const p2p_options_t& opt, uint32_t slot)
{
    return opt.slot_stride_bytes ? GUARD_BYTES + slot * opt.slot_stride_bytes : 0;
}

uint32_t get_target_pe(const p2p_options_t& opt)
{
    // A relay world has exactly three ranks. PE0 issues and the other ranks can swap roles.
    return opt.attributes.protocol == p2p_protocol_t::RELAY ? 3 - opt.relay_pe : 1;
}

bool is_data_receiver(const p2p_options_t& opt, int my_pe)
{
    const auto op = opt.attributes.operation;
    return is_bidirectional(op) || my_pe == (is_put(op) ? static_cast<int>(get_target_pe(opt)) : 0);
}

const char* validate_p2p_runtime(const Runtime& rt)
{
    if (!std::strstr(rt.soc_name, "Ascend950") && rt.ffts_addr == 0) {
        return "this SoC requires an FFTS address";
    }
    return nullptr;
}

bool parse_layout(const char* str, aclshmem_benchmark_p2p_layout_t& layout)
{
    const char* end = str + strlen(str);
    uint32_t* fields[] = {&layout.repeat, &layout.length, &layout.src_ld, &layout.dst_ld};
    for (auto field : fields) {
        const auto parsed = std::from_chars(str, end, *field);
        if (parsed.ec != std::errc{}) {
            return false;
        }
        if (field == &layout.dst_ld) {
            return parsed.ptr == end;
        }
        if (parsed.ptr == end || *parsed.ptr != ',') {
            return false;
        }
        str = parsed.ptr + 1;
    }
    return false;
}

template <typename T>
T read_choice(
    shmem_benchmark::Arguments& args, const char* key, std::initializer_list<std::pair<std::string_view, T>> choices)
{
    const std::string_view value(args.take(key));
    for (const auto& choice : choices) {
        if (value == choice.first) {
            return choice.second;
        }
    }
    std::string message = std::string("--") + key + "=" + std::string(value) + " requires one of";
    for (const auto& choice : choices) {
        message += " ";
        message += choice.first;
    }
    throw std::invalid_argument(message);
}

aclshmem_benchmark_udma_selector_t read_udma_options(Arguments& args)
{
    aclshmem_benchmark_udma_selector_t options{};
    options.wqe_pipe = read_choice<UdmaPipe>(args, "udma-wqe-pipe", {{"s", UdmaPipe::S}, {"mte3", UdmaPipe::MTE3}});
    options.order = read_choice<UdmaOrder>(
        args, "udma-order", {{"no", UdmaOrder::NO}, {"ro", UdmaOrder::RO}, {"so", UdmaOrder::SO}});
    options.fence = args.choice("udma-fence", "1", "0");
    return options;
}

void read_attributes(Arguments& args, p2p_attributes_t& attributes)
{
    using Memory = p2p_memory_t;
    using Shape = p2p_layout_kind_t;
    using Submit = p2p_submit_kind_t;
    using Protocol = p2p_protocol_t;
    attributes.operation = read_choice<Op>(
        args, "operation", {{"put", Op::PUT}, {"get", Op::GET}, {"bi_put", Op::BI_PUT}, {"bi_get", Op::BI_GET}});
    attributes.qp_per_peer = args.integer<uint32_t>("qp-per-peer");
    const std::initializer_list<std::pair<std::string_view, Memory>> memory = {
        {"HBM", Memory::HBM}, {"UB", Memory::UB}};
    attributes.source_memory = read_choice<Memory>(args, "source-memory", memory);
    attributes.destination_memory = read_choice<Memory>(args, "destination-memory", memory);
    attributes.layout_kind =
        read_choice<Shape>(args, "layout-kind", {{"contiguous", Shape::CONTIGUOUS}, {"strided", Shape::STRIDED}});
    attributes.submit_kind =
        read_choice<Submit>(args, "submit-kind", {{"plain", Submit::PLAIN}, {"aggregate", Submit::AGGREGATE}});
    attributes.protocol = read_choice<Protocol>(
        args, "protocol",
        {{"rma", Protocol::RMA}, {"l2", Protocol::L2}, {"signal", Protocol::SIGNAL}, {"relay", Protocol::RELAY}});
    attributes.cores = args.integer<uint32_t>("cores");
}

void read_p2p_arguments(const CommonOptions& common, Arguments& args, p2p_options_t& opt)
{
    static_cast<CommonOptions&>(opt) = common;
    auto& attrs = opt.attributes;
    attrs.backend = common.backend;
    read_attributes(args, attrs);
    const char* dtype_text = args.take("datatype");
    if (!decode_dtype(dtype_text, opt.dtype, opt.element_size_bytes, opt.dtype_name)) {
        throw std::invalid_argument(std::string("--datatype=") + dtype_text + " requires a supported P2P dtype");
    }
    opt.ub_capacity_bytes = args.integer<uint32_t>("ub-size");
    if (args.has("core-offset-bytes")) {
        opt.core_offset_bytes = args.integer<uint64_t>("core-offset-bytes");
    }
    if (attrs.layout_kind == p2p_layout_kind_t::STRIDED) {
        const char* layout = args.take("layout");
        if (!parse_layout(layout, opt.layout)) {
            throw std::invalid_argument(std::string("--layout=") + layout + " requires repeat,length,src_ld,dst_ld");
        }
    } else {
        opt.payload_bytes = args.integer<uint64_t>("size");
    }
    opt.requested_size_bytes = args.integer<uint64_t>("requested-size-bytes");
    opt.per_qp_size = args.choice("size-scope", "per_qp", "total");
    if (args.has("core-qp-offsets")) {
        auto read_list = [&](const char* name) {
            std::istringstream input(args.take(name));
            std::vector<uint32_t> values;
            std::string token;
            while (input >> token) {
                uint32_t value;
                if (!shmem_benchmark::parse_integer(token.c_str(), value)) {
                    throw std::invalid_argument(std::string("--") + name + " requires unsigned integers");
                }
                values.push_back(value);
            }
            if (values.empty()) {
                throw std::invalid_argument(std::string("--") + name + " requires an integer list");
            }
            return values;
        };
        opt.qp_offsets = read_list("core-qp-offsets");
        opt.qp_ids = read_list("qp-ids");
        opt.multi_qp = args.choice("qp-channel", "multi_qp", "gm");
    }
    if (attrs.protocol == p2p_protocol_t::L2) {
        opt.is_l2_enabled = args.choice("enable-l2", "1", "0");
    }
    if (attrs.protocol == p2p_protocol_t::RELAY) {
        opt.relay_pe = args.integer<uint32_t>("relay-pe");
    }
    if (attrs.backend == Backend::UDMA) {
        opt.udma_options = read_udma_options(args);
    }
    if (args.has("shared-jetty")) {
        opt.udma_shared_jetty = args.choice("shared-jetty", "1", "0");
    }
    opt.logical_rounds = args.integer<uint64_t>("logical-rounds");
    opt.warmup_rounds = args.integer<uint32_t>("warmup-iterations");
    opt.correctness_rounds = args.integer<uint32_t>("correctness-epochs");
    opt.window_rounds = args.integer<uint32_t>("window-rounds");
    opt.correctness_window = args.integer<uint32_t>("correctness-window");
    opt.arena_budget_bytes = args.integer<uint64_t>("max-arena-bytes");
    opt.completion_every_requested = args.integer<uint32_t>("completion-every-requested");
    opt.measurement_mode = args.choice("measurement-mode", "latency", "bandwidth") ? "latency" : "bandwidth";
    opt.mode_source = args.choice("mode-source", "explicit", "legacy_inferred") ? "explicit" : "legacy_inferred";
    opt.is_validation_enabled = args.choice("validate", "full", "none");
    args.finish();
}

void prepare_p2p_layout(p2p_options_t& opt)
{
    const auto& attrs = opt.attributes;
    const bool is_correctness_test = opt.is_correctness_test();
    const bool is_signal = attrs.protocol == p2p_protocol_t::SIGNAL;
    const bool is_relay = attrs.protocol == p2p_protocol_t::RELAY;
    const bool is_l2 = attrs.protocol == p2p_protocol_t::L2;
    const bool is_aggregate = attrs.submit_kind == p2p_submit_kind_t::AGGREGATE;

    opt.slot_capacity = is_correctness_test ? std::min(opt.correctness_rounds, opt.correctness_window) :
                                              (is_signal || is_relay ? opt.window_rounds : 1U);
    opt.aggregate_depth = is_aggregate ? opt.window_rounds : 0;

    uint64_t src_span_bytes = 0;
    uint64_t dst_span_bytes = 0;
    if (attrs.layout_kind == p2p_layout_kind_t::STRIDED) {
        const auto& layout = opt.layout;
        const uint64_t row_bytes = uint64_t(layout.length) * opt.element_size_bytes;
        opt.payload_bytes = p2p_checked_extent(layout.repeat, row_bytes, 0);
        src_span_bytes =
            p2p_checked_extent(layout.repeat - 1, uint64_t(layout.src_ld) * opt.element_size_bytes, row_bytes);
        dst_span_bytes =
            p2p_checked_extent(layout.repeat - 1, uint64_t(layout.dst_ld) * opt.element_size_bytes, row_bytes);
    } else {
        src_span_bytes = dst_span_bytes = p2p_checked_extent(attrs.cores, opt.core_offset_bytes, opt.payload_bytes);
    }

    const bool has_slots = is_correctness_test || is_signal || is_relay || is_l2;
    const uint64_t duration_bytes = uint64_t(opt.n_pes) * attrs.cores * ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES;
    const auto layout =
        p2p_slot_layout(opt.slot_capacity, src_span_bytes, dst_span_bytes, duration_bytes, has_slots, is_signal);
    if (layout.allocation.total_bytes > opt.arena_budget_bytes) {
        throw std::invalid_argument(
            "P2P arena needs " + std::to_string(layout.allocation.total_bytes) +
            " bytes, exceeds --max-arena-bytes=" + std::to_string(opt.arena_budget_bytes));
    }
    opt.slot_stride_bytes = layout.slot_stride_bytes;
    opt.signal_offset_bytes = layout.signal_offset_bytes;
    opt.allocation = layout.allocation;
}

output::result_t make_p2p_result(const p2p_options_t& opt, const Runtime& rt)
{
    const auto& a = opt.attributes;
    const bool is_aggregate = a.submit_kind == p2p_submit_kind_t::AGGREGATE;
    const bool is_strided = a.layout_kind == p2p_layout_kind_t::STRIDED;
    const char* submit = is_aggregate ? "aggregate" : "plain";
    const char* source_memory = a.source_memory == p2p_memory_t::UB ? "UB" : "HBM";
    const char* destination_memory = a.destination_memory == p2p_memory_t::UB ? "UB" : "HBM";
    const char* api_variant = shmem_benchmark::rma_api_variant(a.backend);
    output::result_t result{"p2p",
                            rt.pe,
                            rt.n_pes,
                            backend_name(a.backend),
                            operation_name(a.operation),
                            opt.dtype_name,
                            opt.payload_bytes};
    auto& exec = result.execution;
    exec = {
        {"mode", submit},
        {"warmup_iterations", opt.warmup_rounds},
        {"correctness_epochs", opt.correctness_rounds},
        {"cores", a.cores},
        {"qp_per_peer", a.qp_per_peer},
        {"ub_size_bytes", opt.ub_capacity_bytes},
        {"api_variant", api_variant},
        {"validate", opt.is_validation_enabled ? "full" : "none"},
        {"source_memory", source_memory},
        {"destination_memory", destination_memory}};
    exec["requested_size_bytes"] = opt.requested_size_bytes;
    exec["size_scope"] = opt.per_qp_size ? "per_qp" : "total";
    if (!opt.qp_offsets.empty()) {
        Json::Array offsets(opt.qp_offsets.begin(), opt.qp_offsets.end());
        Json::Array ids(opt.qp_ids.begin(), opt.qp_ids.end());
        Json::Array workspaces;
        for (uint32_t core = 0; core < a.cores; ++core) {
            const uint32_t workspace =
                opt.multi_qp ?
                    p2p_qp_workspace_stride(opt.ub_capacity_bytes, opt.qp_offsets[core + 1] - opt.qp_offsets[core]) :
                    opt.ub_capacity_bytes;
            workspaces.emplace_back(workspace);
        }
        exec["qp_plan"] = Json::Object{
            {"core_qp_offsets", offsets},
            {"qp_ids", ids},
            {"channel", opt.multi_qp ? "multi_qp" : "gm"},
            {"workspace_bytes_per_qp_by_core", workspaces}};
    }
    constexpr const char* protocols[] = {"rma", "l2", "signal", "relay"};
    exec["schedule"] = Json::Object{
        {"logical_rounds", opt.logical_rounds},
        {"window_rounds", opt.window_rounds},
        {"tail_rounds", opt.logical_rounds % opt.window_rounds},
        {"slot_capacity", opt.slot_capacity},
        {"correctness_window", opt.correctness_window},
        {"slot_stride_bytes", opt.slot_stride_bytes},
        {"signal_offset_bytes", opt.signal_offset_bytes},
        {"arena_bytes", opt.allocation.total_bytes},
        {"completion_every_requested", opt.completion_every_requested},
        {"aggregate_depth", opt.aggregate_depth},
        {"measurement_mode", opt.measurement_mode},
        {"mode_source", opt.mode_source},
        {"layout_kind", is_strided ? "strided" : "contiguous"},
        {"submit_kind", submit},
        {"protocol", protocols[static_cast<uint32_t>(a.protocol)]},
        {"source_memory", source_memory},
        {"destination_memory", destination_memory}};
    if (is_contiguous_gm_rma(a)) {
        exec["core_offset_bytes"] = opt.core_offset_bytes;
    }
    if (!opt.is_correctness_test()) {
        const bool is_issuer = rt.pe == 0 || is_bidirectional(opt.attributes.operation);
        exec["completion_effective"] = "engine_complete";
        Json::Array apis;
        const char* completion_mechanism = nullptr;
        if (is_issuer) {
            const bool is_qp_api = std::strcmp(api_variant, "qp") == 0;
            switch (a.backend) {
                case Backend::MTE:
                    apis.emplace_back("AscendC::PipeBarrier<PIPE_ALL>");
                    completion_mechanism = "pipeline_barrier";
                    break;
                case Backend::SDMA:
                    apis.emplace_back("aclshmemx_sdma_qp_quiet");
                    completion_mechanism = "qp_quiet";
                    break;
                case Backend::UDMA:
                    apis.emplace_back(is_qp_api ? "aclshmemx_udma_qp_quiet" : "aclshmemx_udma_quiet");
                    completion_mechanism = is_qp_api ? "qp_quiet" : "engine_quiet";
                    break;
                case Backend::RDMA:
                    apis.emplace_back(is_qp_api ? "aclshmemx_roce_qp_quiet" : "aclshmemx_roce_quiet");
                    completion_mechanism = is_qp_api ? "qp_quiet" : "engine_quiet";
                    break;
            }
        }
        exec["completion_apis"] = apis;
        exec["completion_mechanism"] = completion_mechanism;
    }
    if (opt.attributes.backend == Backend::RDMA) {
        exec["rdma_backend"] = shmem_benchmark::compiled_rdma_backend();
    }
    if (opt.attributes.backend == Backend::UDMA) {
        const auto& options = opt.udma_options;
        exec["udma_wqe_pipe"] = options.wqe_pipe == UdmaPipe::S ? "s" : "mte3";
        exec["udma_order"] = options.order == UdmaOrder::RO ? "ro" : options.order == UdmaOrder::SO ? "so" : "no";
        exec["udma_fence"] = bool(options.fence);
    }
    if (opt.udma_shared_jetty.has_value()) {
        exec["udma_shared_jetty"] = *opt.udma_shared_jetty;
    }
    if (is_strided) {
        exec["layout"] = Json::Object{
            {"repeat", opt.layout.repeat},
            {"length", opt.layout.length},
            {"src_ld", opt.layout.src_ld},
            {"dst_ld", opt.layout.dst_ld}};
    }
    if (a.protocol == p2p_protocol_t::L2) {
        exec["enable_l2"] = opt.is_l2_enabled;
    }
    if (a.protocol != p2p_protocol_t::RMA) {
        exec["source_pe"] = opt.attributes.operation == Op::GET ? get_target_pe(opt) : 0;
        exec["destination_pe"] = opt.attributes.operation == Op::GET ? 0 : get_target_pe(opt);
    }
    if (a.protocol == p2p_protocol_t::RELAY) {
        exec["batch_payload_bytes"] = opt.payload_bytes * opt.window_rounds;
        const uint32_t actual = get_target_pe(opt);
        exec["actual_pe"] = actual;
        exec["relay_pe"] = opt.relay_pe;
        exec["route_slot"] = actual * rt.n_pes + opt.relay_pe;
        exec["role"] = rt.pe == 0                          ? "issuer" :
                       uint32_t(rt.pe) == opt.relay_pe     ? "relay" :
                       opt.attributes.operation == Op::GET ? "source" :
                                                             "target";
    }
    return result;
}

p2p_transfer_params_t make_transfer_params(const p2p_options_t& opt, const Runtime& rt)
{
    const auto region_fits = [](const uint8_t* ptr, uint64_t bytes, size_t alignment) {
        const auto address = reinterpret_cast<uintptr_t>(ptr);
        return address != 0 && address % alignment == 0 && bytes <= UINTPTR_MAX - address;
    };
    if (!rt.stream || !region_fits(rt.dst, rt.sizes.dst_bytes, opt.element_size_bytes) ||
        !region_fits(rt.src, rt.sizes.src_bytes, opt.element_size_bytes)) {
        shmem_benchmark::abort_runtime(rt, "P2P launch buffer address");
    }

    const auto& attrs = opt.attributes;
    const uint64_t offset_bytes = slot_offset_bytes(opt, 0);
    const bool is_fixed_endpoint = attrs.protocol == p2p_protocol_t::L2 || has_local_ub(attrs);
    p2p_transfer_params_t params{};
    params.src_addr = reinterpret_cast<uintptr_t>(rt.src + offset_bytes);
    params.dst_addr = reinterpret_cast<uintptr_t>(rt.dst + offset_bytes);
    params.payload_bytes = opt.payload_bytes;
    params.core_offset_bytes = opt.core_offset_bytes;
    params.slot_stride_bytes = is_fixed_endpoint ? 0 : opt.slot_stride_bytes;
    params.cores = attrs.cores;
    params.peer = attrs.protocol == p2p_protocol_t::RELAY ? get_target_pe(opt) : 1U - rt.pe;
    params.ub_capacity_bytes = opt.ub_capacity_bytes;
    params.is_bidirectional = is_bidirectional(attrs.operation);
    params.sync_id = P2P_SYNC_ID;
    params.qp_map_addr = opt.qp_map_addr;
    params.qp_per_peer = attrs.qp_per_peer;
    params.relay_pe = opt.relay_pe;
    params.is_l2_enabled = opt.is_l2_enabled;
    params.layout = opt.layout;
    if (attrs.protocol == p2p_protocol_t::SIGNAL) {
        auto* signals = rt.dst + opt.signal_offset_bytes;
        if (reinterpret_cast<uintptr_t>(signals) % alignof(uint64_t) != 0) {
            shmem_benchmark::abort_runtime(rt, "P2P signal address alignment");
        }
        params.signals_addr = reinterpret_cast<uintptr_t>(signals);
    }
    return params;
}

// Positive test values fit all supported dtypes, including signed int8.
// The pattern repeats every INT8_MAX epochs/elements.
template <typename T>
T source_value(int pe, uint64_t epoch, uint64_t element)
{
    return static_cast<T>(1 + (pe + epoch + element) % INT8_MAX);
}

template <class Visit>
void visit_payload(const p2p_options_t& opt, uint64_t element_bytes, Visit visit)
{
    const uint64_t elements = opt.payload_bytes / element_bytes;
    if (opt.attributes.layout_kind == p2p_layout_kind_t::STRIDED) {
        const auto& layout = opt.layout;
        for (uint64_t row = 0; row < layout.repeat; ++row) {
            for (uint32_t col = 0; col < layout.length; ++col) {
                visit(row * layout.src_ld + col, row * layout.dst_ld + col, row * layout.length + col, 0U);
            }
        }
    } else if (opt.multi_qp) {
        for (uint32_t core = 0; core < opt.attributes.cores; ++core) {
            for (uint32_t s = opt.qp_offsets[core]; s < opt.qp_offsets[core + 1]; ++s) {
                const auto slice = p2p_qp_physical_slice(
                    elements, opt.attributes.qp_per_peer, s, core, opt.core_offset_bytes / element_bytes);
                for (uint32_t i = 0; i < slice.payload.element_count; ++i) {
                    const uint64_t offset = slice.buffer_offset_elements + i;
                    visit(offset, offset, slice.payload.offset_elements + i, opt.qp_ids[s]);
                }
            }
        }
    } else {
        for (uint32_t core = 0; core < opt.attributes.cores; ++core) {
            const auto slice =
                p2p_contiguous_slice(elements, opt.attributes.cores, core, opt.core_offset_bytes / element_bytes);
            for (uint32_t i = 0; i < slice.payload.element_count; ++i) {
                const uint64_t offset = slice.buffer_offset_elements + i;
                visit(offset, offset, slice.payload.offset_elements + i, core);
            }
        }
    }
}

template <typename T>
void prepare_buffers(
    const p2p_options_t& opt, int pe, std::vector<T>& src, std::vector<T>& dst, uint32_t first_epoch,
    uint32_t active_slots, bool qp_pattern = false)
{
    std::fill(src.begin(), src.end(), static_cast<T>(CORE_SOURCE_GAP_VALUE));
    std::fill(dst.begin(), dst.end(), T{});
    for (uint32_t slot = 0; slot < active_slots; ++slot) {
        const uint64_t base = slot_offset_bytes(opt, slot) / sizeof(T);
        visit_payload(opt, sizeof(T), [&](uint64_t src_pos, uint64_t, uint64_t element, uint32_t qp) {
            src[base + src_pos] =
                qp_pattern ? static_cast<T>(qp + 1) : source_value<T>(pe, uint64_t(first_epoch) + slot, element);
        });
    }
}

uint64_t last_signal_epoch(const p2p_options_t& opt, uint32_t slot)
{
    // Measurement starts its first batch at physical slot zero after warmup.
    const uint64_t last = opt.logical_rounds - 1;
    return opt.warmup_rounds + last - (last - slot) % opt.window_rounds;
}

bool add_p2p_timing(
    const p2p_options_t& opt, const std::vector<int64_t>& durations, const char* soc_name, output::result_t& receipt)
{
    const uint32_t direction_count = is_bidirectional(opt.attributes.operation) ? 2 : 1;
    Json::Array directions;
    int64_t longest = 0;
    for (uint32_t id = 0; id < direction_count; ++id) {
        int64_t max_cycles = 0;
        Json::Array samples;
        for (uint32_t core = 0; core < opt.attributes.cores; ++core) {
            const size_t slot =
                (static_cast<size_t>(id) * opt.attributes.cores + core) * ACLSHMEM_BENCHMARK_DURATION_STRIDE;
            if (slot >= durations.size() || durations[slot] <= 0) {
                output::emit_failure(
                    "measurement", "p2p", receipt.rank, "runtime_error", {{"stage", "direction timer"}});
                return false;
            }
            max_cycles = std::max(max_cycles, durations[slot]);
            if (!opt.qp_offsets.empty()) {
                samples.emplace_back(Json::Object{{"core_id", core}, {"cycles", durations[slot]}});
            }
        }
        Json::Object direction{{"direction_id", id}, {"total_cycles", max_cycles}};
        if (!samples.empty()) {
            direction["core_samples"] = samples;
        }
        directions.emplace_back(direction);
        longest = std::max(longest, max_cycles);
    }
    receipt.timing = output::timing("max_core_duration", "active_direction_spans", soc_name, longest, directions);
    return true;
}

std::optional<uint32_t> data_slot_at(const p2p_options_t& opt, uint64_t offset)
{
    if (opt.slot_stride_bytes == 0) {
        return 0;
    }
    if (offset < GUARD_BYTES) {
        return std::nullopt;
    }
    return static_cast<uint32_t>((offset - GUARD_BYTES) / opt.slot_stride_bytes);
}

void report_epoch_mismatch(
    int rank, uint64_t first_epoch, uint32_t active_slots, std::optional<uint32_t> slot, const char* region,
    uint64_t offset_bytes, int expected, int actual, bool is_correctness_test)
{
    // Outer guards and unused physical slots are associated with the window epoch.
    const uint64_t epoch = slot && *slot < active_slots ? first_epoch + *slot : first_epoch;
    output::emit_failure(
        is_correctness_test ? "correctness" : "measurement", "p2p", rank, "fail_validation",
        {{"epoch", is_correctness_test ? Json(epoch) : Json(nullptr)},
         {"slot", slot ? Json(*slot) : Json(nullptr)},
         {"region", region},
         {"byte_offset", offset_bytes},
         {"expected", expected},
         {"actual", actual}});
}

template <typename T>
bool verify_destination(
    const p2p_options_t& opt, int my_pe, const std::vector<T>& received, std::vector<T>& expected, uint32_t first_epoch,
    uint32_t active_slots, bool is_receiver, bool is_correctness_test, bool qp_pattern = false)
{
    const bool is_signal = opt.attributes.protocol == p2p_protocol_t::SIGNAL;
    const auto operation = opt.attributes.operation;
    const int sender = is_bidirectional(operation) ? 1 - my_pe : is_put(operation) ? 0 : int(get_target_pe(opt));
    std::fill(expected.begin(), expected.end(), T{});
    for (uint32_t slot = 0; is_receiver && slot < active_slots; ++slot) {
        const uint64_t base = slot_offset_bytes(opt, slot) / sizeof(T);
        visit_payload(opt, sizeof(T), [&](uint64_t, uint64_t dst_pos, uint64_t element, uint32_t qp) {
            expected[base + dst_pos] =
                qp_pattern ? static_cast<T>(qp + 1) : source_value<T>(sender, uint64_t(first_epoch) + slot, element);
        });
        if (is_signal) {
            const uint64_t epoch = is_correctness_test ? uint64_t(first_epoch) + slot : last_signal_epoch(opt, slot);
            const uint64_t token = P2P_SIGNAL_BASE + epoch;
            std::memcpy(
                reinterpret_cast<uint8_t*>(expected.data()) + opt.signal_offset_bytes + slot * sizeof(token), &token,
                sizeof(token));
        }
        if (opt.attributes.destination_memory == p2p_memory_t::UB &&
            opt.attributes.layout_kind == p2p_layout_kind_t::STRIDED) {
            // Native UB GET permits row padding up to 32 B within the local output span.
            const auto& layout = opt.layout;
            const uint64_t padded = std::min<uint64_t>(
                layout.dst_ld,
                align_buffer_bytes(uint64_t(layout.length) * sizeof(T), ACLSHMEM_BENCHMARK_MTE_UB_DATABLOCK_BYTES) /
                    sizeof(T));
            for (uint32_t row = 0; row + 1 < layout.repeat; ++row) {
                const uint64_t pos = base + uint64_t(row) * layout.dst_ld;
                std::copy(
                    received.begin() + pos + layout.length, received.begin() + pos + padded,
                    expected.begin() + pos + layout.length);
            }
        }
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(received.data());
    const auto* golden = reinterpret_cast<const uint8_t*>(expected.data());
    const auto* end = golden + opt.allocation.sizes.dst_bytes;
    const auto diff = std::mismatch(golden, end, bytes);
    if (diff.first == end) {
        return true;
    }
    const uint64_t offset = diff.first - golden;
    std::optional<uint32_t> slot;
    const char* region;
    if (is_signal && offset >= opt.signal_offset_bytes) {
        const uint64_t token_index = (offset - opt.signal_offset_bytes) / sizeof(uint64_t);
        if (token_index < opt.slot_capacity) {
            slot = static_cast<uint32_t>(token_index);
            region = "signal";
        } else {
            region = "signal_guard";
        }
    } else {
        slot = data_slot_at(opt, offset);
        region = opt.slot_stride_bytes == 0 ? "destination" : "slot_or_guard";
    }
    report_epoch_mismatch(
        my_pe, first_epoch, active_slots, slot, region, offset, *diff.first, *diff.second, is_correctness_test);
    return false;
}

template <typename T>
void verify_source(
    const p2p_options_t& opt, const Runtime& rt, const std::vector<T>& src, std::vector<T>& scratch,
    uint32_t first_epoch, uint32_t active_slots)
{
    const auto bytes = opt.allocation.sizes.src_bytes;
    const auto dst_elements = scratch.size();
    scratch.resize(src.size());
    shmem_benchmark::require_worker_status(
        aclrtMemcpy(scratch.data(), bytes, rt.src, bytes, ACL_MEMCPY_DEVICE_TO_HOST), rt, "p2p", true,
        "P2P source readback", Json(first_epoch));
    const auto* expected = reinterpret_cast<const uint8_t*>(src.data());
    const auto* observed = reinterpret_cast<const uint8_t*>(scratch.data());
    const auto diff = std::mismatch(expected, expected + bytes, observed);
    if (diff.first != expected + bytes) {
        const uint64_t offset = diff.first - expected;
        report_epoch_mismatch(
            rt.pe, first_epoch, active_slots, data_slot_at(opt, offset), "source", offset, *diff.first, *diff.second,
            true);
        shmem_benchmark::abort_runtime(rt, "P2P source validation");
    }
    scratch.resize(dst_elements);
}

void emit_correctness_results(
    const p2p_options_t& opt, const Runtime& rt, uint32_t first_epoch, uint32_t rounds, bool is_receiver)
{
    auto receipt = make_p2p_result(opt, rt);
    receipt.validation = output::validation(
        is_receiver ? "pass" : "not_applicable", is_receiver ? 1 : 0, is_receiver ? opt.payload_bytes : 0);
    const bool should_check_signal = is_receiver && opt.attributes.protocol == p2p_protocol_t::SIGNAL;
    if (should_check_signal) {
        receipt.details["checked_signals"] = 1;
    }
    for (uint32_t slot = 0; slot < rounds; ++slot) {
        if (should_check_signal) {
            receipt.details["final_signal"] = P2P_SIGNAL_BASE + first_epoch + slot;
        }
        output::emit_correctness(receipt, first_epoch + slot);
    }
}

void emit_measurement_result(const p2p_options_t& opt, output::result_t& receipt, bool is_receiver)
{
    const bool should_validate_local_dst = opt.is_validation_enabled && is_receiver;
    const uint32_t checked = should_validate_local_dst ? opt.slot_capacity : 0;
    const char* status = should_validate_local_dst ? "pass" :
                         opt.is_validation_enabled ? "not_applicable" :
                                                     "not_requested";
    receipt.validation = output::validation(status, checked, checked * opt.payload_bytes);
    if (should_validate_local_dst && opt.attributes.protocol == p2p_protocol_t::SIGNAL) {
        receipt.details["checked_signals"] = checked;
        receipt.details["final_signal"] = P2P_SIGNAL_BASE + opt.warmup_rounds + opt.logical_rounds - 1;
    }
    output::emit_measurement(receipt);
}

template <typename T>
void run_correctness(const p2p_options_t& opt, Runtime& rt)
{
    using namespace shmem_benchmark;
    const auto& attrs = opt.attributes;
    const bool is_receiver = is_data_receiver(opt, rt.pe);
    const uint32_t capacity = opt.slot_capacity;
    std::vector<T> src(opt.allocation.sizes.src_bytes / sizeof(T));
    std::vector<T> dst(opt.allocation.sizes.dst_bytes / sizeof(T));
    std::vector<T> received(dst.size()), expected(dst.size());

    p2p_correctness_args_t args{rt.stream, rt.ffts_addr, make_transfer_params(opt, rt), {}, 0};
    for (uint64_t first_epoch = 0; first_epoch < opt.logical_rounds;) {
        const uint32_t rounds = static_cast<uint32_t>(std::min<uint64_t>(capacity, opt.logical_rounds - first_epoch));
        args.schedule = p2p_split_rounds(rounds, opt.window_rounds);
        args.first_epoch = first_epoch;
        const uint32_t window_epoch = static_cast<uint32_t>(first_epoch);
        const Json epoch(first_epoch);

        const uint32_t passes = opt.multi_qp ? 2U : 1U;
        for (uint32_t pass = 0; pass < passes; ++pass) {
            const bool qp_pattern = pass == 1;
            prepare_buffers(opt, rt.pe, src, dst, window_epoch, rounds, qp_pattern);
            require_worker_status(upload_buffers(rt, src.data(), dst.data()), rt, "p2p", true, "P2P upload", epoch);
            require_worker_status(
                launch_p2p_correctness(args, attrs, opt.dtype, opt.udma_options), rt, "p2p", true,
                "P2P correctness launch", epoch);
            require_worker_status(
                finish_and_read(rt, received.data(), nullptr), rt, "p2p", true, "P2P readback", epoch);
            if (!verify_destination(
                    opt, rt.pe, received, expected, window_epoch, rounds, is_receiver, true, qp_pattern)) {
                abort_runtime(rt, "P2P destination validation");
            }
            verify_source(opt, rt, src, expected, window_epoch, rounds);
            require_worker_status(
                aclshmem_team_sync(ACLSHMEM_TEAM_WORLD), rt, "p2p", true, "P2P verification sync", epoch);
        }
        emit_correctness_results(opt, rt, window_epoch, rounds, is_receiver);
        first_epoch += rounds;
    }
}

template <typename T>
void run_measurement(const p2p_options_t& opt, Runtime& rt)
{
    using namespace shmem_benchmark;
    const auto& attrs = opt.attributes;
    const bool is_receiver = is_data_receiver(opt, rt.pe);
    const bool should_read_cycles = rt.pe == 0;

    std::vector<T> src(opt.allocation.sizes.src_bytes / sizeof(T));
    std::vector<T> dst(opt.allocation.sizes.dst_bytes / sizeof(T));
    std::vector<T> received(opt.is_validation_enabled ? dst.size() : 0);
    std::vector<T> expected(received.size());
    std::vector<int64_t> durations(should_read_cycles ? opt.allocation.sizes.duration_bytes / sizeof(int64_t) : 0);

    p2p_measurement_args_t args{rt.stream,
                                rt.ffts_addr,
                                make_transfer_params(opt, rt),
                                p2p_split_rounds(opt.logical_rounds, opt.window_rounds),
                                0,
                                opt.warmup_rounds};
    const auto duration_addr = reinterpret_cast<uintptr_t>(rt.duration_buffer);
    if (duration_addr == 0 || duration_addr % alignof(int64_t) != 0 ||
        rt.sizes.duration_bytes > UINTPTR_MAX - duration_addr) {
        abort_runtime(rt, "P2P duration buffer address");
    }
    args.durations_addr = duration_addr;

    prepare_buffers(opt, rt.pe, src, dst, 0, opt.slot_capacity);
    require_worker_status(upload_buffers(rt, src.data(), dst.data()), rt, "p2p", false, "P2P upload");
    require_worker_status(
        launch_p2p_measurement(args, attrs, opt.dtype, opt.udma_options), rt, "p2p", false, "P2P measurement launch");
    require_worker_status(
        finish_and_read(
            rt, opt.is_validation_enabled ? received.data() : nullptr, should_read_cycles ? durations.data() : nullptr),
        rt, "p2p", false, "P2P readback");
    if (opt.is_validation_enabled &&
        !verify_destination(opt, rt.pe, received, expected, 0, opt.slot_capacity, is_receiver, false)) {
        abort_runtime(rt, "P2P destination validation");
    }
    auto receipt = make_p2p_result(opt, rt);
    if (should_read_cycles && !add_p2p_timing(opt, durations, rt.soc_name, receipt)) {
        abort_runtime(rt, "P2P measurement");
    }
    if (opt.is_validation_enabled) {
        require_worker_status(aclshmem_team_sync(ACLSHMEM_TEAM_WORLD), rt, "p2p", false, "P2P verification sync");
    }
    emit_measurement_result(opt, receipt, is_receiver);
}

template <typename T>
int run_p2p_test(p2p_options_t& opt)
{
    using namespace shmem_benchmark;
    SessionOptions session{opt, opt.attributes.qp_per_peer};
    session.vector_width = opt.attributes.cores;
    session.is_qp_count_explicit = opt.per_qp_size;
    session.udma_shared_jetty = opt.udma_shared_jetty;
    Runtime rt{};
    const int ret = open_runtime(session, opt.allocation, rt);
    if (ret != 0) {
        return ret;
    }
    if (const char* error = validate_p2p_runtime(rt)) {
        abort_runtime(rt, error);
    }
    void* qp_map = nullptr;
    try {
        if (opt.multi_qp) {
            std::vector<uint32_t> table = opt.qp_offsets;
            table.insert(table.end(), opt.qp_ids.begin(), opt.qp_ids.end());
            const size_t bytes = table.size() * sizeof(uint32_t);
            require_worker_status(
                aclrtMalloc(&qp_map, bytes, ACL_MEM_MALLOC_HUGE_FIRST), rt, "p2p", opt.is_correctness_test(),
                "P2P QP map allocation");
            opt.qp_map_addr = reinterpret_cast<uintptr_t>(qp_map);
            if (opt.qp_map_addr == 0 || opt.qp_map_addr % alignof(uint32_t) != 0) {
                abort_runtime(rt, "P2P QP map alignment");
            }
            require_worker_status(
                aclrtMemcpy(qp_map, bytes, table.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), rt, "p2p",
                opt.is_correctness_test(), "P2P QP map upload");
        }
        if (opt.is_correctness_test()) {
            run_correctness<T>(opt, rt);
        } else {
            run_measurement<T>(opt, rt);
        }
    } catch (const std::bad_alloc&) {
        abort_runtime(rt, "P2P host allocation");
    }
    if (qp_map) {
        require_worker_status(aclrtFree(qp_map), rt, "p2p", opt.is_correctness_test(), "P2P QP map free");
    }
    return close_runtime(rt);
}

} // namespace

int run_p2p(const shmem_benchmark::CommonOptions& common, shmem_benchmark::Arguments& args)
{
    p2p_options_t opt{};
    read_p2p_arguments(common, args, opt);
    prepare_p2p_layout(opt);
    const int status =
        dispatch_benchmark_dtype(opt.dtype, [&](auto element) { return run_p2p_test<decltype(element)>(opt); });
    if (status != 0) {
        std::cerr << "[FAILED] shmem_benchmark failed in pe " << opt.pe_id << std::endl;
        return status;
    }
    std::cout << "[SUCCESS] shmem_benchmark done in pe " << opt.pe_id << std::endl;
    return 0;
}
