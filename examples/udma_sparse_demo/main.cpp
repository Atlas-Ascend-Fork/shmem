/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <arpa/inet.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "acl/acl.h"
#include "shmem.h"
#include "udma_sparse_demo_def.h"

namespace {
constexpr uint32_t BYTES_PER_QP = 4096;
constexpr uint8_t UNTOUCHED = 0xA5;
constexpr size_t HEAP_ALIGNMENT = 2UL * 1024 * 1024;
// Keep spare symmetric heap space even when a small PE count needs little payload storage.
constexpr size_t MIN_HEAP_BYTES = 64UL * 1024 * 1024;

struct Options {
    std::vector<int> devices;
    std::string address;
    int total_pes{0};
    int first_pe{0};
    uint32_t qp_count{4};
    std::string plan{"sparse"};
    uint32_t iterations{2};
    std::string config_mode{"instance-instance"};
    std::string layers{"DEFAULT"};
};

void Require(bool ok, const std::string& message)
{
    if (!ok) {
        throw std::runtime_error(message);
    }
}

void Check(int status, const char* operation)
{
    Require(status == 0, std::string(operation) + " failed, status: " + std::to_string(status));
}

// Symmetric per-pair masks: ranks may have different rows, but A[B] must equal B[A].
uint64_t QpMask(int self, int peer, const Options& options)
{
    if (self == peer) {
        return 0;
    }
    if (options.plan == "dense" || options.plan == "full" || options.plan == "mixed") {
        return (uint64_t{1} << options.qp_count) - 1;
    }
    if (options.plan == "qp0") {
        return 1;
    }
    switch ((self + peer) % 3) {
        case 0:
            return 1;
        case 1:
            return 1 | (uint64_t{1} << (options.qp_count / 2));
        default:
            return 3 | (uint64_t{1} << (options.qp_count - 1));
    }
}

size_t RowBytes(const Options& options) { return static_cast<size_t>(options.qp_count) * BYTES_PER_QP; }

uint8_t Pattern(int source, int destination, size_t index, uint32_t iteration)
{
    constexpr int SOURCE_PE_WEIGHT = 41;
    constexpr int DESTINATION_PE_WEIGHT = 17;
    constexpr int QP_WEIGHT = 29;
    constexpr int BYTE_INDEX_MODULUS = 97;
    constexpr int ITERATION_WEIGHT = 13;

    // ValidateData recomputes each expected byte from the source and destination PEs,
    // the logical QP, the byte index within the peer row, and the iteration.
    return static_cast<uint8_t>(
        (source + 1) * SOURCE_PE_WEIGHT + (destination + 1) * DESTINATION_PE_WEIGHT +
        (index / BYTES_PER_QP) * QP_WEIGHT + index % BYTE_INDEX_MODULUS + iteration * ITERATION_WEIGHT);
}

struct Resources {
    int device;
    bool acl{false};
    bool device_set{false};
    bool shmem{false};
    aclrtStream stream{nullptr};
    uint8_t* symmetric{nullptr};
    uint8_t* local{nullptr};
    uint64_t* signals{nullptr};

    int Close(int status)
    {
        const auto record = [&status](int result, const char* operation) {
            if (result != 0) {
                std::cerr << operation << " failed during cleanup, status: " << result << std::endl;
                status = 1;
            }
        };
        if (local != nullptr) {
            record(aclrtFree(local), "aclrtFree");
        }
        // aclshmem_free reports failures through library logs and returns no status.
        if (signals != nullptr) {
            std::clog << "[CLEANUP] device=" << device << " releasing SHMEM signal buffer" << std::endl;
            aclshmem_free(signals);
            signals = nullptr;
        }
        if (symmetric != nullptr) {
            std::clog << "[CLEANUP] device=" << device << " releasing SHMEM data buffer" << std::endl;
            aclshmem_free(symmetric);
            symmetric = nullptr;
        }
        if (shmem) {
            record(aclshmem_finalize(), "aclshmem_finalize");
        }
        if (stream != nullptr) {
            record(aclrtDestroyStream(stream), "aclrtDestroyStream");
        }
        if (device_set) {
            record(aclrtResetDevice(device), "aclrtResetDevice");
        }
        if (acl) {
            record(aclFinalize(), "aclFinalize");
        }
        return status;
    }
};

void ValidateData(
    const std::vector<uint8_t>& actual, int pe, const Options& options, const char* operation, uint32_t iteration)
{
    const size_t row_bytes = RowBytes(options);
    for (int peer = 0; peer < options.total_pes; ++peer) {
        const uint64_t mask = QpMask(pe, peer, options);
        for (size_t i = 0; i < row_bytes; ++i) {
            const uint32_t q = i / BYTES_PER_QP;
            const uint8_t expected = (mask & (uint64_t{1} << q)) ? Pattern(peer, pe, i, iteration) : UNTOUCHED;
            const size_t offset = peer * row_bytes + i;
            if (actual[offset] != expected) {
                throw std::runtime_error(
                    std::string(operation) + " mismatch: peer=" + std::to_string(peer) + ", q=" + std::to_string(q) +
                    ", offset=" + std::to_string(offset) + ", actual=" + std::to_string(actual[offset]) +
                    ", expected=" + std::to_string(expected));
            }
        }
    }
    std::cout << "[PASS] op=" << operation << " pe=" << pe << " iteration=" << (iteration + 1)
              << ": all peer data correct; self and unselected slices unchanged" << std::endl;
}

void ValidateSignals(const std::vector<uint64_t>& signals, int pe, const Options& options, uint32_t iteration)
{
    for (int peer = 0; peer < options.total_pes; ++peer) {
        const uint64_t mask = QpMask(pe, peer, options);
        for (uint32_t q = 0; q < options.qp_count; ++q) {
            const uint64_t expected = (mask & (uint64_t{1} << q)) ? SignalValue(peer, q, iteration) : 0;
            if (signals[peer * options.qp_count + q] != expected) {
                throw std::runtime_error("signal mismatch: peer=" + std::to_string(peer) + ", q=" + std::to_string(q));
            }
        }
    }
    std::cout << "[PASS] op=put_signal pe=" << pe << " iteration=" << (iteration + 1)
              << " signals: selected values correct; self and hole values remain zero" << std::endl;
}

std::vector<uint32_t> RequestedLayers(const Options& options)
{
    std::vector<uint32_t> layers(options.qp_count, ACLSHMEM_NET_LAYER_DEFAULT);
    if (options.layers == "MESH" || options.layers == "CLOS") {
        std::fill(layers.begin(), layers.end(), options.layers == "MESH" ? ACLSHMEM_NET_LAYER_0 : ACLSHMEM_NET_LAYER_1);
    } else if (options.layers == "BOTH") {
        for (uint32_t q = 0; q < options.qp_count; ++q) {
            layers[q] = q % 2 == 0 ? ACLSHMEM_NET_LAYER_0 : ACLSHMEM_NET_LAYER_1;
        }
    }
    return layers;
}

void QueryQps(int pe, const Options& options, const std::vector<uint32_t>& requested)
{
    uint32_t effective_q = 0;
    Check(aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &effective_q), "aclshmemx_get_qp_num");
    Require(effective_q == options.qp_count, "unexpected effective UDMA QP count");
    for (int peer = 0; peer < options.total_pes; ++peer) {
        if (peer == pe) {
            continue;
        }
        const uint64_t mask = QpMask(pe, peer, options);
        // Include q == qp_count to verify that aclshmemx_get_qp_net_layer rejects an out-of-range QP.
        for (uint32_t q = 0; q <= options.qp_count; ++q) {
            aclshmemx_net_layer_t layer = ACLSHMEM_NET_LAYER_DEFAULT;
            const int status = aclshmemx_get_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, peer, q, &layer);
            if (mask & (uint64_t{1} << q)) {
                Check(status, "aclshmemx_get_qp_net_layer(selected QP)");
                if (requested[q] != ACLSHMEM_NET_LAYER_DEFAULT) {
                    Require(
                        static_cast<uint32_t>(layer) == requested[q],
                        "explicit layer mismatch on peer=" + std::to_string(peer) + ", q=" + std::to_string(q));
                }
                std::cout << "PE" << pe << " peer=" << peer << " q=" << q << " layer=" << static_cast<uint32_t>(layer)
                          << std::endl;
            } else {
                Require(
                    status == ACLSHMEM_INVALID_VALUE && layer == ACLSHMEM_NET_LAYER_DEFAULT,
                    "unselected/out-of-range QP query must fail without changing the output");
            }
        }
        std::cout << "[PASS] pe=" << pe << " peer=" << peer << " bitmap=0x" << std::hex << mask << std::dec
                  << " selected/hole/out-of-range QP queries" << std::endl;
    }
}

void RunTransfers(int pe, const Options& options, Resources& resources)
{
    const int count = options.total_pes;
    const size_t row_bytes = RowBytes(options);
    const size_t data_bytes = count * row_bytes;
    const size_t signal_count = static_cast<size_t>(count) * options.qp_count;
    const size_t signal_bytes = signal_count * sizeof(uint64_t);
    resources.symmetric = static_cast<uint8_t*>(aclshmem_malloc(data_bytes));
    Require(resources.symmetric != nullptr, "aclshmem_malloc(data) failed");
    resources.signals = static_cast<uint64_t*>(aclshmem_malloc(signal_bytes));
    Require(resources.signals != nullptr, "aclshmem_malloc(signals) failed");
    Check(
        aclrtMalloc(reinterpret_cast<void**>(&resources.local), data_bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
    std::vector<uint8_t> source(data_bytes), actual(data_bytes);
    std::vector<uint64_t> signals(signal_count);
    for (uint32_t iteration = 0; iteration < options.iterations; ++iteration) {
        // Row p contains the payload intended for receiver p. PUT receivers use a row per sender.
        for (int peer = 0; peer < count; ++peer) {
            for (size_t i = 0; i < row_bytes; ++i) {
                source[peer * row_bytes + i] = Pattern(pe, peer, i, iteration);
            }
        }
        for (int32_t operation : {DEMO_PUT, DEMO_GET, DEMO_PUT_SIGNAL}) {
            const bool get = operation == DEMO_GET;
            const char* name = get ? "get" : (operation == DEMO_PUT ? "put" : "put_signal");
            Check(
                aclrtMemcpy(
                    get ? resources.symmetric : resources.local, data_bytes, source.data(), data_bytes,
                    ACL_MEMCPY_HOST_TO_DEVICE),
                "aclrtMemcpy(source)");
            Check(
                aclrtMemset(get ? resources.local : resources.symmetric, data_bytes, UNTOUCHED, data_bytes),
                "aclrtMemset(target)");
            Check(aclrtMemset(resources.signals, signal_bytes, 0, signal_bytes), "aclrtMemset(signals)");
            Check(aclshmem_barrier(ACLSHMEM_TEAM_WORLD), "aclshmem_barrier before transfer");
            for (int peer = 0; peer < count; ++peer) {
                if (peer == pe) {
                    continue;
                }
                launch_udma_sparse_demo(
                    options.qp_count, resources.stream, resources.symmetric, resources.local, resources.signals,
                    BYTES_PER_QP, QpMask(pe, peer, options), pe, peer, operation, iteration);
                Check(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream");
            }
            Check(aclshmem_barrier(ACLSHMEM_TEAM_WORLD), "aclshmem_barrier after transfer");
            Check(
                aclrtMemcpy(
                    actual.data(), data_bytes, get ? resources.local : resources.symmetric, data_bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST),
                "aclrtMemcpy(result)");
            ValidateData(actual, pe, options, name, iteration);
            if (operation == DEMO_PUT_SIGNAL) {
                Check(
                    aclrtMemcpy(
                        signals.data(), signal_bytes, resources.signals, signal_bytes, ACL_MEMCPY_DEVICE_TO_HOST),
                    "aclrtMemcpy(signals)");
                ValidateSignals(signals, pe, options, iteration);
            }
            // No PE may overwrite a GET source or start the next phase before all validators finish.
            Check(aclshmem_barrier(ACLSHMEM_TEAM_WORLD), "aclshmem_barrier after validation");
        }
    }
}

int RunPe(int pe, const Options& options)
{
    Resources resources{options.devices[pe - options.first_pe]};
    int result = 0;
    try {
        Check(aclInit(nullptr), "aclInit");
        resources.acl = true;
        Check(aclrtSetDevice(resources.device), "aclrtSetDevice");
        resources.device_set = true;
        Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream");
        Check(aclshmemx_set_conf_store_tls(false, nullptr, 0), "aclshmemx_set_conf_store_tls");
        const auto layers = RequestedLayers(options);
        const bool process_qp_count =
            options.config_mode == "process-process" || options.config_mode == "process-instance";
        const bool process_net_layer =
            options.config_mode == "process-process" || options.config_mode == "instance-process";
        if (process_qp_count || process_net_layer) {
            const uint32_t preset = process_qp_count ? options.qp_count : options.qp_count + 1;
            Check(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, preset), "aclshmemx_set_qp_num");
        }
        if (process_net_layer) {
            for (uint32_t q = 0; q < options.qp_count; ++q) {
                const auto layer = layers[q];
                if (layer != ACLSHMEM_NET_LAYER_DEFAULT) {
                    Check(
                        aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, q, static_cast<aclshmemx_net_layer_t>(layer)),
                        "aclshmemx_set_qp_net_layer");
                }
            }
        }
        const int count = options.total_pes;
        std::vector<uint64_t> bitmap(count);
        for (int peer = 0; peer < count; ++peer) {
            bitmap[peer] = QpMask(pe, peer, options);
        }
        aclshmem_udma_qp_config_t config{};
        const bool explicit_bitmap = options.plan != "dense" && (options.plan != "mixed" || pe % 2 != 0);
        if (explicit_bitmap) {
            config.peer_count = count;
            config.words_per_peer = 1;
            config.qp_bitmap = bitmap.data();
        }
        if (!process_net_layer && (process_qp_count || options.layers != "DEFAULT")) {
            config.qp_net_layer = layers.data();
        }
        aclshmemx_init_attr_t attr{};
        attr.my_pe = pe;
        attr.n_pes = count;
        const size_t buffer_bytes = count * (RowBytes(options) + options.qp_count * sizeof(uint64_t));
        attr.local_mem_size = std::max(
            MIN_HEAP_BYTES, ((buffer_bytes + HEAP_ALIGNMENT - 1) / HEAP_ALIGNMENT) * HEAP_ALIGNMENT + HEAP_ALIGNMENT);
        std::snprintf(attr.ip_port, sizeof(attr.ip_port), "%s", options.address.c_str());
        attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
        attr.runtime_config.udma_qp_num = process_qp_count ? 0 : options.qp_count;
        attr.runtime_config.udma_qp_config = explicit_bitmap || config.qp_net_layer != nullptr ? &config : nullptr;
        Check(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), "aclshmemx_init_attr");
        resources.shmem = true;
        QueryQps(pe, options, layers);
        RunTransfers(pe, options, resources);
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] pe=" << pe << " device=" << resources.device << ": " << error.what() << std::endl;
        result = 1;
        if (resources.shmem) {
            // The default Config Store backend attempts to publish the exit status and returns.
            // The void API does not report broadcast success. Close below still runs local cleanup.
            aclshmem_global_exit(result);
        }
    }
    return resources.Close(result);
}

bool ParseNumber(const std::string& text, int& value)
{
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(text.c_str(), &end, 10);
    if (errno != 0 || *end != '\0' || parsed > INT_MAX) {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

Options ParseOptions(int argc, char** argv)
{
    Require(
        (argc >= 3 && argc <= 8) || argc == 10,
        "Usage: udma_sparse_demo DEVICE_IDS ADDRESS [Q=4|8] [PLAN=sparse|qp0|dense|full|mixed] "
        "[ITERATIONS=2] [CONFIG=process-process|process-instance|instance-process|instance-instance] "
        "[LAYERS=DEFAULT|MESH|CLOS|BOTH] "
        "[TOTAL_PES FIRST_PE]");
    Options options;
    const std::string device_list = argv[1];
    size_t first = 0;
    while (true) {
        const size_t comma = device_list.find(',', first);
        int device = 0;
        Require(
            ParseNumber(device_list.substr(first, comma == std::string::npos ? comma : comma - first), device),
            "device IDs must be nonnegative integers");
        Require(
            std::find(options.devices.begin(), options.devices.end(), device) == options.devices.end(),
            "device IDs must be unique");
        options.devices.push_back(device);
        if (comma == std::string::npos) {
            break;
        }
        first = comma + 1;
    }
    Require(options.devices.size() <= ACLSHMEM_MAX_PES, "local device count exceeds ACLSHMEM_MAX_PES");
    const int local_pes = static_cast<int>(options.devices.size());
    options.total_pes = local_pes;
    if (argc == 10) {
        Require(
            ParseNumber(argv[8], options.total_pes) && ParseNumber(argv[9], options.first_pe),
            "TOTAL_PES and FIRST_PE must be nonnegative integers");
    }
    Require(
        options.total_pes >= 2 && options.total_pes <= ACLSHMEM_MAX_PES &&
            options.first_pe <= options.total_pes - local_pes,
        "invalid global PE count or local PE range");
    options.address = argv[2];
    const std::string prefix = "tcp://";
    const size_t separator = options.address.rfind(':');
    int port = 0;
    in_addr bootstrap_address{};
    Require(
        options.address.rfind(prefix, 0) == 0 && separator > prefix.size() &&
            inet_pton(
                AF_INET, options.address.substr(prefix.size(), separator - prefix.size()).c_str(),
                &bootstrap_address) == 1 &&
            ParseNumber(options.address.substr(separator + 1), port) && port > 0 && port <= 65535 &&
            options.address.size() < ACLSHMEM_MAX_IP_PORT_LEN,
        "require tcp://IPv4:PORT, port in [1,65535]");
    if (local_pes < options.total_pes) {
        Require(
            (ntohl(bootstrap_address.s_addr) >> 24) != 127 && bootstrap_address.s_addr != 0,
            "multi-host runs require a reachable bootstrap IPv4 address");
    }
    int number = 0;
    if (argc > 3) {
        Require(ParseNumber(argv[3], number) && (number == 4 || number == 8), "Q must be 4 or 8");
        options.qp_count = number;
    }
    if (argc > 4) {
        options.plan = argv[4];
    }
    Require(
        options.plan == "sparse" || options.plan == "qp0" || options.plan == "dense" || options.plan == "full" ||
            options.plan == "mixed",
        "plan must be sparse, qp0, dense, full or mixed");
    if (argc > 5) {
        Require(ParseNumber(argv[5], number) && number >= 1 && number <= 100, "iterations must be in [1,100]");
        options.iterations = number;
    }
    if (argc > 6) {
        options.config_mode = argv[6];
    }
    if (argc > 7) {
        options.layers = argv[7];
        std::transform(options.layers.begin(), options.layers.end(), options.layers.begin(), [](unsigned char ch) {
            return static_cast<char>(std::toupper(ch));
        });
    }
    Require(
        options.config_mode == "process-process" || options.config_mode == "process-instance" ||
            options.config_mode == "instance-process" || options.config_mode == "instance-instance",
        "invalid config mode");
    Require(
        options.layers == "DEFAULT" || options.layers == "MESH" || options.layers == "CLOS" || options.layers == "BOTH",
        "invalid layer plan");
    return options;
}
} // namespace

int main(int argc, char** argv)
{
    Options options;
    try {
        options = ParseOptions(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 2;
    }
    const int count = static_cast<int>(options.devices.size());
    std::cout << "Starting " << count << " of " << options.total_pes << " PEs, first PE=" << options.first_pe
              << ", devices=" << argv[1] << ", Q=" << options.qp_count << ", plan=" << options.plan
              << ", iterations=" << options.iterations << ", config=" << options.config_mode
              << ", layers=" << options.layers << ", " << options.address << std::endl;
    // Fork before loading ACL: each PE initializes its own runtime and binds its own device.
    std::vector<pid_t> children(count, -1);
    int remaining = 0;
    int result = 0;
    for (int local_pe = 0; local_pe < count; ++local_pe) {
        const pid_t pid = fork();
        if (pid == 0) {
            const int status = RunPe(options.first_pe + local_pe, options);
            _exit(status == 0 ? 0 : 1);
        }
        if (pid < 0) {
            std::cerr << "fork failed, errno: " << errno << std::endl;
            result = 1;
            break;
        }
        children[local_pe] = pid;
        ++remaining;
    }
    while (remaining > 0 && result == 0) {
        int status = 0;
        const pid_t finished = waitpid(-1, &status, 0);
        if (finished < 0 && errno == EINTR) {
            continue;
        }
        if (finished < 0) {
            result = 1;
            break;
        }
        --remaining;
        for (auto& pid : children) {
            if (pid == finished) {
                pid = -1;
            }
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            result = 1;
        }
    }
    // A failure on one PE must not leave other children waiting in a collective indefinitely.
    for (pid_t pid : children) {
        if (pid > 0) {
            (void)kill(pid, SIGTERM);
            while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
            }
        }
    }
    if (result == 0) {
        std::cout << "[PASS] sparse UDMA demo: all " << count << " local PEs passed all checks" << std::endl;
    }
    return result;
}
