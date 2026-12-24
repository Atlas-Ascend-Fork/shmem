/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "shmem.h"
#include "utils.h"
#include "udma_multi_sge_kernel.h"
#if defined(ENABLE_ASCENDC_DUMP)
#include "debug.h"
#endif

int g_npus = 8;
const char* ipport;
int f_pe = 0;
int f_npu = 0;

aclshmemx_uniqueid_t default_flag_uid;

// Notify all ranks and exit without collective cleanup; some bootstrap implementations return.
[[noreturn]] static void abort_after_shmem_init()
{
    std::fflush(nullptr);
    aclshmem_global_exit(EXIT_FAILURE);
    std::_Exit(EXIT_FAILURE);
}

static bool is_valid_ipport(const char* text)
{
    if (text == nullptr) {
        return false;
    }
    const size_t length = std::strlen(text);
    if (length == 0 || length >= ACLSHMEM_MAX_IP_PORT_LEN) {
        return false;
    }
    constexpr const char kPrefix[] = "tcp://";
    constexpr size_t kPrefixLength = sizeof(kPrefix) - 1;
    if (std::strncmp(text, kPrefix, kPrefixLength) != 0) {
        return false;
    }
    const char* host_begin = text + kPrefixLength;
    const char* colon = std::strrchr(host_begin, ':');
    if (colon == nullptr || colon == host_begin) {
        return false;
    }
    for (const char* cursor = host_begin; cursor < colon; ++cursor) {
        const unsigned char ch = static_cast<unsigned char>(*cursor);
        if (!std::isalnum(ch) && ch != '-' && ch != '.') {
            return false;
        }
    }
    const char* port_text = colon + 1;
    if (*port_text == '\0') {
        return false;
    }
    for (const char* cursor = port_text; *cursor != '\0'; ++cursor) {
        if (*cursor < '0' || *cursor > '9') {
            return false;
        }
    }
    errno = 0;
    char* end = nullptr;
    const long port = std::strtol(port_text, &end, 10);
    return errno != ERANGE && end != nullptr && *end == '\0' && port >= 1025 && port <= 65535;
}

static uint8_t pattern_byte(uint32_t pe, uint32_t segment, uint32_t offset)
{
    return static_cast<uint8_t>((pe * 53U + segment * 19U + offset * 7U + 0x31U) & 0xFFU);
}

// Packed layout: concatenation of all segments in SGE order (the remote contiguous layout).
static std::vector<uint8_t> make_packed(uint32_t pe)
{
    std::vector<uint8_t> out(GATHER_BYTES);
    uint32_t offset = 0;
    for (uint32_t segment = 0; segment < SEGMENT_COUNT; ++segment) {
        for (uint32_t i = 0; i < SEGMENT_LENGTHS[segment]; ++i) {
            out[offset + i] = pattern_byte(pe, segment, offset + i);
        }
        offset += SEGMENT_LENGTHS[segment];
    }
    return out;
}

// Scattered layout: each segment starts at segment * SEGMENT_STRIDE; gaps keep the guard byte.
static std::vector<uint8_t> make_scattered(uint32_t pe)
{
    std::vector<uint8_t> out(SCATTER_SPAN, GUARD_BYTE);
    uint32_t offset = 0;
    for (uint32_t segment = 0; segment < SEGMENT_COUNT; ++segment) {
        for (uint32_t i = 0; i < SEGMENT_LENGTHS[segment]; ++i) {
            out[segment * SEGMENT_STRIDE + i] = pattern_byte(pe, segment, offset + i);
        }
        offset += SEGMENT_LENGTHS[segment];
    }
    return out;
}

static bool match_bytes(
    const uint8_t* actual, const std::vector<uint8_t>& expected, const char* what, uint32_t pe, uint32_t pe_id)
{
    for (size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != expected[i]) {
            ERROR_LOG(
                "pe%d: %s mismatch from pe%d, offset=%zu, actual=%u (expect %u)", pe_id, what, pe, i,
                static_cast<uint32_t>(actual[i]), static_cast<uint32_t>(expected[i]));
            return false;
        }
    }
    return true;
}

static bool copy_h2d(void* dst, const void* src, size_t bytes, uint32_t pe_id, const char* what)
{
    int status = aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (status != ACL_SUCCESS) {
        ERROR_LOG("pe%d: H2D copy of %s failed, ret=%d", pe_id, what, status);
        return false;
    }
    return true;
}

static bool copy_d2h(void* dst, const void* src, size_t bytes, uint32_t pe_id, const char* what)
{
    int status = aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (status != ACL_SUCCESS) {
        ERROR_LOG("pe%d: D2H copy of %s failed, ret=%d", pe_id, what, status);
        return false;
    }
    return true;
}

static bool check_results(
    const std::vector<uint8_t>& put_dst, const std::vector<uint8_t>& scatter_dst,
    const std::vector<uint8_t>& signal_dst, const std::vector<uint64_t>& signals, uint32_t pe_id, uint32_t pe_size)
{
    bool ok = true;

    // The self slot is never written (UDMA does not support self-send): it must keep the guard bytes.
    ok = match_bytes(
             scatter_dst.data() + static_cast<size_t>(pe_id) * SCATTER_SPAN,
             std::vector<uint8_t>(SCATTER_SPAN, GUARD_BYTE), "untouched local scatter slot", pe_id, pe_id) &&
         ok;

    for (uint32_t source = 0; source < pe_size; ++source) {
        if (source == pe_id) {
            continue;
        }
        const auto packed = make_packed(source);
        const auto scattered = make_scattered(source);
        ok = match_bytes(
                 put_dst.data() + static_cast<size_t>(source) * GATHER_BYTES, packed, "put_nbi (multi-SGE) data",
                 source, pe_id) &&
             ok;
        ok = match_bytes(
                 signal_dst.data() + static_cast<size_t>(source) * GATHER_BYTES, packed,
                 "put_signal_nbi (multi-SGE) data", source, pe_id) &&
             ok;
        ok = match_bytes(
                 scatter_dst.data() + static_cast<size_t>(source) * SCATTER_SPAN, scattered, "get_nbi (multi-SGE) data",
                 source, pe_id) &&
             ok;
        if (signals[source] != SIGNAL_VALUE) {
            ERROR_LOG(
                "pe%d: signal mismatch from pe%d, actual=%llu (expect %llu)", pe_id, source,
                static_cast<unsigned long long>(signals[source]), static_cast<unsigned long long>(SIGNAL_VALUE));
            ok = false;
        }
    }
    return ok;
}

int test_aclshmem_udma_multi_sge(int pe_id, int n_pes, uint64_t local_mem_size)
{
    const uint32_t rank = static_cast<uint32_t>(pe_id);
    const uint32_t pe_size = static_cast<uint32_t>(n_pes);
    const int32_t device_id = pe_id - f_pe + f_npu;
    const size_t gather_total = static_cast<size_t>(pe_size) * GATHER_BYTES;
    const size_t scatter_total = static_cast<size_t>(pe_size) * SCATTER_SPAN;
    const size_t signal_total = static_cast<size_t>(pe_size) * sizeof(uint64_t);
    const size_t desc_src_bytes = SEGMENT_COUNT * sizeof(aclshmemx_sge_t);
    const size_t desc_get_bytes = static_cast<size_t>(pe_size) * SEGMENT_COUNT * sizeof(aclshmemx_sge_t);

    int status = 0;
    aclrtStream stream = nullptr;
    uint8_t* src_segments = nullptr;
    uint8_t* put_dst = nullptr;
    uint8_t* get_src = nullptr;
    uint8_t* scatter_dst = nullptr;
    uint8_t* signal_dst = nullptr;
    uint8_t* signals = nullptr;
    uint8_t* desc_src = nullptr;
    uint8_t* desc_get = nullptr;
    uint8_t* dump = nullptr;
    bool acl_inited = false;
    bool device_set = false;
    bool stream_created = false;
    bool shmem_inited = false;

#if !defined(ACLSHMEM_RELAY_SUPPORT)
    // Direct UDMA requires QP0 to every peer; an explicit bitmap makes missing routes fail together during init.
    std::vector<uint64_t> qp_bitmap(static_cast<size_t>(n_pes), 0);
    for (int peer = 0; peer < n_pes; ++peer) {
        if (peer != pe_id) {
            qp_bitmap[peer] = 1ULL;
        }
    }
    aclshmem_udma_qp_config_t qp_config{};
    qp_config.peer_count = static_cast<uint32_t>(n_pes);
    qp_config.words_per_peer = 1;
    qp_config.qp_bitmap = qp_bitmap.data();
#endif

    auto check_init = [&](int ret, const char* what) {
        if (ret != 0) {
            ERROR_LOG("pe%d: %s failed, ret=%d", pe_id, what, ret);
            status = ret;
            return false;
        }
        return true;
    };
    auto check_post_init = [&](int ret, const char* what) {
        if (!check_init(ret, what)) {
            abort_after_shmem_init();
        }
    };
    auto record_cleanup = [&](int ret, const char* what) {
        if (ret != 0) {
            ERROR_LOG("pe%d: %s failed, ret=%d", pe_id, what, ret);
            if (status == 0) {
                status = ret;
            }
        }
    };

    do {
        if (!check_init(aclInit(nullptr), "aclInit")) {
            break;
        }
        acl_inited = true;

        if (!check_init(aclrtSetDevice(device_id), "aclrtSetDevice")) {
            break;
        }
        device_set = true;

        if (!check_init(aclrtCreateStream(&stream), "aclrtCreateStream")) {
            break;
        }
        stream_created = true;

        aclshmemx_init_attr_t attributes;
        if (!check_init(
                test_set_attr(pe_id, n_pes, local_mem_size, ipport, default_flag_uid, &attributes), "test_set_attr")) {
            break;
        }
        attributes.comm_args = nullptr;
#if !defined(ACLSHMEM_RELAY_SUPPORT)
        attributes.runtime_config.udma_qp_config = &qp_config;
#endif
        attributes.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
        if (!check_init(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes), "aclshmemx_init_attr")) {
            break;
        }
        shmem_inited = true;

        // All PEs allocate the same regions in the same order so every offset stays symmetric.
        src_segments = static_cast<uint8_t*>(aclshmem_malloc(SCATTER_SPAN));
        put_dst = static_cast<uint8_t*>(aclshmem_malloc(gather_total));
        get_src = static_cast<uint8_t*>(aclshmem_malloc(gather_total));
        scatter_dst = static_cast<uint8_t*>(aclshmem_malloc(scatter_total));
        signal_dst = static_cast<uint8_t*>(aclshmem_malloc(gather_total));
        signals = static_cast<uint8_t*>(aclshmem_malloc(signal_total));
        desc_src = static_cast<uint8_t*>(aclshmem_malloc(desc_src_bytes));
        desc_get = static_cast<uint8_t*>(aclshmem_malloc(desc_get_bytes));
        if (src_segments == nullptr || put_dst == nullptr || get_src == nullptr || scatter_dst == nullptr ||
            signal_dst == nullptr || signals == nullptr || desc_src == nullptr || desc_get == nullptr) {
            ERROR_LOG("pe%d: failed to allocate symmetric memory", pe_id);
            abort_after_shmem_init();
        }

        // Local scattered source shared by put_nbi and put_signal_nbi.
        std::vector<uint8_t> host_src = make_scattered(rank);
        // Contiguous get source owned by this rank; the kernel reads the peer's own slot.
        std::vector<uint8_t> host_get(gather_total, GUARD_BYTE);
        const auto own_packed = make_packed(rank);
        std::memcpy(host_get.data() + static_cast<size_t>(rank) * GATHER_BYTES, own_packed.data(), GATHER_BYTES);
        std::vector<uint8_t> host_put(gather_total, GUARD_BYTE);
        std::vector<uint8_t> host_scatter(scatter_total, GUARD_BYTE);
        std::vector<uint8_t> host_signal(gather_total, GUARD_BYTE);
        std::vector<uint64_t> host_signals(pe_size, 0);

        std::vector<aclshmemx_sge_t> host_desc_src(SEGMENT_COUNT);
        for (uint32_t segment = 0; segment < SEGMENT_COUNT; ++segment) {
            host_desc_src[segment].addr =
                reinterpret_cast<uint64_t>(src_segments) + static_cast<uint64_t>(segment) * SEGMENT_STRIDE;
            host_desc_src[segment].len = SEGMENT_LENGTHS[segment];
            host_desc_src[segment].reserved = 0;
        }
        // One scatter destination descriptor array per peer.
        std::vector<aclshmemx_sge_t> host_desc_get(static_cast<size_t>(pe_size) * SEGMENT_COUNT);
        for (uint32_t peer = 0; peer < pe_size; ++peer) {
            for (uint32_t segment = 0; segment < SEGMENT_COUNT; ++segment) {
                aclshmemx_sge_t& desc = host_desc_get[static_cast<size_t>(peer) * SEGMENT_COUNT + segment];
                desc.addr = reinterpret_cast<uint64_t>(scatter_dst) + static_cast<uint64_t>(peer) * SCATTER_SPAN +
                            static_cast<uint64_t>(segment) * SEGMENT_STRIDE;
                desc.len = SEGMENT_LENGTHS[segment];
                desc.reserved = 0;
            }
        }

        if (!copy_h2d(src_segments, host_src.data(), SCATTER_SPAN, rank, "source segments") ||
            !copy_h2d(put_dst, host_put.data(), gather_total, rank, "put destination") ||
            !copy_h2d(get_src, host_get.data(), gather_total, rank, "get source") ||
            !copy_h2d(scatter_dst, host_scatter.data(), scatter_total, rank, "scatter destination") ||
            !copy_h2d(signal_dst, host_signal.data(), gather_total, rank, "signal destination") ||
            !copy_h2d(signals, host_signals.data(), signal_total, rank, "signal words") ||
            !copy_h2d(desc_src, host_desc_src.data(), desc_src_bytes, rank, "source SGE descriptors") ||
            !copy_h2d(desc_get, host_desc_get.data(), desc_get_bytes, rank, "get SGE descriptors")) {
            abort_after_shmem_init();
        }

        // Wait for every PE to finish its H2D initialization before any peer write starts.
        check_post_init(aclshmem_barrier(ACLSHMEM_TEAM_WORLD), "aclshmem_barrier (H2D initialization)");

#if defined(ENABLE_ASCENDC_DUMP)
        int malloc_ret = aclrtMalloc(reinterpret_cast<void**>(&dump), DEBUG_DUMP_SIZE, ACL_MEM_MALLOC_HUGE_FIRST);
        if (malloc_ret != ACL_SUCCESS || dump == nullptr) {
            ERROR_LOG("pe%d: aclrtMalloc for dump failed, ret=%d", pe_id, malloc_ret);
            abort_after_shmem_init();
        }
#endif

        launch_udma_multi_sge(1, stream, put_dst, get_src, signal_dst, signals, desc_src, desc_get, dump);
        check_post_init(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

        // Wait for every PE's kernel to finish before reading back the symmetric buffers.
        check_post_init(aclshmem_barrier(ACLSHMEM_TEAM_WORLD), "aclshmem_barrier (peer writes)");

#if defined(ENABLE_ASCENDC_DUMP)
        Adx::AdumpPrintWorkSpace(dump, DEBUG_DUMP_SIZE, stream, "udma_multi_sge");
#endif

        if (!copy_d2h(host_put.data(), put_dst, gather_total, rank, "put result") ||
            !copy_d2h(host_scatter.data(), scatter_dst, scatter_total, rank, "scatter result") ||
            !copy_d2h(host_signal.data(), signal_dst, gather_total, rank, "signal result") ||
            !copy_d2h(host_signals.data(), signals, signal_total, rank, "signal words")) {
            abort_after_shmem_init();
        }

        if (!check_results(host_put, host_scatter, host_signal, host_signals, rank, pe_size)) {
            abort_after_shmem_init();
        }
        INFO_LOG("check transport result success, pe=%d", pe_id);
    } while (false);

    if (shmem_inited) {
        if (desc_get != nullptr) {
            aclshmem_free(desc_get);
        }
        if (desc_src != nullptr) {
            aclshmem_free(desc_src);
        }
        if (signals != nullptr) {
            aclshmem_free(signals);
        }
        if (signal_dst != nullptr) {
            aclshmem_free(signal_dst);
        }
        if (scatter_dst != nullptr) {
            aclshmem_free(scatter_dst);
        }
        if (get_src != nullptr) {
            aclshmem_free(get_src);
        }
        if (put_dst != nullptr) {
            aclshmem_free(put_dst);
        }
        if (src_segments != nullptr) {
            aclshmem_free(src_segments);
        }
        record_cleanup(aclshmem_finalize(), "aclshmem_finalize");
    }
#if defined(ENABLE_ASCENDC_DUMP)
    if (dump != nullptr) {
        record_cleanup(aclrtFree(dump), "aclrtFree(dump)");
    }
#endif
    if (stream_created) {
        record_cleanup(aclrtDestroyStream(stream), "aclrtDestroyStream");
    }
    if (device_set) {
        record_cleanup(aclrtResetDevice(device_id), "aclrtResetDevice");
    }
    if (acl_inited) {
        record_cleanup(aclFinalize(), "aclFinalize");
    }
    return status;
}

static bool parse_int_arg(const char* text, int& value)
{
    if (text == nullptr || text[0] == '\0') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    long parsed = std::strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || parsed < INT_MIN || parsed > INT_MAX) {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

int main(int argc, char* argv[])
{
    if (argc != 7) {
        ERROR_LOG("Usage: %s <n_pes> <pe_id> <ipport> <g_npus> <f_pe> <f_npu>", argv[0]);
        return 1;
    }

    int arg_idx = 1;
    int status = 0;
    int n_pes = 0;
    int pe_id = 0;
    if (!parse_int_arg(argv[arg_idx++], n_pes) || !parse_int_arg(argv[arg_idx++], pe_id)) {
        ERROR_LOG("Invalid numeric argument for n_pes or pe_id");
        return 1;
    }
    ipport = argv[arg_idx++];
    if (!is_valid_ipport(ipport)) {
        ERROR_LOG("Invalid ipport argument");
        return 1;
    }
    if (!parse_int_arg(argv[arg_idx++], g_npus) || !parse_int_arg(argv[arg_idx++], f_pe) ||
        !parse_int_arg(argv[arg_idx++], f_npu)) {
        ERROR_LOG("Invalid numeric argument for g_npus, f_pe or f_npu");
        return 1;
    }
    if (n_pes < 2 || n_pes > ACLSHMEM_MAX_PES || pe_id < 0 || pe_id >= n_pes || g_npus <= 0 || f_pe < 0 ||
        pe_id < f_pe || pe_id - f_pe >= g_npus || static_cast<long long>(f_pe) + g_npus > n_pes || f_npu < 0 ||
        static_cast<long long>(f_npu) + g_npus > INT_MAX) {
        ERROR_LOG(
            "Invalid argument range: require 2 <= n_pes <= %d, 0 <= pe_id < n_pes, f_pe >= 0, g_npus > 0, "
            "f_pe + g_npus <= n_pes, f_pe <= pe_id < f_pe + g_npus, f_npu >= 0",
            ACLSHMEM_MAX_PES);
        ERROR_LOG("Usage: %s <n_pes> <pe_id> <ipport> <g_npus> <f_pe> <f_npu>", argv[0]);
        return 1;
    }
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    status = test_aclshmem_udma_multi_sge(pe_id, n_pes, local_mem_size);
    if (status != 0) {
        ERROR_LOG("[FAILED] demo run failed in pe %d, status=%d", pe_id, status);
    } else {
        INFO_LOG("[SUCCESS] demo run success in pe %d", pe_id);
    }
    return status;
}
