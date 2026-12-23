/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "runtime.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include "host_device/shmem_common_types.h"
#include "shmem.h"
#include "utils.h"

namespace shmem_benchmark {
namespace {

int copy_region(void* dst, const void* src, uint64_t bytes, aclrtMemcpyKind kind)
{
    if (bytes == 0) {
        return ACL_SUCCESS;
    }
    if (!dst || !src) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return aclrtMemcpy(dst, bytes, src, bytes, kind);
}

data_op_engine_type_t backend_to_engine(aclshmem_benchmark_backend_t backend)
{
    switch (backend) {
        case aclshmem_benchmark_backend_t::SDMA:
            return ACLSHMEM_DATA_OP_SDMA;
        case aclshmem_benchmark_backend_t::UDMA:
            return ACLSHMEM_DATA_OP_UDMA;
        case aclshmem_benchmark_backend_t::RDMA:
            return ACLSHMEM_DATA_OP_ROCE;
        case aclshmem_benchmark_backend_t::MTE:
            return ACLSHMEM_DATA_OP_MTE;
    }
    return ACLSHMEM_DATA_OP_MTE;
}

void record_cleanup_error(int ret, const char* stage, int& first_error)
{
    if (ret != 0) {
        std::cerr << "[ERROR] " << stage << " failed, ret=" << ret << std::endl;
        if (first_error == 0) {
            first_error = ret;
        }
    }
}

} // namespace

int close_runtime(Runtime& rt)
{
    int first_error = 0;
    if (rt.allocation != nullptr) {
        aclshmem_free(rt.allocation);
        rt.allocation = rt.dst = rt.src = rt.duration_buffer = nullptr;
    }
    if (rt.is_shmem_initialized) {
        record_cleanup_error(aclshmem_finalize(), "aclshmem_finalize", first_error);
        rt.is_shmem_initialized = false;
    }
    if (rt.stream != nullptr) {
        record_cleanup_error(aclrtDestroyStream(rt.stream), "aclrtDestroyStream", first_error);
        rt.stream = nullptr;
    }
    if (rt.device_id >= 0) {
        record_cleanup_error(aclrtResetDevice(rt.device_id), "aclrtResetDevice", first_error);
        rt.device_id = -1;
    }
    if (rt.is_acl_initialized) {
        record_cleanup_error(aclFinalize(), "aclFinalize", first_error);
        rt.is_acl_initialized = false;
    }
    return first_error;
}

[[noreturn]] void abort_runtime(const Runtime& rt, const char* stage)
{
    std::cerr << "[ERROR] pe=" << rt.pe << " stage=" << stage << std::endl;
    aclshmem_global_exit(EXIT_FAILURE);
    // Some bootstrap implementations return. Leave without calling collective free/finalize.
    std::_Exit(EXIT_FAILURE);
}

int open_runtime(const SessionOptions& options, const BufferLayout& layout, Runtime& rt)
{
    if (rt.is_acl_initialized) {
        std::cerr << "[ERROR] runtime is already initialized" << std::endl;
        return -1;
    }
    if (options.udma_shared_jetty.has_value() &&
        (options.backend != aclshmem_benchmark_backend_t::UDMA || options.is_rooted_team || options.n_pes != 2)) {
        std::cerr << "[ERROR] shared jetty requires ordinary two-PE UDMA P2P" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    if (options.udma_shared_jetty.value_or(false) && std::strcmp(rma_api_variant(options.backend), "qp") != 0) {
        std::cerr << "[ERROR] shared jetty requires a direct UDMA build" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    const int device_id = options.device_id;
    auto fail_init = [&](int ret, const char* stage) {
        std::cerr << "[ERROR] pe=" << options.pe_id << " " << stage << " failed, ret=" << ret << std::endl;
        close_runtime(rt);
        return ret;
    };

    int ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        return fail_init(ret, "aclInit");
    }
    rt.is_acl_initialized = true;
    ret = aclrtSetDevice(device_id);
    if (ret != ACL_SUCCESS) {
        return fail_init(ret, "aclrtSetDevice");
    }
    rt.device_id = device_id;
    ret = aclrtCreateStream(&rt.stream);
    if (ret != ACL_SUCCESS) {
        return fail_init(ret, "aclrtCreateStream");
    }
    aclshmemx_uniqueid_t uid{};
    aclshmemx_init_attr_t attributes{};
    ret = test_set_attr(options.pe_id, options.n_pes, layout.heap_bytes, options.ip_port, uid, &attributes);
    if (ret != ACLSHMEM_SUCCESS) {
        return fail_init(ret, "test_set_attr");
    }
    // Keep the bootstrap argument alive across init; test_set_attr receives its UID by value.
    attributes.comm_args = &uid;
    const auto data_engine = backend_to_engine(options.backend);
    attributes.option_attr.data_op_engine_type = data_engine;
    if (options.is_rooted_team && (options.backend == aclshmem_benchmark_backend_t::SDMA ||
                                   options.backend == aclshmem_benchmark_backend_t::UDMA)) {
        attributes.option_attr.data_op_engine_type =
            static_cast<data_op_engine_type_t>(data_engine | ACLSHMEM_DATA_OP_MTE);
        if (options.backend == aclshmem_benchmark_backend_t::UDMA) {
            attributes.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DISABLED;
        }
    } else if (options.udma_shared_jetty.has_value()) {
        attributes.runtime_config.udma_shared_jetty =
            *options.udma_shared_jetty ? ACLSHMEM_CONFIG_ENABLED : ACLSHMEM_CONFIG_DISABLED;
    }
    if ((options.qp_per_peer != 1 || options.is_qp_count_explicit) &&
        options.backend != aclshmem_benchmark_backend_t::MTE) {
        ret = aclshmemx_set_qp_num(data_engine, options.qp_per_peer);
        if (ret != ACLSHMEM_SUCCESS) {
            return fail_init(ret, "aclshmemx_set_qp_num");
        }
    }
    if (options.pe_id == 0) {
        std::cout << "BENCH_DEVICE_READY 0" << std::endl;
    }
    ret = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    if (ret != ACLSHMEM_SUCCESS) {
        return fail_init(ret, "aclshmemx_init_attr");
    }
    rt.is_shmem_initialized = true;
    // SHMEM sync initialization publishes the FFTS address, including zero on targets that omit FFTS.
    rt.ffts_addr = util_get_ffts_config();
    rt.pe = aclshmem_my_pe();
    rt.n_pes = aclshmem_n_pes();
    rt.soc_name = aclrtGetSocName();
    if (rt.pe != options.pe_id || rt.n_pes != options.n_pes) {
        abort_runtime(rt, "SHMEM world mismatch");
    }

#ifdef ACLSHMEM_SOC_950
    const bool does_soc_match_build = rt.soc_name && std::strstr(rt.soc_name, "Ascend950");
#else
    const bool does_soc_match_build =
        rt.soc_name && (std::strstr(rt.soc_name, "Ascend910B") || std::strstr(rt.soc_name, "Ascend910_93"));
#endif
    if (!does_soc_match_build) {
        abort_runtime(rt, "device SoC differs from compiled target");
    }
    if (options.should_check_vector_capacity) {
        if (const char* error = validate_vector_capacity(options.vector_width)) {
            abort_runtime(rt, error);
        }
    }
    rt.allocation = static_cast<uint8_t*>(aclshmem_malloc(layout.total_bytes));
    if (!rt.allocation) {
        abort_runtime(rt, "aclshmem_malloc");
    }
    rt.dst = rt.allocation;
    rt.src = rt.allocation + layout.src_offset_bytes;
    rt.duration_buffer = rt.allocation + layout.duration_offset_bytes;
    if (reinterpret_cast<uintptr_t>(rt.duration_buffer) % ACLSHMEM_BENCHMARK_DURATION_SLOT_BYTES != 0) {
        abort_runtime(rt, "unaligned duration slot");
    }
    rt.sizes = layout.sizes;
    return 0;
}

int upload_buffers(const Runtime& rt, const void* src, const void* dst)
{
    int ret = copy_region(rt.src, src, rt.sizes.src_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret == ACL_SUCCESS) {
        ret = copy_region(rt.dst, dst, rt.sizes.dst_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    if (ret == ACL_SUCCESS && rt.sizes.duration_bytes != 0) {
        if (!rt.duration_buffer) {
            return ACL_ERROR_INVALID_PARAM;
        }
        ret = aclrtMemset(rt.duration_buffer, rt.sizes.duration_bytes, 0, rt.sizes.duration_bytes);
    }
    return ret;
}

int read_buffers(const Runtime& rt, void* dst, void* durations)
{
    int ret = ACL_SUCCESS;
    if (dst != nullptr) {
        ret = copy_region(dst, rt.dst, rt.sizes.dst_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    }
    if (ret == ACL_SUCCESS && durations != nullptr) {
        ret = copy_region(durations, rt.duration_buffer, rt.sizes.duration_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    }
    return ret;
}

int finish_and_read(const Runtime& rt, void* dst, void* durations)
{
    const int ret = aclrtSynchronizeStream(rt.stream);
    return ret == ACL_SUCCESS ? read_buffers(rt, dst, durations) : ret;
}

} // namespace shmem_benchmark
