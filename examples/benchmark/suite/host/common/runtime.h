/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_HOST_RUNTIME_H
#define SHMEMI_BENCHMARK_HOST_RUNTIME_H

#include <optional>

#include "acl/acl.h"
#include "buffer_layout.h"
#include "options.h"
#include "result_output.h"

namespace shmem_benchmark {

struct SessionOptions : CommonOptions {
    uint32_t qp_per_peer;
    // Some explicit-QP workers configure the engine even at width 1.
    bool is_qp_count_explicit = false;
    // Rooted collectives use vector WORLD control for SDMA/direct UDMA.
    bool is_rooted_team = false;
    uint32_t vector_width = 1;
    // Unset for cases that do not configure UDMA shared jetty.
    std::optional<bool> udma_shared_jetty = std::nullopt;
};

// Owns the stream and raw symmetric allocation until close_runtime.
struct Runtime {
    aclrtStream stream = nullptr;
    uint64_t ffts_addr = 0;
    int pe = -1;
    int n_pes = 0;
    const char* soc_name = nullptr;
    // GM pointers into allocation; free only the raw allocation.
    uint8_t* dst = nullptr;
    uint8_t* src = nullptr;
    uint8_t* duration_buffer = nullptr;
    uint8_t* allocation = nullptr;
    region_sizes_t sizes{};

    Runtime() = default;
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

private:
    friend int open_runtime(const SessionOptions&, const BufferLayout&, Runtime&);
    friend int close_runtime(Runtime&);
    int device_id = -1;
    bool is_acl_initialized = false;
    bool is_shmem_initialized = false;
};

// A world barrier requires all launched AIVs to be resident together.
inline const char* validate_vector_capacity(uint32_t required)
{
    int32_t device_id = 0;
    int64_t count = 0;
    if (aclrtGetDevice(&device_id) != ACL_SUCCESS) {
        return "cannot query the current device";
    }
    int status = aclrtGetDeviceInfo(device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &count);
    if (status != ACL_SUCCESS || count <= 0) {
        status = aclGetDeviceCapability(device_id, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &count);
    }
    if (status != ACL_SUCCESS || count <= 0 || required > static_cast<uint64_t>(count)) {
        return "device has insufficient or unknown vector-core capacity";
    }
    return nullptr;
}

// Returns the initialization status. Close successful sessions collectively after all work and readbacks.
int open_runtime(const SessionOptions& options, const BufferLayout& layout, Runtime& rt);
int close_runtime(Runtime& rt);
// Copy Host inputs into GM and clear the device duration region.
int upload_buffers(const Runtime& rt, const void* src, const void* dst);
// Requires completed device work on all ranks that write the requested buffers.
int read_buffers(const Runtime& rt, void* dst, void* durations);
// Wait for the local data kernel before reading; a null output skips that region.
int finish_and_read(const Runtime& rt, void* dst, void* durations);
// Only valid after SHMEM init. The failing PE cannot enter collective cleanup on its own.
[[noreturn]] void abort_runtime(const Runtime& rt, const char* stage);

// Preserve the first failing native return code at the existing Host abort point.
inline void require_worker_status(
    int code, const Runtime& rt, const char* worker, bool is_correctness_phase, const char* stage,
    output::Json epoch = nullptr)
{
    if (code == ACL_SUCCESS) {
        return;
    }
    output::emit_failure(
        is_correctness_phase ? "correctness" : "measurement", worker, rt.pe, "runtime_error",
        {{"stage", stage}, {"returncode", code}, {"epoch", epoch}});
    abort_runtime(rt, stage);
}

} // namespace shmem_benchmark
#endif
