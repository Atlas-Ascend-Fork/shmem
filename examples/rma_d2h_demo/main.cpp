/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <cstdio>
#include <iostream>
#include <cstdlib>
#include <string>
#include <vector>
#include <cstring>
#include <cerrno>
#include "acl/acl.h"
#include "kernel_operator.h"
#include "shmem.h"
#include "../utils/utils.h"

const char* ipport = "tcp://127.0.0.1:8998";

aclshmemx_uniqueid_t default_flag_uid;

extern "C" __global__ __aicore__ void kernel_test(__gm__ int* input, __gm__ int* output)
{
    if ASCEND_IS_AIC {
        return;
    }

    auto coreId = AscendC::GetBlockIdx();
    if (coreId > 0) {
        return;
    }

    int mype = aclshmem_my_pe();
    int npes = aclshmem_n_pes();
    int peer = (mype + 1) % npes;

    for (int iii = 0; iii < 10; iii++) {
        aclshmem_int32_p(input, peer, peer);
        aclshmem_quiet();
        auto get_num = aclshmem_int32_g(input, peer);
        aclshmem_quiet();
        *(output) = get_num;
    }
}

void run_demo_scalar(uint32_t block_dim, void* stream, int* input, int* output)
{
    kernel_test<<<block_dim, nullptr, stream>>>(input, output);
}

constexpr uint32_t MESSAGE_BYTES = 32;
constexpr uint64_t DEMO_HEAP_BYTES = 1ULL << 30;

extern "C" ACLSHMEM_GLOBAL_VECTOR void transfer(__gm__ uint8_t* host, __gm__ uint8_t* hbm, int peer, bool put)
{
    constexpr uint32_t ub_bytes = 4096;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buffer;
    pipe.InitBuffer(buffer, ub_bytes);
    auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(buffer.Get<uint8_t>().GetPhyAddr());
    if (put) {
        aclshmemx_mte_put_nbi<uint8_t>(host, hbm, scratch, ub_bytes, MESSAGE_BYTES, peer, 0);
    } else {
        aclshmemx_mte_get_nbi<uint8_t>(hbm, host, scratch, ub_bytes, MESSAGE_BYTES, peer, 0);
    }
    aclshmemx_mte_quiet();
}

struct DemoResources {
    aclrtStream stream = nullptr;
    uint8_t* input = nullptr;
    uint8_t* hbm = nullptr;
    int32_t* input_host = nullptr;
    int32_t* output_host = nullptr;
    bool device_set = false;
    bool initialized = false;
    uint32_t access = ACLSHMEM_MEM_ACCESS_NONE;

    int initialize(int my_pe, int n_pes);
    int run_mte_transfer(int my_pe, int n_pes);
    int run_scalar_transfer(int my_pe, int n_pes);
    int cleanup(int my_pe);
};

int DemoResources::initialize(int my_pe, int n_pes)
{
    aclshmemx_init_attr_t attributes;
    ACL_CHECK_WITH_RET(aclrtSetDevice(my_pe), ERROR_LOG("aclrtSetDevice failed"), return -1);
    device_set = true;
    ACL_CHECK_WITH_RET(aclrtCreateStream(&stream), ERROR_LOG("aclrtCreateStream failed"), return -1);

    ACL_CHECK_WITH_RET(
        test_set_attr(my_pe, n_pes, DEMO_HEAP_BYTES, ipport, default_flag_uid, &attributes),
        ERROR_LOG("test_set_attr failed"), return -1);
    ACL_CHECK_WITH_RET(
        aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes), ERROR_LOG("aclshmemx_init_attr failed"),
        return -1);
    initialized = true;
    input = static_cast<uint8_t*>(aclshmemx_malloc(2 * 1024 * 1024, HOST_SIDE));
    if (input == nullptr) {
        ERROR_LOG("HOST_SIDE allocation failed in PE %d", my_pe);
        return -1;
    }

    ACL_CHECK_WITH_RET(aclshmemx_get_host_heap_access(&access), ERROR_LOG("HOST_SIDE access query failed"), return -1);
    return 0;
}

int DemoResources::run_mte_transfer(int my_pe, int n_pes)
{
    const int peer = (my_pe + 1) % n_pes;
    std::array<uint8_t, MESSAGE_BYTES> expected{};
    std::array<uint8_t, MESSAGE_BYTES> actual{};
    ACL_CHECK_WITH_RET(
        aclrtMalloc(reinterpret_cast<void**>(&hbm), 2 * MESSAGE_BYTES, ACL_MEM_MALLOC_HUGE_FIRST),
        ERROR_LOG("aclrtMalloc for MTE HBM buffer failed"), return -1);

    for (uint32_t i = 0; i < MESSAGE_BYTES; ++i) {
        expected[i] = static_cast<uint8_t>(1 + my_pe * MESSAGE_BYTES + i);
    }
    ACL_CHECK_WITH_RET(
        aclrtMemcpy(hbm, MESSAGE_BYTES, expected.data(), MESSAGE_BYTES, ACL_MEMCPY_HOST_TO_DEVICE),
        ERROR_LOG("aclrtMemcpy H2D to HBM send buffer failed"), return -1);
    ACL_CHECK_WITH_RET(
        aclrtMemset(hbm + MESSAGE_BYTES, MESSAGE_BYTES, 0, MESSAGE_BYTES),
        ERROR_LOG("aclrtMemset for HBM receive buffer failed"), return -1);

    aclshmem_barrier_all();
    transfer<<<1, nullptr, stream>>>(input, hbm, peer, true);
    ACL_CHECK_WITH_RET(
        aclrtSynchronizeStream(stream), ERROR_LOG("aclrtSynchronizeStream after MTE D2H put failed"), return -1);
    aclshmem_barrier_all();
    transfer<<<1, nullptr, stream>>>(input, hbm + MESSAGE_BYTES, peer, false);
    ACL_CHECK_WITH_RET(
        aclrtSynchronizeStream(stream), ERROR_LOG("aclrtSynchronizeStream after MTE H2D get failed"), return -1);
    aclshmem_barrier_all();
    ACL_CHECK_WITH_RET(
        aclrtMemcpy(actual.data(), MESSAGE_BYTES, hbm + MESSAGE_BYTES, MESSAGE_BYTES, ACL_MEMCPY_DEVICE_TO_HOST),
        ERROR_LOG("aclrtMemcpy D2H from HBM receive buffer failed"), return -1);

    if (actual != expected) {
        ERROR_LOG("MTE D2H/H2D round-trip data mismatch in PE %d", my_pe);
        return -1;
    }
    return 0;
}

int DemoResources::run_scalar_transfer(int my_pe, int n_pes)
{
    ACL_CHECK_WITH_RET(
        aclrtMallocHost(reinterpret_cast<void**>(&input_host), sizeof(int)),
        ERROR_LOG("aclrtMallocHost for input_host failed"), return -1);
    ACL_CHECK_WITH_RET(
        aclrtMallocHost(reinterpret_cast<void**>(&output_host), sizeof(int)),
        ERROR_LOG("aclrtMallocHost for output_host failed"), return -1);
    *input_host = 0;
    *output_host = my_pe;

    ACL_CHECK_WITH_RET(
        aclrtMalloc(reinterpret_cast<void**>(&hbm), sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST),
        ERROR_LOG("aclrtMalloc failed"), return -1);
    ACL_CHECK_WITH_RET(
        aclrtMemcpy(input, sizeof(int), input_host, sizeof(int), ACL_MEMCPY_HOST_TO_DEVICE),
        ERROR_LOG("aclrtMemcpy H2D input failed"), return -1);
    ACL_CHECK_WITH_RET(
        aclrtMemcpy(hbm, sizeof(int), output_host, sizeof(int), ACL_MEMCPY_HOST_TO_DEVICE),
        ERROR_LOG("aclrtMemcpy H2D output failed"), return -1);

    aclshmem_barrier_all();
    run_demo_scalar(1, stream, reinterpret_cast<int*>(input), reinterpret_cast<int*>(hbm));

    ACL_CHECK_WITH_RET(aclrtSynchronizeStream(stream), ERROR_LOG("aclrtSynchronizeStream failed"), return -1);
    aclshmem_barrier_all();

    ACL_CHECK_WITH_RET(
        aclrtMemcpy(input_host, sizeof(int), input, sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST),
        ERROR_LOG("aclrtMemcpy D2H input failed"), return -1);
    ACL_CHECK_WITH_RET(
        aclrtMemcpy(output_host, sizeof(int), hbm, sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST),
        ERROR_LOG("aclrtMemcpy D2H output failed"), return -1);

    if (*output_host != (my_pe + 1) % n_pes) {
        ERROR_LOG("Scalar transfer result incorrect in PE %d", my_pe);
        return -1;
    }
    return 0;
}

int DemoResources::cleanup(int my_pe)
{
    int result = 0;
    if (hbm != nullptr) {
        ACL_CHECK_WITH_RET(aclrtFree(hbm), ERROR_LOG("aclrtFree for HBM buffer failed"), result = -1);
    }
    if (input_host != nullptr) {
        ACL_CHECK_WITH_RET(aclrtFreeHost(input_host), ERROR_LOG("aclrtFreeHost input_host failed"), result = -1);
    }
    if (output_host != nullptr) {
        ACL_CHECK_WITH_RET(aclrtFreeHost(output_host), ERROR_LOG("aclrtFreeHost output_host failed"), result = -1);
    }

    if (input != nullptr) {
        aclshmemx_free(input, HOST_SIDE);
    }
    if (initialized) {
        ACL_CHECK_WITH_RET(aclshmem_finalize(), ERROR_LOG("aclshmem_finalize failed"), result = -1);
    }
    if (stream != nullptr) {
        ACL_CHECK_WITH_RET(aclrtDestroyStream(stream), ERROR_LOG("aclrtDestroyStream failed"), result = -1);
    }
    if (device_set) {
        ACL_CHECK_WITH_RET(aclrtResetDevice(my_pe), ERROR_LOG("aclrtResetDevice failed"), result = -1);
    }
    ACL_CHECK_WITH_RET(aclFinalize(), ERROR_LOG("aclFinalize failed"), result = -1);
    return result;
}

int run_demo(int my_pe, int n_pes)
{
    DemoResources demo;
    ACL_CHECK_WITH_RET(aclInit(nullptr), ERROR_LOG("aclInit failed"), return -1);
    int result = demo.initialize(my_pe, n_pes);
    if (result == 0) {
        // Match the two documented access profiles. DEVICE alone does not imply scalar p/g support.
        if (demo.access == ACLSHMEM_MEM_ACCESS_DEVICE) {
            result = demo.run_mte_transfer(my_pe, n_pes);
        } else if (demo.access == (ACLSHMEM_MEM_ACCESS_HOST | ACLSHMEM_MEM_ACCESS_DEVICE)) {
            result = demo.run_scalar_transfer(my_pe, n_pes);
        } else {
            ERROR_LOG("Unsupported HOST_SIDE access flags: %u", demo.access);
            result = -1;
        }
    }

    if (result != 0 && demo.initialized) {
        // Peers may be waiting in a different collective. Let run.sh stop the job
        // without entering collective free/finalize or running process destructors.
        std::fprintf(stderr, "PE %d failed, terminating the demo job.\n", my_pe);
        std::fflush(nullptr);
        std::_Exit(EXIT_FAILURE);
    }

    if (demo.cleanup(my_pe) != 0 || result != 0) {
        return -1;
    }
    printf(
        "[SUCCESS] run success in pe %d (%s)\n", my_pe, demo.access == ACLSHMEM_MEM_ACCESS_DEVICE ? "MTE" : "scalar");
    return 0;
}

int main(int argc, char* argv[])
{
    if (argc != 3) {
        ERROR_LOG("Usage: rma_d2h_demo <PE count> <PE rank>");
        return EXIT_FAILURE;
    }
    const int n_pes = atoi(argv[1]);
    const int my_pe = atoi(argv[2]);
    const int ret = run_demo(my_pe, n_pes);
    INFO_LOG("demo run end in pe %d.", my_pe);
    return ret == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
