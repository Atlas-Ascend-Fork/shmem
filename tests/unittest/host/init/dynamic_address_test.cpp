/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <acl/acl.h>
#include <gtest/gtest.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <dlfcn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include "shmem.h"
#include "host_device/shmem_common_macros.h"
#include "mem_entity_entry.h"
#include "shmemi_host_def.h"
#include "unittest_main_test.h"

namespace {
#define CHECK(call)                                    \
    do {                                               \
        int rc = (call);                               \
        if (rc) {                                      \
            std::printf("FAIL %s rc=%d\n", #call, rc); \
            std::exit(1);                              \
        }                                              \
    } while (0)
constexpr size_t bytes = 128 * 64;
constexpr uint64_t fixedMeta = 0x180000000000ULL - (1ULL << 30) - (32ULL << 20);
bool failFixedMetaInit = false;
bool fixedMetaFailureInjected = false;
int failNextAclrtFreeCount = 0;
using Reader = void (*)(aclrtStream, void*, int, bool);
struct Module {
    void* handle;
    Reader read;
    uint64_t symbol = 0;
};
Module Load(int id)
{
    char path[4096];
    std::snprintf(path, sizeof(path), ACLSHMEM_DYNAMIC_TEST_MODULE_DIR "/libaclshmem_dynamic_reader%d.so", id);
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::puts(dlerror());
        std::exit(2);
    }
    auto read = reinterpret_cast<Reader>(dlsym(h, "meta_read"));
    if (!read)
        std::exit(2);
    return {h, read, 0};
}
uint64_t Verify(
    Module& module, int id, int rank, int npes, aclrtStream stream, void* output, bool active, bool dynamic = true)
{
    uint64_t data[bytes / sizeof(uint64_t)];
    uint64_t root = 0;
    for (int reader = 0; reader < 2; ++reader) {
        CHECK(aclrtMemset(output, bytes, 0xff, bytes));
        module.read(stream, output, reader, active);
        CHECK(aclrtSynchronizeStream(stream));
        CHECK(aclrtMemcpy(data, bytes, output, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        for (int side = reader == 0 ? 1 : 0; side < 2; ++side) {
            for (int core = 0; core < (reader == 1 && side == 1 ? 16 : 8); ++core) {
                auto p = data + (side * 64 + core) * 8;
                if (root == 0)
                    root = p[0];
                if (module.symbol == 0)
                    module.symbol = p[3];
                bool valid = p[0] == root && p[1] == uint64_t(active ? rank : 0) &&
                             p[2] == uint64_t(active ? npes : 0) && p[3] == module.symbol && p[4] == uint64_t(id);
                valid = valid && (active ? root != 0 && (root != fixedMeta) == dynamic : root == 0);
                if (!valid) {
                    std::printf(
                        "MISMATCH module=%d reader=%d side=%d core=%d root=%lx rank=%lu npes=%lu\n", id, reader, side,
                        core, p[0], p[1], p[2]);
                    std::exit(3);
                }
            }
        }
    }
    std::printf("PASS rank=%d module=%d active=%d root=%lx symbol=%lx\n", rank, id, active, root, module.symbol);
    return root;
}
bool Transfer(int fd, void* buffer, size_t size, bool send)
{
    auto p = static_cast<char*>(buffer);
    while (size) {
        ssize_t count = send ? write(fd, p, size) : read(fd, p, size);
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0)
            return false;
        p += count;
        size -= count;
    }
    return true;
}

uint16_t UidPort(const aclshmemx_uniqueid_t& uid)
{
    const auto* state = reinterpret_cast<const aclshmemi_bootstrap_uid_state_t*>(&uid);
    return ntohs(state->addr.type == ADDR_IPv4 ? state->addr.addr.addr4.sin_port : state->addr.addr.addr6.sin6_port);
}

int GetDistinctInstanceUid(aclshmemx_uniqueid_t& uid, uint16_t port1, uint16_t port2 = 0)
{
    constexpr char sessionIdEnv[] = "SHMEM_UID_SESSION_ID";
    const char* sessionId = std::getenv(sessionIdEnv);
    const std::string savedSessionId = sessionId == nullptr ? "" : sessionId;
    if (sessionId != nullptr && unsetenv(sessionIdEnv) != 0)
        return -1;
    int status = -1;
    for (int attempt = 0; attempt < 32; ++attempt) {
        uid = ACLSHMEM_UNIQUEID_INITIALIZER;
        status = aclshmemx_get_uniqueid(&uid);
        if (status != ACLSHMEM_SUCCESS)
            break;
        const uint16_t port = UidPort(uid);
        if (port != port1 && port != port2)
            break;
        std::printf("UID_PORT_RETRY port=%u\n", port);
        const auto* state = reinterpret_cast<const aclshmemi_bootstrap_uid_state_t*>(&uid);
        if (close(state->inner_sockFd) != 0) {
            status = -1;
            break;
        }
        status = -1;
    }
    if (sessionId != nullptr && setenv(sessionIdEnv, savedSessionId.c_str(), 1) != 0)
        return -1;
    return status;
}

int Worker(int device, int rank, int npes, int fd)
{
    // Keep child diagnostics when an assertion or the timeout terminates it.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    alarm(120);
    // A symbol-capable module alone does not request dynamic allocation.
    Module first{};
    auto second = Load(2);
    Module multi{};
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(device));
    aclrtStream stream;
    CHECK(aclrtCreateStream(&stream));
    void* output;
    CHECK(aclrtMalloc(&output, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    // Make the two ranks' allocator histories different; meta bases need not agree.
    void* padding = nullptr;
    if (rank != 0)
        CHECK(aclrtMalloc(&padding, 2ULL << 20, ACL_MEM_MALLOC_HUGE_FIRST));
    for (int cycle = 0; cycle < 5; ++cycle) {
        std::printf("INIT rank=%d device=%d cycle=%d\n", rank, device, cycle);
        aclshmemx_uniqueid_t uid = ACLSHMEM_UNIQUEID_INITIALIZER;
        if (rank == 0) {
            CHECK(aclshmemx_get_uniqueid(&uid));
            if (!Transfer(fd, &uid, sizeof(uid), true))
                return 5;
        } else if (!Transfer(fd, &uid, sizeof(uid), false))
            return 5;
        aclshmemx_uniqueid_t instanceUid = ACLSHMEM_UNIQUEID_INITIALIZER;
        if (cycle >= 3) {
            // Bound sockets can share a port with SO_REUSEADDR before listen.
            // Compare ports explicitly, including the world UID's port.
            uint16_t firstInstancePort = 0;
            if (rank == 1 && !Transfer(fd, &firstInstancePort, sizeof(firstInstancePort), false))
                return 5;
            CHECK(GetDistinctInstanceUid(instanceUid, UidPort(uid), firstInstancePort));
            if (rank == 0)
                firstInstancePort = UidPort(instanceUid);
            if (!Transfer(fd, &firstInstancePort, sizeof(firstInstancePort), true) ||
                (rank == 0 && !Transfer(fd, &firstInstancePort, sizeof(firstInstancePort), false)))
                return 5;
        }
        aclshmemx_init_attr_t attr{};
        CHECK(aclshmemx_set_attr_uniqueid_args(rank, npes, 64ULL << 20, &uid, &attr));
        attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
        std::printf("BOOTSTRAP rank=%d cycle=%d\n", rank, cycle);
        // Fail fixed metadata allocation only on rank 0. Dynamic init must bypass the fault.
        failFixedMetaInit = rank == 0 && (cycle == 1 || cycle >= 3);
        fixedMetaFailureInjected = false;
        const int initStatus = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
        failFixedMetaInit = false;
        if (cycle == 1) {
            if (initStatus != ACLSHMEM_MALLOC_FAILED || fixedMetaFailureInjected != (rank == 0)) {
                std::printf(
                    "Unexpected fixed metadata failure status: rank=%d status=%d injected=%d\n", rank, initStatus,
                    fixedMetaFailureInjected);
                return 4;
            }
            std::printf("FIXED_META_FAILURE_PASS rank=%d status=%d\n", rank, initStatus);
            continue;
        }
        CHECK(initStatus);
        if (cycle == 0 || cycle == 2) {
            Verify(second, 2, rank, npes, stream, output, true, false);
            if (cycle == 2) {
                first = Load(1);
                Verify(first, 1, rank, npes, stream, output, true, false);
            }
            CHECK(aclshmemx_finalize(0));
            continue;
        }
        if (cycle == 3) {
            // The registrar must find the compiler's symbol during a late load.
            multi = Load(3);
        }
        auto root = Verify(first, 1, rank, npes, stream, output, true);
        // Query and execute in another Context on the same device. No owner
        // Context switch is performed by SHMEM's publication/cleanup code.
        aclrtContext owner = nullptr;
        aclrtContext loaderContext = nullptr;
        CHECK(aclrtGetCurrentContext(&owner));
        CHECK(aclrtCreateContext(&loaderContext, device));
        CHECK(aclrtSetCurrentContext(loaderContext));
        aclrtStream contextStream;
        CHECK(aclrtCreateStream(&contextStream));
        aclrtContext restored = nullptr;
        CHECK(aclrtGetCurrentContext(&restored));
        if (restored != loaderContext)
            return 12;
        auto peek = reinterpret_cast<int (*)(uint64_t*, void**, uint64_t*)>(dlsym(second.handle, "meta_host_root"));
        uint64_t peekRoot = 0;
        uint64_t udmaInfo = 0;
        void* peekAddress = nullptr;
        if (!peek)
            return 12;
        CHECK(peek(&peekRoot, &peekAddress, &udmaInfo));
        if (peekRoot != root || peekAddress == nullptr)
            return 12;
        std::printf("HOST other_context root=%lx slot=%p expected=%lx\n", peekRoot, peekAddress, root);
        if (Verify(second, 2, rank, npes, contextStream, output, true) != root)
            return 6;
        CHECK(aclrtSetCurrentContext(owner));
        uint64_t ownerRoot = 0, ownerUdma = 0;
        void* ownerAddress = nullptr;
        CHECK(peek(&ownerRoot, &ownerAddress, &ownerUdma));
        if (ownerRoot != peekRoot || ownerAddress != peekAddress || ownerUdma != udmaInfo)
            return 12;
        std::printf("SAME_DEVICE_CONTEXT_PASS rank=%d slot=%p root=%lx\n", rank, ownerAddress, ownerRoot);
#if defined(TEST_SIMT)
        auto simtRead = reinterpret_cast<void (*)(aclrtStream, void*)>(dlsym(second.handle, "meta_simt_read"));
        if (!simtRead)
            return 10;
        simtRead(stream, output);
        CHECK(aclrtSynchronizeStream(stream));
        uint64_t simtOutput[32 * 4];
        CHECK(aclrtMemcpy(simtOutput, sizeof(simtOutput), output, sizeof(simtOutput), ACL_MEMCPY_DEVICE_TO_HOST));
        for (int tid = 0; tid < 32; ++tid) {
            if (simtOutput[tid * 4] != root || simtOutput[tid * 4 + 1] != uint64_t(rank) ||
                simtOutput[tid * 4 + 2] != uint64_t(npes) || simtOutput[tid * 4 + 3] != udmaInfo)
                return 10;
        }
        std::printf("SIMT_PASS rank=%d threads=32 udma_info=%lx\n", rank, udmaInfo);
#endif
        if (first.symbol == second.symbol)
            return 6;
        // A second, single-PE instance has different rank state from world on
        // rank 1. Its context is two entity slots beyond the default context.
        // Keep rank 0's listener active while rank 1 initializes its instance.
        char listenerReady = 0;
        if (rank == 1 && !Transfer(fd, &listenerReady, sizeof(listenerReady), false))
            return 5;
        aclshmemx_init_attr_t instanceAttr{};
        CHECK(aclshmemx_set_attr_uniqueid_args(0, 1, 64ULL << 20, &instanceUid, &instanceAttr));
        instanceAttr.instance_id = 1;
        instanceAttr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
        CHECK(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &instanceAttr));
        if (!Transfer(fd, &listenerReady, sizeof(listenerReady), true) ||
            (rank == 0 && !Transfer(fd, &listenerReady, sizeof(listenerReady), false)))
            return 5;
        auto instanceRead =
            reinterpret_cast<void (*)(aclrtStream, void*, uint64_t)>(dlsym(multi.handle, "meta_instance_read"));
        if (!instanceRead)
            return 11;
        for (uint64_t instance = 0; instance < 2; ++instance) {
            instanceRead(stream, output, instance);
            CHECK(aclrtSynchronizeStream(stream));
            uint64_t state[5];
            CHECK(aclrtMemcpy(state, sizeof(state), output, sizeof(state), ACL_MEMCPY_DEVICE_TO_HOST));
            if (state[0] != root || state[1] != uint64_t(instance ? 0 : rank) ||
                state[2] != uint64_t(instance ? 1 : npes) ||
                state[3] != root + (64ULL << 10) + (instance << 1) * (64ULL << 10) || state[4] != (instance << 1)) {
                std::printf(
                    "INSTANCE_MISMATCH rank=%d instance=%lu root=%lx mype=%lu npes=%lu state=%lx\n", rank, instance,
                    state[0], state[1], state[2], state[3]);
                return 11;
            }
        }
        CHECK(aclshmemx_finalize(1));
        CHECK(aclshmemx_instance_ctx_set(0));
        Verify(first, 1, rank, npes, stream, output, true);
        std::printf("MULTI_INSTANCE_PASS rank=%d\n", rank);
        void* symmetric = aclshmem_malloc(64);
        if (!symmetric)
            return 8;
        CHECK(aclrtMemset(symmetric, 64, 0, 64));
        aclshmem_barrier_all();
        auto communicate = reinterpret_cast<void (*)(aclrtStream, void*)>(dlsym(second.handle, "meta_communicate"));
        if (!communicate)
            return 8;
        communicate(stream, symmetric);
        CHECK(aclrtSynchronizeStream(stream));
        // Keep the world instance alive until both ranks have finished the communication kernel.
        aclshmem_barrier_all();
        int32_t value = 0;
        CHECK(aclrtMemcpy(&value, sizeof(value), symmetric, sizeof(value), ACL_MEMCPY_DEVICE_TO_HOST));
        if (value != 100 + (rank + npes - 1) % npes)
            return 9;
        aclshmem_free(symmetric);
        // Finalize in the initialization Context: existing SHMEM streams still
        // belong to it. Then verify cleared entries from the other Context.
        CHECK(aclrtSetCurrentContext(owner));
        CHECK(aclshmem_finalize());
        CHECK(aclrtSetCurrentContext(loaderContext));
        Verify(first, 1, rank, npes, contextStream, output, false);
        Verify(second, 2, rank, npes, contextStream, output, false);
        CHECK(aclrtDestroyStream(contextStream));
        CHECK(aclrtSetCurrentContext(owner));
        CHECK(aclrtDestroyContext(loaderContext));
        std::printf("CYCLE_PASS rank=%d cycle=%d communication=%d\n", rank, cycle, value);
    }
    CHECK(aclrtFree(output));
    CHECK(aclrtDestroyStream(stream));
    if (padding != nullptr)
        CHECK(aclrtFree(padding));
    CHECK(dlclose(multi.handle));
    CHECK(dlclose(second.handle));
    CHECK(dlclose(first.handle));
    CHECK(aclrtResetDevice(device));
    CHECK(aclFinalize());
    if (fd >= 0)
        close(fd);
    alarm(0);
    std::puts("META_SYMBOLS_PASS");
    return 0;
}
int RunTwoRanks(int firstDevice, int (*workerFn)(int, int, int, int))
{
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0)
        return 2;
    pid_t children[2];
    for (int rank = 0; rank < 2; ++rank) {
        children[rank] = fork();
        if (children[rank] < 0) {
            close(fds[0]);
            close(fds[1]);
            for (int previous = 0; previous < rank; ++previous) {
                kill(children[previous], SIGKILL);
                waitpid(children[previous], nullptr, 0);
            }
            return 2;
        }
        if (children[rank] == 0) {
            close(fds[1 - rank]);
            _exit(workerFn(firstDevice + rank, rank, 2, fds[rank]));
        }
    }
    close(fds[0]);
    close(fds[1]);
    int result = 0;
    for (int rank = 0; rank < 2; ++rank) {
        int status;
        if (waitpid(children[rank], &status, 0) != children[rank]) {
            std::perror("waitpid");
            result = 1;
        } else if (!WIFEXITED(status) || WEXITSTATUS(status)) {
            std::printf("WORKER_FAILED rank=%d status=%d\n", rank, status);
            result = 1;
        }
    }
    return result;
}

#if defined(TEST_SIMT_UDMA)
int SimtUdmaWorker(int device, int rank, int npes, int fd)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    alarm(120);
    auto first = Load(1);
    auto second = Load(2);
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(device));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));
    void* output = nullptr;
    CHECK(aclrtMalloc(&output, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));

    aclshmemx_uniqueid_t uid = ACLSHMEM_UNIQUEID_INITIALIZER;
    if (rank == 0) {
        CHECK(aclshmemx_get_uniqueid(&uid));
        if (!Transfer(fd, &uid, sizeof(uid), true))
            return 5;
    } else if (!Transfer(fd, &uid, sizeof(uid), false)) {
        return 5;
    }

    aclshmemx_init_attr_t attr{};
    CHECK(aclshmemx_set_attr_uniqueid_args(rank, npes, 64ULL << 20, &uid, &attr));
    attr.option_attr.data_op_engine_type =
        static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_UDMA);
    CHECK(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr));

    auto root = Verify(first, 1, rank, npes, stream, output, true);
    auto peek = reinterpret_cast<int (*)(uint64_t*, void**, uint64_t*)>(dlsym(second.handle, "meta_host_root"));
    auto simtRead = reinterpret_cast<void (*)(aclrtStream, void*)>(dlsym(second.handle, "meta_simt_read"));
    if (!peek || !simtRead)
        return 10;

    uint64_t peekRoot = 0;
    uint64_t udmaInfo = 0;
    void* peekAddress = nullptr;
    CHECK(peek(&peekRoot, &peekAddress, &udmaInfo));
    if (peekRoot != root || peekAddress == nullptr || udmaInfo == 0) {
        std::printf("SIMT_UDMA_HOST_FAIL rank=%d root=%lx udma_info=%lx\n", rank, peekRoot, udmaInfo);
        return 10;
    }

    CHECK(aclrtMemset(output, bytes, 0, bytes));
    simtRead(stream, output);
    CHECK(aclrtSynchronizeStream(stream));
    uint64_t simtOutput[32 * 4];
    CHECK(aclrtMemcpy(simtOutput, sizeof(simtOutput), output, sizeof(simtOutput), ACL_MEMCPY_DEVICE_TO_HOST));
    for (int tid = 0; tid < 32; ++tid) {
        if (simtOutput[tid * 4] != root || simtOutput[tid * 4 + 1] != uint64_t(rank) ||
            simtOutput[tid * 4 + 2] != uint64_t(npes) || simtOutput[tid * 4 + 3] == 0 ||
            simtOutput[tid * 4 + 3] != udmaInfo) {
            std::printf(
                "SIMT_UDMA_MISMATCH rank=%d tid=%d got=%lx expected=%lx\n", rank, tid, simtOutput[tid * 4 + 3],
                udmaInfo);
            return 10;
        }
    }
    std::printf("SIMT_UDMA_PASS rank=%d threads=32 udma_info=%lx\n", rank, udmaInfo);

    CHECK(aclshmem_finalize());
    CHECK(aclrtFree(output));
    CHECK(aclrtDestroyStream(stream));
    CHECK(dlclose(second.handle));
    CHECK(dlclose(first.handle));
    CHECK(aclrtResetDevice(device));
    CHECK(aclFinalize());
    if (fd >= 0)
        close(fd);
    alarm(0);
    return 0;
}
#endif
} // namespace

int32_t aclshmem_test_hybm_init_with_meta_mode(int32_t device, uint64_t flags, bool dynamic)
{
    if (!dynamic && failFixedMetaInit) {
        fixedMetaFailureInjected = true;
        return ACLSHMEM_MALLOC_FAILED;
    }
    return hybm_init_with_meta_mode(device, flags, dynamic);
}

TEST(DynamicDeviceAddress, ModulesCommunicationAndReinitialization)
{
    if (test_gnpu_num < 2 || test_global_ranks != 2 || test_first_rank != 0) {
        GTEST_SKIP() << "Requires a single-host two-PE run with two available devices";
    }
    if (dlsym(RTLD_DEFAULT, "aclrtGetSymbolAddress") == nullptr) {
        GTEST_SKIP() << "Dynamic metadata requires aclrtGetSymbolAddress";
    }
    ASSERT_EQ(RunTwoRanks(test_first_npu, Worker), 0);
}

#if defined(TEST_SIMT_UDMA)
TEST(DynamicDeviceAddress, SimtUdmaNonZeroAddress)
{
    if (test_gnpu_num < 2 || test_global_ranks != 2 || test_first_rank != 0) {
        GTEST_SKIP() << "Requires a single-host two-PE run with two available devices";
    }
    if (dlsym(RTLD_DEFAULT, "aclrtGetSymbolAddress") == nullptr) {
        GTEST_SKIP() << "Dynamic metadata requires aclrtGetSymbolAddress";
    }
    ASSERT_EQ(RunTwoRanks(test_first_npu, SimtUdmaWorker), 0);
}
#endif

namespace {

int CollectiveRetryWorker(int device, int rank, int npes, int fd)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    alarm(120);
    auto first = Load(1);
    auto second = Load(2);
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(device));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));
    void* output = nullptr;
    CHECK(aclrtMalloc(&output, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));

    aclshmemx_uniqueid_t uid = ACLSHMEM_UNIQUEID_INITIALIZER;
    if (rank == 0) {
        CHECK(aclshmemx_get_uniqueid(&uid));
        if (!Transfer(fd, &uid, sizeof(uid), true))
            return 5;
    } else if (!Transfer(fd, &uid, sizeof(uid), false)) {
        return 5;
    }

    aclshmemx_init_attr_t attr{};
    CHECK(aclshmemx_set_attr_uniqueid_args(rank, npes, 64ULL << 20, &uid, &attr));
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
    CHECK(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr));
    Verify(first, 1, rank, npes, stream, output, true);

    // Inject two consecutive dynamic metadata free failures on PE0 only.
    if (rank == 0) {
        failNextAclrtFreeCount = 2;
    }

    // Round 1: both PEs must observe the same non-zero error and retain SHM_CREATED.
    const int firstRet = aclshmem_finalize();
    if (firstRet == ACLSHMEM_SUCCESS || aclshmemx_init_status() != ACLSHMEM_STATUS_SHM_CREATED) {
        std::printf("COLLECTIVE_RETRY_R1_FAIL rank=%d ret=%d status=%d\n", rank, firstRet, aclshmemx_init_status());
        return 20;
    }
    int peerRet = 0;
    if (rank == 0) {
        if (!Transfer(fd, const_cast<int*>(&firstRet), sizeof(firstRet), true) ||
            !Transfer(fd, &peerRet, sizeof(peerRet), false))
            return 5;
    } else {
        if (!Transfer(fd, &peerRet, sizeof(peerRet), false) ||
            !Transfer(fd, const_cast<int*>(&firstRet), sizeof(firstRet), true))
            return 5;
    }
    if (peerRet != firstRet) {
        std::printf("COLLECTIVE_RETRY_R1_MISMATCH rank=%d local=%d peer=%d\n", rank, firstRet, peerRet);
        return 20;
    }

    // Re-init on the same retained instance must be rejected before finalize completes.
    if (aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr) == ACLSHMEM_SUCCESS) {
        std::printf("COLLECTIVE_RETRY_REINIT_UNEXPECTED_SUCCESS rank=%d\n", rank);
        return 21;
    }

    // Round 2: PE0 fails again; both PEs must still enter the collective gate and return identical error.
    const int secondRet = aclshmem_finalize();
    if (secondRet == ACLSHMEM_SUCCESS || aclshmemx_init_status() != ACLSHMEM_STATUS_SHM_CREATED) {
        std::printf("COLLECTIVE_RETRY_R2_FAIL rank=%d ret=%d status=%d\n", rank, secondRet, aclshmemx_init_status());
        return 22;
    }
    if (rank == 0) {
        if (!Transfer(fd, const_cast<int*>(&secondRet), sizeof(secondRet), true) ||
            !Transfer(fd, &peerRet, sizeof(peerRet), false))
            return 5;
    } else {
        if (!Transfer(fd, &peerRet, sizeof(peerRet), false) ||
            !Transfer(fd, const_cast<int*>(&secondRet), sizeof(secondRet), true))
            return 5;
    }
    if (peerRet != secondRet) {
        std::printf("COLLECTIVE_RETRY_R2_MISMATCH rank=%d local=%d peer=%d\n", rank, secondRet, peerRet);
        return 22;
    }

    // Round 3: fault cleared; all PEs succeed together.
    CHECK(aclshmem_finalize());
    if (aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED) {
        std::printf("COLLECTIVE_RETRY_R3_STATUS_FAIL rank=%d status=%d\n", rank, aclshmemx_init_status());
        return 23;
    }
    Verify(second, 2, rank, npes, stream, output, false);

    // Re-init after cleanup succeeds and cleans up normally.
    aclshmemx_uniqueid_t uid2 = ACLSHMEM_UNIQUEID_INITIALIZER;
    if (rank == 0) {
        CHECK(aclshmemx_get_uniqueid(&uid2));
        if (!Transfer(fd, &uid2, sizeof(uid2), true))
            return 5;
    } else if (!Transfer(fd, &uid2, sizeof(uid2), false)) {
        return 5;
    }
    aclshmemx_init_attr_t attr2{};
    CHECK(aclshmemx_set_attr_uniqueid_args(rank, npes, 64ULL << 20, &uid2, &attr2));
    attr2.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
    CHECK(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr2));
    Verify(first, 1, rank, npes, stream, output, true);
    CHECK(aclshmem_finalize());

    CHECK(aclrtFree(output));
    CHECK(aclrtDestroyStream(stream));
    CHECK(dlclose(second.handle));
    CHECK(dlclose(first.handle));
    CHECK(aclrtResetDevice(device));
    CHECK(aclFinalize());
    if (fd >= 0)
        close(fd);
    alarm(0);
    return 0;
}

int StaleInstanceRetryWorker(int device)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    alarm(120);
    auto first = Load(1);
    auto second = Load(2);
    auto multi = Load(3);
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(device));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));
    void* output = nullptr;
    CHECK(aclrtMalloc(&output, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));

    auto instanceRead =
        reinterpret_cast<void (*)(aclrtStream, void*, uint64_t)>(dlsym(multi.handle, "meta_instance_read"));
    if (!instanceRead)
        return 11;

    // Initialize instance A (id=0).
    aclshmemx_uniqueid_t uidA = ACLSHMEM_UNIQUEID_INITIALIZER;
    CHECK(aclshmemx_get_uniqueid(&uidA));
    aclshmemx_uniqueid_t uidB = ACLSHMEM_UNIQUEID_INITIALIZER;
    CHECK(GetDistinctInstanceUid(uidB, UidPort(uidA)));
    aclshmemx_init_attr_t attrA{};
    CHECK(aclshmemx_set_attr_uniqueid_args(0, 1, 64ULL << 20, &uidA, &attrA));
    attrA.instance_id = 0;
    attrA.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
    CHECK(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attrA));
    Verify(first, 1, 0, 1, stream, output, true);

    // Fail A's metadata free once: backend decrements hybm_init_count to 0 and leaves pending cleanup.
    failNextAclrtFreeCount = 1;
    const int failRet = aclshmemx_finalize(0);
    if (failRet == ACLSHMEM_SUCCESS) {
        std::printf("STALE_RETRY_EXPECTED_FAIL_GOT_SUCCESS\n");
        return 30;
    }

    // Initialize a new instance B (id=1): cleans A's pending arena and allocates fresh metadata for B.
    aclshmemx_init_attr_t attrB{};
    CHECK(aclshmemx_set_attr_uniqueid_args(0, 1, 64ULL << 20, &uidB, &attrB));
    attrB.instance_id = 1;
    attrB.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
    CHECK(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attrB));

    auto readInstanceB = [&](uint64_t expectedRoot) -> uint64_t {
        uint64_t state[5] = {};
        instanceRead(stream, output, 1);
        CHECK(aclrtSynchronizeStream(stream));
        CHECK(aclrtMemcpy(state, sizeof(state), output, sizeof(state), ACL_MEMCPY_DEVICE_TO_HOST));
        const bool ok = state[0] != 0 && (expectedRoot == 0 || state[0] == expectedRoot) && state[1] == 0 &&
                        state[2] == 1 && state[3] == state[0] + (64ULL << 10) + (1ULL << 1) * (64ULL << 10) &&
                        state[4] == (1ULL << 1);
        if (!ok) {
            std::printf(
                "STALE_RETRY_INSTANCE_B_MISMATCH root=%lx expected=%lx mype=%lu npes=%lu state=%lx eid=%lu\n", state[0],
                expectedRoot, state[1], state[2], state[3], state[4]);
            std::exit(31);
        }
        return state[0];
    };
    const uint64_t rootB = readInstanceB(0);

    // Retry A's finalize: must complete A without decrementing B's metadata reference or freeing B's memory.
    CHECK(aclshmemx_finalize(0));

    // Switch back to B and verify B's metadata root and symmetric heap operations are still intact.
    CHECK(aclshmemx_instance_ctx_set(1));
    if (readInstanceB(rootB) != rootB) {
        std::printf("STALE_RETRY_ROOT_B_CORRUPTED\n");
        return 31;
    }
    void* symmetric = aclshmem_malloc(64);
    if (!symmetric) {
        std::printf("STALE_RETRY_MALLOC_B_FAILED\n");
        return 32;
    }
    CHECK(aclrtMemset(symmetric, 64, 0, 64));
    aclshmem_barrier_all();
    aclshmem_free(symmetric);

    // Finalize B and verify metadata root is cleared only after B exits.
    CHECK(aclshmemx_finalize(1));
    Verify(second, 2, 0, 1, stream, output, false);

    CHECK(aclrtFree(output));
    CHECK(aclrtDestroyStream(stream));
    CHECK(dlclose(multi.handle));
    CHECK(dlclose(second.handle));
    CHECK(dlclose(first.handle));
    CHECK(aclrtResetDevice(device));
    CHECK(aclFinalize());
    alarm(0);
    return 0;
}

#undef CHECK
} // namespace

extern "C" aclError aclshmem_test_aclrtFree(void* devPtr)
{
    if (failNextAclrtFreeCount > 0) {
        --failNextAclrtFreeCount;
        return ACL_ERROR_INTERNAL_ERROR;
    }
    return aclrtFree(devPtr);
}

TEST(DynamicDeviceAddress, CollectiveFinalizeRetryAfterRepeatedFailure)
{
    if (test_gnpu_num < 2 || test_global_ranks != 2 || test_first_rank != 0) {
        GTEST_SKIP() << "Requires a single-host two-PE run with two available devices";
    }
    if (dlsym(RTLD_DEFAULT, "aclrtGetSymbolAddress") == nullptr) {
        GTEST_SKIP() << "Dynamic metadata requires aclrtGetSymbolAddress";
    }
    ASSERT_EQ(RunTwoRanks(test_first_npu, CollectiveRetryWorker), 0);
}

TEST(DynamicDeviceAddress, StaleInstanceRetryDoesNotReleaseNewInstance)
{
    if (test_gnpu_num < 1 || test_first_rank != 0) {
        GTEST_SKIP() << "Requires at least one available device on rank 0";
    }
    if (dlsym(RTLD_DEFAULT, "aclrtGetSymbolAddress") == nullptr) {
        GTEST_SKIP() << "Dynamic metadata requires aclrtGetSymbolAddress";
    }
    pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        _exit(StaleInstanceRetryWorker(test_first_npu));
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
}
