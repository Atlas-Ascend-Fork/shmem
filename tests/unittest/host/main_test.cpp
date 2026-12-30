/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <csignal>
#include <iostream>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unistd.h>
#include <vector>
#include "acl/acl.h"
#include "shmem.h"
#include "shmemi_host_common.h"
#include "unittest_main_test.h"

int test_global_ranks;
int test_gnpu_num;
char test_global_ipport[ACLSHMEM_MAX_IP_PORT_LEN];
int test_first_rank;
int test_first_npu;
static char g_ipport[ACLSHMEM_MAX_IP_PORT_LEN] = {0};
aclshmemx_uniqueid_t default_flag_uid;
int32_t test_set_attr(
    int32_t my_pe, int32_t n_pes, uint64_t local_mem_size, const char* ip_port, aclshmemx_init_attr_t* attributes)
{
    SHM_ASSERT_RETURN(local_mem_size <= ACLSHMEM_MAX_LOCAL_SIZE, ACLSHMEM_INVALID_VALUE);
    SHM_ASSERT_RETURN(n_pes <= ACLSHMEM_MAX_PES, ACLSHMEM_INVALID_VALUE);
    SHM_ASSERT_RETURN(my_pe < ACLSHMEM_MAX_PES, ACLSHMEM_INVALID_VALUE);
    size_t ip_len = 0;
    if (ip_port != nullptr) {
        ip_len = std::min(strlen(ip_port), sizeof(g_ipport) - 1);

        std::copy_n(ip_port, ip_len, attributes->ip_port);
        if (attributes->ip_port[0] == '\0') {
            SHM_LOG_ERROR("my_pe:" << my_pe << " ip_port is nullptr!");
            return ACLSHMEM_INVALID_VALUE;
        }
    } else {
        SHM_LOG_WARN("init with my_pe:" << my_pe << " ip_port is nullptr!");
    }

    // Field-wise assignment only: never overwrite option_attr wholesale — that clobbers the
    // version written by the header's default member initializer, silently dropping
    // runtime_config (legacy-layout decode). version stays untouched (0 from a memset-zeroed
    // attr is a valid legacy value; the NSDMI 0x200B8 survives on normally-declared attrs).
    attributes->my_pe = my_pe;
    attributes->n_pes = n_pes;
    attributes->ip_port[ip_len] = '\0';
    attributes->local_mem_size = local_mem_size;
    attributes->option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
    attributes->option_attr.shm_init_timeout = DEFAULT_TIMEOUT;
    attributes->option_attr.shm_create_timeout = DEFAULT_TIMEOUT;
    attributes->option_attr.control_operation_timeout = DEFAULT_TIMEOUT;
    attributes->comm_args = reinterpret_cast<void*>(&default_flag_uid);
    aclshmemx_uniqueid_t* uid_args = (aclshmemx_uniqueid_t*)(attributes->comm_args);

    return ACLSHMEM_SUCCESS;
}

void test_init(int rank_id, int n_ranks, uint64_t local_mem_size, aclrtStream* st)
{
    test_init(rank_id, n_ranks, local_mem_size, st, 0);
}

void test_init(int rank_id, int n_ranks, uint64_t local_mem_size, aclrtStream* st, uint32_t sync_timeout_us)
{
    *st = nullptr;
    int status = 0;
    if (n_ranks != (n_ranks & (~(static_cast<unsigned int>(n_ranks) - 1)))) {
        std::cout << "[TEST] input rank_size: " << n_ranks << " is not the power of 2" << std::endl;
        status = -1;
    }
    EXPECT_EQ(status, 0);
    EXPECT_EQ(aclInit(nullptr), 0);
    int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclrtStream stream = nullptr;
    EXPECT_EQ(status = aclrtCreateStream(&stream), 0);
    EXPECT_EQ(status = aclshmemx_set_conf_store_tls(false, nullptr, 0), 0);

    aclshmemx_init_attr_t attributes;

    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);

    attributes.timeout_config.sync_timeout_us = sync_timeout_us;
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);

    EXPECT_EQ(status, 0);
    *st = stream;
}

void test_cross_init(int pe_id, int n_pes, uint64_t local_mem_size, aclrtStream* st)
{
    *st = nullptr;
    int status = 0;
    if (n_pes != (n_pes & (~(static_cast<unsigned int>(n_pes) - 1)))) {
        std::cout << "[TEST] input pe_size: " << n_pes << " is not the power of 2" << std::endl;
        status = -1;
    }
    EXPECT_EQ(status, 0);
    EXPECT_EQ(aclInit(nullptr), 0);
    int32_t device_id = pe_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclrtStream stream = nullptr;
    EXPECT_EQ(status = aclrtCreateStream(&stream), 0);
    EXPECT_EQ(status = aclshmemx_set_conf_store_tls(false, nullptr, 0), 0);

    aclshmemx_init_attr_t attributes;
    test_set_attr(pe_id, n_pes, local_mem_size, test_global_ipport, &attributes);
    attributes.option_attr.data_op_engine_type =
        static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_ROCE);
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);

    EXPECT_EQ(status, 0);
    *st = stream;
}

void test_multi_instance_init(int pe_id, int n_pes, uint64_t local_mem_size, aclrtStream* st, int inst_count)
{
    *st = nullptr;
    int status = 0;
    if (n_pes != (n_pes & (~(static_cast<unsigned int>(n_pes) - 1)))) {
        std::cout << "[TEST] input pe_size: " << n_pes << " is not the power of 2" << std::endl;
        status = -1;
    }
    EXPECT_EQ(status, 0);
    EXPECT_EQ(aclInit(nullptr), 0);
    int32_t device_id = pe_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclrtStream stream = nullptr;
    EXPECT_EQ(status = aclrtCreateStream(&stream), 0);
    EXPECT_EQ(status = aclshmemx_set_conf_store_tls(false, nullptr, 0), 0);

    // 创建inst_count个shmem实例，用于UT内切换
    for (int i = 0; i < inst_count; i++) {
        aclshmemx_init_attr_t attributes;
        const char* ipport = "tcp://127.0.0.1:0";
        test_set_attr(pe_id, n_pes, local_mem_size, ipport, &attributes);
        attributes.option_attr.data_op_engine_type = static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE);

        // 起始ID为1
        uint64_t INSTANCE_ID = (1 + i);
        attributes.instance_id = INSTANCE_ID;
        attributes.comm_args = nullptr;
        status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);

        EXPECT_EQ(status, 0);
    }

    *st = stream;
}

static int32_t test_transport_init_with_va_gap(
    int rank_id, int n_ranks, uint64_t local_mem_size, data_op_engine_type_t engine, size_t va_gap_size,
    aclrtStream* st, void** va_gap, uint32_t sync_timeout_us = 0)
{
    *st = nullptr;
    *va_gap = nullptr;
    int status = 0;
    if (n_ranks != (n_ranks & (~(static_cast<unsigned int>(n_ranks) - 1)))) {
        std::cout << "[TEST] input rank_size: " << n_ranks << " is not the power of 2" << std::endl;
        status = -1;
    }
    EXPECT_EQ(status, 0);
    EXPECT_EQ(aclInit(nullptr), 0);
    int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclrtStream stream = nullptr;
    EXPECT_EQ(status = aclrtCreateStream(&stream), 0);
    if (va_gap_size != 0) {
        EXPECT_EQ(status = aclrtReserveMemAddress(va_gap, va_gap_size, 0, nullptr, 0), ACL_SUCCESS);
    }
    EXPECT_EQ(status = aclshmemx_set_conf_store_tls(false, nullptr, 0), 0);
    aclshmemx_init_attr_t attributes;

    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);

    attributes.option_attr.data_op_engine_type = engine;
    attributes.timeout_config.sync_timeout_us = sync_timeout_us;
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);

    EXPECT_EQ(status, 0);
    *st = stream;
    return status;
}

int32_t test_rdma_init(int rank_id, int n_ranks, uint64_t local_mem_size, aclrtStream* st)
{
    return test_rdma_init(rank_id, n_ranks, local_mem_size, st, 0);
}

int32_t test_rdma_init(int rank_id, int n_ranks, uint64_t local_mem_size, aclrtStream* st, uint32_t sync_timeout_us)
{
    void* va_gap = nullptr;
    return test_transport_init_with_va_gap(
        rank_id, n_ranks, local_mem_size, ACLSHMEM_DATA_OP_ROCE, 0, st, &va_gap, sync_timeout_us);
}

int32_t test_rdma_init_with_va_gap(
    int rank_id, int n_ranks, uint64_t local_mem_size, size_t va_gap_size, aclrtStream* st, void** va_gap)
{
    return test_transport_init_with_va_gap(
        rank_id, n_ranks, local_mem_size, ACLSHMEM_DATA_OP_ROCE, va_gap_size, st, va_gap);
}

int32_t test_sdma_init(int rank_id, int n_ranks, uint64_t local_mem_size, aclrtStream* st)
{
    *st = nullptr;
    int status = 0;
    if (n_ranks != (n_ranks & (~(static_cast<unsigned int>(n_ranks) - 1)))) {
        std::cout << "[TEST] input rank_size: " << n_ranks << " is not the power of 2" << std::endl;
        status = -1;
    }
    EXPECT_EQ(status, 0);
    EXPECT_EQ(aclInit(nullptr), 0);
    int32_t device_id = rank_id % test_gnpu_num + test_first_npu;
    EXPECT_EQ(status = aclrtSetDevice(device_id), 0);
    aclrtStream stream = nullptr;
    EXPECT_EQ(status = aclrtCreateStream(&stream), 0);
    EXPECT_EQ(status = aclshmemx_set_conf_store_tls(false, nullptr, 0), 0);
    aclshmemx_init_attr_t attributes;

    test_set_attr(rank_id, n_ranks, local_mem_size, test_global_ipport, &attributes);

    attributes.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_SDMA;
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);

    EXPECT_EQ(status, 0);
    *st = stream;
    return status;
}

int32_t test_udma_init(int rank_id, int n_ranks, uint64_t local_mem_size, aclrtStream* st)
{
    void* va_gap = nullptr;
    return test_transport_init_with_va_gap(rank_id, n_ranks, local_mem_size, ACLSHMEM_DATA_OP_UDMA, 0, st, &va_gap);
}

int32_t test_udma_init_with_va_gap(
    int rank_id, int n_ranks, uint64_t local_mem_size, size_t va_gap_size, aclrtStream* st, void** va_gap)
{
    return test_transport_init_with_va_gap(
        rank_id, n_ranks, local_mem_size, ACLSHMEM_DATA_OP_UDMA, va_gap_size, st, va_gap);
}

void test_finalize(aclrtStream stream, int device_id)
{
    int status = aclshmem_finalize();
    EXPECT_EQ(status, 0);
    EXPECT_EQ(aclrtDestroyStream(stream), 0);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

void test_multi_instance_finalize(aclrtStream stream, int device_id, int inst_count)
{
    // 多实例销毁
    for (int i = 0; i < inst_count; i++) {
        uint64_t INSTANCE_ID = (1 + i);
        int status = aclshmemx_finalize(INSTANCE_ID);
        EXPECT_EQ(status, 0);
    }

    EXPECT_EQ(aclrtDestroyStream(stream), 0);
    EXPECT_EQ(aclrtResetDevice(device_id), 0);
    EXPECT_EQ(aclFinalize(), 0);
}

const std::string& get_multi_instance_port_range()
{
    // Generate once in the launcher process. ScopedEnv sets it before fork, so
    // every rank in this UT run inherits the same range while concurrent runs
    // are unlikely to select the same instance ports.
    static const std::string port_range = []() {
        constexpr uint32_t first_port = 20000;
        // Keep instance ports out of the Linux ephemeral port range (32768-60999 by default). A rank
        // that retries connect() before the server listens can otherwise be given its own target
        // port as source port, connect to itself and leave the port busy for the server's bind().
        constexpr uint32_t last_port = 32767;
        constexpr uint32_t max_instance_id = 1023;
        constexpr uint32_t start_port_count = last_port - first_port - max_instance_id + 1;
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        const uint64_t seed = static_cast<uint64_t>(now) ^ (static_cast<uint64_t>(getpid()) << 32);
        std::mt19937_64 generator(seed);
        const char* port_separator = std::strrchr(test_global_ipport, ':');
        const uint32_t bootstrap_port =
            port_separator == nullptr ? 0 : static_cast<uint32_t>(std::strtoul(port_separator + 1, nullptr, 10));
        uint32_t start_port;
        do {
            start_port = first_port + generator() % start_port_count;
        } while (bootstrap_port >= start_port && bootstrap_port <= start_port + max_instance_id);
        return std::to_string(start_port) + ":" + std::to_string(start_port + max_instance_id);
    }();
    return port_range;
}

[[noreturn]] static void terminate_child_process(int sig)
{
    // Restore default disposition so a signal handler installed by a third-party library
    // cannot swallow SIGUSR1/SIGUSR2 and let the forked worker return into GoogleTest.
    std::signal(sig, SIG_DFL);
    std::raise(sig);
    _exit(127);
}

void test_mutil_task(std::function<void(int, int, uint64_t)> func, uint64_t local_mem_size, int process_count)
{
    constexpr int child_skipped = 77;
    pid_t pids[process_count];
    for (int i = 0; i < process_count; ++i) {
        pids[i] = fork();
        if (pids[i] < 0) {
            std::cout << "fork failed ! " << pids[i] << std::endl;
        } else if (pids[i] == 0) {
            func(i + test_first_rank, test_global_ranks, local_mem_size);
            if (!::testing::Test::HasFailure() && ::testing::Test::IsSkipped()) {
                _exit(child_skipped);
            }
            terminate_child_process(::testing::Test::HasFailure() ? SIGUSR2 : SIGUSR1);
        }
    }
    int skipped = 0;
    for (int i = 0; i < process_count; ++i) {
        if (pids[i] < 0) {
            ADD_FAILURE() << "Could not start PE " << i + test_first_rank;
            continue;
        }
        int status = 0;
        pid_t waited;
        do {
            waited = waitpid(pids[i], &status, 0);
        } while (waited < 0 && errno == EINTR);
        if (waited < 0) {
            ADD_FAILURE() << "Could not wait for PE " << i + test_first_rank;
        } else if (WIFEXITED(status)) {
            const int code = WEXITSTATUS(status);
            if (code == child_skipped) {
                ++skipped;
            } else {
                ADD_FAILURE() << "PE " << i + test_first_rank << " exited unexpectedly with code " << code;
            }
        } else if (WIFSIGNALED(status)) {
            const int sig = WTERMSIG(status);
            if (sig == SIGUSR2) {
                ADD_FAILURE() << "PE " << i + test_first_rank << " reported a GoogleTest failure (SIGUSR2)";
            } else if (sig != SIGUSR1) {
                ADD_FAILURE() << "PE " << i + test_first_rank << " terminated by signal " << sig;
            }
        } else {
            ADD_FAILURE() << "PE " << i + test_first_rank << " returned unexpected wait status " << status;
        }
    }
    if (!::testing::Test::HasFailure() && skipped > 0) {
        ASSERT_EQ(skipped, process_count) << "Only some local PEs skipped the test";
        GTEST_SKIP() << "All local PEs skipped the test";
    }
}

static ssize_t read_full(int fd, void* buf, size_t count)
{
    size_t total = 0;
    while (total < count) {
        ssize_t n = read(fd, static_cast<char*>(buf) + total, count - total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (n == 0) {
            return static_cast<ssize_t>(total);
        }
        total += static_cast<size_t>(n);
    }
    return static_cast<ssize_t>(total);
}

static ssize_t write_full(int fd, const void* buf, size_t count)
{
    size_t total = 0;
    while (total < count) {
        ssize_t n = write(fd, static_cast<const char*>(buf) + total, count - total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        total += static_cast<size_t>(n);
    }
    return static_cast<ssize_t>(total);
}

void test_mutil_task_with_uid(
    std::function<void(int, int, uint64_t, aclshmemx_uniqueid_t&)> func, uint64_t local_mem_size, int process_count)
{
    if (process_count == 0) {
        return;
    }

    pid_t pids[process_count];
    int status[process_count];

    std::vector<std::array<int, 2>> dist_pipes(process_count);
    std::array<int, 2> uid_pipe;
    if (pipe(uid_pipe.data()) != 0) {
        ADD_FAILURE() << "pipe(uid_pipe) failed: " << strerror(errno);
        return;
    }

    for (int i = 0; i < process_count; ++i) {
        if (pipe(dist_pipes[i].data()) != 0) {
            ADD_FAILURE() << "pipe(dist_pipes[" << i << "]) failed: " << strerror(errno);
            close(uid_pipe[0]);
            close(uid_pipe[1]);
            for (int k = 0; k < i; ++k) {
                close(dist_pipes[k][0]);
                close(dist_pipes[k][1]);
                kill(pids[k], SIGKILL);
                waitpid(pids[k], &status[k], 0);
            }
            return;
        }
        pids[i] = fork();
        if (pids[i] < 0) {
            ADD_FAILURE() << "fork[" << i << "] failed: " << strerror(errno);
            close(uid_pipe[0]);
            close(uid_pipe[1]);
            for (int k = 0; k <= i; ++k) {
                close(dist_pipes[k][0]);
                close(dist_pipes[k][1]);
            }
            for (int k = 0; k < i; ++k) {
                kill(pids[k], SIGKILL);
                waitpid(pids[k], &status[k], 0);
            }
            return;
        }
        if (pids[i] == 0) {
            close(uid_pipe[0]);
            for (int j = 0; j < process_count; ++j) {
                close(dist_pipes[j][1]);
                if (j != i) {
                    close(dist_pipes[j][0]);
                }
            }

            aclshmemx_uniqueid_t uid{};
            if (i == 0) {
                // Inherit the per-run session endpoint configured by the launcher.
                int ret = aclshmemx_get_uniqueid(&uid);
                if (ret != ACLSHMEM_SUCCESS || uid.version != ACLSHMEM_UNIQUEID_VERSION) {
                    ret = (ret != ACLSHMEM_SUCCESS) ? ret : ACLSHMEM_INVALID_VALUE;
                }
                if (write_full(uid_pipe[1], &ret, sizeof(ret)) != sizeof(ret) ||
                    write_full(uid_pipe[1], &uid, sizeof(uid)) != sizeof(uid)) {
                    close(uid_pipe[1]);
                    terminate_child_process(SIGUSR2);
                }
                close(uid_pipe[1]);
                func(i + test_first_rank, test_global_ranks, local_mem_size, uid);
                terminate_child_process(::testing::Test::HasFailure() ? SIGUSR2 : SIGUSR1);
            }
            close(uid_pipe[1]);

            if (read_full(dist_pipes[i][0], &uid, sizeof(uid)) != sizeof(uid)) {
                close(dist_pipes[i][0]);
                terminate_child_process(SIGUSR2);
            }
            close(dist_pipes[i][0]);

            func(i + test_first_rank, test_global_ranks, local_mem_size, uid);
            terminate_child_process(::testing::Test::HasFailure() ? SIGUSR2 : SIGUSR1);
        }
    }

    close(uid_pipe[1]);
    close(dist_pipes[0][1]);
    for (int i = 0; i < process_count; ++i) {
        close(dist_pipes[i][0]);
    }

    aclshmemx_uniqueid_t uid{};
    int get_uid_ret = ACLSHMEM_SUCCESS;
    if (read_full(uid_pipe[0], &get_uid_ret, sizeof(get_uid_ret)) != sizeof(get_uid_ret) ||
        read_full(uid_pipe[0], &uid, sizeof(uid)) != sizeof(uid)) {
        ADD_FAILURE() << "read uid_pipe failed: " << strerror(errno);
        close(uid_pipe[0]);
        for (int i = 1; i < process_count; ++i) {
            close(dist_pipes[i][1]);
        }
        for (int i = 0; i < process_count; ++i) {
            kill(pids[i], SIGKILL);
            waitpid(pids[i], &status[i], 0);
        }
        return;
    }
    close(uid_pipe[0]);

    if (get_uid_ret != ACLSHMEM_SUCCESS) {
        ADD_FAILURE() << "aclshmemx_get_uniqueid failed in rank 0, ret=" << get_uid_ret;
        for (int i = 1; i < process_count; ++i) {
            close(dist_pipes[i][1]);
        }
        for (int i = 0; i < process_count; ++i) {
            kill(pids[i], SIGKILL);
            waitpid(pids[i], &status[i], 0);
        }
        return;
    }

    for (int i = 1; i < process_count; ++i) {
        if (write_full(dist_pipes[i][1], &uid, sizeof(uid)) != sizeof(uid)) {
            ADD_FAILURE() << "write dist_pipes[" << i << "] failed: " << strerror(errno);
            close(dist_pipes[i][1]);
            for (int k = i + 1; k < process_count; ++k) {
                close(dist_pipes[k][1]);
            }
            for (int k = 0; k < process_count; ++k) {
                kill(pids[k], SIGKILL);
            }
            for (int k = 0; k < process_count; ++k) {
                waitpid(pids[k], &status[k], 0);
            }
            return;
        }
        close(dist_pipes[i][1]);
    }

    for (int i = 0; i < process_count; ++i) {
        pid_t pid_ret = waitpid(pids[i], &status[i], 0);
        if (pid_ret == -1) {
            ADD_FAILURE() << "waitpid[" << i << "] failed: " << strerror(errno);
            continue;
        }
        if (WIFSIGNALED(status[i])) {
            int sig = WTERMSIG(status[i]);
            if (sig != SIGUSR1) {
                FAIL();
            }
        } else {
            FAIL();
        }
    }
}

// UID init/finalize loop helper.  In each iteration rank 0 calls
// aclshmemx_get_uniqueid() to obtain a fresh UID (with a fresh socket fd
// and magic), then distributes it to the other ranks through
// pre-created pipes.  All ranks call func(), barrier, then finalize.
void test_mutil_task_uid_loop(
    std::function<void(int, int, uint64_t, aclshmemx_uniqueid_t&)> func, uint64_t local_mem_size, int process_count,
    int loop_count)
{
    if (process_count == 0) {
        return;
    }

    pid_t pids[process_count];
    int status[process_count];

    // pipes for rank-0 → other-ranks UID distribution (intra-iteration)
    std::vector<std::array<int, 2>> uid_to_rank(process_count);
    for (int i = 1; i < process_count; ++i) {
        if (pipe(uid_to_rank[i].data()) != 0) {
            ADD_FAILURE() << "pipe(uid_to_rank[" << i << "]) failed: " << strerror(errno);
            return;
        }
    }

    for (int i = 0; i < process_count; ++i) {
        pids[i] = fork();
        if (pids[i] < 0) {
            ADD_FAILURE() << "fork[" << i << "] failed: " << strerror(errno);
            for (int k = 0; k < i; ++k) {
                kill(pids[k], SIGKILL);
                waitpid(pids[k], &status[k], 0);
            }
            for (int j = 1; j < process_count; ++j) {
                close(uid_to_rank[j][0]);
                close(uid_to_rank[j][1]);
            }
            return;
        }
        if (pids[i] == 0) {
            // --- child ---
            if (i == 0) {
                // Inherit the per-run session endpoint configured by the launcher.
                for (int j = 1; j < process_count; ++j) {
                    close(uid_to_rank[j][0]);
                }
            } else {
                for (int j = 1; j < process_count; ++j) {
                    if (j == i) {
                        close(uid_to_rank[j][1]);
                    } else {
                        close(uid_to_rank[j][0]);
                        close(uid_to_rank[j][1]);
                    }
                }
            }

            int32_t device_id = i % test_gnpu_num + test_first_npu;
            aclInit(nullptr);
            aclrtSetDevice(device_id);
            aclshmemx_set_conf_store_tls(false, nullptr, 0);

            for (int loop = 0; loop < loop_count; ++loop) {
                aclshmemx_uniqueid_t uid{};
                if (i == 0) {
                    int ret = aclshmemx_get_uniqueid(&uid);
                    if (ret != ACLSHMEM_SUCCESS || uid.version != ACLSHMEM_UNIQUEID_VERSION) {
                        terminate_child_process(SIGUSR2);
                    }
                    for (int j = 1; j < process_count; ++j) {
                        if (write_full(uid_to_rank[j][1], &uid, sizeof(uid)) != sizeof(uid)) {
                            terminate_child_process(SIGUSR2);
                        }
                    }
                } else {
                    if (read_full(uid_to_rank[i][0], &uid, sizeof(uid)) != sizeof(uid)) {
                        terminate_child_process(SIGUSR2);
                    }
                }
                func(i + test_first_rank, test_global_ranks, local_mem_size, uid);
            }

            aclrtResetDevice(device_id);
            aclFinalize();

            if (i == 0) {
                for (int j = 1; j < process_count; ++j) {
                    close(uid_to_rank[j][1]);
                }
            } else {
                close(uid_to_rank[i][0]);
            }
            terminate_child_process(::testing::Test::HasFailure() ? SIGUSR2 : SIGUSR1);
        }
    }

    for (int j = 1; j < process_count; ++j) {
        close(uid_to_rank[j][0]);
        close(uid_to_rank[j][1]);
    }

    for (int i = 0; i < process_count; ++i) {
        pid_t pid_ret = waitpid(pids[i], &status[i], 0);
        if (pid_ret == -1) {
            ADD_FAILURE() << "waitpid[" << i << "] failed: " << strerror(errno);
            continue;
        }
        if (WIFSIGNALED(status[i])) {
            int sig = WTERMSIG(status[i]);
            if (sig != SIGUSR1) {
                FAIL();
            }
        } else {
            FAIL();
        }
    }
}

int main(int argc, char** argv)
{
    int idx = 1;
    test_global_ranks = std::atoi(argv[idx++]);
    std::copy_n(argv[idx++], ACLSHMEM_MAX_IP_PORT_LEN - 1, test_global_ipport);
    test_global_ipport[ACLSHMEM_MAX_IP_PORT_LEN - 1] = '\0';
    test_gnpu_num = std::atoi(argv[idx++]);
    test_first_rank = std::atoi(argv[idx++]);
    test_first_npu = std::atoi(argv[idx++]);

    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
