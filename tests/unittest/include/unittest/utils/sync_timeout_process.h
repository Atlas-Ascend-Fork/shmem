/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLSHMEM_TEST_SYNC_TIMEOUT_PROCESS_H
#define ACLSHMEM_TEST_SYNC_TIMEOUT_PROCESS_H

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <gtest/gtest.h>

namespace sync_timeout_test {
constexpr unsigned kProcessTimeoutSeconds = 45;

struct fault_child_t {
    std::unique_ptr<FILE, decltype(&std::fclose)> log{std::tmpfile(), &std::fclose};
    pid_t pid = -1;
    int status = 0;
    bool done = false;
    ~fault_child_t()
    {
        if (pid > 0 && !done) {
            kill(pid, SIGKILL);
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
            }
        }
    }
};

[[noreturn]] inline void park_fault_peer(int ready_fd)
{
    const char ready = 1;
    if (pwrite(ready_fd, &ready, sizeof(ready), 0) != sizeof(ready)) {
        _exit(10);
    }
    // Keep mappings live until the parent has collected PE0's timeout result.
    while (true)
        pause();
}

template <typename Worker>
void run_fault_children(std::array<fault_child_t, 2>& children, bool missing_peer, bool& released_peer, Worker worker)
{
    // A separate file allows a nonblocking readiness check independent of captured logs.
    std::unique_ptr<FILE, decltype(&std::fclose)> peer_ready{std::tmpfile(), &std::fclose};
    ASSERT_NE(peer_ready.get(), nullptr);
    const int ready_fd = fileno(peer_ready.get());
    for (auto& child : children) {
        ASSERT_NE(child.log.get(), nullptr);
    }
    std::fflush(nullptr);
    for (int rank = 0; rank < 2; ++rank) {
        auto& child = children[rank];
        child.pid = fork();
        ASSERT_GE(child.pid, 0);
        if (child.pid == 0) {
            if (dup2(fileno(child.log.get()), STDOUT_FILENO) < 0 || dup2(fileno(child.log.get()), STDERR_FILENO) < 0) {
                _exit(6);
            }
            worker(rank, ready_fd);
            _exit(7);
        }
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kProcessTimeoutSeconds);
    bool all_done = false;
    while (!all_done && std::chrono::steady_clock::now() < deadline) {
        all_done = true;
        for (auto& child : children) {
            if (!child.done) {
                const auto pid = waitpid(child.pid, &child.status, WNOHANG);
                ASSERT_TRUE(pid >= 0 || errno == EINTR);
                child.done = pid == child.pid;
            }
            all_done = all_done && child.done;
        }
        if (missing_peer && children[0].done && !children[1].done && !released_peer) {
            char ready = 0;
            const auto count = pread(ready_fd, &ready, sizeof(ready), 0);
            ASSERT_TRUE(count >= 0 || errno == EINTR);
            if (count == sizeof(ready) && ready == 1) {
                ASSERT_EQ(kill(children[1].pid, SIGTERM), 0);
                released_peer = true;
            }
        }
        if (!all_done)
            usleep(100000);
    }
    ASSERT_TRUE(all_done) << "fault workers exceeded the process deadline";
}

inline void expect_fault_children(const std::array<fault_child_t, 2>& children, bool missing_peer, bool released_peer)
{
    for (int rank = 0; rank < 2; ++rank) {
        const auto& child = children[rank];
        std::rewind(child.log.get());
        std::string log;
        std::array<char, 4096> buffer{};
        size_t count;
        while ((count = std::fread(buffer.data(), 1, buffer.size(), child.log.get())) != 0) {
            log.append(buffer.data(), count);
        }
        if (missing_peer && rank == 1) {
            ASSERT_TRUE(released_peer) << "PE1 did not confirm stream completion: " << log;
            ASSERT_TRUE(WIFSIGNALED(child.status)) << log;
            EXPECT_EQ(WTERMSIG(child.status), SIGTERM) << log;
            continue;
        }
        ASSERT_TRUE(WIFEXITED(child.status)) << log;
        ASSERT_EQ(WEXITSTATUS(child.status), 0) << log;
    }
}
} // namespace sync_timeout_test

#endif
