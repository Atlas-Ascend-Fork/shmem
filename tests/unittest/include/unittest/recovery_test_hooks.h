/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLSHMEM_UNITTEST_RECOVERY_TEST_HOOKS_H
#define ACLSHMEM_UNITTEST_RECOVERY_TEST_HOOKS_H

#include <cstdint>

namespace shm {
namespace test {

struct RecoveryTestHooks {
    bool fail_precheck{false};
    bool throw_on_create{false};
    bool fail_close_device{false};
    int32_t close_device_status{0};
    bool fail_register_mr{false};
    int32_t register_mr_status{0};
    bool fail_connect{false};
    int32_t connect_status{0};
    bool fail_publish{false};
    int32_t publish_status{0};
    bool fail_backend_release{false};

    bool open_device_called{false};
    uint32_t close_calls{0};
    uint32_t register_calls{0};
    uint32_t rdma_connects{0};
    uint32_t publish_calls{0};
    bool failure_injected{false};
};

RecoveryTestHooks& recovery_test_hooks();
void reset_recovery_test_hooks();

// Enable transport instrumentation for a selected RECONNECT test on this PE.
// The scope must start before the instance is initialized and cover its finalization.
class ScopedReconnectTestHooks {
public:
    ScopedReconnectTestHooks();
    ~ScopedReconnectTestHooks();
    ScopedReconnectTestHooks(const ScopedReconnectTestHooks&) = delete;
    ScopedReconnectTestHooks& operator=(const ScopedReconnectTestHooks&) = delete;
};

} // namespace test
} // namespace shm

#endif // ACLSHMEM_UNITTEST_RECOVERY_TEST_HOOKS_H
