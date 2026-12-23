/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include "transport/device_rdma/device_rdma_transport_manager.h"

namespace shm {
namespace transport {
namespace device {
class RdmaRaLifecycleTest : public ::testing::Test {
protected:
    using Manager = RdmaTransportManager;
    static constexpr uint32_t DEVICE = 12345;
    void TearDown() override { Manager::raInstances_.erase(DEVICE); }

    static void CheckReleasedHandle()
    {
        auto& state = Manager::raInstances_[DEVICE];
        state.reinitialize = true;
        void* handle = reinterpret_cast<void*>(1);
        bool referenced = true;
        EXPECT_FALSE(Manager::TryGetRdmaHandleAndReferenceManagedRa(DEVICE, handle, referenced));
        EXPECT_EQ(handle, nullptr);
        EXPECT_FALSE(referenced);
        Manager::ResetOpenDeviceState(DEVICE);
        EXPECT_TRUE(Manager::raInstances_.at(DEVICE).reinitialize);
    }

    static void CheckFailedDeinit()
    {
        auto& state = Manager::raInstances_[DEVICE];
        state.deinitFailed = true;
        state.selfOwned = true;
        state.rdmaHandle = reinterpret_cast<void*>(1);
        Manager::ResetOpenDeviceState(DEVICE);
        ASSERT_TRUE(Manager::raInstances_.at(DEVICE).deinitFailed);
        EXPECT_FALSE(Manager::RaInit(DEVICE));
        void* handle = reinterpret_cast<void*>(1);
        bool referenced = true;
        EXPECT_FALSE(Manager::TryGetRdmaHandleAndReferenceManagedRa(DEVICE, handle, referenced));
        EXPECT_EQ(handle, nullptr);
        EXPECT_FALSE(referenced);
        Manager manager;
        net_addr_t ip{};
        EXPECT_FALSE(manager.PrepareOpenDevice(0, DEVICE, 2, ip, handle));
    }
};
TEST_F(RdmaRaLifecycleTest, ReleasedRaCannotReuseResidualHandle) { CheckReleasedHandle(); }
TEST_F(RdmaRaLifecycleTest, FailedDeinitRemainsUnusable) { CheckFailedDeinit(); }
} // namespace device
} // namespace transport
} // namespace shm
