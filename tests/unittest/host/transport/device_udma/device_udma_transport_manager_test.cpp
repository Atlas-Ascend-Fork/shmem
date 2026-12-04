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

#include "device_udma_transport_manager.h"
#include "host/shmem_host_def.h"

namespace shm {
namespace transport {
namespace device {

#if defined(ACLSHMEM_RELAY_SUPPORT)
TEST(UdmaTransportManagerTest, RejectsExplicitBitmapBeforeOpeningDevice)
{
    UdmaTransportManager manager;
    TransportOptions options{};
    options.udmaQpConfig.qpNum = 4;
    options.udmaQpConfig.qpBitmap.specified = true;
    options.udmaQpConfig.qpBitmap.peerCount = 2;
    options.udmaQpConfig.qpBitmap.wordsPerPeer = 1;
    options.udmaQpConfig.qpBitmap.words = {0, 5};
    EXPECT_EQ(manager.OpenDevice(options), ACLSHMEM_NOT_SUPPORTED);
}

#endif

TEST(UdmaTransportManagerTest, RejectsInvalidQpCountBeforeOpeningDevice)
{
    UdmaTransportManager manager;
    TransportOptions options{};

    options.udmaQpConfig.qpNum = 0;
    EXPECT_EQ(manager.OpenDevice(options), ACLSHMEM_INVALID_VALUE);

    options.udmaQpConfig.qpNum = ACLSHMEM_MAX_QP_NUM + 1;
    EXPECT_EQ(manager.OpenDevice(options), ACLSHMEM_INVALID_VALUE);
}

#if defined(ACLSHMEM_RELAY_SUPPORT)
TEST(UdmaTransportManagerTest, RejectsMultipleQpsInRelayModeBeforeOpeningDevice)
{
    UdmaTransportManager manager;
    TransportOptions options{};
    options.udmaQpConfig.qpNum = 2;

    EXPECT_EQ(manager.OpenDevice(options), ACLSHMEM_NOT_SUPPORTED);
}

TEST(UdmaTransportManagerTest, RejectsSharedJettyInRelayModeBeforeOpeningDevice)
{
    // Relay routing resolves one jetty per (actual_pe, relay_pe) slot and cannot honor the
    // group-wide queue-state semantics shared jetty implies, so the combination is rejected
    // before any resource is opened (qpNum stays at the relay-supported 1).
    UdmaTransportManager manager;
    TransportOptions options{};
    options.udmaQpConfig.qpNum = 1;
    options.udmaQpConfig.sharedJettyEnabled = true;

    EXPECT_EQ(manager.OpenDevice(options), ACLSHMEM_NOT_SUPPORTED);
}
#endif

} // namespace device
} // namespace transport
} // namespace shm
