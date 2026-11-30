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
#include <cstdint>
#include <fstream>
#include "aclshmemi_server_identity.h"

namespace shm {
namespace topo {

namespace {
constexpr int PHY_ID = 3;

dcmi_spod_info ValidSpod()
{
    dcmi_spod_info spod{};
    spod.super_pod_id = 7;
    spod.server_index = 9;
    return spod;
}
} // namespace

// The aclshmemi_topo_unittest target links mock_hal.cpp, so the production HAL object
// is not under test here. aclshmemi_server_identity.cpp is compiled from real sources
// and the SPOD query is injected, which keeps the boot-ID fallback under test.
TEST(ServerIdentityTest, UsesSpodIdentityWhenDriverReportsValidFields)
{
    const auto identity = aclshmemi_resolve_server_identity(PHY_ID, [](int, dcmi_spod_info* spod) {
        *spod = ValidSpod();
        return 0;
    });
    ASSERT_TRUE(identity.has_value());
    EXPECT_EQ(*identity, "sp_7_srv_9");
}

TEST(ServerIdentityTest, FallsBackToOsBootIdWhenSpodUnavailable)
{
    std::ifstream file("/proc/sys/kernel/random/boot_id");
    std::string bootId;
    ASSERT_TRUE(static_cast<bool>(file >> bootId));
    ASSERT_FALSE(bootId.empty());

    const auto identity = aclshmemi_resolve_server_identity(PHY_ID, [](int, dcmi_spod_info*) { return -1; });
    ASSERT_TRUE(identity.has_value());
    EXPECT_EQ(*identity, "os_" + bootId);
}

TEST(ServerIdentityTest, RejectsInvalidSpodFields)
{
    dcmi_spod_info spod{};
    spod.super_pod_id = UINT32_MAX; // invalid marker
    spod.server_index = 9;
    const auto identity = aclshmemi_resolve_server_identity(PHY_ID, [&spod](int, dcmi_spod_info* out) {
        *out = spod;
        return 0;
    });
    // Invalid SPOD fields fall through to the OS boot ID, so every PE on the same
    // machine still derives one shared identity.
    ASSERT_TRUE(identity.has_value());
    EXPECT_EQ(identity->substr(0, 3), "os_");
}

TEST(ServerIdentityTest, RejectsInvalidServerIndex)
{
    dcmi_spod_info spod{};
    spod.super_pod_id = 7;
    spod.server_index = UINT16_MAX; // invalid marker
    const auto identity = aclshmemi_resolve_server_identity(PHY_ID, [&spod](int, dcmi_spod_info* out) {
        *out = spod;
        return 0;
    });
    ASSERT_TRUE(identity.has_value());
    EXPECT_EQ(identity->substr(0, 3), "os_");
}

} // namespace topo
} // namespace shm
