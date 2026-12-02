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
#include "init/shmemi_device_capabilities.h"

TEST(DeviceCapabilitiesTest, QueriesOnceAndUsesFallbackOnlyWhenNeeded)
{
    for (int scenario = 0; scenario < 3; ++scenario) {
        SCOPED_TRACE(scenario);
        int device_calls = 0, info_calls = 0, capability_calls = 0;
        uint32_t count = 999;
        const auto status = shm::QueryVectorCoreCount(
            count,
            [&](int32_t* device) {
                ++device_calls;
                *device = 2;
                return ACL_SUCCESS;
            },
            [&](int32_t device, auto, int64_t* value) {
                EXPECT_EQ(device, 2);
                ++info_calls;
                *value = scenario == 0 ? 64 : 0;
                return scenario == 0 ? ACL_SUCCESS : static_cast<aclError>(1);
            },
            [&](int32_t device, auto, int64_t* value) {
                EXPECT_EQ(device, 2);
                ++capability_calls;
                *value = scenario == 1 ? 48 : 0;
                return scenario == 2 ? static_cast<aclError>(1) : ACL_SUCCESS;
            });
        EXPECT_EQ(status, scenario == 2 ? ACLSHMEM_INNER_ERROR : ACLSHMEM_SUCCESS);
        EXPECT_EQ(count, scenario == 0 ? 64U : scenario == 1 ? 48U : 0U);
        EXPECT_EQ(device_calls, 1);
        EXPECT_EQ(info_calls, 1);
        EXPECT_EQ(capability_calls, scenario == 0 ? 0 : 1);
    }
}

TEST(DeviceCapabilitiesTest, RejectsDeviceFailureWithoutQueryingCapabilities)
{
    uint32_t count = 1;
    int calls = 0;
    EXPECT_EQ(
        shm::QueryVectorCoreCount(
            count, [](int32_t*) { return ACLSHMEM_INNER_ERROR; },
            [&](int32_t, auto, int64_t*) {
                ++calls;
                return ACL_SUCCESS;
            },
            [&](int32_t, auto, int64_t*) {
                ++calls;
                return ACL_SUCCESS;
            }),
        ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(count, 0U);
    EXPECT_EQ(calls, 0);
}
