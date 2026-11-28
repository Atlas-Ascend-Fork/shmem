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
#include "init/shmemi_init.h"

TEST(RuntimeQpPolicyTest, InstanceTrimmingPreservesProcessPolicy)
{
    shm::transport::UdmaQpConfig preset{};
    preset.qpNum = 8;
    preset.netLayerPolicy = {{0, 1}, {7, 0}};
    const auto a = aclshmemi_make_udma_qp_config(preset, 4, false);
    EXPECT_EQ(a.qpNum, 4U);
    EXPECT_EQ(a.netLayerPolicy.count(7), 0U);
    const auto b = aclshmemi_make_udma_qp_config(preset, 8, true);
    EXPECT_EQ(b.qpNum, 8U);
    EXPECT_EQ(b.netLayerPolicy.at(7), 0U);
    EXPECT_EQ(preset.qpNum, 8U);
    EXPECT_EQ(preset.netLayerPolicy.size(), 2U);
    EXPECT_FALSE(preset.sharedJettyEnabled);
    EXPECT_TRUE(b.sharedJettyEnabled);
}
