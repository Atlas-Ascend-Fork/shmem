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

#include "transport/device_rdma/device_rdma_helper.h"

namespace {
namespace rdma = shm::transport::device;

TEST(RdmaContextDecodeTest, PreservesLegacySplitDbDefaults)
{
    const auto decoded = rdma::DecodeHns1825SqVendorFields(0, 3);
    EXPECT_FALSE(decoded.present);
    EXPECT_EQ(decoded.mtuShift, 3);
    EXPECT_EQ(decoded.dbCos, 7);
    EXPECT_EQ(decoded.sgidIndex, 1);
}

TEST(RdmaContextDecodeTest, DecodesTransitionCos)
{
    const auto decoded = rdma::DecodeHns1825SqVendorFields(5, 3);
    EXPECT_TRUE(decoded.present);
    EXPECT_EQ(decoded.mtuShift, 4);
    EXPECT_EQ(decoded.dbCos, 5);
    EXPECT_EQ(decoded.sgidIndex, 1);
}

TEST(RdmaContextDecodeTest, IgnoresUnrecognizedLegacyTail)
{
    const auto decoded = rdma::DecodeHns1825SqVendorFields(0x100, 3);
    EXPECT_FALSE(decoded.present);
    EXPECT_EQ(decoded.mtuShift, 3);
    EXPECT_EQ(decoded.dbCos, 7);
    EXPECT_EQ(decoded.sgidIndex, 1);
}

TEST(RdmaContextDecodeTest, DecodesPackedSgid)
{
    const uint64_t packed = (3ULL << 50) | (5ULL << 24) | (50ULL << 53);
    const auto decoded = rdma::DecodeHns1825SqVendorFields(packed, 4);
    EXPECT_TRUE(decoded.present);
    EXPECT_EQ(decoded.mtuShift, 3);
    EXPECT_EQ(decoded.dbCos, 5);
    EXPECT_EQ(decoded.sgidIndex, 50);
}

TEST(RdmaContextDecodeTest, FallsBackForUnsetPackedSgid)
{
    const uint64_t packed = (3ULL << 50) | (7ULL << 24);
    const auto decoded = rdma::DecodeHns1825SqVendorFields(packed, 4);
    EXPECT_EQ(decoded.mtuShift, 3);
    EXPECT_EQ(decoded.dbCos, 7);
    EXPECT_EQ(decoded.sgidIndex, 1);
}

TEST(RdmaContextDecodeTest, PreservesZeroCos)
{
    const uint64_t packed = (3ULL << 50) | (2ULL << 53);
    const auto decoded = rdma::DecodeHns1825SqVendorFields(packed, 4);
    EXPECT_EQ(decoded.mtuShift, 3);
    EXPECT_EQ(decoded.dbCos, 0);
    EXPECT_EQ(decoded.sgidIndex, 2);
}

TEST(RdmaContextDecodeTest, IgnoresUnknownPackedExtensionBits)
{
    const uint64_t packed = (3ULL << 50) | (5ULL << 24) | (127ULL << 53);
    const auto decoded = rdma::DecodeHns1825SqVendorFields(packed | (1ULL << 63) | (1ULL << 8), 4);
    EXPECT_EQ(decoded.mtuShift, 3);
    EXPECT_EQ(decoded.dbCos, 5);
    EXPECT_EQ(decoded.sgidIndex, 127);
}

TEST(RdmaContextDecodeTest, PreservesZeroPackedMtuWithExtensionBits)
{
    const uint64_t vendorFields = (3ULL << 24) | (50ULL << 53) | (1ULL << 63);
    const auto decoded = rdma::DecodeHns1825SqVendorFields(vendorFields, 4);
    EXPECT_TRUE(decoded.present);
    EXPECT_EQ(decoded.mtuShift, 0);
    EXPECT_EQ(decoded.dbCos, 3);
    EXPECT_EQ(decoded.sgidIndex, 50);
}

TEST(RdmaContextDecodeTest, DecodesPackedCosWithoutMtuOrSgid)
{
    const auto decoded = rdma::DecodeHns1825SqVendorFields(5ULL << 24, 4);
    EXPECT_TRUE(decoded.present);
    EXPECT_EQ(decoded.mtuShift, 0);
    EXPECT_EQ(decoded.dbCos, 5);
    EXPECT_EQ(decoded.sgidIndex, 1);
}

TEST(RdmaContextDecodeTest, DecodesPackedSgidWithoutMtuOrCos)
{
    const auto decoded = rdma::DecodeHns1825SqVendorFields(50ULL << 53, 4);
    EXPECT_TRUE(decoded.present);
    EXPECT_EQ(decoded.mtuShift, 0);
    EXPECT_EQ(decoded.dbCos, 0);
    EXPECT_EQ(decoded.sgidIndex, 50);
}

TEST(RdmaContextDecodeTest, IgnoresExtensionBitsWithoutKnownFields)
{
    const auto decoded = rdma::DecodeHns1825SqVendorFields((1ULL << 63) | (1ULL << 8), 3);
    EXPECT_FALSE(decoded.present);
    EXPECT_EQ(decoded.mtuShift, 3);
    EXPECT_EQ(decoded.dbCos, 7);
    EXPECT_EQ(decoded.sgidIndex, 1);
}

TEST(RdmaContextDecodeTest, IgnoresInvalidTransitionValue)
{
    const auto decoded = rdma::DecodeHns1825SqVendorFields(0x80, 3);
    EXPECT_FALSE(decoded.present);
    EXPECT_EQ(decoded.mtuShift, 3);
    EXPECT_EQ(decoded.dbCos, 7);
    EXPECT_EQ(decoded.sgidIndex, 1);
}
} // namespace
