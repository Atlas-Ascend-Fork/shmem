/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include "acl/acl.h"
#include "host/shmem_host_def.h"

#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "dl_comm_def.h"
#include "mem/heap/hybm_mem_common.h"
#include "mem/heap/hybm_mem_access_device.h"
#include "mem/heap/hybm_mem_slice.h"
#include "mem_entity_def.h"
#include "transport_def.h"

// Include dependencies first so the access overrides apply only to the segment classes.
#define protected public
#include "mem/heap/hybm_mem_segment.h"
#define private public
#include "mem/heap/hybm_device_mem_segment.h"
#undef private
#undef protected

namespace {
struct AccessCall {
    int calls = 0;
    void* address = nullptr;
    int32_t device = -1;
};
thread_local AccessCall* capturedAccess = nullptr;
} // namespace

extern "C" aclError RealMemSetAccess(void*, size_t, aclrtMemAccessDesc*, size_t) asm("__real_aclrtMemSetAccess");
extern "C" aclError WrapMemSetAccess(void*, size_t, aclrtMemAccessDesc*, size_t) asm("__wrap_aclrtMemSetAccess");

aclError WrapMemSetAccess(void* address, size_t size, aclrtMemAccessDesc* desc, size_t count)
{
    if (capturedAccess == nullptr) {
        return RealMemSetAccess(address, size, desc, count);
    }
    if (desc == nullptr || count != 1) {
        return ACL_ERROR_INVALID_PARAM;
    }
    ++capturedAccess->calls;
    capturedAccess->address = address;
    capturedAccess->device = desc->location.id;
    EXPECT_EQ(desc->location.type, ACL_MEM_LOCATION_TYPE_DEVICE);
    EXPECT_EQ(desc->flags, ACL_RT_MEM_ACCESS_FLAGS_READWRITE);
    return ACL_SUCCESS;
}

namespace shm {
struct DramAccessTest {
    static void Check(uint32_t rank, int32_t userId, int32_t logicId, const char* version, int32_t expectedId)
    {
        MemSegmentOptions options{};
        options.segType = HYBM_MST_DRAM;
        options.rankId = rank;
        options.rankCnt = 3;
        options.devId = userId;
        options.size = DEVICE_LARGE_PAGE_SIZE;
        AclMemSegmentDevice segment(options, 0);
        segment.reservedVirtualAddresses_ = {0x200000, 0x400000, 0x600000};
        if (userId == logicId) {
            const auto savedUser = segment.deviceId_;
            const auto savedLogic = segment.logicDeviceId_;
            segment.deviceId_ = userId;
            segment.logicDeviceId_ = logicId;
            const auto prepared = segment.PrepareHostAccess();
            segment.deviceId_ = savedUser;
            segment.logicDeviceId_ = savedLogic;
            ASSERT_EQ(prepared, ACLSHMEM_SUCCESS);
        } else {
            // Supply the Runtime version independently of the installed toolkit.
            ASSERT_EQ(select_access_device(version, userId, logicId, &segment.hostAccessId_), ACL_SUCCESS);
        }
        AccessCall call;
        capturedAccess = &call;
        const auto status = segment.SetMemAccess();
        capturedAccess = nullptr;
        ASSERT_EQ(status, ACLSHMEM_SUCCESS);
        ASSERT_EQ(call.calls, 1);
        EXPECT_EQ(call.device, expectedId);
        EXPECT_EQ(call.address, reinterpret_cast<void*>(segment.reservedVirtualAddresses_[rank]));
    }
};
} // namespace shm

TEST(MemAccessDeviceTest, DramAccessUsesSelectedDeviceAndRankAddress)
{
    shm::DramAccessTest::Check(0, 2, 2, "9.2.0", 2);
    shm::DramAccessTest::Check(0, 0, 2, "9.1.0", 2);
    shm::DramAccessTest::Check(0, 0, 2, "9.2.0", 0);
    shm::DramAccessTest::Check(1, 0, 2, "9.2.0", 0);
}
#endif
