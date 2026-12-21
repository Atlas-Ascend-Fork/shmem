/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstring>

#include <gtest/gtest.h>

#include "dl_acl_api.h"
#include "host_device/shmemi_host_meta.h"

namespace {
struct Slot {
    uint64_t root = 0;
    bool failWrite = false;
    bool failClear = false;
};

constexpr uint64_t kRoot = 0x10000;
int32_t currentDevice = 0;
bool injectAclFailure = false;

aclError Resolve(const void* token, void** address)
{
    *address = const_cast<void*>(token);
    return ACL_SUCCESS;
}

} // namespace

// Keep the ELF symbol names required by the linker's --wrap option.
extern "C" aclError RealAclrtGetDevice(int32_t* device) asm("__real_aclrtGetDevice");
extern "C" aclError RealAclrtMemcpy(void* dst, size_t destMax, const void* src, size_t count, aclrtMemcpyKind kind) asm(
    "__real_aclrtMemcpy");
extern "C" aclError WrapAclrtGetDevice(int32_t* device) asm("__wrap_aclrtGetDevice");
extern "C" aclError WrapAclrtMemcpy(void* dst, size_t destMax, const void* src, size_t count, aclrtMemcpyKind kind) asm(
    "__wrap_aclrtMemcpy");

aclError WrapAclrtGetDevice(int32_t* device)
{
    if (!injectAclFailure)
        return RealAclrtGetDevice(device);
    *device = currentDevice;
    return ACL_SUCCESS;
}

aclError WrapAclrtMemcpy(void* dst, size_t destMax, const void* src, size_t count, aclrtMemcpyKind kind)
{
    if (!injectAclFailure)
        return RealAclrtMemcpy(dst, destMax, src, count, kind);
    auto& slot = *static_cast<Slot*>(dst);
    uint64_t value = 0;
    std::memcpy(&value, src, count);
    if (value == 0 && slot.failClear)
        return ACL_ERROR_INVALID_PARAM;
    slot.root = value;
    return value != 0 && slot.failWrite ? ACL_ERROR_INVALID_PARAM : ACL_SUCCESS;
}

namespace shm {
struct MetaRegistryTestAccess {
    decltype(DlAclApi::pAclrtGetSymbolAddress) resolve = DlAclApi::pAclrtGetSymbolAddress;
    decltype(DlAclApi::pAclrtReserveMemAddress) reserve = DlAclApi::pAclrtReserveMemAddress;

    MetaRegistryTestAccess()
    {
        injectAclFailure = true;
        DlAclApi::pAclrtGetSymbolAddress = Resolve;
        DlAclApi::pAclrtReserveMemAddress = nullptr;
    }

    ~MetaRegistryTestAccess()
    {
        injectAclFailure = false;
        DlAclApi::pAclrtGetSymbolAddress = resolve;
        DlAclApi::pAclrtReserveMemAddress = reserve;
    }
};
} // namespace shm

class MetaRegistryFailure : public testing::Test {
protected:
    void TearDown() override
    {
        currentDevice = 0;
        second.failClear = false;
        EXPECT_EQ(aclshmemi_meta_publish(0), ACLSHMEM_SUCCESS);
        aclshmemi_meta_unregister(&second);
        aclshmemi_meta_unregister(&first);
    }

    shm::MetaRegistryTestAccess access;
    Slot first;
    Slot second;
};

TEST_F(MetaRegistryFailure, LateWriteFailureRollsBackOnlyNewSlot)
{
    ASSERT_EQ(aclshmemi_meta_register(&first), ACLSHMEM_SUCCESS);
    ASSERT_EQ(aclshmemi_meta_publish(kRoot), ACLSHMEM_SUCCESS);
    second.failWrite = true;
    EXPECT_EQ(aclshmemi_meta_register_dynamic(&second), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(first.root, kRoot);
    EXPECT_EQ(second.root, 0U);
    EXPECT_EQ(aclshmemi_meta_dynamic_requested(), 0);
    second.failWrite = false;
    EXPECT_EQ(aclshmemi_meta_register_dynamic(&second), ACLSHMEM_SUCCESS);
    EXPECT_EQ(second.root, kRoot);
}

TEST_F(MetaRegistryFailure, FailedLateRollbackBlocksRegistrationUntilCleanup)
{
    ASSERT_EQ(aclshmemi_meta_register(&first), ACLSHMEM_SUCCESS);
    ASSERT_EQ(aclshmemi_meta_publish(kRoot), ACLSHMEM_SUCCESS);
    second.failWrite = second.failClear = true;
    EXPECT_EQ(aclshmemi_meta_register_dynamic(&second), ACLSHMEM_SMEM_ERROR);
    EXPECT_EQ(aclshmemi_meta_register(&first), ACLSHMEM_SMEM_ERROR);
    EXPECT_EQ(aclshmemi_meta_dynamic_requested(), 0);
    EXPECT_EQ(first.root, kRoot);
    EXPECT_EQ(second.root, kRoot);
    EXPECT_EQ(aclshmemi_meta_publish(0), ACLSHMEM_SMEM_ERROR);
    second.failWrite = second.failClear = false;
    EXPECT_EQ(aclshmemi_meta_publish(0), ACLSHMEM_SUCCESS);
    EXPECT_EQ(first.root, 0U);
    EXPECT_EQ(second.root, 0U);
    EXPECT_EQ(aclshmemi_meta_register_dynamic(&second), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemi_meta_dynamic_requested(), 1);
}

TEST_F(MetaRegistryFailure, PublishReportsPendingRollbackAndCanRetry)
{
    ASSERT_EQ(aclshmemi_meta_register(&first), ACLSHMEM_SUCCESS);
    ASSERT_EQ(aclshmemi_meta_register_dynamic(&second), ACLSHMEM_SUCCESS);
    second.failWrite = true;
    EXPECT_EQ(aclshmemi_meta_publish(kRoot), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(first.root, 0U);
    EXPECT_EQ(second.root, 0U);

    second.failClear = true;
    EXPECT_EQ(aclshmemi_meta_publish(kRoot), ACLSHMEM_SMEM_ERROR);
    EXPECT_EQ(first.root, 0U);
    EXPECT_EQ(second.root, kRoot);
    EXPECT_EQ(aclshmemi_meta_publish(kRoot), ACLSHMEM_SMEM_ERROR);
    second.failWrite = second.failClear = false;
    EXPECT_EQ(aclshmemi_meta_publish(0), ACLSHMEM_SUCCESS);
    EXPECT_EQ(aclshmemi_meta_publish(kRoot), ACLSHMEM_SUCCESS);
    EXPECT_EQ(first.root, kRoot);
    EXPECT_EQ(second.root, kRoot);
}

TEST_F(MetaRegistryFailure, WrongDeviceLeavesPublishedSlotsIntact)
{
    ASSERT_EQ(aclshmemi_meta_register(&first), ACLSHMEM_SUCCESS);
    ASSERT_EQ(aclshmemi_meta_publish(kRoot), ACLSHMEM_SUCCESS);
    currentDevice = 1;
    EXPECT_EQ(aclshmemi_meta_register_dynamic(&second), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(aclshmemi_meta_publish(0), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(first.root, kRoot);
    EXPECT_EQ(second.root, 0U);
}

TEST_F(MetaRegistryFailure, UnspecifiedAddressRequiresAcl)
{
    void* address = nullptr;
    EXPECT_EQ(shm::DlAclApi::AclrtReserveMemAddress(&address, 4096, 0, nullptr, 1), ACLSHMEM_DL_FUNC_FAILED);
    EXPECT_EQ(address, nullptr);
}
