/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEM_UT_USER_BUFFER_MAPPING_H
#define SHMEM_UT_USER_BUFFER_MAPPING_H

#include "hybm_mem_access_device.h"

#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
#include "dl_api.h"

namespace user_buffer_test {

inline aclError GetAccessDevice(int32_t userDeviceId, int32_t* accessId)
{
    if (accessId == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    int32_t logicDeviceId = -1;
    auto status = aclrtGetLogicDevIdByUserDevId(userDeviceId, &logicDeviceId);
    if (status != ACL_SUCCESS) {
        return status;
    }
    // The tests create their source mapping before SHMEM loads the ACL libraries.
    if (logicDeviceId != userDeviceId && shm::DlApi::LoadAclLibrary() != ACLSHMEM_SUCCESS) {
        return ACLSHMEM_UNDER_API_UNLOAD;
    }
    return shm::get_mem_access_device(userDeviceId, logicDeviceId, accessId);
}

} // namespace user_buffer_test
#endif
#endif
