/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef HYBM_MEM_ACCESS_DEVICE_H
#define HYBM_MEM_ACCESS_DEVICE_H

#include <cstdio>
#include "acl/acl.h"

#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
#include "dl_acl_api.h"
#include "shmemi_logger.h"

namespace shm {

inline aclError select_access_device(
    const char* version, int32_t userDeviceId, int32_t logicDeviceId, int32_t* accessId)
{
    int major = 0;
    int minor = 0;
    int patch = 0;
    if (version == nullptr || accessId == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    char suffix = '\0';
    const int fields = std::sscanf(version, "%d.%d.%d%c", &major, &minor, &patch, &suffix);
    if (fields < 3 || major < 0 || minor < 0 || patch < 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    // Only official releases are supported. Keep the numeric fallback for unverified prereleases.
    if (fields == 4 && suffix != '+') {
        SHM_LOG_WARN(
            "CANN Runtime "
            << version
            << " has a version suffix. Device remapping for aclrtMemSetAccess "
               "is only supported on official releases. Using the numeric version for device ID selection.");
    }
    // Before 9.2 the Runtime forwards descriptors unchanged. From 9.2 it converts user IDs itself.
    *accessId = (major < 9 || (major == 9 && minor < 2)) ? logicDeviceId : userDeviceId;
    return ACL_SUCCESS;
}

inline aclError get_mem_access_device(int32_t userDeviceId, int32_t logicDeviceId, int32_t* accessId)
{
    if (accessId == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (logicDeviceId == userDeviceId) {
        *accessId = userDeviceId;
        return ACL_SUCCESS;
    }
    char version[ACL_PKG_VERSION_MAX_SIZE]{};
    const auto status = DlAclApi::GetRuntimeVersion(version);
    if (status != ACL_SUCCESS) {
        SHM_LOG_ERROR(
            "GetRuntimeVersion failed, ret=" << status << ", userDeviceId=" << userDeviceId
                                             << ", logicDeviceId=" << logicDeviceId);
        return status;
    }
    const auto result = select_access_device(version, userDeviceId, logicDeviceId, accessId);
    if (result != ACL_SUCCESS) {
        SHM_LOG_ERROR(
            "select_access_device failed to parse Runtime version, ret=" << result << ", version='" << version
                                                                         << "', userDeviceId=" << userDeviceId
                                                                         << ", logicDeviceId=" << logicDeviceId);
    }
    return result;
}

} // namespace shm
#endif
#endif
