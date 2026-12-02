/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_DEVICE_CAPABILITIES_H
#define SHMEMI_DEVICE_CAPABILITIES_H

#include <cstdint>
#include <limits>
#include "acl/acl.h"
#include "utils/shmemi_logger.h"

namespace shm {

template <typename GetDevice, typename GetInfo, typename GetCapability>
int32_t QueryVectorCoreCount(uint32_t& aiv_count, GetDevice get_device, GetInfo get_info, GetCapability get_capability)
{
    aiv_count = 0;
    int32_t device_id = -1;
    auto ret = get_device(&device_id);
    if (ret != ACL_SUCCESS) {
        SHM_LOG_ERROR("aclrtGetDevice failed when initializing the core sync pool, ret=" << ret);
        return ACLSHMEM_INNER_ERROR;
    }

    int64_t vector_core_num = 0;
    const auto device_info_ret = get_info(device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector_core_num);
    if (device_info_ret != ACL_SUCCESS || vector_core_num <= 0) {
        const int64_t device_info_value = vector_core_num;
        int64_t capability_value = 0;
        const auto capability_ret = get_capability(device_id, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &capability_value);
        if (capability_ret != ACL_SUCCESS || capability_value <= 0) {
            SHM_LOG_ERROR(
                "failed to query vector core count for core sync pool, device_id="
                << device_id << ", aclrtGetDeviceInfo_ret=" << device_info_ret << ", aclrtGetDeviceInfo_value="
                << device_info_value << ", aclGetDeviceCapability_ret=" << capability_ret
                << ", aclGetDeviceCapability_value=" << capability_value);
            return ACLSHMEM_INNER_ERROR;
        }
        SHM_LOG_WARN(
            "aclrtGetDeviceInfo did not return a valid vector core count, device_id="
            << device_id << ", ret=" << device_info_ret << ", value=" << device_info_value
            << "; aclGetDeviceCapability succeeded, value=" << capability_value);
        vector_core_num = capability_value;
    }
    if (vector_core_num > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        SHM_LOG_ERROR(
            "invalid vector core count for core sync pool, device_id=" << device_id
                                                                       << ", vector_core_num=" << vector_core_num);
        return ACLSHMEM_INNER_ERROR;
    }

    aiv_count = static_cast<uint32_t>(vector_core_num);
    SHM_LOG_INFO("initialize core sync pool for " << aiv_count << " AIVs");
    return ACLSHMEM_SUCCESS;
}

inline int32_t QueryVectorCoreCount(uint32_t& count)
{
    return QueryVectorCoreCount(count, aclrtGetDevice, aclrtGetDeviceInfo, aclGetDeviceCapability);
}

} // namespace shm
#endif
