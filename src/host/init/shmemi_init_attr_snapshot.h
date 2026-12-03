/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_INIT_ATTR_SNAPSHOT_H
#define SHMEMI_INIT_ATTR_SNAPSHOT_H
#include <cstddef>
#include "host/shmem_host_def.h"
#include "securec.h"
namespace shm {
// Call only after the public version decoder accepts the input.
inline int32_t SnapshotInitAttr(const aclshmemx_init_attr_t& input, aclshmemx_init_attr_t& output)
{
    output = aclshmemx_init_attr_t{};
    constexpr size_t runtime_prefix_size = offsetof(aclshmemx_init_attr_t, timeout_config);
    constexpr int32_t runtime_prefix_version = (2 << 16) + runtime_prefix_size;
    size_t size = offsetof(aclshmemx_init_attr_t, runtime_config);
    if (input.option_attr.version == ACLSHMEM_INIT_ATTR_VERSION) {
        size = sizeof(input);
    } else if (input.option_attr.version == runtime_prefix_version) {
        size = runtime_prefix_size;
    }
    if (memcpy_s(&output, sizeof(output), &input, size) != EOK) {
        return ACLSHMEM_INVALID_PARAM;
    }
    output.runtime_config.udma_qp_config = nullptr;
    output.runtime_config.rdma_qp_config = nullptr;
    return ACLSHMEM_SUCCESS;
}
} // namespace shm
#endif // SHMEMI_INIT_ATTR_SNAPSHOT_H
