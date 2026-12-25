/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLSHMEMI_RECOVERY_MTE_RESUME_H
#define ACLSHMEMI_RECOVERY_MTE_RESUME_H

#include <cstdint>

#include "host/shmem_host_def.h"
#include "host_device/shmem_common_types.h"
#include "init/backends/shmemi_init_backend.h"

namespace shm {
namespace recovery {

// Check recorded address ranges, cached peer bases and device metadata, and synchronize the private stream.
// The caller must guarantee that retained mappings and memory remain valid and old work is isolated.
int32_t validate_mte_for_resume(
    uint64_t instance_id, const aclshmem_device_host_state_t& state, const aclshmem_host_state_t& host_state,
    const entity_member* entity_elem);

// Phase 2: reset library-private barrier/sync/signal slots and rounds to consistent initial values across all PEs.
int32_t reset_mte_for_resume(
    uint64_t instance_id, const aclshmem_device_host_state_t& state, const aclshmem_host_state_t& host_state);

} // namespace recovery
} // namespace shm

#endif // ACLSHMEMI_RECOVERY_MTE_RESUME_H
