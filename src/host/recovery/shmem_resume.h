/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLSHMEMI_RECOVERY_SHMEM_RESUME_H
#define ACLSHMEMI_RECOVERY_SHMEM_RESUME_H

#include <cstdint>

#include "host/shmem_host_def.h"

namespace shm {
namespace recovery {

// Must be accessed while holding g_aclshmem_ctx_mutex so the active instance cannot be switched or finalized.
// retired is set once the old channels start being destroyed and is cleared only by a complete rebuild, so a
// partial failure never issues a second destroy and requires finalization.
struct ResumeState {
    bool retired{false};
};

int32_t public_resume_status(int32_t status);
int32_t reconnect_locked(ResumeState& state, aclshmemx_resume_mode_t mode);

#if defined(ACLSHMEM_UNIT_TEST)
using RecoveryStatusHook = int32_t (*)(const char* stage, int32_t status);
void set_recovery_status_hook_for_test(RecoveryStatusHook hook);
int32_t observe_recovery_stage_for_test(const char* stage, int32_t status = ACLSHMEM_SUCCESS);
#endif

} // namespace recovery
} // namespace shm

#endif // ACLSHMEMI_RECOVERY_SHMEM_RESUME_H
