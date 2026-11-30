/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLSHMEMI_SERVER_IDENTITY_H
#define ACLSHMEMI_SERVER_IDENTITY_H

#include <functional>
#include <optional>
#include <string>

#include "dl_dcmi_types.h"

namespace shm {
namespace topo {

// Read the OS boot ID from /proc/sys/kernel/random/boot_id. Exposed for tests.
std::optional<std::string> aclshmemi_read_os_boot_id();

// Query signature for the driver SPOD capability, mirrors dcmi get_spod_info.
using aclshmemi_spod_query = std::function<int(int, dcmi_spod_info*)>;

// Compose the machine identity: driver SPOD identity (sp_<id>_srv_<index>) when the
// driver reports valid fields, otherwise "os_" + boot ID so every PE on one machine
// derives the same value. Shared by the HAL and unit tests.
std::optional<std::string> aclshmemi_resolve_server_identity(int phy_id, const aclshmemi_spod_query& get_spod_info);

} // namespace topo
} // namespace shm

#endif // ACLSHMEMI_SERVER_IDENTITY_H
