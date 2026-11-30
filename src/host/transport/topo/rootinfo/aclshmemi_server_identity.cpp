/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclshmemi_server_identity.h"

#include <cstdint>
#include <fstream>
#include <limits>
#include <string>

#include "utils/shmemi_logger.h"

namespace shm {
namespace topo {

std::optional<std::string> aclshmemi_read_os_boot_id()
{
    std::ifstream file("/proc/sys/kernel/random/boot_id");
    std::string boot_id;
    if ((file >> boot_id) && !boot_id.empty()) {
        return boot_id;
    }
    return std::nullopt;
}

std::optional<std::string> aclshmemi_resolve_server_identity(int phy_id, const aclshmemi_spod_query& get_spod_info)
{
    // Keep the existing 16-bit server-index range check at the driver boundary.
    constexpr uint32_t invalidId = std::numeric_limits<uint32_t>::max();
    constexpr uint16_t maxServerIndex = std::numeric_limits<uint16_t>::max() - 1U;
    dcmi_spod_info spod{};
    const int ret = get_spod_info(phy_id, &spod);
    if (ret == 0 && spod.super_pod_id != invalidId && spod.server_index <= maxServerIndex) {
        return "sp_" + std::to_string(spod.super_pod_id) + "_srv_" + std::to_string(spod.server_index);
    }
    // Use the full boot ID rather than namespace-specific MAC/IP or a truncated ID.
    // Containers using this fallback must expose the host boot ID consistently.
    const auto boot_id = aclshmemi_read_os_boot_id();
    if (boot_id) {
        SHM_LOG_WARN(
            "Driver server identity unavailable for phy_id="
            << phy_id << ", ret=" << ret << ", super_pod_id=" << spod.super_pod_id
            << ", server_index=" << spod.server_index << "; using OS boot ID");
        return "os_" + *boot_id;
    }
    SHM_LOG_ERROR("No driver server identity or OS boot ID available for phy_id=" << phy_id << ", ret=" << ret);
    return std::nullopt;
}

} // namespace topo
} // namespace shm
