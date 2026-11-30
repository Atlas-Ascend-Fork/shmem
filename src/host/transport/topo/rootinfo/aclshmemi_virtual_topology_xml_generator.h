/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLSHMEMI_VIRTUAL_TOPOLOGY_XML_GENERATOR_H
#define ACLSHMEMI_VIRTUAL_TOPOLOGY_XML_GENERATOR_H

#include <cstdint>
#include <optional>
#include <string>
#include <sys/socket.h>
#include <vector>

namespace shm {
namespace topo {

// Internal path injection for isolated sysfs tests; not an environment or public API.
struct aclshmemi_xml_generation_paths_t {
    std::string sysfs_root = "/sys";
};

struct aclshmemi_hca_affinity_t {
    std::vector<uint32_t> visible_phy_ids;
    std::vector<std::string> hca_names;
    std::vector<std::vector<uint32_t>> npus_by_hca;
};

std::optional<aclshmemi_hca_affinity_t> aclshmemi_discover_hca_affinity(const aclshmemi_xml_generation_paths_t& paths);

std::optional<std::string> aclshmemi_format_virtual_topology_xml(const aclshmemi_hca_affinity_t& affinity);

// Enumerates only the HCA names the driver affinity queries consume.
// Attributes of unrelated sysfs entries must not affect healthy HCAs:
// the per-pair driver query is the authority on usability.
std::optional<std::vector<std::string>> aclshmemi_discover_hcas(const std::string& sysfs_root);
std::optional<std::string> aclshmemi_generate_virtual_topology_xml(
    int family = AF_UNSPEC, const aclshmemi_xml_generation_paths_t& paths = {});

} // namespace topo
} // namespace shm
#endif
