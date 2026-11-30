/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclshmemi_virtual_topology_xml_generator.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <dirent.h>
#include <map>
#include <sstream>

#include "aclshmemi_hal.h"
#include "aclshmemi_xml_parser.h"
#include "utils/shmemi_logger.h"

namespace shm {
namespace topo {
namespace {

constexpr size_t MAX_HCAS = 64;
constexpr size_t MAX_GROUPS = 16;
using AffinityGroups = std::map<std::vector<uint32_t>, std::vector<size_t>>;

bool fits_xml(const AffinityGroups& groups)
{
    size_t tags = 1; // system
    for (const auto& group : groups) {
        tags += 1 + 2 * group.second.size() + group.first.size(); // ub + nic/net + npu
    }
    return groups.size() <= MAX_GROUPS && tags <= aclshmemi_xml_parser_t::MAX_TAG_ENTRIES;
}

bool safe_name(const std::string& name)
{
    if (name.empty() || name.size() > 63 || name == "." || name == "..") {
        return false;
    }
    for (char c : name) {
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' ||
              c == '.')) {
            return false;
        }
    }
    return true;
}

std::optional<std::vector<std::string>> entries(const std::string& path)
{
    DIR* dir = opendir(path.c_str());
    if (dir == nullptr) {
        return std::nullopt;
    }
    std::vector<std::string> names;
    int read_error = 0;
    for (;;) {
        errno = 0;
        auto* entry = readdir(dir);
        if (entry == nullptr) {
            read_error = errno;
            break;
        }
        const std::string name(entry->d_name);
        if (name != "." && name != "..") {
            if (!safe_name(name)) {
                SHM_LOG_DEBUG("Invalid device name in virtual topology discovery: " << path);
                closedir(dir);
                return std::nullopt;
            }
            if (names.size() == MAX_HCAS) {
                SHM_LOG_DEBUG("Virtual topology discovery exceeds 64 entries: " << path);
                closedir(dir);
                return std::nullopt;
            }
            names.push_back(name);
        }
    }
    closedir(dir);
    if (read_error != 0) {
        return std::nullopt;
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

} // namespace

// Only HCA names feed the affinity queries, so discovery enumerates exactly
// the class/infiniband directory entries and nothing else. Attributes of
// unrelated entries (a missing device link, extra net ports) must never
// influence healthy HCAs: each (NPU, HCA) pair is decided by its own driver
// query, which is the authority on usability.
std::optional<std::vector<std::string>> aclshmemi_discover_hcas(const std::string& sysfs_root)
{
    auto names = entries(sysfs_root + "/class/infiniband");
    if (!names || names->empty()) {
        return std::nullopt;
    }
    return names;
}

std::optional<aclshmemi_hca_affinity_t> aclshmemi_discover_hca_affinity(const aclshmemi_xml_generation_paths_t& paths)
{
    auto& hal = aclshmemi_hal_t::instance();
    auto ids = hal.get_visible_phy_ids();
    auto hcas = aclshmemi_discover_hcas(paths.sysfs_root);
    if (!ids || ids->empty() || ids->size() > ACLSHMEMI_MAX_NPU_COUNT || !hcas) {
        SHM_LOG_DEBUG("Virtual topology discovery unavailable");
        return std::nullopt;
    }
    std::sort(ids->begin(), ids->end());
    if (std::adjacent_find(ids->begin(), ids->end()) != ids->end() || ids->back() >= ACLSHMEMI_MAX_NPU_COUNT) {
        return std::nullopt;
    }
    // Same driver affinity source as hcomm: query every (device, NIC) pair via
    // dcmiv2_get_topo_info_by_device_id_and_nic_name and treat DCMI_TOPO_TYPE_UB
    // as affined. Device id is the driver logic id, exactly like hcomm's
    // hal_get_topo_info_by_device_id_and_nic_name caller. Single-pair failures
    // (e.g. HCAs unrelated to this product) are skipped; the chain only gives up
    // when no query succeeds or no UB affinity pair exists.
    std::vector<std::vector<uint32_t>> groups(hcas->size());
    size_t success_count = 0;
    for (uint32_t id : *ids) {
        auto logic_id = hal.get_logic_id_from_phy_id(id);
        if (!logic_id) {
            SHM_LOG_DEBUG("Driver logic id unavailable for virtual topology affinity, phy_id=" << id);
            continue;
        }
        for (size_t j = 0; j < hcas->size(); ++j) {
            int topo_type = -1;
            const int ret =
                hal.get_topo_info_by_device_id_and_nic_name(static_cast<int>(*logic_id), (*hcas)[j], &topo_type);
            if (ret == -2) {
                // Optional driver capability absent: the whole fallback is unusable.
                SHM_LOG_DEBUG("Driver topo query capability is unavailable");
                return std::nullopt;
            }
            if (ret != 0) {
                continue;
            }
            ++success_count;
            // DCMI_TOPO_TYPE_UB: NIC and NPU are affined (value 8, kept in sync
            // with the driver-side enum exactly like hcomm).
            constexpr int DCMI_TOPO_TYPE_UB = 8;
            if (topo_type == DCMI_TOPO_TYPE_UB) {
                groups[j].push_back(id);
            }
        }
    }
    if (success_count == 0) {
        SHM_LOG_DEBUG("No driver topo query succeeded for virtual topology affinity");
        return std::nullopt;
    }
    if (std::all_of(groups.begin(), groups.end(), [](const auto& group) { return group.empty(); })) {
        SHM_LOG_DEBUG("No UB affinity pairs available for virtual topology");
        return std::nullopt;
    }
    return aclshmemi_hca_affinity_t{std::move(*ids), std::move(*hcas), std::move(groups)};
}

std::optional<std::string> aclshmemi_format_virtual_topology_xml(const aclshmemi_hca_affinity_t& affinity)
{
    const auto& groups = affinity.npus_by_hca;
    AffinityGroups merged_groups;
    for (size_t i = 0; i < groups.size(); ++i) {
        if (!groups[i].empty()) {
            // Physical IDs were visited in sorted order; HCA indices follow name order.
            merged_groups[groups[i]].push_back(i);
        }
    }
    if (merged_groups.empty()) {
        SHM_LOG_DEBUG("No UB affinity pairs available for virtual topology");
        return std::nullopt;
    }
    if (!fits_xml(merged_groups)) {
        // Transpose the same affinity relation and merge NPUs with identical HCA sets.
        std::map<uint32_t, std::vector<size_t>> hcas_by_npu;
        for (size_t hca = 0; hca < groups.size(); ++hca) {
            for (uint32_t id : groups[hca]) {
                hcas_by_npu[id].push_back(hca);
            }
        }
        std::map<std::vector<size_t>, std::vector<uint32_t>> npus_by_hcas;
        for (const auto& entry : hcas_by_npu) {
            npus_by_hcas[entry.second].push_back(entry.first);
        }
        merged_groups.clear();
        for (const auto& entry : npus_by_hcas) {
            merged_groups.emplace(entry.second, entry.first);
        }
        if (!fits_xml(merged_groups)) {
            SHM_LOG_DEBUG("Generated virtual topology exceeds XML group or tag capacity");
            return std::nullopt;
        }
    }
    std::ostringstream xml;
    xml << "<system version=\"1.0\">";
    for (const auto& group : merged_groups) {
        xml << "<ub>";
        for (size_t i : group.second) {
            xml << "<nic><net name=\"" << affinity.hca_names[i] << "\"/></nic>";
        }
        for (uint32_t id : group.first) {
            xml << "<npu chipphyid=\"" << id << "\"/>";
        }
        xml << "</ub>";
    }
    xml << "</system>";
    return xml.str();
}

std::optional<std::string> aclshmemi_generate_virtual_topology_xml(
    int family, const aclshmemi_xml_generation_paths_t& paths)
{
    if (family != AF_UNSPEC && family != AF_INET && family != AF_INET6) {
        return std::nullopt;
    }
    const auto affinity = aclshmemi_discover_hca_affinity(paths);
    return affinity ? aclshmemi_format_virtual_topology_xml(*affinity) : std::nullopt;
}

} // namespace topo
} // namespace shm
