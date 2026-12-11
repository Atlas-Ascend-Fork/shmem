/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <limits>
#include <set>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <tuple>
#include <vector>

#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
#include "rootinfo/aclshmemi_virtual_topology_root_info.h"
#endif
#include "rootinfo/topo_addr_info.h"
#include "shmemi_file_util.h"
#include "shmemi_host_common.h"
#include "topo_reader.h"

namespace shm {
namespace transport {

namespace {

constexpr uint8_t FABRIC_MESH_MASK = 1U;
constexpr uint8_t FABRIC_CLOS_MASK = 2U;

uint64_t MakeLocalPairKey(uint32_t lhs, uint32_t rhs)
{
    if (lhs > rhs) {
        std::swap(lhs, rhs);
    }
    return (static_cast<uint64_t>(lhs) << 32U) | static_cast<uint64_t>(rhs);
}

void BuildTopoIndexes(TopoInfo& topoInfo);

bool CheckTopoFilePath(const std::string& path, std::string& realPath)
{
    realPath = path;
    if (utils::FileUtil::IsSymlink(realPath) || !utils::FileUtil::Realpath(realPath) ||
        !utils::FileUtil::IsFile(realPath) || !utils::FileUtil::CheckFileSize(realPath)) {
        SHM_LOG_ERROR("Topo file path check failed: " << path);
        return false;
    }
    return true;
}

bool NetTypeFromString(const std::string& netType, NetType& out)
{
    if (netType == "TOPO_FILE_DESC") {
        out = NetType::TopoFileDesc;
        return true;
    }
    if (netType == "MESH") {
        out = NetType::Mesh;
        return true;
    }
    if (netType == "CLOS") {
        out = NetType::Clos;
        return true;
    }
    return false;
}

// addrType defaults to EID when the field is absent; IPV4 / IPV6 select the dotted-string
// converters. Matching is case-insensitive: the caller upper-cases before calling.
bool RankAddrTypeFromString(const std::string& addrType, RankAddrType& out)
{
    if (addrType == "EID") {
        out = RankAddrType::EID;
        return true;
    }
    if (addrType == "IPV4") {
        out = RankAddrType::IPV4;
        return true;
    }
    if (addrType == "IPV6") {
        out = RankAddrType::IPV6;
        return true;
    }
    return false;
}

const char* AddrTypeName(RankAddrType addrType)
{
    switch (addrType) {
        case RankAddrType::EID:
            return "EID";
        case RankAddrType::IPV4:
            return "IPV4";
        case RankAddrType::IPV6:
            return "IPV6";
        default:
            return "UNKNOWN";
    }
}

// TryGet: extract a typed value from a json node. Returns true and writes out only when
// the node holds a compatible value; never logs. One overload per supported field type.
bool TryGet(const nlohmann::json& value, std::string& out)
{
    if (!value.is_string()) {
        return false;
    }
    out = value.get<std::string>();
    return true;
}

bool TryGet(const nlohmann::json& value, uint32_t& out)
{
    try {
        if (value.is_string()) {
            out = static_cast<uint32_t>(std::stoul(value.get<std::string>()));
            return true;
        }
        if (value.is_number()) {
            out = value.get<uint32_t>();
            return true;
        }
    } catch (const std::exception&) {
        // fall through to the failure return below
    }
    return false;
}

bool TryGet(const nlohmann::json& value, std::vector<std::string>& out)
{
    if (!value.is_array()) {
        return false;
    }
    out.clear();
    for (const auto& element : value) {
        if (element.is_string()) {
            out.push_back(element.get<std::string>());
        }
    }
    return true;
}

// Candidate parsing records diagnostics for the source selector to report.
template <typename... Parts>
void ReportRootInfoParseError(std::string* diagnostic, const Parts&... parts)
{
    std::ostringstream detail;
    (detail << ... << parts);
    if (diagnostic != nullptr) {
        *diagnostic = detail.str();
    } else {
        SHM_LOG_ERROR(detail.str());
    }
}

// GetRequiredField: field must exist and hold a value of type T, else log and fail.
// context carries caller-side locators (localId/phyId/eidIndex) for diagnostics.
template <typename T>
bool GetRequiredField(
    const nlohmann::json& obj, const char* key, T& out, const std::string& context = "",
    std::string* diagnostic = nullptr)
{
    const auto item = obj.find(key);
    if (item == obj.end() || !TryGet(*item, out)) {
        ReportRootInfoParseError(diagnostic, "Rootinfo/Topo: missing or invalid field '", key, "'. ", context);
        return false;
    }
    return true;
}

// GetOptionalField: write out only when the field exists and matches type T, else leave
// out untouched. Silent by design.
template <typename T>
bool GetOptionalField(const nlohmann::json& obj, const char* key, T& out)
{
    const auto item = obj.find(key);
    return item != obj.end() && TryGet(*item, out);
}

// GetRequiredArray: returns a pointer to the array node for iteration, or nullptr (with a
// log) when the field is missing, not an array, or empty while requireNonEmpty is set.
const nlohmann::json* GetRequiredArray(
    const nlohmann::json& obj, const char* key, bool requireNonEmpty, const std::string& context = "",
    std::string* diagnostic = nullptr)
{
    const auto item = obj.find(key);
    if (item == obj.end() || !item->is_array() || (requireNonEmpty && item->empty())) {
        ReportRootInfoParseError(diagnostic, "Rootinfo/Topo: missing or invalid array '", key, "'. ", context);
        return nullptr;
    }
    return &(*item);
}

bool IsUsableNetInstanceId(const std::string& instanceId);

// Only endpoints parsed for the current device participate in the comparison.
std::array<std::set<std::string>, 2> CollectL0NetInstances(const RootInfo& root)
{
    std::array<std::set<std::string>, 2> ids;
    for (const auto& entry : root.eidIndexToRankAddr) {
        const auto& level = *entry.second->levelInfo;
        if (level.netLayer == 0 && entry.second->addrType == RankAddrType::EID &&
            !EidConverter::IsUbRtp(entry.second->eidData) && IsUsableNetInstanceId(level.netInstanceId)) {
            ids[level.netType == NetType::Clos ? 1 : 0].insert(level.netInstanceId);
        }
    }
    return ids;
}

} // namespace

EndpointResourceKey TopoReader::MakeEndpointResourceKey(const RankAddr& rankAddr, TopoFabric fabric)
{
    EndpointResourceKey identity;
    identity.addrType = rankAddr.addrType;
    identity.eid = rankAddr.eidData;
    identity.fabric = fabric;
    identity.planeId = rankAddr.planeId;
    identity.ports = rankAddr.ports;
    std::sort(identity.ports.begin(), identity.ports.end());
    identity.ports.erase(std::unique(identity.ports.begin(), identity.ports.end()), identity.ports.end());
    return identity;
}

bool TopoReader::TryLoadRootInfoFile(const std::string& path, nlohmann::json& out, bool quiet)
{
    std::ifstream file(path);
    if (!file.is_open()) {
        if (!quiet) {
            SHM_LOG_WARN("Rootinfo file unavailable: " << path);
        }
        return false;
    }
    try {
        file >> out;
    } catch (const std::exception&) {
        if (!quiet) {
            SHM_LOG_WARN("Rootinfo file is not valid JSON: " << path);
        }
        return false;
    }
    return true;
}

namespace {
bool ParseGeneratedRootInfo(const std::string& generatedRootInfo, uint32_t phyId, nlohmann::json& out)
{
    try {
        out = nlohmann::json::parse(generatedRootInfo);
#ifdef DEBUG_MODE
        SHM_LOG_DEBUG("Generated rootinfo json for phyId " << phyId << ":\n" << out.dump(2));
#endif
    } catch (const nlohmann::json::exception& ex) {
        SHM_LOG_WARN("Generated rootinfo json is not valid for phyId " << phyId << ", json exception id " << ex.id);
        return false;
    } catch (const std::exception&) {
        SHM_LOG_WARN("Generated rootinfo json is not valid for phyId " << phyId);
        return false;
    }
    return true;
}
} // namespace

bool TopoReader::TryGenerateRootInfoJson(uint32_t phyId, int family, nlohmann::json& out)
{
    // General-purpose source, always the driver topo_addr_info API. Consumers of the
    // plain rootinfo (UDMA endpoints, topo files) get their data from here, so a
    // process that never enables the RDMA backend never runs RDMA-only generation.
    std::string generatedRootInfo;
    size_t rootInfoSize = 0;
    int ret = topo_addr_info_get_size(static_cast<int>(phyId), &rootInfoSize);
    if (ret != 0 || rootInfoSize == 0) {
        // WARN only: the parse entries own the single terminal ERROR.
        SHM_LOG_WARN(
            "Generated rootinfo size unavailable for phyId " << phyId << ", ret = " << ret
                                                             << ", size = " << rootInfoSize);
        return false;
    }
    SHM_LOG_INFO("Generated rootinfo size for phyId " << phyId << " is " << rootInfoSize);

    std::vector<char> rootInfoBuffer(rootInfoSize + 1, '\0');
    size_t actualSize = rootInfoSize;
    ret = topo_addr_info_get_with_family(static_cast<int>(phyId), family, rootInfoBuffer.data(), &actualSize);
    if (ret != 0 || actualSize == 0) {
        SHM_LOG_WARN(
            "Generated rootinfo content unavailable for phyId " << phyId << ", ret = " << ret
                                                                << ", actualSize = " << actualSize);
        return false;
    }
    if (actualSize > rootInfoBuffer.size() - 1) {
        SHM_LOG_WARN(
            "Generated rootinfo size overflow, actualSize " << actualSize << ", capacity " << rootInfoBuffer.size());
        return false;
    }
    generatedRootInfo.assign(rootInfoBuffer.data(), actualSize);

    return ParseGeneratedRootInfo(generatedRootInfo, phyId, out);
}

bool TopoReader::TryGenerateRdmaRootInfoJson(uint32_t phyId, int family, nlohmann::json& out)
{
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    // RDMA-only source: the HNS_1825 virtual topology generator derives the RoCE
    // address from driver UB affinity and HCA discovery. Only ParseRdmaNetAddr
    // (the RDMA transport manager) consumes it, so unrelated transports stay
    // independent of this generation chain.
    auto virtualTopologyRootInfo =
        shm::topo::aclshmemi_generate_virtual_topology_root_info_json(static_cast<int>(phyId), family);
    if (!virtualTopologyRootInfo) {
        // Generation diagnostics use DEBUG/WARN; parse entries own the terminal ERROR.
        return false;
    }
    return ParseGeneratedRootInfo(*virtualTopologyRootInfo, phyId, out);
#else
    return TryGenerateRootInfoJson(phyId, family, out);
#endif
}

bool TopoReader::ParseRootInfo(
    uint32_t phyId, RootInfo& out, RootInfoGenerator generator, const std::string& fallback_path)
{
    out = RootInfo{};
    nlohmann::json generatedJson;
    RootInfo generatedRoot;
    std::string generatedDiagnostic = "generation unavailable";
    const bool generated = generator(phyId, AF_UNSPEC, generatedJson) &&
                           ParseRootInfoJson(generatedJson, phyId, generatedRoot, &generatedDiagnostic);
    const auto [generatedMesh, generatedClos] = CollectL0NetInstances(generatedRoot);
    std::string fileDiagnostic = "file missing, unreadable or invalid JSON";
    if (!generated || !generatedMesh.empty() || !generatedClos.empty()) {
        nlohmann::json fileJson;
        RootInfo fileRoot;
        if (TryLoadRootInfoFile(fallback_path, fileJson, true) &&
            ParseRootInfoJson(fileJson, phyId, fileRoot, &fileDiagnostic)) {
            const auto [fileMesh, fileClos] = CollectL0NetInstances(fileRoot);
            // An extra CLOS level must not override a matching Mesh identity.
            const bool conflict = (!generatedMesh.empty() && !fileMesh.empty() && generatedMesh != fileMesh) ||
                                  (!generatedClos.empty() && !fileClos.empty() && generatedClos != fileClos);
            if (!generated || conflict) {
                SHM_LOG_WARN(
                    "Rootinfo served by fallback file for phyId "
                    << phyId << ": " << fallback_path << " ("
                    << (generated ? "layer-0 instance mismatch" : generatedDiagnostic) << ")");
                out = std::move(fileRoot);
                return true;
            }
        }
    }
    if (generated) {
        SHM_LOG_INFO("Rootinfo served by auto-generation for phyId " << phyId);
        out = std::move(generatedRoot);
        return true;
    }
    SHM_LOG_ERROR(
        "Failed to load rootinfo for phyId " << phyId << ": " << generatedDiagnostic << ", fallback file "
                                             << fallback_path << ": " << fileDiagnostic);
    return false;
}

bool TopoReader::ParseLevelInfo(const nlohmann::json& levelJson, LevelInfo& out, std::string* diagnostic)
{
    std::string netType;
    if (!GetRequiredField(levelJson, "net_type", netType, {}, diagnostic)) {
        return false;
    }
    if (!NetTypeFromString(netType, out.netType)) {
        ReportRootInfoParseError(diagnostic, "Rootinfo: unsupported net_type ", netType);
        return false;
    }

    out.netLayer = 0;
    if (!GetRequiredField(levelJson, "net_layer", out.netLayer, {}, diagnostic) ||
        !GetRequiredField(levelJson, "net_instance_id", out.netInstanceId, {}, diagnostic)) {
        return false;
    }
    GetOptionalField(levelJson, "net_attr", out.netAttr);
    return true;
}

bool TopoReader::ParseRankAddr(
    const nlohmann::json& rankAddrJson, uint32_t localId, uint32_t eidIndex,
    const std::shared_ptr<LevelInfo>& levelInfo, RankAddr& out, std::string* diagnostic)
{
    const std::string context = "localId " + std::to_string(localId) + ", eidIndex " + std::to_string(eidIndex);
    if (!rankAddrJson.contains("addr")) {
        ReportRootInfoParseError(diagnostic, "Rootinfo rank_addr entry missing addr, ", context);
        return false;
    }

    out.levelInfo = levelInfo;

    std::string addrTypeStr = "EID";
    if (rankAddrJson.contains("addr_type") && !TryGet(rankAddrJson["addr_type"], addrTypeStr)) {
        ReportRootInfoParseError(diagnostic, "Rootinfo addr_type format is unsupported, ", context);
        return false;
    }
    std::transform(addrTypeStr.begin(), addrTypeStr.end(), addrTypeStr.begin(), [](unsigned char ch) {
        return static_cast<char>(std::toupper(ch));
    });
    if (!RankAddrTypeFromString(addrTypeStr, out.addrType)) {
        ReportRootInfoParseError(diagnostic, "Rootinfo addr_type is unsupported: ", addrTypeStr, ", ", context);
        return false;
    }

    if (!EidConverter::Convert(out.addrType, rankAddrJson["addr"], out.eidData, diagnostic)) {
        ReportRootInfoParseError(diagnostic, "Rootinfo: failed to parse addr, ", context);
        return false;
    }

    if (!GetRequiredField(rankAddrJson, "plane_id", out.planeId, context, diagnostic)) {
        return false;
    }
    GetOptionalField(rankAddrJson, "ports", out.ports);
    return true;
}

bool TopoReader::ParseRootInfoJson(const nlohmann::json& rootInfoJson, uint32_t phyId, RootInfo& out)
{
    return ParseRootInfoJson(rootInfoJson, phyId, out, nullptr);
}

bool TopoReader::ParseRootInfoJson(
    const nlohmann::json& rootInfoJson, uint32_t phyId, RootInfo& out, std::string* diagnostic)
{
    if (!GetRequiredField(rootInfoJson, "topo_file_path", out.topoFilePath, {}, diagnostic)) {
        return false;
    }

    const auto* rankList = GetRequiredArray(rootInfoJson, "rank_list", false, {}, diagnostic);
    if (rankList == nullptr) {
        return false;
    }

    for (const auto& rankJson : *rankList) {
        uint32_t deviceId = 0;
        uint32_t localId = 0;
        if (!GetRequiredField(rankJson, "device_id", deviceId, {}, diagnostic) ||
            !GetRequiredField(rankJson, "local_id", localId, {}, diagnostic)) {
            return false;
        }
        if (deviceId != phyId) {
            continue;
        }

        out.deviceId = deviceId;
        out.localId = localId;
        const std::string context = "phyId " + std::to_string(phyId) + ", localId " + std::to_string(localId);

        const auto* levelList = GetRequiredArray(rankJson, "level_list", true, context, diagnostic);
        if (levelList == nullptr) {
            return false;
        }

        uint32_t eidIndex = 0;
        for (const auto& levelJson : *levelList) {
            auto levelInfo = std::make_shared<LevelInfo>();
            if (!ParseLevelInfo(levelJson, *levelInfo, diagnostic)) {
                return false;
            }
            out.levels.push_back(levelInfo);

            const auto* rankAddrList = GetRequiredArray(levelJson, "rank_addr_list", false, context, diagnostic);
            if (rankAddrList == nullptr) {
                return false;
            }

            for (const auto& rankAddrJson : *rankAddrList) {
                auto rankAddr = std::make_shared<RankAddr>();
                if (!ParseRankAddr(rankAddrJson, localId, eidIndex, levelInfo, *rankAddr, diagnostic)) {
                    if (diagnostic == nullptr) {
                        SHM_LOG_WARN(
                            "Rootinfo: skip invalid rank_addr, localId " << localId << ", eidIndex " << eidIndex);
                    }
                    ++eidIndex;
                    continue;
                }
                out.eidIndexToRankAddr[eidIndex] = rankAddr;
                for (const auto& port : rankAddr->ports) {
                    out.portsToRankAddr[port] = rankAddr;
                }
                ++eidIndex;
            }
        }

        out.totalEidCount = static_cast<uint32_t>(out.eidIndexToRankAddr.size());
        if (out.totalEidCount == 0) {
            ReportRootInfoParseError(
                diagnostic, "Rootinfo: invalid eid count for phyId ", phyId, ", localId ", localId);
            return false;
        }

        if (diagnostic == nullptr) {
            SHM_LOG_INFO(
                "Parse rootinfo success for phyId " << phyId << ", localId " << localId << ", eidCount "
                                                    << out.totalEidCount);
        }
        return true;
    }

    ReportRootInfoParseError(diagnostic, "Rootinfo: no rank entry found for phyId ", phyId);
    return false;
}

bool TopoReader::ParseTopoInfo(const std::string& path, TopoInfo& out)
{
    out = TopoInfo{};
    std::string realPath;
    if (!CheckTopoFilePath(path, realPath)) {
        return false;
    }

    std::ifstream topoFile(realPath);
    if (!topoFile.is_open()) {
        SHM_LOG_ERROR("Failed to open topo file: " << realPath);
        return false;
    }
    nlohmann::json topoInfoJson;
    try {
        topoFile >> topoInfoJson;
    } catch (const nlohmann::json::exception& e) {
        SHM_LOG_ERROR("Topo parse failed: " << e.what());
        return false;
    }
    SHM_LOG_INFO("Read topo json from " << realPath);

    const auto* edgeList = GetRequiredArray(topoInfoJson, "edge_list", false);
    if (edgeList == nullptr) {
        return false;
    }

    for (const auto& edgeObj : *edgeList) {
        if (!edgeObj.contains("local_a")) {
            continue;
        }

        // CLOS edges describe a scale-out attachment (single endpoint, no peer local_b);
        // every other edge is a point-to-point mesh link between local_a and local_b.
        bool isClos = false;
        std::string topoType;
        if (GetOptionalField(edgeObj, "topo_type", topoType)) {
            isClos = topoType == "CLOS";
        }
        if (!edgeObj.contains("local_b")) {
            isClos = true;
        }

        if (isClos) {
            ClosTopoEdge edge;
            edge.netLayer = 0;
            edge.topoInstanceId = 0;
            if (!GetRequiredField(edgeObj, "local_a", edge.localA) ||
                !GetRequiredField(edgeObj, "net_layer", edge.netLayer) ||
                !GetRequiredField(edgeObj, "topo_instance_id", edge.topoInstanceId)) {
                return false;
            }
            GetOptionalField(edgeObj, "local_a_ports", edge.ports);
            out.closTopoEdges.push_back(std::move(edge));
            continue;
        }

        MeshTopoEdge edge;
        if (!GetRequiredField(edgeObj, "local_a", edge.localA) || !GetRequiredField(edgeObj, "local_b", edge.localB)) {
            return false;
        }
        GetOptionalField(edgeObj, "local_a_ports", edge.localAPorts);
        GetOptionalField(edgeObj, "local_b_ports", edge.localBPorts);
        out.meshTopoEdges.push_back(std::move(edge));
    }

    if (out.meshTopoEdges.empty() && out.closTopoEdges.empty()) {
        SHM_LOG_ERROR("Topo parse failed: no valid edge entries parsed.");
        return false;
    }

    // Keep CLOS edges ordered by netLayer ascending so route lookup probes the
    // closest scale-out layer first.
    std::stable_sort(
        out.closTopoEdges.begin(), out.closTopoEdges.end(),
        [](const ClosTopoEdge& lhs, const ClosTopoEdge& rhs) { return lhs.netLayer < rhs.netLayer; });
    BuildTopoIndexes(out);
    return true;
}

bool TopoReader::GetLocalId(const RootInfo& root, uint32_t deviceId, uint32_t& localId)
{
    if (!root.eidIndexToRankAddr.empty() && root.deviceId == deviceId) {
        localId = root.localId;
        return true;
    }
    SHM_LOG_ERROR("RootInfo is invalid or incomplete, failed to find localId for deviceId " << deviceId);
    return false;
}

bool TopoReader::GetEidCount(const RootInfo& root, uint32_t& count)
{
    if (root.totalEidCount > 0) {
        count = root.totalEidCount;
        return true;
    }
    SHM_LOG_ERROR("RootInfo is invalid or incomplete, failed to find a valid eid count.");
    return false;
}

static bool MatchesRdmaDevice(const nlohmann::json& rank, uint32_t phyId)
{
    uint32_t deviceId = 0;
    const auto device = rank.find("device_id");
    return device != rank.end() && rank.contains("local_id") && TryGet(*device, deviceId) && deviceId == phyId;
}

static bool HasUboePlaneAddress(const nlohmann::json& rootInfo, uint32_t phyId)
{
    const auto ranks = rootInfo.find("rank_list");
    if (ranks == rootInfo.end() || !ranks->is_array()) {
        return false;
    }
    for (const auto& rank : *ranks) {
        if (!MatchesRdmaDevice(rank, phyId)) {
            continue;
        }
        const auto levels = rank.find("level_list");
        if (levels == rank.end() || !levels->is_array()) {
            continue;
        }
        for (const auto& level : *levels) {
            const auto addresses = level.find("rank_addr_list");
            if (addresses == level.end() || !addresses->is_array()) {
                continue;
            }
            for (const auto& address : *addresses) {
                const auto plane = address.find("plane_id");
                if (plane != address.end() && plane->is_string() && *plane == "plane_uboe") {
                    return true;
                }
            }
        }
    }
    return false;
}

bool TopoReader::ParseRdmaNetAddr(
    uint32_t phyId, net_addr_t& outIp, const std::string& fallback_path, RootInfoGenerator generator)
{
    nlohmann::json rootInfoJson;
    int family = AF_UNSPEC;
    if (outIp.type == IpV4) {
        family = AF_INET;
    } else if (outIp.type == IpV6) {
        family = AF_INET6;
    }
    const bool generated = generator(phyId, family, rootInfoJson);
    if (generated && ParseRdmaNetAddrJson(rootInfoJson, phyId, outIp)) {
        return true;
    }
    if (generated) {
        if (HasUboePlaneAddress(rootInfoJson, phyId)) {
            SHM_LOG_WARN("Generated rootinfo has UBOE plane addresses without a usable RDMA address; "
                         "the RDMA transport does not currently support UBOE; using fallback file");
        } else {
            SHM_LOG_WARN(
                "Generated rootinfo has no usable RDMA address for phyId " << phyId << ", address family " << family
                                                                           << "; using fallback file");
        }
    }
    nlohmann::json fileJson;
    if (TryLoadRootInfoFile(fallback_path, fileJson) && ParseRdmaNetAddrJson(fileJson, phyId, outIp)) {
        SHM_LOG_WARN("Auto-generation unavailable for RDMA, rootinfo served by fallback file: " << fallback_path);
        return true;
    }
    SHM_LOG_ERROR("Failed to load rootinfo for phyId " << phyId);
    return false;
}

bool TopoReader::ParseRdmaNetAddrJson(const nlohmann::json& rootInfoJson, uint32_t phyId, net_addr_t& outIp)
{
    // Parsing may precede file fallback; the orchestration entry owns the terminal ERROR.
    if (!rootInfoJson.contains("rank_list") || !rootInfoJson["rank_list"].is_array()) {
        SHM_LOG_WARN("Rootinfo: missing or invalid rank_list, phyId " << phyId);
        return false;
    }

    const IpType requestedType = outIp.type;
    bool found = false;
    in6_addr ipv6Fallback{};
    bool hasIpv6Fallback = false;
    const auto& rankListJson = rootInfoJson["rank_list"];
    for (const auto& rankJson : rankListJson) {
        if (!MatchesRdmaDevice(rankJson, phyId)) {
            continue;
        }

        if (!rankJson.contains("level_list") || !rankJson["level_list"].is_array() || rankJson["level_list"].empty()) {
            SHM_LOG_WARN("Rootinfo: missing level_list for phyId " << phyId);
            return false;
        }

        const auto& levelListJson = rankJson["level_list"];
        for (const auto& levelJson : levelListJson) {
            if (!levelJson.contains("net_type") || !levelJson["net_type"].is_string()) {
                continue;
            }
            if (levelJson["net_type"].get<std::string>() != "CLOS") {
                continue;
            }
            if (!levelJson.contains("rank_addr_list") || !levelJson["rank_addr_list"].is_array()) {
                SHM_LOG_WARN("Rootinfo: missing rank_addr_list for phyId " << phyId);
                return false;
            }

            const auto& rankAddrListJson = levelJson["rank_addr_list"];
            for (const auto& rankAddrJson : rankAddrListJson) {
                // UBOE CNA/IP identifies a UB device endpoint, not a RoCE NIC.
                const auto plane = rankAddrJson.find("plane_id");
                if (plane != rankAddrJson.end() && plane->is_string() && *plane == "plane_uboe") {
                    continue;
                }
                if (!rankAddrJson.contains("addr_type")) {
                    continue;
                }
                if (!rankAddrJson["addr_type"].is_string()) {
                    SHM_LOG_WARN("Rootinfo addr_type format is unsupported, phyId " << phyId);
                    return false;
                }
                if (!rankAddrJson.contains("addr") || !rankAddrJson["addr"].is_string()) {
                    SHM_LOG_WARN("Rootinfo: missing or invalid addr field in CLOS entry, phyId " << phyId);
                    continue;
                }
                std::string addrType = rankAddrJson["addr_type"].get<std::string>();
                std::string addrStr = rankAddrJson["addr"].get<std::string>();
                if (addrType == "IPV4") {
                    if (requestedType != IPNONE && requestedType != IpV4) {
                        continue;
                    }
                    if (inet_pton(AF_INET, addrStr.c_str(), &outIp.ip.ipv4) != 1) {
                        SHM_LOG_WARN(
                            "Rootinfo: invalid IPv4 addr in CLOS entry, phyId " << phyId << ", addr " << addrStr);
                        continue;
                    }
                    outIp.type = IpV4;
                    found = true;
                    if (requestedType == IPNONE) {
                        return true;
                    }
                } else if (addrType == "IPV6") {
                    in6_addr ipv6{};
                    if (inet_pton(AF_INET6, addrStr.c_str(), &ipv6) != 1) {
                        SHM_LOG_WARN(
                            "Rootinfo: invalid IPv6 addr in CLOS entry, phyId " << phyId << ", addr " << addrStr);
                        continue;
                    }
                    if (requestedType == IPNONE && IN6_IS_ADDR_V4MAPPED(&ipv6)) {
                        const auto* bytes = reinterpret_cast<const uint8_t*>(&ipv6);
                        std::memcpy(&outIp.ip.ipv4.s_addr, bytes + 12, sizeof(outIp.ip.ipv4.s_addr));
                        outIp.type = IpV4;
                        return true;
                    }
                    if (IN6_IS_ADDR_LINKLOCAL(&ipv6) || (requestedType != IPNONE && requestedType != IpV6)) {
                        continue;
                    }
                    if (requestedType == IPNONE) {
                        if (!hasIpv6Fallback) {
                            ipv6Fallback = ipv6;
                            hasIpv6Fallback = true;
                        }
                        continue;
                    }
                    outIp.ip.ipv6 = ipv6;
                    outIp.type = IpV6;
                    found = true;
                }
            }
        }
        break;
    }

    if (requestedType == IPNONE && hasIpv6Fallback) {
        outIp.ip.ipv6 = ipv6Fallback;
        outIp.type = IpV6;
        return true;
    }

    if (!found) {
        SHM_LOG_DEBUG("Rootinfo: no valid CLOS address found for phyId " << phyId);
    }
    return found;
}

bool EidConverter::IsUbRtp(const EidData& raw)
{
    constexpr size_t UB_PROTOCOL_FLAG_BYTE = 7;
    constexpr uint8_t UB_PROTOCOL_MASK = 0xc0;
    constexpr uint8_t UB_PROTOCOL_RTP = 0x80;
    return (raw[UB_PROTOCOL_FLAG_BYTE] & UB_PROTOCOL_MASK) == UB_PROTOCOL_RTP;
}

bool EidConverter::Convert(RankAddrType addrType, const nlohmann::json& addr, EidData& raw, std::string* diagnostic)
{
    bool converted = false;
    switch (addrType) {
        case RankAddrType::EID:
            converted = FromPlainEid(addrType, addr, raw, diagnostic);
            break;
        case RankAddrType::IPV4:
            converted = FromIpv4(addrType, addr, raw, diagnostic);
            break;
        case RankAddrType::IPV6:
            converted = FromIpv6(addrType, addr, raw, diagnostic);
            break;
    }
    if (!converted && diagnostic == nullptr) {
        ReportRootInfoParseError(diagnostic, "Rootinfo: failed to parse addr as ", AddrTypeName(addrType));
        return false;
    }
    return converted;
}

bool EidConverter::FromPlainEid(
    RankAddrType addrType, const nlohmann::json& addr, EidData& raw, std::string* diagnostic)
{
    raw.fill(0);
    if (addr.is_array()) {
        if (addr.size() != raw.size()) {
            ReportRootInfoParseError(
                diagnostic, "Rootinfo ", AddrTypeName(addrType), " addr array size is invalid: actual ", addr.size(),
                ", expected ", raw.size());
            return false;
        }
        for (size_t i = 0; i < raw.size(); ++i) {
            if (!addr[i].is_number_unsigned() && !addr[i].is_number_integer()) {
                ReportRootInfoParseError(diagnostic, "Rootinfo addr array contains non-numeric value at index ", i);
                return false;
            }
            auto value = addr[i].get<int32_t>();
            if (value < 0 || value > 0xff) {
                ReportRootInfoParseError(
                    diagnostic, "Rootinfo addr array value out of byte range [0, 255] at index ", i, ", value ", value);
                return false;
            }
            raw[i] = static_cast<uint8_t>(value);
        }
        return true;
    }

    if (!addr.is_string()) {
        ReportRootInfoParseError(diagnostic, "Rootinfo addr format is unsupported.");
        return false;
    }

    const std::string& jsonString = addr.get_ref<const std::string&>();
    if (jsonString.empty()) {
        ReportRootInfoParseError(diagnostic, "Rootinfo addr hex string is empty.");
        return false;
    }

    std::string normalized;
    normalized.reserve(jsonString.size());
    for (const char ch : jsonString) {
        const auto uchar = static_cast<unsigned char>(ch);
        if (!std::isxdigit(uchar)) {
            ReportRootInfoParseError(diagnostic, "Rootinfo addr contains a non-hex character.");
            return false;
        }
        normalized.push_back(static_cast<char>(std::tolower(uchar)));
    }

    // Tolerate odd-length hex by left-padding to the full EID width.
    if (normalized.size() < URMA_EID_HEX_SIZE) {
        normalized.insert(normalized.begin(), URMA_EID_HEX_SIZE - normalized.size(), '0');
    }
    if (normalized.size() != URMA_EID_HEX_SIZE) {
        ReportRootInfoParseError(
            diagnostic, "Rootinfo addr hex length is invalid: actual ", normalized.size(), ", expected ",
            URMA_EID_HEX_SIZE);
        return false;
    }

    try {
        for (size_t i = 0; i < raw.size(); ++i) {
            const std::string byteStr = normalized.substr(i * 2, 2);
            raw[i] = static_cast<uint8_t>(std::stoul(byteStr, nullptr, 16));
        }
    } catch (const std::exception& ex) {
        ReportRootInfoParseError(diagnostic, "Failed to parse rootinfo addr hex string, error: ", ex.what());
        return false;
    }
    return true;
}

bool EidConverter::FromIpv4(RankAddrType addrType, const nlohmann::json& addr, EidData& raw, std::string* diagnostic)
{
    if (!addr.is_string()) {
        ReportRootInfoParseError(diagnostic, "Rootinfo ", AddrTypeName(addrType), " addr must be a string.");
        return false;
    }
    const std::string& addrStr = addr.get_ref<const std::string&>();

    in_addr ipv4Addr{};
    if (inet_pton(AF_INET, addrStr.c_str(), &ipv4Addr) != 1) {
        ReportRootInfoParseError(diagnostic, "Rootinfo IPV4 addr is invalid: ", addrStr);
        return false;
    }

    raw.fill(0);
    raw[10] = static_cast<uint8_t>((URMA_EID_IPV4_PREFIX >> 8) & 0xff);
    raw[11] = static_cast<uint8_t>(URMA_EID_IPV4_PREFIX & 0xff);

    const auto* ipv4Bytes = reinterpret_cast<const uint8_t*>(&ipv4Addr.s_addr);
    std::copy_n(ipv4Bytes, sizeof(ipv4Addr), raw.begin() + 12);
    if (diagnostic == nullptr) {
        SHM_LOG_INFO("Rootinfo IPV4 addr converted to EID, addr " << addrStr);
    }
    return true;
}

bool EidConverter::FromIpv6(RankAddrType addrType, const nlohmann::json& addr, EidData& raw, std::string* diagnostic)
{
    if (!addr.is_string()) {
        ReportRootInfoParseError(diagnostic, "Rootinfo ", AddrTypeName(addrType), " addr must be a string.");
        return false;
    }
    const std::string& addrStr = addr.get_ref<const std::string&>();

    raw.fill(0);
    if (inet_pton(AF_INET6, addrStr.c_str(), raw.data()) != 1) {
        ReportRootInfoParseError(diagnostic, "Rootinfo IPV6 addr is invalid: ", addrStr);
        return false;
    }
    if (diagnostic == nullptr) {
        SHM_LOG_INFO("Rootinfo IPV6 addr converted to EID, addr " << addrStr);
    }
    return true;
}

bool TopoReader::ParseUint(const nlohmann::json& jsonValue, uint32_t& value)
{
    if (!TryGet(jsonValue, value)) {
        SHM_LOG_ERROR("Failed to parse uint value.");
        return false;
    }
    return true;
}

namespace {

bool PortsContain(const std::vector<EidPort>& ports, const EidPort& port)
{
    return std::find(ports.begin(), ports.end(), port) != ports.end();
}

bool EndpointHasPort(const SyncEndpoint& endpoint, const EidPort& port) { return PortsContain(endpoint.ports, port); }

void BuildTopoIndexes(TopoInfo& topoInfo)
{
    topoInfo.portFabricMask.clear();
    topoInfo.meshEdgeByLocalPair.clear();
    topoInfo.closEdgeIndicesByLocalA.clear();

    for (size_t i = 0; i < topoInfo.meshTopoEdges.size(); ++i) {
        const auto& edge = topoInfo.meshTopoEdges[i];
        topoInfo.meshEdgeByLocalPair.emplace(MakeLocalPairKey(edge.localA, edge.localB), i);
        for (const auto& port : edge.localAPorts) {
            topoInfo.portFabricMask[port] |= FABRIC_MESH_MASK;
        }
        for (const auto& port : edge.localBPorts) {
            topoInfo.portFabricMask[port] |= FABRIC_MESH_MASK;
        }
    }

    for (size_t i = 0; i < topoInfo.closTopoEdges.size(); ++i) {
        const auto& edge = topoInfo.closTopoEdges[i];
        topoInfo.closEdgeIndicesByLocalA[edge.localA].push_back(i);
        for (const auto& port : edge.ports) {
            topoInfo.portFabricMask[port] |= FABRIC_CLOS_MASK;
        }
    }
}

bool PortInMeshTopo(const TopoInfo& topoInfo, const EidPort& port)
{
    if (!topoInfo.portFabricMask.empty()) {
        const auto it = topoInfo.portFabricMask.find(port);
        return it != topoInfo.portFabricMask.end() && (it->second & FABRIC_MESH_MASK) != 0;
    }
    for (const auto& edge : topoInfo.meshTopoEdges) {
        if (PortsContain(edge.localAPorts, port) || PortsContain(edge.localBPorts, port)) {
            return true;
        }
    }
    return false;
}

bool PortInClosTopo(const TopoInfo& topoInfo, const EidPort& port)
{
    if (!topoInfo.portFabricMask.empty()) {
        const auto it = topoInfo.portFabricMask.find(port);
        return it != topoInfo.portFabricMask.end() && (it->second & FABRIC_CLOS_MASK) != 0;
    }
    for (const auto& edge : topoInfo.closTopoEdges) {
        if (PortsContain(edge.ports, port)) {
            return true;
        }
    }
    return false;
}

bool IsMeshEndpoint(const TopoInfo& topoInfo, const SyncEndpoint& endpoint)
{
    if (endpoint.addrType != RankAddrType::EID || endpoint.isUbRtp) {
        return false;
    }
    if (endpoint.netType == NetType::Mesh) {
        return true;
    }
    if (endpoint.netType != NetType::TopoFileDesc || endpoint.fabric != TopoFabric::Mesh) {
        return false;
    }
    return std::any_of(
        endpoint.ports.begin(), endpoint.ports.end(), [&](const auto& port) { return PortInMeshTopo(topoInfo, port); });
}

std::string MeshNetInstanceId(
    const TopoInfo& topoInfo, const std::vector<std::vector<SyncEndpoint>>& rankIdxToSyncEndpoint, uint32_t rank)
{
    if (rank >= rankIdxToSyncEndpoint.size()) {
        return {};
    }
    for (const auto& endpoint : rankIdxToSyncEndpoint[rank]) {
        if (endpoint.netLayer == 0 && IsMeshEndpoint(topoInfo, endpoint)) {
            return endpoint.netInstanceId;
        }
    }
    return {};
}

std::string LayerZeroNetInstanceId(
    const TopoInfo& topoInfo, const std::vector<std::vector<SyncEndpoint>>& rankIdxToSyncEndpoint, uint32_t rank)
{
    if (rank >= rankIdxToSyncEndpoint.size()) {
        return {};
    }
    for (const auto& endpoint : rankIdxToSyncEndpoint[rank]) {
        if (endpoint.netLayer == 0 && !endpoint.netInstanceId.empty() && IsMeshEndpoint(topoInfo, endpoint)) {
            return endpoint.netInstanceId;
        }
    }
    for (const auto& endpoint : rankIdxToSyncEndpoint[rank]) {
        if (endpoint.netLayer == 0 && endpoint.addrType == RankAddrType::EID && !endpoint.isUbRtp &&
            endpoint.netType == NetType::Clos && !endpoint.netInstanceId.empty()) {
            return endpoint.netInstanceId;
        }
    }
    return {};
}

bool IsUnknownNetInstanceId(const std::string& instanceId)
{
    static constexpr char UNKNOWN[] = "unknown";
    return instanceId.size() == sizeof(UNKNOWN) - 1 &&
           std::equal(instanceId.begin(), instanceId.end(), UNKNOWN, [](unsigned char lhs, unsigned char rhs) {
               return std::tolower(lhs) == std::tolower(rhs);
           });
}

bool IsUsableNetInstanceId(const std::string& instanceId)
{
    return !instanceId.empty() && !IsUnknownNetInstanceId(instanceId);
}

bool ResolveLocalEidByIndex(const RootInfo& root, uint32_t eidIndex, EidData& localEidRaw)
{
    const auto item = root.eidIndexToRankAddr.find(eidIndex);
    if (item == root.eidIndexToRankAddr.end() || item->second == nullptr) {
        SHM_LOG_ERROR("Failed to get local eid raw, eidIndex " << eidIndex << " not indexed.");
        return false;
    }
    localEidRaw = item->second->eidData;
    return true;
}

bool UsesMergedBaseLayer(const RootInfo& rootInfo, const TopoInfo& topoInfo)
{
    const bool hasMergedRootLevel = std::any_of(rootInfo.levels.begin(), rootInfo.levels.end(), [](const auto& level) {
        return level != nullptr && level->netLayer == 0 && level->netType == NetType::TopoFileDesc;
    });
    if (!hasMergedRootLevel || topoInfo.meshTopoEdges.empty()) {
        return false;
    }
    return std::any_of(topoInfo.closTopoEdges.begin(), topoInfo.closTopoEdges.end(), [](const auto& edge) {
        return edge.netLayer == 0;
    });
}

uint32_t EffectiveRouteNetLayer(
    const RootInfo& rootInfo, const TopoInfo& topoInfo, TopoFabric fabric, uint32_t rawNetLayer)
{
    // A merged UBX-style rootinfo puts FullMesh and CLOS addresses in one raw layer-0
    // TOPO_FILE_DESC level. Keep that raw value for topology edge/endpoint
    // matching, but expose the product-level network semantics as Mesh=0 and
    // CLOS=1 to per-QP policy selection, saved routes and the public getter.
    // Explicit layer-0 CLOS (550EL) also belongs to the CLOS policy pool.
    // Preserve raw layers for topology matching; only policy/route metadata is normalized.
    const bool hasBaseClos = std::any_of(rootInfo.levels.begin(), rootInfo.levels.end(), [](const auto& level) {
        return level != nullptr && level->netLayer == 0 && level->netType == NetType::Clos;
    });
    if (rawNetLayer == 0 && fabric == TopoFabric::Clos && (hasBaseClos || UsesMergedBaseLayer(rootInfo, topoInfo))) {
        return 1;
    }
    return rawNetLayer;
}

bool EndpointMatchesFabric(const SyncEndpoint& endpoint, TopoFabric fabric)
{
    return fabric == TopoFabric::Unknown || endpoint.fabric == fabric;
}

bool PortMatchesFabric(const TopoInfo& topoInfo, const std::string& port, TopoFabric fabric)
{
    switch (fabric) {
        case TopoFabric::Mesh:
            return PortInMeshTopo(topoInfo, port);
        case TopoFabric::Clos:
            return PortInClosTopo(topoInfo, port);
        case TopoFabric::Unknown:
        default:
            return true;
    }
}

bool EndpointMatchesResolvedFabric(
    const TopoInfo& topoInfo, const SyncEndpoint& endpoint, const std::string& port, TopoFabric fabric)
{
    // The direct UDMA backend creates channels from EIDs. IP-address entries belong
    // to RoCE/RDMA discovery and must not become UDMA candidates merely because
    // their layer, fabric or port happens to match a topology edge. RTP EIDs also
    // require a different connection protocol and cannot use the CTP backend.
    if (endpoint.addrType != RankAddrType::EID || endpoint.isUbRtp) {
        return false;
    }
    if (EndpointMatchesFabric(endpoint, fabric)) {
        return true;
    }
    // Only legacy topology-file endpoints without an explicit fabric may fall back to
    // topology membership. An endpoint explicitly marked for another fabric must not
    // be selected merely because both fabrics expose the same physical port.
    if (endpoint.netType != NetType::TopoFileDesc || endpoint.fabric != TopoFabric::Unknown) {
        return false;
    }
    return PortMatchesFabric(topoInfo, port, fabric);
}

const SyncEndpoint* FindEndpointByPortPlaneAndFabric(
    const TopoInfo& topoInfo, const std::vector<SyncEndpoint>& endpoints, const std::string& port,
    const SyncEndpoint& localEndpoint, TopoFabric fabric, uint32_t netLayer)
{
    const SyncEndpoint* best = nullptr;
    size_t bestPortCount = 0;
    for (const auto& endpoint : endpoints) {
        if (!EndpointHasPort(endpoint, port) || !EndpointMatchesResolvedFabric(topoInfo, endpoint, port, fabric)) {
            continue;
        }
        if (fabric != TopoFabric::Mesh && endpoint.planeId != localEndpoint.planeId) {
            continue;
        }
        // CLOS endpoints are usable only inside the same rootinfo network instance.
        // This applies to merged TOPO_FILE_DESC endpoints as well as explicit CLOS
        // endpoints; otherwise equal server-local topology IDs from another machine
        // can be combined into a route which HCOMM cannot actually connect.
        if (fabric == TopoFabric::Clos &&
            (endpoint.netLayer != netLayer || localEndpoint.netLayer != endpoint.netLayer ||
             localEndpoint.netInstanceId != endpoint.netInstanceId)) {
            continue;
        }

        // Prefer the higher-bandwidth endpoint that matches the requested port.
        // UBX clos rootinfo may expose both a single-port address and an aggregated multi-port
        // address on the same plane; the aggregated entry is preferred when both are usable.
        const size_t portCount = endpoint.ports.size();
        if (best == nullptr || portCount > bestPortCount) {
            best = &endpoint;
            bestPortCount = portCount;
        }
    }
    return best;
}

bool ResolveRouteByPortsAndPlane(
    const TopoInfo& topoInfo, const RootInfo& rootInfo, const std::vector<SyncEndpoint>& localEndpoints,
    const std::vector<SyncEndpoint>& peerEndpoints, const std::string& localPort, const std::string& remotePort,
    TopoFabric fabric, uint32_t& localEidIndex, EidData& localEidRaw, uint32_t& remoteEidIndex, std::string& planeId,
    uint32_t netLayer = 0, std::string* netInstanceId = nullptr, uint32_t* resolvedNetLayer = nullptr,
    size_t* resolvedPortCount = nullptr)
{
    const SyncEndpoint* bestLocalEndpoint = nullptr;
    const SyncEndpoint* bestPeerEndpoint = nullptr;
    size_t bestLocalPortCount = 0;
    size_t bestPeerPortCount = 0;

    for (const auto& localEndpoint : localEndpoints) {
        if (!EndpointHasPort(localEndpoint, localPort) ||
            !EndpointMatchesResolvedFabric(topoInfo, localEndpoint, localPort, fabric)) {
            continue;
        }
        if (fabric != TopoFabric::Mesh && localEndpoint.planeId.empty()) {
            continue;
        }
        if (fabric == TopoFabric::Clos && localEndpoint.netType == NetType::Clos &&
            localEndpoint.netLayer != netLayer) {
            continue;
        }
        const auto* peerEndpoint =
            FindEndpointByPortPlaneAndFabric(topoInfo, peerEndpoints, remotePort, localEndpoint, fabric, netLayer);
        if (peerEndpoint == nullptr) {
            continue;
        }

        const size_t localPortCount = localEndpoint.ports.size();
        const size_t peerPortCount = peerEndpoint->ports.size();
        if (bestLocalEndpoint == nullptr || localPortCount > bestLocalPortCount ||
            (localPortCount == bestLocalPortCount && peerPortCount > bestPeerPortCount)) {
            bestLocalEndpoint = &localEndpoint;
            bestPeerEndpoint = peerEndpoint;
            bestLocalPortCount = localPortCount;
            bestPeerPortCount = peerPortCount;
        }
    }

    if (bestLocalEndpoint == nullptr || bestPeerEndpoint == nullptr) {
        return false;
    }
    if (!ResolveLocalEidByIndex(rootInfo, bestLocalEndpoint->eidIndex, localEidRaw)) {
        return false;
    }
    localEidIndex = bestLocalEndpoint->eidIndex;
    remoteEidIndex = bestPeerEndpoint->eidIndex;
    planeId = bestLocalEndpoint->planeId;
    if (netInstanceId != nullptr) {
        *netInstanceId = bestLocalEndpoint->netInstanceId;
    }
    if (resolvedNetLayer != nullptr) {
        *resolvedNetLayer = bestLocalEndpoint->netLayer;
    }
    if (resolvedPortCount != nullptr) {
        *resolvedPortCount = std::min(bestLocalEndpoint->ports.size(), bestPeerEndpoint->ports.size());
    }
    return true;
}

struct ClosRouteCandidate {
    uint32_t localEidIndex{};
    EidData localEidRaw{};
    uint32_t remoteEidIndex{};
    uint32_t effectiveNetLayer{};
    std::string netInstanceId{};
    uint32_t topoInstanceId{};
    std::string planeId{};
    EidPort localPort{};
    EidPort remotePort{};
    std::string orderedPortFirst{};
    std::string orderedPortSecond{};
    uint32_t orderedEidFirst{};
    uint32_t orderedEidSecond{};
    size_t portCount{};
};

EidRoute MakeClosEidRoute(const ClosRouteCandidate& candidate)
{
    EidRoute route{candidate.localEidIndex, candidate.localEidRaw, candidate.remoteEidIndex};
    route.netType = NetType::Clos;
    route.netLayer = candidate.effectiveNetLayer;
    route.netInstanceId = candidate.netInstanceId;
    route.planeId = candidate.planeId;
    route.portCount = candidate.portCount;
    return route;
}

std::vector<ClosRouteCandidate> BuildClosRouteCandidates(
    const RootInfo& rootInfo, const TopoInfo& topoInfo, const std::vector<SyncEndpoint>& myEndpoints,
    uint32_t myLocalId, uint32_t peerLocalId, uint32_t myRank, uint32_t peerRank,
    const std::vector<SyncEndpoint>& peerEndpoints)
{
    std::vector<ClosRouteCandidate> candidates;
    const auto processEdgePair = [&](const ClosTopoEdge& myEdge, const ClosTopoEdge& peerEdge) {
        if (peerEdge.netLayer != myEdge.netLayer || peerEdge.topoInstanceId != myEdge.topoInstanceId ||
            peerEdge.ports.empty()) {
            return;
        }
        for (const auto& localPort : myEdge.ports) {
            for (const auto& remotePort : peerEdge.ports) {
                uint32_t localEidIndex = 0;
                EidData localEidRaw{};
                uint32_t remoteEidIndex = 0;
                std::string planeId;
                std::string netInstanceId;
                size_t resolvedPortCount = 0;
                if (!ResolveRouteByPortsAndPlane(
                        topoInfo, rootInfo, myEndpoints, peerEndpoints, localPort, remotePort, TopoFabric::Clos,
                        localEidIndex, localEidRaw, remoteEidIndex, planeId, myEdge.netLayer, &netInstanceId, nullptr,
                        &resolvedPortCount)) {
                    continue;
                }
                ClosRouteCandidate candidate;
                candidate.localEidIndex = localEidIndex;
                candidate.localEidRaw = localEidRaw;
                candidate.remoteEidIndex = remoteEidIndex;
                candidate.effectiveNetLayer =
                    EffectiveRouteNetLayer(rootInfo, topoInfo, TopoFabric::Clos, myEdge.netLayer);
                candidate.netInstanceId = std::move(netInstanceId);
                candidate.topoInstanceId = myEdge.topoInstanceId;
                candidate.planeId = std::move(planeId);
                candidate.localPort = localPort;
                candidate.remotePort = remotePort;
                if (myRank < peerRank) {
                    candidate.orderedPortFirst = localPort;
                    candidate.orderedPortSecond = remotePort;
                    candidate.orderedEidFirst = localEidIndex;
                    candidate.orderedEidSecond = remoteEidIndex;
                } else {
                    candidate.orderedPortFirst = remotePort;
                    candidate.orderedPortSecond = localPort;
                    candidate.orderedEidFirst = remoteEidIndex;
                    candidate.orderedEidSecond = localEidIndex;
                }
                candidate.portCount = resolvedPortCount;
                candidates.push_back(std::move(candidate));
            }
        }
    };

    if (!topoInfo.closEdgeIndicesByLocalA.empty()) {
        const auto myIt = topoInfo.closEdgeIndicesByLocalA.find(myLocalId);
        const auto peerIt = topoInfo.closEdgeIndicesByLocalA.find(peerLocalId);
        if (myIt == topoInfo.closEdgeIndicesByLocalA.end() || peerIt == topoInfo.closEdgeIndicesByLocalA.end()) {
            return candidates;
        }
        for (const auto myEdgeIndex : myIt->second) {
            const auto& myEdge = topoInfo.closTopoEdges[myEdgeIndex];
            if (myEdge.ports.empty()) {
                continue;
            }
            for (const auto peerEdgeIndex : peerIt->second) {
                const auto& peerEdge = topoInfo.closTopoEdges[peerEdgeIndex];
                processEdgePair(myEdge, peerEdge);
            }
        }
    } else {
        for (const auto& myEdge : topoInfo.closTopoEdges) {
            if (myEdge.ports.empty() || myEdge.localA != myLocalId) {
                continue;
            }
            for (const auto& peerEdge : topoInfo.closTopoEdges) {
                if (peerEdge.localA != peerLocalId) {
                    continue;
                }
                processEdgePair(myEdge, peerEdge);
            }
        }
    }

    std::stable_sort(candidates.begin(), candidates.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.effectiveNetLayer != rhs.effectiveNetLayer) {
            return lhs.effectiveNetLayer < rhs.effectiveNetLayer;
        }
        if (lhs.portCount != rhs.portCount) {
            return lhs.portCount > rhs.portCount;
        }
        if (lhs.topoInstanceId != rhs.topoInstanceId) {
            return lhs.topoInstanceId < rhs.topoInstanceId;
        }
        if (lhs.planeId != rhs.planeId) {
            return lhs.planeId < rhs.planeId;
        }
        if (lhs.orderedPortFirst != rhs.orderedPortFirst) {
            return lhs.orderedPortFirst < rhs.orderedPortFirst;
        }
        if (lhs.orderedPortSecond != rhs.orderedPortSecond) {
            return lhs.orderedPortSecond < rhs.orderedPortSecond;
        }
        if (lhs.orderedEidFirst != rhs.orderedEidFirst) {
            return lhs.orderedEidFirst < rhs.orderedEidFirst;
        }
        if (lhs.orderedEidSecond != rhs.orderedEidSecond) {
            return lhs.orderedEidSecond < rhs.orderedEidSecond;
        }
        return false;
    });
    // Sort before deduplication so both ranks retain the same highest-priority port pair.
    // Aggregated addresses may resolve several port pairs to the same EID route.
    // Layer and topology metadata are not HCOMM path selectors; candidates with the same
    // local/remote EIDs and plane therefore represent one usable route.
    std::set<std::tuple<uint32_t, uint32_t, std::string>> seenRoutes;
    candidates.erase(
        std::remove_if(
            candidates.begin(), candidates.end(),
            [&](const auto& candidate) {
                return !seenRoutes.emplace(candidate.localEidIndex, candidate.remoteEidIndex, candidate.planeId).second;
            }),
        candidates.end());
    return candidates;
}

} // namespace

bool TopoQuerier::GetEidRouteMesh1D(uint32_t targetRank, EidRoute& route, bool& hasMeshTopoEdge)
{
    hasMeshTopoEdge = false;
    if (myRank_ >= rankIdxToSyncEndpoint_.size() || targetRank >= rankIdxToSyncEndpoint_.size()) {
        SHM_LOG_ERROR(
            "Mesh1D route failed, rank out of range in endpoint array, myRank "
            << myRank_ << ", targetRank " << targetRank << ", totalRank " << rankIdxToSyncEndpoint_.size());
        return false;
    }

    // Mesh local IDs are scoped to the layer-0 network instance, which may span
    // servers for 16FM. Check that boundary before matching topology edges.
    const std::string myInstance = MeshNetInstanceId(topoInfo_, rankIdxToSyncEndpoint_, myRank_);
    const std::string targetInstance = MeshNetInstanceId(topoInfo_, rankIdxToSyncEndpoint_, targetRank);
    const bool hasExplicitMeshLevel = !myInstance.empty() || !targetInstance.empty();
    if (hasExplicitMeshLevel && (myInstance.empty() || myInstance != targetInstance)) {
        SHM_LOG_DEBUG(
            "Mesh1D route skipped, mesh net_instance mismatch for rank "
            << myRank_ << " (\"" << myInstance << "\") and target rank " << targetRank << " (\"" << targetInstance
            << "\").");
        return false;
    }

    if (myRank_ >= rankToLocalId_.size() || targetRank >= rankToLocalId_.size()) {
        SHM_LOG_ERROR(
            "Mesh1D route failed, rank out of range in localId array, myRank "
            << myRank_ << ", targetRank " << targetRank << ", totalRank " << rankToLocalId_.size());
        return false;
    }
    const uint32_t myLocalId = rankToLocalId_[myRank_];
    const uint32_t peerLocalId = rankToLocalId_[targetRank];
    const auto& myEndpoints = rankIdxToSyncEndpoint_[myRank_];
    const auto& peerEndpoints = rankIdxToSyncEndpoint_[targetRank];

    std::string localPort;
    std::string remotePort;
    if (!topoInfo_.meshEdgeByLocalPair.empty()) {
        const auto meshIt = topoInfo_.meshEdgeByLocalPair.find(MakeLocalPairKey(myLocalId, peerLocalId));
        if (meshIt != topoInfo_.meshEdgeByLocalPair.end()) {
            const auto& edge = topoInfo_.meshTopoEdges[meshIt->second];
            if (edge.localA == myLocalId && edge.localB == peerLocalId && !edge.localAPorts.empty() &&
                !edge.localBPorts.empty()) {
                localPort = edge.localAPorts[0];
                remotePort = edge.localBPorts[0];
            } else if (
                edge.localB == myLocalId && edge.localA == peerLocalId && !edge.localBPorts.empty() &&
                !edge.localAPorts.empty()) {
                localPort = edge.localBPorts[0];
                remotePort = edge.localAPorts[0];
            }
        }
    } else {
        for (const auto& edge : topoInfo_.meshTopoEdges) {
            if (edge.localA == myLocalId && edge.localB == peerLocalId && !edge.localAPorts.empty() &&
                !edge.localBPorts.empty()) {
                localPort = edge.localAPorts[0];
                remotePort = edge.localBPorts[0];
                break;
            }
            if (edge.localB == myLocalId && edge.localA == peerLocalId && !edge.localBPorts.empty() &&
                !edge.localAPorts.empty()) {
                localPort = edge.localBPorts[0];
                remotePort = edge.localAPorts[0];
                break;
            }
        }
    }
    if (localPort.empty() || remotePort.empty()) {
        SHM_LOG_DEBUG(
            "Mesh1D route not found, no direct mesh link between localId " << myLocalId << " and " << peerLocalId);
        return false;
    }
    hasMeshTopoEdge = true;

    uint32_t localEidIndex = 0;
    uint32_t remoteEidIndex = 0;
    uint32_t netLayer = 0;
    EidData localEidRaw{};
    std::string planeId;
    std::string netInstanceId;
    if (!ResolveRouteByPortsAndPlane(
            topoInfo_, rootInfo_, myEndpoints, peerEndpoints, localPort, remotePort, TopoFabric::Mesh, localEidIndex,
            localEidRaw, remoteEidIndex, planeId, 0, &netInstanceId, &netLayer)) {
        SHM_LOG_ERROR(
            "Mesh1D route failed, no shared plane found for local port " << localPort << " and peer port " << remotePort
                                                                         << ".");
        return false;
    }
    route = EidRoute{localEidIndex, localEidRaw, remoteEidIndex};
    route.netType = NetType::Mesh;
    route.netLayer = EffectiveRouteNetLayer(rootInfo_, topoInfo_, TopoFabric::Mesh, netLayer);
    route.netInstanceId = std::move(netInstanceId);
    route.planeId = planeId;
    // Mesh routing selects one direct port pair, not the whole endpoint's port set.
    route.portCount = 1;
    SHM_LOG_INFO(
        "Mesh1D route success, myRank " << myRank_ << ", targetRank " << targetRank << ", localPort " << localPort
                                        << ", remotePort " << remotePort << ", planeId " << planeId
                                        << ", localEidIndex " << localEidIndex << ", remoteEidIndex "
                                        << remoteEidIndex);
    return true;
}

Result TopoQuerier::ResolveEidRoutes(uint32_t targetRank, uint32_t routeCount, std::vector<EidRoute>& routes)
{
    std::vector<uint32_t> selected;
    for (uint32_t q = 0; q < routeCount; ++q) {
        selected.push_back(q);
    }
    return ResolveEidRoutes(targetRank, routeCount, selected, routes);
}

Result TopoQuerier::ResolveEidRoutes(
    uint32_t targetRank, uint32_t routeCount, const std::vector<uint32_t>& selected, std::vector<EidRoute>& routes)
{
    routes.clear();
    if (routeCount == 0 || selected.empty() || selected.back() >= routeCount ||
        !std::is_sorted(selected.begin(), selected.end()) ||
        std::adjacent_find(selected.begin(), selected.end()) != selected.end() ||
        (!netLayerPolicy_.empty() && netLayerPolicy_.rbegin()->first >= routeCount)) {
        SHM_LOG_ERROR(
            "Invalid QP count, selected indices or policy range for target rank " << targetRank << ", count "
                                                                                  << routeCount);
        return ACLSHMEM_INVALID_VALUE;
    }

    EidRoute meshRoute;
    bool hasMeshTopoEdge = false;
    const bool hasMesh = GetEidRouteMesh1D(targetRank, meshRoute, hasMeshTopoEdge);

    if (myRank_ >= rankIdxToSyncEndpoint_.size() || targetRank >= rankIdxToSyncEndpoint_.size()) {
        SHM_LOG_ERROR(
            "Clos route failed, rank out of range, myRank " << myRank_ << ", targetRank " << targetRank
                                                            << ", totalRank " << rankIdxToSyncEndpoint_.size());
        return ACLSHMEM_INVALID_VALUE;
    }
    if (myRank_ >= rankToLocalId_.size() || targetRank >= rankToLocalId_.size()) {
        SHM_LOG_ERROR(
            "Clos route failed, local id out of range, myRank " << myRank_ << ", targetRank " << targetRank
                                                                << ", totalRank " << rankToLocalId_.size());
        return ACLSHMEM_INVALID_VALUE;
    }
    const auto candidates = BuildClosRouteCandidates(
        rootInfo_, topoInfo_, rankIdxToSyncEndpoint_[myRank_], rankToLocalId_[myRank_], rankToLocalId_[targetRank],
        myRank_, targetRank, rankIdxToSyncEndpoint_[targetRank]);
    std::vector<EidRoute> allChoices;
    allChoices.reserve(candidates.size() + static_cast<size_t>(hasMesh));
    if (hasMesh) {
        allChoices.push_back(std::move(meshRoute));
    }
    for (const auto& candidate : candidates) {
        allChoices.push_back(MakeClosEidRoute(candidate));
    }
    // BuildClosRouteCandidates already returns Clos routes in deterministic order.
    // There is at most one Mesh route, and it is intentionally inserted first
    // (effective layer 0) before the Clos candidates (effective layer 1).

    const std::string myLayerZeroInstance = LayerZeroNetInstanceId(topoInfo_, rankIdxToSyncEndpoint_, myRank_);
    const std::string peerLayerZeroInstance = LayerZeroNetInstanceId(topoInfo_, rankIdxToSyncEndpoint_, targetRank);
    const bool hasUsableLayerZeroInstances =
        IsUsableNetInstanceId(myLayerZeroInstance) && IsUsableNetInstanceId(peerLayerZeroInstance);
    const bool bothEmpty = myLayerZeroInstance.empty() && peerLayerZeroInstance.empty();
    const bool bothUnknown =
        IsUnknownNetInstanceId(myLayerZeroInstance) && IsUnknownNetInstanceId(peerLayerZeroInstance);
    // HCOMM may emit empty instance IDs when server-ID discovery fails. Neither empty IDs nor "unknown"
    // prove a shared domain: accept a matching missing-ID form only when a direct Mesh route was resolved.
    // Keep cross-domain selection for different valid IDs, one-sided missing IDs and peers without Mesh.
    const bool sameRootInfoInstance = hasUsableLayerZeroInstances ? myLayerZeroInstance == peerLayerZeroInstance :
                                                                    (bothEmpty || bothUnknown) && hasMesh;
    // UBX shares a merged layer-0 instance across four-device MESH groups. A topology edge
    // identifies peers in the same group even if their MESH endpoints cannot form a route.
    const bool sameLayerZeroInstance =
        sameRootInfoInstance && (hasMeshTopoEdge || !UsesMergedBaseLayer(rootInfo_, topoInfo_));

    std::vector<EidRoute> routeChoices;
    if (!sameLayerZeroInstance && (defaultMultiLinkEnabled_ || !netLayerPolicy_.empty())) {
        // Explicit policies also use cross-domain Clos routing, independently of automatic defaults.
        std::copy_if(allChoices.begin(), allChoices.end(), std::back_inserter(routeChoices), [](const auto& route) {
            return route.netType == NetType::Clos;
        });
    } else if (!defaultMultiLinkEnabled_ && hasMesh) {
        const auto meshIt = std::find_if(
            allChoices.begin(), allChoices.end(), [](const EidRoute& route) { return route.netType == NetType::Mesh; });
        routeChoices.push_back(*meshIt);
    } else {
        routeChoices = allChoices;
    }

    if (routeChoices.empty()) {
        SHM_LOG_INFO(
            "EID route: no usable route choices for rank "
            << myRank_ << " to target rank " << targetRank << ", hasMesh=" << hasMesh
            << ", closCandidateCount=" << candidates.size() << ", configuredPolicyCount=" << netLayerPolicy_.size()
            << ", defaultMultiLink=" << defaultMultiLinkEnabled_);
        return ACLSHMEM_NOT_SUPPORTED;
    }

    routes.resize(routeCount);
    for (uint32_t routeIdx : selected) {
        routes[routeIdx] = routeChoices[routeIdx % routeChoices.size()];
    }

    if (sameLayerZeroInstance && !netLayerPolicy_.empty()) {
        std::map<uint32_t, std::vector<const EidRoute*>> candidatesByLayer;
        for (const auto& candidate : allChoices) {
            candidatesByLayer[candidate.netLayer].push_back(&candidate);
        }
        std::map<uint32_t, size_t> nextByLayer;
        for (const auto& policy : netLayerPolicy_) {
            const uint32_t qpIdx = policy.first;
            const uint32_t requestedLayer = policy.second;
            // Count every request, including unselected q, to retain dense path assignment.
            const size_t ordinal = nextByLayer[requestedLayer]++;
            if (!std::binary_search(selected.begin(), selected.end(), qpIdx)) {
                continue;
            }
            const auto layerIt = candidatesByLayer.find(requestedLayer);
            if (layerIt == candidatesByLayer.end() || layerIt->second.empty()) {
                SHM_LOG_ERROR(
                    "UDMA netLayer " << requestedLayer << " is unavailable between same-domain rank " << myRank_
                                     << " and target rank " << targetRank);
                routes.clear();
                return ACLSHMEM_INVALID_VALUE;
            }
            const auto& layerCandidates = layerIt->second;
            routes[qpIdx] = *layerCandidates[ordinal % layerCandidates.size()];
            if (routes[qpIdx].netLayer != requestedLayer) {
                SHM_LOG_ERROR(
                    "Resolved UDMA netLayer " << routes[qpIdx].netLayer << " does not match requested layer "
                                              << requestedLayer << " for QP " << qpIdx);
                routes.clear();
                return ACLSHMEM_INNER_ERROR;
            }
        }
    }

    for (uint32_t routeIdx : selected) {
        const auto& route = routes[routeIdx];
        const auto policyIt = netLayerPolicy_.find(routeIdx);
        const bool explicitPolicyApplied = sameLayerZeroInstance && policyIt != netLayerPolicy_.end();
        SHM_LOG_INFO(
            "UDMA route selected, myRank "
            << myRank_ << ", targetRank " << targetRank << ", routeIdx " << routeIdx << ", netType "
            << static_cast<uint32_t>(route.netType) << ", netLayer " << route.netLayer << ", netInstanceId \""
            << route.netInstanceId << "\", planeId \"" << route.planeId << "\", portCount " << route.portCount
            << ", localEidIndex " << route.localEidIndex << ", remoteEidIndex " << route.remoteEidIndex
            << ", defaultMultiLink=" << defaultMultiLinkEnabled_ << ", sameLayerZeroInstance=" << sameLayerZeroInstance
            << ", source=" << (explicitPolicyApplied ? "explicit" : "default") << ", requestedNetLayer="
            << (policyIt == netLayerPolicy_.end() ? std::string("default") : std::to_string(policyIt->second))
            << ", configuredPolicyIgnored=" << (policyIt != netLayerPolicy_.end() && !explicitPolicyApplied));
    }
    return ACLSHMEM_SUCCESS;
}

Result TopoQuerier::GetEidRoutes(uint32_t targetRank, uint32_t routeCount, std::vector<EidRoute>& routes)
{
    return ResolveEidRoutes(targetRank, routeCount, routes);
}

Result TopoQuerier::GetEidRoutes(
    uint32_t targetRank, uint32_t routeCount, const std::vector<uint32_t>& selected, std::vector<EidRoute>& routes)
{
    return ResolveEidRoutes(targetRank, routeCount, selected, routes);
}

bool TopoQuerier::GetEidRoute(
    uint32_t targetRank, uint32_t& localEidIndex, EidData& localEidRaw, uint32_t& remoteEidIndex)
{
    std::vector<EidRoute> routes;
    // This legacy single-route interface returns the default route and must not inherit
    // per-QP layer policies configured for GetEidRoutes().
    TopoQuerier defaultQuerier(
        rootInfo_, topoInfo_, myRank_, rankToLocalId_, rankIdxToSyncEndpoint_, {}, defaultMultiLinkEnabled_);
    if (defaultQuerier.ResolveEidRoutes(targetRank, 1U, routes) != ACLSHMEM_SUCCESS || routes.empty()) {
        return false;
    }
    localEidIndex = routes.front().localEidIndex;
    localEidRaw = routes.front().localEidRaw;
    remoteEidIndex = routes.front().remoteEidIndex;
    return true;
}

} // namespace transport
} // namespace shm
