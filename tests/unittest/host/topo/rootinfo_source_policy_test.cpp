/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <algorithm>
#include <arpa/inet.h>
#include <cstring>
#include <fstream>
#include <optional>
#include <set>
#include <tuple>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "transport/topo/topo_reader.h"
#include "aclshmemi_product_strategy.h"
#include "aclshmemi_types.h"
#include "mock_hal.h"
#include "utils/shmemi_logger.h"

namespace shm {
namespace transport {
using shm::topo::MockHal;
namespace {

class MockGuard {
public:
    ~MockGuard() { testing::Mock::VerifyAndClear(&MockHal::instance()); }
};

class topology_log_capture_t {
public:
    topology_log_capture_t()
    {
        active_ = this;
        aclshmem_log::aclshmem_out_logger::Instance().set_extern_log_func(Capture, true);
    }
    ~topology_log_capture_t()
    {
        aclshmem_log::aclshmem_out_logger::Instance().set_extern_log_func(nullptr, true);
        active_ = nullptr;
    }
    size_t Count(int level, const std::string& text = "") const
    {
        return static_cast<size_t>(std::count_if(logs_.begin(), logs_.end(), [&](const auto& log) {
            return log.first == level && log.second.find(text) != std::string::npos;
        }));
    }

private:
    static void Capture(int32_t level, const char* text)
    {
        if (active_ != nullptr) {
            active_->logs_.emplace_back(level, text);
        }
    }
    inline static thread_local topology_log_capture_t* active_ = nullptr;
    std::vector<std::pair<int32_t, std::string>> logs_;
};

} // namespace

class RootInfoSourcePolicyTest : public testing::Test {
protected:
    void SetUp() override
    {
        char path[] = "/tmp/aclshmem_rootinfo_policy_XXXXXX";
        const int fd = mkstemp(path);
        ASSERT_GE(fd, 0);
        close(fd);
        path_ = path;
        std::ofstream file(path_);
        file << "{\"source\":\"sentinel\"}";
        ASSERT_TRUE(file.good());
    }
    void TearDown() override { unlink(path_.c_str()); }
    static bool Failed(uint32_t, int, nlohmann::json&) { return false; }
    bool Read(nlohmann::json& out)
    {
        std::ifstream file(path_);
        return file.is_open() && static_cast<bool>(file >> out);
    }
    static bool GenerateJson(uint32_t phyId, int family, nlohmann::json& out)
    {
        return TopoReader::TryGenerateRootInfoJson(phyId, family, out);
    }
    static bool ParseJson(const nlohmann::json& json, uint32_t phyId, RootInfo& out)
    {
        return TopoReader::ParseRootInfoJson(json, phyId, out);
    }
    void ExpectUboeOnlyGeneration()
    {
        testing::Mock::AllowLeak(&MockHal::instance());
        EXPECT_CALL(MockHal::instance(), get_mainboard_id(0))
            .WillRepeatedly(
                testing::Return(std::optional<uint32_t>(shm::topo::ACLSHMEMI_MAIN_BOARD_ID_SERVER_650E_4P)));
        EXPECT_CALL(MockHal::instance(), get_driver_install_path()).WillRepeatedly(testing::Return("/driver-root"));
        EXPECT_CALL(MockHal::instance(), get_server_id(0)).WillRepeatedly(testing::Return(std::string("server-id")));
        EXPECT_CALL(MockHal::instance(), get_ue_list(0, testing::_))
            .WillRepeatedly(testing::Invoke([](int, UEList* ue) {
                *ue = {};
                ue->ueNum = 1;
                ue->ueList[0].eidNum = 1;
                auto& eid = ue->ueList[0].eidList[0].eid;
                eid.raw[7] = 0xC0; // UBOE protocol, no MESH or RoCE entity.
                eid.raw[6] = 192;
                eid.raw[12] = 0;
                eid.raw[13] = 2;
                eid.raw[14] = 99;
                return 0;
            }));
    }
    void WriteRdmaFile(const std::string& type, const std::string& address)
    {
        nlohmann::json addr = {{"addr_type", type}, {"addr", address}, {"plane_id", "plane0"}, {"ports", {"d2h"}}};
        nlohmann::json level = {
            {"net_layer", 3},
            {"net_type", "CLOS"},
            {"net_instance_id", "cluster"},
            {"rank_addr_list", nlohmann::json::array({addr})}};
        nlohmann::json rank = {{"device_id", 0}, {"local_id", 0}, {"level_list", nlohmann::json::array({level})}};
        std::ofstream file(path_, std::ios::trunc);
        ASSERT_TRUE(file.is_open());
        file << nlohmann::json{{"rank_list", nlohmann::json::array({rank})}}.dump();
        ASSERT_TRUE(file.good());
    }
    static bool PolicyGenerated(uint32_t, int, nlohmann::json& out)
    {
        out = PolicyJson("os_x", 7);
        return true;
    }
    static nlohmann::json PolicyJson(const std::string& instance, uint32_t localId)
    {
        return {
            {"topo_file_path", "/driver-root/driver/topo/950/atlas_650E.json"},
            {"rank_list",
             nlohmann::json::array(
                 {{{"device_id", 0},
                   {"local_id", localId},
                   {"level_list", nlohmann::json::array(
                                      {{{"net_layer", 0},
                                        {"net_type", "TOPO_FILE_DESC"},
                                        {"net_instance_id", instance},
                                        {"rank_addr_list", nlohmann::json::array(
                                                               {{{"addr_type", "EID"},
                                                                 {"addr", "000000000008030000100000df000901"},
                                                                 {"plane_id", "plane_0"},
                                                                 {"ports", {"0/8"}}}})}}})}}})}};
    }
    void WritePolicyFile(const std::string& instance)
    {
        std::ofstream file(path_, std::ios::trunc);
        ASSERT_TRUE(file.is_open());
        file << PolicyJson(instance, 3).dump();
        ASSERT_TRUE(file.good());
    }
    std::string path_;
    static bool HasMeshRoute(const RootInfo& local, const RootInfo& peer)
    {
        TopoInfo topo;
        topo.meshTopoEdges.push_back(MeshTopoEdge{0, 1, {"0/8"}, {"1/8"}});
        std::vector<std::vector<SyncEndpoint>> endpoints(2);
        const RootInfo* roots[] = {&local, &peer};
        for (size_t rank = 0; rank < 2; ++rank) {
            for (const auto& entry : roots[rank]->eidIndexToRankAddr) {
                const auto& addr = *entry.second;
                if (addr.levelInfo->netLayer != 0) {
                    continue;
                }
                SyncEndpoint endpoint;
                endpoint.netLayer = addr.levelInfo->netLayer;
                endpoint.netType = addr.levelInfo->netType;
                endpoint.netInstanceId = addr.levelInfo->netInstanceId;
                endpoint.fabric = TopoFabric::Mesh;
                endpoint.planeId = addr.planeId;
                endpoint.ports = addr.ports;
                endpoint.eidIndex = entry.first;
                endpoints[rank].push_back(std::move(endpoint));
            }
        }
        const std::vector<uint32_t> localIds{local.localId, peer.localId};
        TopoQuerier querier(local, topo, 0, localIds, endpoints);
        uint32_t localIndex = 0;
        uint32_t remoteIndex = 0;
        EidData raw{};
        return querier.GetEidRoute(1, localIndex, raw, remoteIndex);
    }
};

TEST_F(RootInfoSourcePolicyTest, UnusableGeneratedRootinfoTriesFile)
{
    MockGuard mock_guard;
    testing::Mock::AllowLeak(&MockHal::instance());
    EXPECT_CALL(MockHal::instance(), get_mainboard_id(0))
        .WillRepeatedly(testing::Return(std::optional<uint32_t>(shm::topo::ACLSHMEMI_MAIN_BOARD_ID_SERVER_650E_4P)));
    EXPECT_CALL(MockHal::instance(), get_driver_install_path()).WillRepeatedly(testing::Return("/driver-root"));
    EXPECT_CALL(MockHal::instance(), get_server_id(0)).WillRepeatedly(testing::Return("server-id"));
    uint32_t ueCount = 0;
    EXPECT_CALL(MockHal::instance(), get_ue_list(0, testing::_))
        .Times(4)
        .WillRepeatedly(testing::Invoke([&ueCount](int, UEList* ue) {
            *ue = {};
            ue->ueNum = ueCount;
            return 0;
        }));
    // Cover both an empty UE list and a list whose UEs have no usable EID.
    for (ueCount = 0; ueCount < 2; ++ueCount) {
        SCOPED_TRACE(ueCount);
        WritePolicyFile("file-machine");
        RootInfo out{};
        {
            topology_log_capture_t logs;
            ASSERT_TRUE(TopoReader::ParseRootInfo(0, out, GenerateJson, path_));
            EXPECT_EQ(out.localId, 3U);
            EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
        }
        ASSERT_EQ(unlink(path_.c_str()), 0);
        {
            topology_log_capture_t logs;
            EXPECT_FALSE(TopoReader::ParseRootInfo(0, out, GenerateJson, path_));
            EXPECT_TRUE(out.eidIndexToRankAddr.empty());
            EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 1U);
        }
    }
}

TEST_F(RootInfoSourcePolicyTest, CardUeQueryFailureReportsOnlyTerminalError)
{
    MockGuard mock_guard;
    testing::Mock::AllowLeak(&MockHal::instance());
    EXPECT_CALL(MockHal::instance(), get_mainboard_id(0))
        .WillRepeatedly(testing::Return(std::optional<uint32_t>(shm::topo::ACLSHMEMI_MAIN_BOARD_ID_CARD_NOMESH)));
    EXPECT_CALL(MockHal::instance(), get_driver_install_path()).WillRepeatedly(testing::Return("/driver-root"));
    EXPECT_CALL(MockHal::instance(), get_ue_list(0, testing::_)).Times(2).WillRepeatedly(testing::Return(-1));

    for (const bool fileAvailable : {true, false}) {
        if (fileAvailable) {
            WritePolicyFile("file-machine");
        } else {
            ASSERT_EQ(unlink(path_.c_str()), 0);
        }
        RootInfo out{};
        topology_log_capture_t logs;
        EXPECT_EQ(TopoReader::ParseRootInfo(0, out, GenerateJson, path_), fileAvailable);
        EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), fileAvailable ? 0U : 1U);
    }
}

TEST_F(RootInfoSourcePolicyTest, OptionalFileNeverOverridesGeneration)
{
    // The fallback file is consulted only when generation fails. Even a file
    // carrying extra layers or foreign-device instances must not influence a
    // working generation result.
    for (const auto* type : {"TOPO_FILE_DESC", "CLOS"}) {
        const auto generator = +[](uint32_t phyId, int, nlohmann::json& out) {
            out = PolicyJson("same-domain", 7);
            out["rank_list"][0]["device_id"] = phyId;
            if (phyId == 1) {
                out["rank_list"][0]["level_list"][0]["net_type"] = "CLOS";
            }
            return true;
        };
        const uint32_t phyId = std::string(type) == "CLOS" ? 1U : 0U;
        for (const auto* instance : {"same-domain", "file-domain"}) {
            auto file = PolicyJson(instance, 3);
            file["rank_list"][0]["device_id"] = phyId;
            auto& levels = file["rank_list"][0]["level_list"];
            levels[0]["net_type"] = type;
            if (phyId == 0) {
                auto clos = levels[0];
                clos["net_type"] = "CLOS";
                clos["net_instance_id"] = "extra-clos-domain";
                levels.push_back(std::move(clos));
            }
            auto other = PolicyJson("other-domain", 2)["rank_list"][0];
            other["device_id"] = 2;
            file["rank_list"].insert(file["rank_list"].begin(), other);
            std::ofstream(path_) << file;
            topology_log_capture_t logs;
            RootInfo out{};
            ASSERT_TRUE(TopoReader::ParseRootInfo(phyId, out, generator, path_));
            EXPECT_EQ(out.localId, 7U);
            EXPECT_EQ(out.levels[0]->netInstanceId, "same-domain");
            EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL), 0U);
            EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
        }
    }
}

TEST_F(RootInfoSourcePolicyTest, FileAndGeneratedSourcesYieldIdenticalParsedRootinfo)
{
    // Independent file fixture follows HCOMM's 650E sample; PG endpoints are deliberately absent.
    const auto fixture = nlohmann::json::parse(R"json(
    {
      "version": "1.0",
      "topo_file_path": "/driver-root/driver/topo/950/atlas_650E.json",
      "rank_list": [
        {
          "device_id": 0,
          "local_id": 0,
          "level_list": [
            {
              "net_layer": 0,
              "net_type": "TOPO_FILE_DESC",
              "net_instance_id": "sp_1_srv_1",
              "rank_addr_list": [
                {
                  "addr_type": "EID",
                  "addr": "000000000008030000100000df000901",
                  "plane_id": "plane_0",
                  "ports": [
                    "0/8"
                  ]
                },
                {
                  "addr_type": "EID",
                  "addr": "000000000007030000100000df000801",
                  "plane_id": "plane_0",
                  "ports": [
                    "0/7"
                  ]
                },
                {
                  "addr_type": "EID",
                  "addr": "000000000006030000100000df000701",
                  "plane_id": "plane_0",
                  "ports": [
                    "0/6"
                  ]
                },
                {
                  "addr_type": "EID",
                  "addr": "000000000005030000100000df000601",
                  "plane_id": "plane_0",
                  "ports": [
                    "0/5"
                  ]
                },
                {
                  "addr_type": "EID",
                  "addr": "000000000004030000100000df000501",
                  "plane_id": "plane_0",
                  "ports": [
                    "0/4"
                  ]
                },
                {
                  "addr_type": "EID",
                  "addr": "000000000003030000100000df000401",
                  "plane_id": "plane_0",
                  "ports": [
                    "0/3"
                  ]
                },
                {
                  "addr_type": "EID",
                  "addr": "000000000047050000100000df001800",
                  "plane_id": "plane_1",
                  "ports": [
                    "1/7"
                  ]
                },
                {
                  "addr_type": "EID",
                  "addr": "000000000046050000100000df001700",
                  "plane_id": "plane_1",
                  "ports": [
                    "1/6"
                  ]
                },
                {
                  "addr_type": "EID",
                  "addr": "000000000045050000100000df001600",
                  "plane_id": "plane_1",
                  "ports": [
                    "1/5"
                  ]
                },
                {
                  "addr_type": "EID",
                  "addr": "000000000044050000100000df001500",
                  "plane_id": "plane_1",
                  "ports": [
                    "1/4"
                  ]
                },
                {
                  "addr_type": "EID",
                  "addr": "000000000043050000100000df001400",
                  "plane_id": "plane_1",
                  "ports": [
                    "1/3"
                  ]
                },
                {
                  "addr_type": "EID",
                  "addr": "000000000042050000100000df001300",
                  "plane_id": "plane_1",
                  "ports": [
                    "1/2"
                  ]
                }
              ]
            },
            {
              "net_layer": 2,
              "net_type": "CLOS",
              "net_instance_id": "cluster",
              "rank_addr_list": [
                {
                  "addr_type": "IPV4",
                  "addr": "10.10.20.2",
                  "plane_id": "plane_uboe",
                  "ports": [
                    "1/8"
                  ]
                }
              ]
            }
          ]
        }
      ]
    }
    )json");
    MockGuard mock_guard;
    testing::Mock::AllowLeak(&MockHal::instance());
    EXPECT_CALL(MockHal::instance(), get_driver_install_path()).WillRepeatedly(testing::Return("/driver-root"));
    EXPECT_CALL(MockHal::instance(), get_server_id(0)).WillRepeatedly(testing::Return(std::string("sp_1_srv_1")));
    ON_CALL(MockHal::instance(), get_spod_info(testing::_, testing::_))
        .WillByDefault(testing::Invoke([](int, dcmi_spod_info* info) {
            *info = {};
            info->super_pod_id = 1;
            info->server_index = 1;
            return 0;
        }));
    EXPECT_CALL(MockHal::instance(), get_ue_list(0, testing::_)).WillOnce(testing::Invoke([](int, UEList* ue) {
        *ue = {};
        ue->ueNum = 3;
        const std::vector<std::vector<std::string>> entities = {
            {"00000000003f030000100000df000b01", "000000000008030000100000df000901", "000000000007030000100000df000801",
             "000000000006030000100000df000701", "000000000005030000100000df000601", "000000000004030000100000df000501",
             "000000000003030000100000df000401"},
            {"00000000007f050000100000df001b00", "000000000047050000100000df001800", "000000000046050000100000df001700",
             "000000000045050000100000df001600", "000000000044050000100000df001500", "000000000043050000100000df001400",
             "000000000042050000100000df001300"},
            {"0000000000ff0ac0000000000a140200"}};
        for (size_t die = 0; die < entities.size(); ++die) {
            ue->ueList[die].eidNum = entities[die].size();
            for (size_t eid = 0; eid < entities[die].size(); ++eid) {
                for (size_t byte = 0; byte < 16; ++byte) {
                    ue->ueList[die].eidList[eid].eid.raw[byte] =
                        static_cast<uint8_t>(std::stoul(entities[die][eid].substr(byte * 2, 2), nullptr, 16));
                }
            }
        }
        return 0;
    }));
    const auto board = shm::topo::ACLSHMEMI_MAIN_BOARD_ID_SERVER_650E_4P;
    auto strategy = shm::topo::aclshmemi_product_strategy_t::create(board);
    ASSERT_NE(strategy, nullptr);
    auto root = strategy->get_root_info(0, board);
    ASSERT_TRUE(root.has_value());
    const auto generated = nlohmann::json::parse(shm::topo::aclshmemi_root_info_to_string(*root));
    {
        std::ofstream file(path_, std::ios::trunc);
        ASSERT_TRUE(file.is_open());
        file << fixture.dump();
        ASSERT_TRUE(file.good());
    }
    nlohmann::json from_file;
    ASSERT_TRUE(Read(from_file));
    RootInfo parsed_generated{};
    RootInfo parsed_file{};
    ASSERT_TRUE(ParseJson(generated, 0, parsed_generated));
    ASSERT_TRUE(ParseJson(from_file, 0, parsed_file));
    EXPECT_EQ(parsed_generated.topoFilePath, parsed_file.topoFilePath);
    EXPECT_EQ(parsed_generated.deviceId, parsed_file.deviceId);
    EXPECT_EQ(parsed_generated.localId, parsed_file.localId);
    EXPECT_EQ(parsed_generated.totalEidCount, 13U);
    EXPECT_EQ(parsed_generated.totalEidCount, parsed_file.totalEidCount);
    ASSERT_EQ(parsed_generated.levels.size(), parsed_file.levels.size());
    for (size_t i = 0; i < parsed_generated.levels.size(); ++i) {
        EXPECT_EQ(parsed_generated.levels[i]->netLayer, parsed_file.levels[i]->netLayer);
        EXPECT_EQ(parsed_generated.levels[i]->netInstanceId, parsed_file.levels[i]->netInstanceId);
        EXPECT_EQ(parsed_generated.levels[i]->netType, parsed_file.levels[i]->netType);
        EXPECT_EQ(parsed_generated.levels[i]->netAttr, parsed_file.levels[i]->netAttr);
    }
    // Compare complete per-layer endpoint sets, including every mesh EID, plane and port.
    const auto addresses = [](const RootInfo& info) {
        std::set<std::tuple<uint32_t, RankAddrType, EidData, std::string, std::vector<EidPort>>> result;
        for (const auto& entry : info.eidIndexToRankAddr) {
            const auto& addr = *entry.second;
            auto ports = addr.ports;
            std::sort(ports.begin(), ports.end());
            result.emplace(addr.levelInfo->netLayer, addr.addrType, addr.eidData, addr.planeId, ports);
        }
        return result;
    };
    EXPECT_EQ(addresses(parsed_generated), addresses(parsed_file));

    auto peerJson = PolicyJson("sp_1_srv_1", 1);
    peerJson["rank_list"][0]["level_list"][0]["rank_addr_list"][0]["ports"] = {"1/8"};
    RootInfo peer{};
    ASSERT_TRUE(ParseJson(peerJson, 0, peer));
    EXPECT_TRUE(HasMeshRoute(parsed_generated, peer));
    EXPECT_TRUE(HasMeshRoute(parsed_file, peer));
    // A changed machine identity must still be rejected by route domain isolation.
    auto mutated = generated;
    mutated["rank_list"][0]["level_list"][0]["net_instance_id"] = "another-machine";
    RootInfo parsed_mutated{};
    ASSERT_TRUE(ParseJson(mutated, 0, parsed_mutated));
    EXPECT_FALSE(HasMeshRoute(parsed_mutated, peer));
}

TEST_F(RootInfoSourcePolicyTest, UnusableGeneratedRdmaAddressAlwaysTriesFile)
{
    // A wrong-family result need not contain a UBOE plane.
    const auto generator = +[](uint32_t, int family, nlohmann::json& out) {
        const bool wantV4 = family == AF_INET;
        out = {
            {"rank_list",
             nlohmann::json::array(
                 {{{"device_id", 0},
                   {"local_id", 0},
                   {"level_list", nlohmann::json::array(
                                      {{{"net_type", "CLOS"},
                                        {"rank_addr_list", nlohmann::json::array(
                                                               {{{"addr_type", wantV4 ? "IPV6" : "IPV4"},
                                                                 {"addr", wantV4 ? "2001:db8::99" : "192.0.2.99"},
                                                                 {"plane_id", "roce"}}})}}})}}})}};
        return true;
    };
    for (const auto type : {IpV4, IpV6}) {
        SCOPED_TRACE(type);
        WriteRdmaFile(type == IpV4 ? "IPV4" : "IPV6", type == IpV4 ? "192.0.2.7" : "2001:db8::7");
        net_addr_t expected{};
        expected.type = type;
        nlohmann::json fileJson;
        ASSERT_TRUE(Read(fileJson));
        ASSERT_TRUE(TopoReader::ParseRdmaNetAddrJson(fileJson, 0, expected));
        net_addr_t actual{};
        actual.type = type;
        topology_log_capture_t logs;
        ASSERT_TRUE(TopoReader::ParseRdmaNetAddr(0, actual, path_, generator));
        EXPECT_EQ(actual.type, type);
        if (type == IpV4) {
            EXPECT_EQ(actual.ip.ipv4.s_addr, expected.ip.ipv4.s_addr);
        } else {
            EXPECT_EQ(std::memcmp(&actual.ip.ipv6, &expected.ip.ipv6, sizeof(in6_addr)), 0);
        }
        EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
    }
    ASSERT_EQ(unlink(path_.c_str()), 0);
    net_addr_t out{};
    out.type = IpV4;
    topology_log_capture_t logs;
    EXPECT_FALSE(TopoReader::ParseRdmaNetAddr(0, out, path_, generator));
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 1U);
}

TEST_F(RootInfoSourcePolicyTest, MixedSourcesDivergedInstanceKeepsGenerated)
{
    WritePolicyFile("sp_1_srv_1");
    topology_log_capture_t logs;
    RootInfo out{};
    ASSERT_TRUE(TopoReader::ParseRootInfo(0, out, PolicyGenerated, path_));
    EXPECT_EQ(out.localId, 7U);
    EXPECT_EQ(out.levels[0]->netInstanceId, "os_x");
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL), 0U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
}

TEST_F(RootInfoSourcePolicyTest, MixedSourcesSameInstanceKeepsGenerated)
{
    WritePolicyFile("os_x");
    topology_log_capture_t logs;
    RootInfo out{};
    ASSERT_TRUE(TopoReader::ParseRootInfo(0, out, PolicyGenerated, path_));
    EXPECT_EQ(out.localId, 7U);
    EXPECT_EQ(out.levels[0]->netInstanceId, "os_x");
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL), 0U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
}

TEST_F(RootInfoSourcePolicyTest, MixedSourcesMeshRouteRequiresMatchingInstance)
{
    const auto generate = +[](uint32_t, int, nlohmann::json& out) {
        out = PolicyJson("os_x", 0);
        return true;
    };
    for (const std::string instance : {"os_x", "file-machine"}) {
        SCOPED_TRACE(instance);
        auto json = PolicyJson(instance, 1);
        auto& rank = json["rank_list"][0];
        rank["device_id"] = 1;
        auto& addr = rank["level_list"][0]["rank_addr_list"][0];
        addr["addr"] = "02";
        addr["ports"] = {"1/8"};
        {
            std::ofstream file(path_, std::ios::trunc);
            file << json;
            ASSERT_TRUE(file.good());
        }
        RootInfo local{};
        RootInfo peer{};
        ASSERT_TRUE(TopoReader::ParseRootInfo(0, local, generate, path_));
        ASSERT_TRUE(TopoReader::ParseRootInfo(1, peer, Failed, path_));
        const bool sameInstance = instance == "os_x";
        EXPECT_EQ(HasMeshRoute(local, peer), sameInstance);
        EXPECT_EQ(HasMeshRoute(peer, local), sameInstance);
    }
}

TEST_F(RootInfoSourcePolicyTest, GenerationOnlyStaysGenerated)
{
    ASSERT_EQ(unlink(path_.c_str()), 0);
    topology_log_capture_t logs;
    RootInfo out{};
    ASSERT_TRUE(TopoReader::ParseRootInfo(0, out, PolicyGenerated, path_));
    EXPECT_EQ(out.localId, 7U);
    EXPECT_EQ(out.levels[0]->netInstanceId, "os_x");
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL), 0U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
}

TEST_F(RootInfoSourcePolicyTest, UnusableOptionalFileStaysSilent)
{
    // "" is the zero-byte file: present on disk but contentless, e.g. left behind
    // by a crashed writer. TryLoadRootInfoFile must treat it like invalid JSON and
    // keep the generated rootinfo authoritative without a log.
    auto wrongDevice = PolicyJson("file-domain", 3);
    wrongDevice["rank_list"][0]["device_id"] = 9;
    auto badRank = PolicyJson("file-domain", 3);
    badRank["rank_list"].insert(badRank["rank_list"].begin(), nlohmann::json{{"device_id", 9}});
    auto badEid = PolicyJson("file-domain", 3);
    badEid["rank_list"][0]["level_list"][0]["rank_addr_list"][0]["addr"] = "invalid-eid";
    for (const auto& text : std::vector<std::string>{
             "", "{", "{}", R"({"topo_file_path":"x","rank_list":[0]})", wrongDevice.dump(), badRank.dump(),
             badEid.dump()}) {
        SCOPED_TRACE(text);
        {
            std::ofstream file(path_, std::ios::trunc);
            file << text;
        }
        topology_log_capture_t logs;
        RootInfo out{};
        ASSERT_TRUE(TopoReader::ParseRootInfo(0, out, PolicyGenerated, path_));
        EXPECT_EQ(out.localId, 7U);
        EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL), 0U);
        EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
    }
}

TEST_F(RootInfoSourcePolicyTest, RealChainFailureEmitsExactlyOneTerminalError)
{
    // Full orchestration entry (ParseRootInfo -> generator):
    // generation probes in both 1825 and non-1825 builds emit WARN, and the parse entry emits
    // the single terminal ERROR. The fallback file is removed so the file
    // branch cannot add terminal diagnostics; the explicit path keeps the case hermetic.
    ASSERT_EQ(unlink(path_.c_str()), 0);
    MockGuard mock_guard;
    testing::Mock::AllowLeak(&MockHal::instance());
    EXPECT_CALL(MockHal::instance(), get_mainboard_id(testing::_)).WillOnce(testing::Return(std::nullopt));

    topology_log_capture_t logs;
    RootInfo out{};
    EXPECT_FALSE(TopoReader::ParseRootInfo(0, out, TopoReader::TryGenerateRootInfoJson, path_));
    // Exactly one terminal ERROR, owned by the parse entry; the generation
    // chain only adds WARN/DEBUG lines (branch-specific text).
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL, "Failed to load rootinfo"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 1U);
}

TEST_F(RootInfoSourcePolicyTest, RealChainGenerationFailureWithValidFileEmitsNoError)
{
    WritePolicyFile("file-machine");
    MockGuard mock_guard;
    testing::Mock::AllowLeak(&MockHal::instance());
    EXPECT_CALL(MockHal::instance(), get_mainboard_id(testing::_)).WillOnce(testing::Return(std::nullopt));
    topology_log_capture_t logs;
    RootInfo out{};
    ASSERT_TRUE(TopoReader::ParseRootInfo(0, out, TopoReader::TryGenerateRootInfoJson, path_));
    EXPECT_EQ(out.localId, 3U);
    EXPECT_EQ(out.levels[0]->netInstanceId, "file-machine");
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
}

TEST_F(RootInfoSourcePolicyTest, GeneralGenerationSourceIsDriverApiNotVirtualTopology)
{
    // The general rootinfo source serves UDMA endpoints and plain topo consumers.
    // It must stay on the driver topo_addr_info chain and never run the RDMA-only
    // virtual topology generator, so processes that never enable the RDMA backend
    // are free of RDMA generation side effects. The WARN prefixes identify the
    // chain: "topo_addr_info_get_size:" (driver) vs "rootinfo generation:" (1825
    // virtual topology).
    ASSERT_EQ(unlink(path_.c_str()), 0);
    MockGuard mock_guard;
    testing::Mock::AllowLeak(&MockHal::instance());
    EXPECT_CALL(MockHal::instance(), get_mainboard_id(testing::_)).WillOnce(testing::Return(std::nullopt));

    topology_log_capture_t logs;
    RootInfo out{};
    EXPECT_FALSE(TopoReader::ParseRootInfo(0, out, TopoReader::TryGenerateRootInfoJson, path_));
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "topo_addr_info_get_size:"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "rootinfo generation:"), 0U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 1U);
}

TEST_F(RootInfoSourcePolicyTest, ParseRdmaNetAddrDefaultsToRdmaSource)
{
    // The RDMA entry point keeps the RDMA-only default source: the virtual
    // topology chain on 1825 builds, the driver chain elsewhere.
    ASSERT_EQ(unlink(path_.c_str()), 0);
    MockGuard mock_guard;
    testing::Mock::AllowLeak(&MockHal::instance());
    EXPECT_CALL(MockHal::instance(), get_mainboard_id(testing::_)).WillOnce(testing::Return(std::nullopt));

    topology_log_capture_t logs;
    net_addr_t out{};
    out.type = IpV4;
    EXPECT_FALSE(TopoReader::ParseRdmaNetAddr(0, out, path_));
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "rootinfo generation:"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "topo_addr_info_get_size:"), 0U);
#else
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "topo_addr_info_get_size:"), 1U);
#endif
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 1U);
}

TEST_F(RootInfoSourcePolicyTest, GeneratedUboeOnlyFallsBackToFileIpv4)
{
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    GTEST_SKIP() << "UBOE-only generation uses the non-1825 product strategy";
#else
    MockGuard mock_guard;
    ExpectUboeOnlyGeneration();
    nlohmann::json generated;
    ASSERT_TRUE(GenerateJson(0, AF_INET, generated));
    ASSERT_EQ(generated["rank_list"][0]["level_list"].size(), 1U);
    EXPECT_EQ(generated["rank_list"][0]["level_list"][0]["rank_addr_list"][0]["plane_id"], "plane_uboe");
    WriteRdmaFile("IPV4", "192.0.2.7");
    topology_log_capture_t logs;
    net_addr_t out{};
    out.type = IpV4;
    ASSERT_TRUE(TopoReader::ParseRdmaNetAddr(0, out, path_));
    in_addr expected{};
    ASSERT_EQ(inet_pton(AF_INET, "192.0.2.7", &expected), 1);
    EXPECT_EQ(out.type, IpV4);
    EXPECT_EQ(out.ip.ipv4.s_addr, expected.s_addr);
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "does not currently support UBOE"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "served by fallback file"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
#endif
}

TEST_F(RootInfoSourcePolicyTest, GeneratedUboeOnlyFallsBackToFileIpv6)
{
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    GTEST_SKIP() << "UBOE-only generation uses the non-1825 product strategy";
#else
    MockGuard mock_guard;
    ExpectUboeOnlyGeneration();
    WriteRdmaFile("IPV6", "2001:db8::7");
    topology_log_capture_t logs;
    net_addr_t out{};
    out.type = IpV6;
    ASSERT_TRUE(TopoReader::ParseRdmaNetAddr(0, out, path_));
    in6_addr expected{};
    ASSERT_EQ(inet_pton(AF_INET6, "2001:db8::7", &expected), 1);
    EXPECT_EQ(out.type, IpV6);
    EXPECT_EQ(std::memcmp(&out.ip.ipv6, &expected, sizeof(expected)), 0);
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "served by fallback file"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
#endif
}

TEST_F(RootInfoSourcePolicyTest, UboeOnlyGenerationWithoutFileFailsWithSingleError)
{
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    GTEST_SKIP() << "UBOE-only generation uses the non-1825 product strategy";
#else
    MockGuard mock_guard;
    ExpectUboeOnlyGeneration();
    ASSERT_EQ(unlink(path_.c_str()), 0);
    topology_log_capture_t logs;
    net_addr_t out{};
    out.type = IpV4;
    EXPECT_FALSE(TopoReader::ParseRdmaNetAddr(0, out, path_));
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "does not currently support UBOE"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL, "Failed to load rootinfo"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 1U);
#endif
}

} // namespace transport
} // namespace shm
