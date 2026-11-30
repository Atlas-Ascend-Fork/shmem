/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <arpa/inet.h>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

#include "aclshmemi_virtual_topology_root_info.h"
#include "aclshmemi_product_strategy.h"
#include "mock_hal.h"
#include "transport/topo/topo_reader.h"
#include "utils/shmemi_logger.h"

namespace shm {
namespace topo {

namespace {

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

class fixed_nic_ip_resolver_t : public aclshmemi_nic_ip_resolver_t {
public:
    explicit fixed_nic_ip_resolver_t(std::string ip) : fixed_nic_ip_resolver_t("hrn5_0", std::move(ip)) {}
    fixed_nic_ip_resolver_t(std::string name, std::string ip) : name_(std::move(name)), ip_(std::move(ip)) {}

    std::optional<std::string> resolve(const std::string& name, int family) const override
    {
        (void)family;
        return name == name_ ? std::optional<std::string>(ip_) : std::nullopt;
    }

private:
    std::string name_;
    std::string ip_;
};

class family_nic_ip_resolver_t : public aclshmemi_nic_ip_resolver_t {
public:
    std::optional<std::string> resolve(const std::string& name, int family) const override
    {
        if (name != "hrn5_0") {
            return std::nullopt;
        }
        return family == AF_INET6 ? "2001:db8::40" : "192.0.2.40";
    }
};

void FillUbxUeList(UEList* ue_list)
{
    *ue_list = {};
    ue_list->ueNum = 2;

    auto& mesh = ue_list->ueList[0];
    mesh.eidNum = 2;
    mesh.eidList[0].eid.raw[5] = 0x41;
    mesh.eidList[0].eid.raw[6] = 3;
    mesh.eidList[1].eid.raw[5] = 0x42;
    mesh.eidList[1].eid.raw[6] = 3;

    auto& clos = ue_list->ueList[1];
    clos.eidNum = 3;
    clos.eidList[0].eid.raw[5] = 0x44;
    clos.eidList[0].eid.raw[6] = 2;
    clos.eidList[1].eid.raw[5] = 0x45;
    clos.eidList[1].eid.raw[6] = 2;
    clos.eidList[2].eid.raw[5] = 0x7F;
    clos.eidList[2].eid.raw[6] = 2;
}

} // namespace

class VirtualTopologyRootInfoTest : public testing::Test {
protected:
    void SetUp() override
    {
        testing::Mock::AllowLeak(&MockHal::instance());
        char path[] = "/tmp/aclshmem_virtual_topology_rootinfo_XXXXXX";
        const int fd = mkstemp(path);
        ASSERT_GE(fd, 0);
        close(fd);
        xml_path_ = path;
        generation_paths_ = {xml_path_ + "_sysfs"};
    }

    void TearDown() override
    {
        for (auto it = sysfs_entries_.rbegin(); it != sysfs_entries_.rend(); ++it) {
            unlink(it->c_str());
            rmdir(it->c_str());
        }
        if (!xml_path_.empty()) {
            std::remove(xml_path_.c_str());
        }
        testing::Mock::VerifyAndClearExpectations(&MockHal::instance());
    }

    void WriteXml(const std::string& xml)
    {
        std::ofstream file(xml_path_, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(file.is_open());
        file << xml;
        ASSERT_TRUE(file.good());
    }

    void WriteValidXml()
    {
        WriteXml("<system><ub><nic><net name=\"hrn5_0\"/></nic><npu chipphyid=\"0\"/></ub></system>");
    }

    void ExpectVisibleNpu()
    {
        EXPECT_CALL(MockHal::instance(), get_visible_phy_ids())
            .Times(testing::AnyNumber())
            .WillRepeatedly(testing::Return(std::vector<uint32_t>{0}));
    }

    void ExpectCardBaseGeneration()
    {
        EXPECT_CALL(MockHal::instance(), get_mainboard_id(0))
            .WillOnce(testing::Return(std::optional<uint32_t>(ACLSHMEMI_MAIN_BOARD_ID_CARD_NOMESH)));
        EXPECT_CALL(MockHal::instance(), get_driver_install_path()).WillOnce(testing::Return("/usr/local/Ascend"));
        EXPECT_CALL(MockHal::instance(), get_ue_list(0, testing::_)).WillOnce(testing::Invoke([](int, UEList* ue_list) {
            *ue_list = {};
            return 0;
        }));
        ExpectVisibleNpu();
    }

    void SysfsDir(const std::string& relative)
    {
        const std::string path = generation_paths_.sysfs_root + relative;
        ASSERT_EQ(mkdir(path.c_str(), 0755), 0);
        sysfs_entries_.push_back(path);
    }

    void PrepareSysfs()
    {
        // sysfs only feeds HCA discovery (device symlink + net names). NPU-NIC
        // affinity comes from the driver topo query, exactly like hcomm.
        for (const char* path :
             {"", "/devices", "/devices/switch0", "/devices/switch0/0000:00:00.0",
              "/devices/switch0/0000:00:00.0/0000:ff:00.0", "/devices/switch0/0000:00:00.0/0000:ff:00.0/net",
              "/devices/switch0/0000:00:00.0/0000:ff:00.0/net/eth0", "/class", "/class/infiniband",
              "/class/infiniband/hrn5_0"}) {
            SysfsDir(path);
        }
        const auto path = generation_paths_.sysfs_root + "/class/infiniband/hrn5_0/device";
        const auto target = generation_paths_.sysfs_root + "/devices/switch0/0000:00:00.0/0000:ff:00.0";
        ASSERT_EQ(symlink(target.c_str(), path.c_str()), 0);
        sysfs_entries_.push_back(path);
        EXPECT_CALL(MockHal::instance(), get_logic_id_from_phy_id(0))
            .WillRepeatedly(testing::Return(std::optional<uint32_t>(0)));
        EXPECT_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(0, std::string("hrn5_0"), testing::_))
            .WillRepeatedly(testing::Invoke([](int, const std::string&, int* topo_type) {
                *topo_type = 8; // DCMI_TOPO_TYPE_UB
                return 0;
            }));
    }

    std::string xml_path_;
    aclshmemi_xml_generation_paths_t generation_paths_;
    std::vector<std::string> sysfs_entries_;
};

TEST_F(VirtualTopologyRootInfoTest, CardFallsBackToTopologydXmlRoceLayer)
{
    ExpectCardBaseGeneration();
    WriteValidXml();
    // The fixture generation paths point to a non-existent sysfs root, so discovery
    // fails deterministically and the readable topologyd XML serves the RoCE layer.
    fixed_nic_ip_resolver_t resolver("10.20.30.40");
    topology_log_capture_t logs;
    auto root_info = aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_INET, generation_paths_);
    ASSERT_TRUE(root_info.has_value());
    EXPECT_EQ(logs.Count(aclshmem_log::INFO_LEVEL, "served by topologyd XML"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "falling back to topologyd XML"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
    ASSERT_EQ(root_info->ranks.size(), 1U);
    ASSERT_EQ(root_info->ranks[0].level_list.size(), 1U);
    const auto& layer = root_info->ranks[0].level_list[0];
    EXPECT_EQ(layer.level, 3);
    EXPECT_EQ(layer.net_type, "CLOS");
    ASSERT_EQ(layer.addr_list.size(), 1U);
    EXPECT_EQ(layer.addr_list[0].addr_type, "IPV4");
    EXPECT_EQ(layer.addr_list[0].addr, "10.20.30.40");
    EXPECT_EQ(layer.addr_list[0].plane_id, "plane0");
    ASSERT_EQ(layer.addr_list[0].ports.size(), 1U);
    EXPECT_EQ(layer.addr_list[0].ports[0], "d2h");
}

TEST_F(VirtualTopologyRootInfoTest, XmlIpv6AddressIsEmittedAsIpv6RootInfo)
{
    ExpectCardBaseGeneration();
    WriteValidXml();
    fixed_nic_ip_resolver_t resolver("2001:db8::40");

    topology_log_capture_t logs;
    // Default family: the resolver owns address selection; this pins that an IPv6
    // resolver address flows through the topologyd XML fallback into IPV6 output.
    auto root_info =
        aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_UNSPEC, generation_paths_);
    ASSERT_TRUE(root_info.has_value());
    EXPECT_EQ(logs.Count(aclshmem_log::INFO_LEVEL, "served by topologyd XML"), 1U);
    ASSERT_EQ(root_info->ranks.size(), 1U);
    ASSERT_EQ(root_info->ranks[0].level_list.size(), 1U);
    const auto& addr = root_info->ranks[0].level_list[0].addr_list[0];
    EXPECT_EQ(addr.addr_type, "IPV6");
    EXPECT_EQ(addr.addr, "2001:db8::40");

    const auto root_info_json = aclshmemi_root_info_to_string(*root_info);
    EXPECT_NE(root_info_json.find("\"addr_type\": \"IPV6\""), std::string::npos);
    EXPECT_NE(root_info_json.find("\"addr\": \"2001:db8::40\""), std::string::npos);
}

TEST_F(VirtualTopologyRootInfoTest, ExplicitIpv6SelectsIpv6FromDualStackGeneratedNic)
{
    ExpectCardBaseGeneration();
    PrepareSysfs();
    family_nic_ip_resolver_t resolver;

    auto root_info = aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_INET6, generation_paths_);
    ASSERT_TRUE(root_info.has_value());
    ASSERT_EQ(root_info->ranks.size(), 1U);
    const auto& addr = root_info->ranks[0].level_list[0].addr_list[0];
    EXPECT_EQ(addr.addr_type, "IPV6");
    EXPECT_EQ(addr.addr, "2001:db8::40");
}

TEST_F(VirtualTopologyRootInfoTest, GeneratedHcaUsesAssociatedInterfaceDespiteSameNameNetdev)
{
    class SameNameResolver : public aclshmemi_system_nic_ip_resolver_t {
    protected:
        std::vector<std::string> get_hca_interfaces(const std::string& name) const override
        {
            return name == "hrn5_0" ? std::vector<std::string>{"roce0"} : std::vector<std::string>{};
        }
        std::optional<std::string> get_interface_ip(const std::string& name, int family) const override
        {
            if (name == "hrn5_0") {
                return family == AF_INET6 ? "2001:db8::99" : "198.51.100.33";
            }
            if (name == "roce0") {
                return family == AF_INET6 ? "2001:db8::7" : "192.0.2.7";
            }
            return std::nullopt;
        }
    } resolver;

    ExpectCardBaseGeneration();
    PrepareSysfs();
    WriteValidXml();
    EXPECT_EQ(aclshmemi_get_roce_ip_from_xml(0, xml_path_, resolver, AF_INET), "198.51.100.33");
    auto root = aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_INET, generation_paths_);
    ASSERT_TRUE(root);
    const auto json = nlohmann::json::parse(aclshmemi_root_info_to_string(*root));
    net_addr_t address{};
    address.type = IpV4;
    ASSERT_TRUE(shm::transport::TopoReader::ParseRdmaNetAddrJson(json, 0, address));
    in_addr expected{};
    ASSERT_EQ(inet_pton(AF_INET, "192.0.2.7", &expected), 1);
    EXPECT_EQ(address.ip.ipv4.s_addr, expected.s_addr);
    EXPECT_EQ(resolver.resolve_hca("hrn5_0", AF_INET6), "2001:db8::7");
}

TEST_F(VirtualTopologyRootInfoTest, XmlAndDiscoveryFailureFailsWholeGeneration)
{
    ExpectCardBaseGeneration();
    WriteXml("<system><ub><net name=\"hrn5_0\"></system>");
    fixed_nic_ip_resolver_t resolver("10.20.30.40");

    topology_log_capture_t logs;
    EXPECT_FALSE(aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_UNSPEC, generation_paths_));
    // In-generation diagnostics are WARN; the terminal ERROR belongs to the
    // parse entries (ParseRootInfo / ParseRdmaNetAddr).
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "rootinfo generation"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "falling back to topologyd XML"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::INFO_LEVEL, "served by topologyd XML"), 0U);
    EXPECT_EQ(logs.Count(aclshmem_log::INFO_LEVEL, "generated virtual topology"), 0U);
}

TEST_F(VirtualTopologyRootInfoTest, GeneratedTopologyPreferredOverReadableXml)
{
    ExpectCardBaseGeneration();
    PrepareSysfs();
    WriteValidXml();
    // Neither the generated path (driver logic-id affinity, ub-only XML) nor the
    // topologyd XML path needs PCI BDF discovery; pin that invariant.
    EXPECT_CALL(MockHal::instance(), get_device_pcie_info(testing::_, testing::_)).Times(0);
    fixed_nic_ip_resolver_t resolver("10.20.30.40");
    topology_log_capture_t logs;
    ASSERT_TRUE(aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_INET, generation_paths_));
    EXPECT_EQ(logs.Count(aclshmem_log::INFO_LEVEL, "generated virtual topology"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::INFO_LEVEL, "served by topologyd XML"), 0U);
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "falling back to topologyd XML"), 0U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
}

TEST_F(VirtualTopologyRootInfoTest, MissingXmlGeneratesAndParsesMemory)
{
    ExpectCardBaseGeneration();
    PrepareSysfs();
    ASSERT_EQ(unlink(xml_path_.c_str()), 0);
    fixed_nic_ip_resolver_t resolver("10.20.30.40");
    topology_log_capture_t logs;
    auto root = aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_INET, generation_paths_);
    ASSERT_TRUE(root);
    ASSERT_EQ(root->ranks.size(), 1U);
    ASSERT_EQ(root->ranks[0].level_list.size(), 1U);
    EXPECT_EQ(root->ranks[0].level_list[0].addr_list[0].addr, "10.20.30.40");
    EXPECT_EQ(logs.Count(aclshmem_log::INFO_LEVEL, "generated virtual topology"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::INFO_LEVEL, "served by topologyd XML"), 0U);
}

TEST_F(VirtualTopologyRootInfoTest, GeneratedTopologyIgnoresInvalidXml)
{
    ExpectCardBaseGeneration();
    PrepareSysfs();
    WriteXml("<system><ub></system>");
    fixed_nic_ip_resolver_t resolver("10.20.30.40");
    topology_log_capture_t logs;
    auto root = aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_INET, generation_paths_);
    ASSERT_TRUE(root);
    ASSERT_EQ(root->ranks.size(), 1U);
    ASSERT_EQ(root->ranks[0].level_list.size(), 1U);
    EXPECT_EQ(root->ranks[0].level_list[0].level, 3);
    EXPECT_EQ(logs.Count(aclshmem_log::INFO_LEVEL, "generated virtual topology"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::INFO_LEVEL, "served by topologyd XML"), 0U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "falling back to topologyd XML"), 0U);
}

TEST_F(VirtualTopologyRootInfoTest, E650GeneratedTopologyAppendsClusterClosD2hWithoutSpod)
{
    EXPECT_CALL(MockHal::instance(), get_mainboard_id(0))
        .WillOnce(testing::Return(std::optional<uint32_t>(ACLSHMEMI_MAIN_BOARD_ID_SERVER_650E_4P)));
    EXPECT_CALL(MockHal::instance(), get_driver_install_path()).WillOnce(testing::Return("/driver-root"));
    EXPECT_CALL(MockHal::instance(), get_server_id(0)).WillOnce(testing::Return("os-id"));
    EXPECT_CALL(MockHal::instance(), get_spod_info(testing::_, testing::_)).Times(0);
    EXPECT_CALL(MockHal::instance(), get_ue_list(0, testing::_)).WillOnce(testing::Invoke([](int, UEList* list) {
        FillUbxUeList(list);
        return 0;
    }));
    ExpectVisibleNpu();
    PrepareSysfs();
    WriteValidXml();
    fixed_nic_ip_resolver_t resolver("10.20.30.40");
    auto root = aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_INET, generation_paths_);
    ASSERT_TRUE(root);
    EXPECT_EQ(root->topo_file_path, "/driver-root/driver/topo/950/atlas_650E.json");
    ASSERT_EQ(root->ranks.size(), 1U);
    const auto& rank = root->ranks[0];
    EXPECT_EQ(rank.local_id, 0);
    ASSERT_EQ(rank.level_list.size(), 2U);
    const auto& layer = rank.level_list.back();
    EXPECT_EQ(layer.level, 3);
    EXPECT_EQ(layer.instance_id, "cluster");
    EXPECT_EQ(layer.net_type, "CLOS");
    ASSERT_EQ(layer.addr_list.size(), 1U);
    EXPECT_EQ(layer.addr_list[0].addr, "10.20.30.40");
    EXPECT_THAT(layer.addr_list[0].ports, testing::ElementsAre("d2h"));
}

TEST_F(VirtualTopologyRootInfoTest, ServerKeepsBaseLayersAndAppendsRoceLayer)
{
    EXPECT_CALL(MockHal::instance(), get_mainboard_id(0))
        .WillOnce(testing::Return(std::optional<uint32_t>(ACLSHMEMI_MAIN_BOARD_ID_SERVER_8PMESH)));
    EXPECT_CALL(MockHal::instance(), get_driver_install_path()).WillOnce(testing::Return("/usr/local/Ascend"));
    EXPECT_CALL(MockHal::instance(), get_ue_list(0, testing::_)).WillOnce(testing::Invoke([](int, UEList* ue_list) {
        *ue_list = {};
        return 0;
    }));
    EXPECT_CALL(MockHal::instance(), get_spod_info(0, testing::_))
        .WillOnce(testing::Invoke([](int, dcmi_spod_info* spod_info) {
            *spod_info = {};
            return 0;
        }));
    ExpectVisibleNpu();
    PrepareSysfs();
    WriteValidXml();
    fixed_nic_ip_resolver_t resolver("10.20.30.40");

    auto root_info = aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_INET, generation_paths_);
    ASSERT_TRUE(root_info.has_value());
    ASSERT_EQ(root_info->ranks[0].level_list.size(), 3U);
    EXPECT_EQ(root_info->ranks[0].level_list[0].net_type, "MESH");
    EXPECT_EQ(root_info->ranks[0].level_list[1].net_type, "CLOS");
    EXPECT_EQ(root_info->ranks[0].level_list[2].addr_list[0].addr, "10.20.30.40");
}

TEST_F(VirtualTopologyRootInfoTest, PodKeepsBaseLayersAndAppendsRoceLayer)
{
    EXPECT_CALL(MockHal::instance(), get_mainboard_id(0))
        .WillOnce(testing::Return(std::optional<uint32_t>(ACLSHMEMI_MAIN_BOARD_ID_POD)));
    EXPECT_CALL(MockHal::instance(), get_driver_install_path()).WillOnce(testing::Return("/usr/local/Ascend"));
    EXPECT_CALL(MockHal::instance(), get_ue_list(0, testing::_)).WillOnce(testing::Invoke([](int, UEList* ue_list) {
        *ue_list = {};
        return 0;
    }));
    EXPECT_CALL(MockHal::instance(), get_spod_info(0, testing::_))
        .WillOnce(testing::Invoke([](int, dcmi_spod_info* spod_info) {
            *spod_info = {};
            return 0;
        }));
    ExpectVisibleNpu();
    PrepareSysfs();
    WriteValidXml();
    fixed_nic_ip_resolver_t resolver("10.20.30.40");

    auto root_info = aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_INET, generation_paths_);
    ASSERT_TRUE(root_info.has_value());
    ASSERT_EQ(root_info->ranks[0].level_list.size(), 3U);
    EXPECT_EQ(root_info->ranks[0].level_list[0].net_type, "MESH");
    EXPECT_EQ(root_info->ranks[0].level_list[1].net_type, "CLOS");
    EXPECT_EQ(root_info->ranks[0].level_list[2].addr_list[0].addr, "10.20.30.40");
}

TEST_F(VirtualTopologyRootInfoTest, UbxKeepsBaseLayerAndAppendsRoceLayer)
{
    EXPECT_CALL(MockHal::instance(), get_mainboard_id(0))
        .WillOnce(testing::Return(std::optional<uint32_t>(ACLSHMEMI_MAIN_BOARD_ID_SERVER_UBX)));
    EXPECT_CALL(MockHal::instance(), get_driver_install_path()).WillOnce(testing::Return("/usr/local/Ascend"));
    EXPECT_CALL(MockHal::instance(), get_server_id(0)).WillOnce(testing::Return("server-id"));
    EXPECT_CALL(MockHal::instance(), get_ue_list(0, testing::_)).WillOnce(testing::Invoke([](int, UEList* ue_list) {
        FillUbxUeList(ue_list);
        return 0;
    }));
    ExpectVisibleNpu();
    PrepareSysfs();
    WriteValidXml();
    fixed_nic_ip_resolver_t resolver("10.20.30.40");

    auto root_info = aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_INET, generation_paths_);
    ASSERT_TRUE(root_info.has_value());
    ASSERT_EQ(root_info->ranks[0].level_list.size(), 2U);
    EXPECT_EQ(root_info->ranks[0].level_list[0].net_type, "TOPO_FILE_DESC");
    EXPECT_EQ(root_info->ranks[0].level_list[0].addr_list.size(), 5U);
    EXPECT_EQ(root_info->ranks[0].level_list[1].addr_list[0].addr, "10.20.30.40");
}

TEST_F(VirtualTopologyRootInfoTest, DiscoveryAddressSelectionFailureFallsBackToTopologydXml)
{
    ExpectCardBaseGeneration();
    PrepareSysfs();
    // The discovered topology exposes hrn5_0 while the topologyd XML exposes hrn5_7;
    // only the XML NIC resolves to an address, so the XML fallback must win.
    WriteXml("<system><ub><nic><net name=\"hrn5_7\"/></nic><npu chipphyid=\"0\"/></ub></system>");
    fixed_nic_ip_resolver_t resolver("hrn5_7", "10.20.30.40");
    topology_log_capture_t logs;
    auto root_info = aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver, AF_INET, generation_paths_);
    ASSERT_TRUE(root_info.has_value());
    EXPECT_EQ(logs.Count(aclshmem_log::WARN_LEVEL, "falling back to topologyd XML"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::INFO_LEVEL, "served by topologyd XML"), 1U);
    EXPECT_EQ(logs.Count(aclshmem_log::INFO_LEVEL, "generated virtual topology"), 0U);
    EXPECT_EQ(logs.Count(aclshmem_log::ERROR_LEVEL), 0U);
    ASSERT_EQ(root_info->ranks.size(), 1U);
    EXPECT_EQ(root_info->ranks[0].level_list[0].addr_list[0].addr, "10.20.30.40");
}

TEST_F(VirtualTopologyRootInfoTest, UbxWithoutBaseEidFailsBeforeXmlLayer)
{
    EXPECT_CALL(MockHal::instance(), get_mainboard_id(0))
        .WillOnce(testing::Return(std::optional<uint32_t>(ACLSHMEMI_MAIN_BOARD_ID_SERVER_UBX)));
    EXPECT_CALL(MockHal::instance(), get_driver_install_path()).WillOnce(testing::Return("/usr/local/Ascend"));
    EXPECT_CALL(MockHal::instance(), get_server_id(0)).WillOnce(testing::Return("server-id"));
    EXPECT_CALL(MockHal::instance(), get_ue_list(0, testing::_)).WillOnce(testing::Invoke([](int, UEList* ue_list) {
        *ue_list = {};
        return 0;
    }));
    fixed_nic_ip_resolver_t resolver("10.20.30.40");

    EXPECT_FALSE(aclshmemi_generate_virtual_topology_root_info(0, xml_path_, resolver).has_value());
}

} // namespace topo
} // namespace shm
