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
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#include <securec.h>

#include "aclshmemi_virtual_topology_xml_generator.h"
#include "aclshmemi_virtual_topology_root_info.h"
#include "aclshmemi_npu_nic_affinity.h"
#include "aclshmemi_xml_parser.h"
#include "mock_hal.h"

namespace shm {
namespace topo {
namespace {

void RemoveTree(const std::string& path)
{
    struct stat st {};
    if (lstat(path.c_str(), &st) != 0) {
        return;
    }
    if (!S_ISDIR(st.st_mode)) {
        unlink(path.c_str());
        return;
    }
    DIR* dir = opendir(path.c_str());
    if (dir != nullptr) {
        while (auto* entry = readdir(dir)) {
            const std::string name(entry->d_name);
            if (name != "." && name != "..") {
                RemoveTree(path + "/" + name);
            }
        }
        closedir(dir);
    }
    rmdir(path.c_str());
}

class generator_resolver_t : public aclshmemi_nic_ip_resolver_t {
public:
    std::optional<std::string> resolve(const std::string& name, int family) const override
    {
        if (name != "hca0") {
            return std::nullopt;
        }
        return family == AF_INET6 ? "2001:db8::7" : "192.0.2.7";
    }
};

class multi_port_resolver_t : public aclshmemi_system_nic_ip_resolver_t {
protected:
    std::vector<std::string> get_hca_interfaces(const std::string& name) const override
    {
        return name == "hca0" ? std::vector<std::string>{"eth0", "eth1"} : std::vector<std::string>{};
    }
    std::optional<std::string> get_interface_ip(const std::string& name, int family) const override
    {
        if (name == "eth1" && family != AF_INET6) {
            return "192.0.2.8";
        }
        return std::nullopt;
    }
};

} // namespace

class VirtualTopologyXmlGeneratorTest : public testing::Test {
protected:
    void SetUp() override
    {
        testing::Mock::AllowLeak(&MockHal::instance());
        char path[] = "/tmp/aclshmem_xml_generator_XXXXXX";
        ASSERT_NE(mkdtemp(path), nullptr);
        root_ = path;
        paths_ = {root_ + "/sys"};
        Mkdir(paths_.sysfs_root + "/class/infiniband");
        Mkdir(paths_.sysfs_root + "/bus/pci/devices");
        ON_CALL(MockHal::instance(), get_device_pcie_info(testing::_, testing::_))
            .WillByDefault(testing::Invoke([](int id, dcmi_pcie_info_all* info) {
                *info = {};
                info->bdf_busid = id + 1;
                return 0;
            }));
        // Driver affinity defaults behind the positive cases: every phy id
        // resolves to itself as logic id and every (logic id, NIC) pair
        // reports UB affinity (DCMI_TOPO_TYPE_UB = 8, matching the driver
        // enum the generator compares against). Without these the affinity
        // loop never sees a successful query, success_count stays 0 and
        // generation returns nullopt. Individual tests override these
        // ON_CALLs to model non-UB, failed or capability-absent pairs.
        ON_CALL(MockHal::instance(), get_logic_id_from_phy_id(testing::_))
            .WillByDefault(testing::Invoke([](uint32_t phy_id) { return std::optional<uint32_t>(phy_id); }));
        ON_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(testing::_, testing::_, testing::_))
            .WillByDefault(testing::Invoke([](int, const std::string&, int* topo_type) {
                *topo_type = 8;
                return 0;
            }));
    }
    void TearDown() override
    {
        if (!root_.empty()) {
            RemoveTree(root_);
        }
        testing::Mock::VerifyAndClear(&MockHal::instance());
    }
    void Mkdir(const std::string& path)
    {
        for (size_t i = root_.size() + 1; i <= path.size(); ++i) {
            if (i == path.size() || path[i] == '/') {
                const auto prefix = path.substr(0, i);
                ASSERT_TRUE(mkdir(prefix.c_str(), 0755) == 0 || errno == EEXIST);
            }
        }
    }
    // Builds a fully attributed HCA fixture. Only the class/infiniband entry
    // itself feeds discovery; the device link and net ports model real sysfs
    // and stay relevant for the end-to-end XML content assertions.
    void AddHca(const std::string& name, int group, const std::vector<std::string>& eth = {"eth0"})
    {
        const auto device =
            paths_.sysfs_root + "/devices/switch" + std::to_string(group) + "/0000:00:00.0/0000:ff:00.0";
        Mkdir(device + "/net");
        for (const auto& port : eth) {
            Mkdir(device + "/net/" + port);
        }
        const auto hca = paths_.sysfs_root + "/class/infiniband/" + name;
        Mkdir(hca);
        ASSERT_EQ(symlink(device.c_str(), (hca + "/device").c_str()), 0);
    }
    // An unrelated HCA: a bare class/infiniband entry with no device link at
    // all, like an HCA of another product on a shared CPU probe host.
    void AddBareHca(const std::string& name) { Mkdir(paths_.sysfs_root + "/class/infiniband/" + name); }
    void AddNpu(int id, int group)
    {
        char bdf[32] = {};
        ASSERT_GT(sprintf_s(bdf, sizeof(bdf), "0000:%02x:00.0", id + 1), 0);
        const auto device = paths_.sysfs_root + "/devices/switch" + std::to_string(group) + "/0000:00:00.0/" + bdf;
        Mkdir(device);
        ASSERT_EQ(symlink(device.c_str(), (paths_.sysfs_root + "/bus/pci/devices/" + bdf).c_str()), 0);
    }
    void Visible(const std::vector<uint32_t>& ids)
    {
        EXPECT_CALL(MockHal::instance(), get_visible_phy_ids())
            .Times(testing::AnyNumber())
            .WillRepeatedly(testing::Return(ids));
    }
    std::string root_;
    aclshmemi_xml_generation_paths_t paths_;
};

TEST_F(VirtualTopologyXmlGeneratorTest, GeneratedSchemaRoundTripsThroughRealParserAndAffinity)
{
    AddHca("hca0", 0, {"eth1", "eth0"});
    AddNpu(0, 0);
    AddNpu(3, 0);
    Visible({3, 0});
    auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    ASSERT_TRUE(xml);
    EXPECT_EQ(
        *xml, "<system version=\"1.0\"><ub><nic><net name=\"hca0\"/></nic>"
              "<npu chipphyid=\"0\"/><npu chipphyid=\"3\"/></ub></system>");
    std::vector<aclshmemi_xml_tag_t> tags;
    std::string error;
    ASSERT_TRUE(aclshmemi_xml_parser_t::parse(*xml, tags, error)) << error;
    ASSERT_EQ(tags.size(), 6U);
    EXPECT_EQ(tags[0].name, "system");
    ASSERT_NE(tags[0].find_attr("version"), nullptr);
    EXPECT_EQ(*tags[0].find_attr("version"), "1.0");
    EXPECT_EQ(tags[1].parent_index, 0);
    EXPECT_EQ(tags[2].parent_index, 1);
    EXPECT_EQ(tags[3].parent_index, 2);
    generator_resolver_t resolver;
    for (int id : {0, 3}) {
        EXPECT_EQ(aclshmemi_get_roce_ip_from_xml_content(id, *xml, resolver, AF_INET), "192.0.2.7");
        EXPECT_EQ(aclshmemi_get_roce_ip_from_xml_content(id, *xml, resolver, AF_INET6), "2001:db8::7");
    }
    multi_port_resolver_t multi_port;
    EXPECT_EQ(aclshmemi_get_roce_ip_from_xml_content(0, *xml, multi_port, AF_INET), "192.0.2.8");
    auto hcas = aclshmemi_discover_hcas(paths_.sysfs_root);
    ASSERT_TRUE(hcas);
    EXPECT_THAT(*hcas, testing::ElementsAre("hca0"));
    auto second = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    EXPECT_EQ(second, xml);
}

TEST_F(VirtualTopologyXmlGeneratorTest, DiscoverySortsHcasAndRejectsInvalidNames)
{
    AddHca("hca9", 9);
    AddHca("hca0", 0);
    auto hcas = aclshmemi_discover_hcas(paths_.sysfs_root);
    ASSERT_TRUE(hcas);
    ASSERT_EQ(hcas->size(), 2U);
    EXPECT_EQ((*hcas)[0], "hca0");
    EXPECT_EQ((*hcas)[1], "hca9");
    AddHca("bad\"name", 1);
    EXPECT_FALSE(aclshmemi_discover_hcas(paths_.sysfs_root));
}

TEST_F(VirtualTopologyXmlGeneratorTest, UnattributedHcaStillReachesAffinityQueries)
{
    AddHca("hca0", 0, {});
    AddNpu(0, 0);
    Visible({0});
    auto hcas = aclshmemi_discover_hcas(paths_.sysfs_root);
    ASSERT_TRUE(hcas);
    EXPECT_THAT(*hcas, testing::ElementsAre("hca0"));
    auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    ASSERT_TRUE(xml);
    generator_resolver_t resolver;
    EXPECT_EQ(aclshmemi_get_roce_ip_from_xml_content(0, *xml, resolver, AF_INET), "192.0.2.7");
}

TEST_F(VirtualTopologyXmlGeneratorTest, GroupsAreOrderedByFirstPhysicalNpu)
{
    AddHca("hca0", 0);
    AddHca("hca9", 9);
    AddNpu(0, 9);
    AddNpu(3, 0);
    // Cross affinity: npu0 is UB-affined only with hca9, npu3 only with hca0.
    // Group order must follow each group's first physical npu (0 < 3), so
    // hca9 comes first even though hca0 sorts earlier by name.
    ON_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([](int logic_id, const std::string& nic_name, int* topo_type) {
            const bool ub = (logic_id == 0 && nic_name == "hca9") || (logic_id == 3 && nic_name == "hca0");
            *topo_type = ub ? 8 : 0;
            return 0;
        }));
    Visible({3, 0});
    auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    ASSERT_TRUE(xml);
    EXPECT_EQ(
        *xml, "<system version=\"1.0\"><ub><nic><net name=\"hca9\"/></nic>"
              "<npu chipphyid=\"0\"/></ub><ub><nic><net name=\"hca0\"/></nic>"
              "<npu chipphyid=\"3\"/></ub></system>");
}

TEST_F(VirtualTopologyXmlGeneratorTest, DiscoveryRejectsMoreThan64HcaEntries)
{
    for (int i = 0; i < 65; ++i) {
        Mkdir(paths_.sysfs_root + "/class/infiniband/hca" + std::to_string(i));
    }
    EXPECT_FALSE(aclshmemi_discover_hcas(paths_.sysfs_root));
}

TEST_F(VirtualTopologyXmlGeneratorTest, UnrelatedHcaWithoutDeviceDoesNotBlockGeneration)
{
    // A healthy HCA generates on its own; an unrelated class/infiniband entry
    // without a resolvable device link must not affect it. Discovery only
    // enumerates names, so the unrelated entry reaches the affinity loop and
    // its failing per-pair queries are skipped like any other non-UB pair.
    AddHca("hca0", 0);
    AddNpu(0, 0);
    Visible({0});
    ASSERT_TRUE(aclshmemi_generate_virtual_topology_xml(AF_INET, paths_));
    AddBareHca("unrelated");
    auto hcas = aclshmemi_discover_hcas(paths_.sysfs_root);
    ASSERT_TRUE(hcas);
    EXPECT_THAT(*hcas, testing::ElementsAre("hca0", "unrelated"));
    ON_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([](int, const std::string& nic_name, int* topo_type) {
            if (nic_name == "unrelated") {
                return 1;
            }
            *topo_type = 8;
            return 0;
        }));
    auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    ASSERT_TRUE(xml);
    EXPECT_EQ(*xml, "<system version=\"1.0\"><ub><nic><net name=\"hca0\"/></nic><npu chipphyid=\"0\"/></ub></system>");
}

TEST_F(VirtualTopologyXmlGeneratorTest, UnrelatedNetPortsBeyond64DoNotBlockGeneration)
{
    // Unrelated net ports are never enumerated by discovery, so no global
    // port budget exists anymore: one healthy HCA next to 70 unrelated ports
    // keeps generating exactly as before.
    AddHca("hca0", 0);
    AddNpu(0, 0);
    Visible({0});
    std::vector<std::string> ports;
    for (int i = 0; i < 70; ++i) {
        ports.push_back("eth" + std::to_string(i));
    }
    AddHca("unrelated", 1, ports);
    // The unrelated HCA's driver query fails, as it would for foreign hardware.
    ON_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([](int, const std::string& nic_name, int* topo_type) {
            if (nic_name == "unrelated") {
                return 1;
            }
            *topo_type = 8;
            return 0;
        }));
    auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    ASSERT_TRUE(xml);
    EXPECT_EQ(*xml, "<system version=\"1.0\"><ub><nic><net name=\"hca0\"/></nic><npu chipphyid=\"0\"/></ub></system>");
}

TEST_F(VirtualTopologyXmlGeneratorTest, MergesAffinityGroupsByNpuSet)
{
    for (int i = 0; i < 17; ++i) {
        AddHca("hca" + std::to_string(i), i);
    }
    Visible({0});
    auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    ASSERT_TRUE(xml);
    std::vector<aclshmemi_xml_tag_t> tags;
    std::string error;
    ASSERT_TRUE(aclshmemi_xml_parser_t::parse(*xml, tags, error)) << error;
    size_t group_count = 0;
    std::vector<std::string> names;
    for (const auto& tag : tags) {
        if (tag.name == "ub") {
            ++group_count;
        } else if (tag.name == "net") {
            ASSERT_NE(tag.find_attr("name"), nullptr);
            names.push_back(*tag.find_attr("name"));
        }
    }
    EXPECT_EQ(group_count, 1U);
    ASSERT_EQ(names.size(), 17U);
    EXPECT_TRUE(std::is_sorted(names.begin(), names.end()));
    // Enable one HCA at a time through the public affinity entry: all 17
    // (physical NPU 0, HCA) pairs must be reachable after real parsing.
    class single_hca_resolver_t : public aclshmemi_nic_ip_resolver_t {
    public:
        explicit single_hca_resolver_t(const std::string& name) : name_(name) {}
        std::optional<std::string> resolve(const std::string& name, int) const override
        {
            return name == name_ ? std::optional<std::string>("192.0.2.7") : std::nullopt;
        }

    private:
        std::string name_;
    };
    for (const auto& name : names) {
        single_hca_resolver_t resolver(name);
        EXPECT_EQ(aclshmemi_get_roce_ip_from_xml_content(0, *xml, resolver, AF_INET), "192.0.2.7") << name;
    }
}

TEST_F(VirtualTopologyXmlGeneratorTest, TransposedGroupsPreserveAffinityMatrix)
{
    for (int i = 0; i < 17; ++i) {
        AddHca("hca" + std::to_string(i), i);
    }
    Visible({0, 1, 2, 3, 4});
    ON_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([](int logic_id, const std::string& name, int* topo_type) {
            const unsigned int subset = static_cast<unsigned int>(std::stoul(name.substr(3))) + 1;
            *topo_type = (subset & (1U << logic_id)) ? 8 : 0;
            return 0;
        }));
    const auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    ASSERT_TRUE(xml);
    class SingleHcaResolver : public aclshmemi_nic_ip_resolver_t {
    public:
        std::string hca;
        std::optional<std::string> resolve(const std::string& name, int) const override
        {
            return name == hca ? std::optional<std::string>("192.0.2.7") : std::nullopt;
        }
    } resolver;
    for (unsigned int hca = 0; hca < 17; ++hca) {
        resolver.hca = "hca" + std::to_string(hca);
        for (int npu = 0; npu < 5; ++npu) {
            SCOPED_TRACE(resolver.hca + " npu " + std::to_string(npu));
            const auto ip = aclshmemi_get_roce_ip_from_xml_content(npu, *xml, resolver, AF_INET);
            EXPECT_EQ(ip.has_value(), ((hca + 1) & (1U << npu)) != 0);
        }
    }
}

TEST_F(VirtualTopologyXmlGeneratorTest, RejectsDiagonalMatrixThatNeeds17Groups)
{
    std::vector<uint32_t> ids;
    for (int i = 0; i < 17; ++i) {
        ids.push_back(i);
        AddHca("hca" + std::to_string(i), i);
    }
    Visible(ids);
    ON_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([](int logic_id, const std::string& name, int* topo_type) {
            *topo_type = logic_id == std::stoi(name.substr(3)) ? 8 : 0;
            return 0;
        }));
    EXPECT_FALSE(aclshmemi_generate_virtual_topology_xml(AF_INET, paths_));
}

TEST_F(VirtualTopologyXmlGeneratorTest, DiscoverySelectsRoceBeyondXmlGroupBudget)
{
    std::vector<uint32_t> ids;
    for (int id = 0; id < 31; ++id) {
        ids.push_back(id);
        AddHca("hca" + std::to_string(id), id);
    }
    Visible(ids);
    ON_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([](int npu, const std::string& name, int* topo_type) {
            const int hca = std::stoi(name.substr(3));
            *topo_type = ((npu + 1) & (hca + 1)) != 0 ? 8 : 0;
            return 0;
        }));
    EXPECT_FALSE(aclshmemi_generate_virtual_topology_xml(AF_INET, paths_));
    const generator_resolver_t resolver;
    EXPECT_EQ(aclshmemi_get_roce_ip_by_discovery(0, resolver, AF_INET, paths_), "192.0.2.7");
    EXPECT_FALSE(aclshmemi_get_roce_ip_by_discovery(1, resolver, AF_INET, paths_));
    EXPECT_EQ(aclshmemi_get_roce_ip_by_discovery(30, resolver, AF_INET6, paths_), "2001:db8::7");
}

TEST_F(VirtualTopologyXmlGeneratorTest, AcceptsUpToParserTagBudget)
{
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < 64; ++i) {
        AddNpu(i, i);
        ids.push_back(i);
    }
    for (int i = 0; i < 16; ++i) {
        AddHca("hca" + std::to_string(i), i);
    }
    Visible(ids);
    for (int extra_omissions : {2, 1, 0}) {
        const size_t expected_tags = 1025 - extra_omissions;
        SCOPED_TRACE(expected_tags);
        ON_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(testing::_, testing::_, testing::_))
            .WillByDefault(testing::Invoke([extra_omissions](int logic_id, const std::string& name, int* topo_type) {
                const int nic_id = std::stoi(name.substr(3));
                const bool omitted =
                    logic_id / 3 == nic_id || (nic_id == 15 && logic_id >= 48 && logic_id < 48 + extra_omissions);
                *topo_type = omitted ? 0 : 8;
                return 0;
            }));
        const auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
        if (expected_tags > aclshmemi_xml_parser_t::MAX_TAG_ENTRIES) {
            EXPECT_FALSE(xml);
            continue;
        }
        ASSERT_TRUE(xml);
        std::vector<aclshmemi_xml_tag_t> tags;
        std::string error;
        ASSERT_TRUE(aclshmemi_xml_parser_t::parse(*xml, tags, error)) << error;
        EXPECT_EQ(tags.size(), expected_tags);
    }
}

TEST_F(VirtualTopologyXmlGeneratorTest, RejectsSuccessfulQueriesWithoutUbAffinity)
{
    for (int i = 0; i < 17; ++i) {
        AddHca("hca" + std::to_string(i), i);
    }
    Visible({0});
    ON_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([](int, const std::string&, int* topo_type) {
            *topo_type = 0;
            return 0;
        }));
    EXPECT_FALSE(aclshmemi_generate_virtual_topology_xml(AF_INET, paths_));
}

TEST_F(VirtualTopologyXmlGeneratorTest, AllUbMatrixStaysWithinParserTagLimit)
{
    for (int i = 0; i < 16; ++i) {
        AddHca("hca" + std::to_string(i), i);
    }
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < 64; ++i) {
        ids.push_back(i);
    }
    Visible(ids);
    auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    ASSERT_TRUE(xml);
    std::vector<aclshmemi_xml_tag_t> tags;
    std::string error;
    ASSERT_TRUE(aclshmemi_xml_parser_t::parse(*xml, tags, error)) << error;
    EXPECT_EQ(tags.size(), 98U); // system + ub + 16 * (nic + net) + 64 npu
    EXPECT_LT(tags.size(), 1024U);
}

TEST_F(VirtualTopologyXmlGeneratorTest, QueriesDriverWithLogicIdButEmitsPhysicalId)
{
    AddHca("hca0", 0);
    Visible({3});
    EXPECT_CALL(MockHal::instance(), get_logic_id_from_phy_id(3)).WillOnce(testing::Return(std::optional<uint32_t>(1)));
    EXPECT_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(3, testing::_, testing::_)).Times(0);
    EXPECT_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(1, "hca0", testing::_)).Times(1);
    auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    ASSERT_TRUE(xml);
    EXPECT_EQ(
        *xml, "<system version=\"1.0\"><ub><nic><net name=\"hca0\"/></nic>"
              "<npu chipphyid=\"3\"/></ub></system>");
}

TEST_F(VirtualTopologyXmlGeneratorTest, KeepsRemainingNpusWhenOneLogicIdUnavailable)
{
    AddHca("hca0", 0);
    Visible({0, 3});
    EXPECT_CALL(MockHal::instance(), get_logic_id_from_phy_id(0)).WillOnce(testing::Return(std::nullopt));
    EXPECT_CALL(MockHal::instance(), get_logic_id_from_phy_id(3)).WillOnce(testing::Return(std::optional<uint32_t>(1)));
    EXPECT_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(0, testing::_, testing::_)).Times(0);
    EXPECT_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(3, testing::_, testing::_)).Times(0);
    EXPECT_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(1, "hca0", testing::_)).Times(1);
    auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    ASSERT_TRUE(xml);
    EXPECT_EQ(
        *xml, "<system version=\"1.0\"><ub><nic><net name=\"hca0\"/></nic>"
              "<npu chipphyid=\"3\"/></ub></system>");
}

TEST_F(VirtualTopologyXmlGeneratorTest, SkipsSinglePairDriverFailure)
{
    AddHca("hca0", 0);
    AddHca("hca1", 1);
    AddNpu(0, 0);
    AddNpu(1, 1);
    // Single-pair failure (hca1 with every NPU) is skipped; hca0 still
    // affines both NPUs and the topology is generated from the rest.
    ON_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([](int, const std::string& nic_name, int* topo_type) {
            if (nic_name == "hca1") {
                return 1;
            }
            *topo_type = 8;
            return 0;
        }));
    Visible({0, 1});
    auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    ASSERT_TRUE(xml);
    EXPECT_EQ(
        *xml, "<system version=\"1.0\"><ub><nic><net name=\"hca0\"/></nic>"
              "<npu chipphyid=\"0\"/><npu chipphyid=\"1\"/></ub></system>");
}

TEST_F(VirtualTopologyXmlGeneratorTest, DropsUnaffinedPairsFromAffinityGroups)
{
    AddHca("hca0", 0);
    AddHca("hca1", 1);
    AddNpu(0, 0);
    AddNpu(1, 1);
    // One affined pair plus one successful but non-UB pair: only the UB pair
    // forms a group, the non-UB pair is dropped without failing the chain.
    ON_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([](int logic_id, const std::string& nic_name, int* topo_type) {
            *topo_type = (logic_id == 0 && nic_name == "hca0") ? 8 : 0;
            return 0;
        }));
    Visible({0, 1});
    auto xml = aclshmemi_generate_virtual_topology_xml(AF_INET, paths_);
    ASSERT_TRUE(xml);
    EXPECT_EQ(*xml, "<system version=\"1.0\"><ub><nic><net name=\"hca0\"/></nic><npu chipphyid=\"0\"/></ub></system>");
}

TEST_F(VirtualTopologyXmlGeneratorTest, RejectsMissingDriverTopoCapability)
{
    AddHca("hca0", 0);
    AddNpu(0, 0);
    // ret == -2 means the driver capability itself is absent, which makes
    // the whole generation-first chain unusable, not just one pair.
    ON_CALL(MockHal::instance(), get_topo_info_by_device_id_and_nic_name(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([](int, const std::string&, int* topo_type) {
            (void)topo_type;
            return -2;
        }));
    Visible({0});
    EXPECT_FALSE(aclshmemi_generate_virtual_topology_xml(AF_INET, paths_));
}

TEST_F(VirtualTopologyXmlGeneratorTest, MissingSysfsAndInvalidVisibleIdsFailGeneration)
{
    AddHca("hca0", 0);
    Visible({64});
    EXPECT_FALSE(aclshmemi_generate_virtual_topology_xml(AF_INET, paths_));
    paths_.sysfs_root = root_ + "/missing";
    EXPECT_FALSE(aclshmemi_generate_virtual_topology_xml(AF_INET, paths_));
}

} // namespace topo
} // namespace shm
