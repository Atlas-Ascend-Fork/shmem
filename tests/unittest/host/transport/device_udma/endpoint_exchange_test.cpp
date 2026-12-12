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

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>

// Test-only access override scoped strictly to the two under-api headers, so this fixture can
// replace their dynamically loaded entry points with local recorders. Pre-include the transitive
// standard headers first: dl_acl_api.h pulls in the logger's <sstream> via shmemi_functions.h,
// and a class redeclared with different access under the override is a hard error. Keep the undef
// right after these includes and place no other header inside this scope.
#include <mutex>
#include <sstream>
#define private public
#include "dl_hcomm_api.h"
#include "dl_acl_api.h"
#undef private

#include "device_udma_transport_manager.h"
#include "shmemi_host_common.h"
#include "init/shmemi_user_buffer_heap.h"

namespace shm {
namespace transport {
namespace device {

class UdmaEndpointExchangeTest : public testing::Test {
protected:
    using Descriptor = UdmaTransportManager::ExchangedEndpointDesc;
    using Exchange = UdmaTransportManager::EndpointExchange;
    using BuildState = UdmaTransportManager::ChannelBuildState;
    using JettyStateMaps = UdmaTransportManager::JettyStateMaps;
#if !defined(ACLSHMEM_RELAY_SUPPORT)
    static void CheckUnreachablePeerStatus(uint32_t rank, bool explicit_bitmap)
    {
        UdmaTransportManager manager;
        ConfigureManager(manager, rank, 2, 1);
        if (explicit_bitmap) {
            manager.qp_bitmap_ = {true, 2, 1, {1, 0}};
        }
        RootInfo root;
        TopoInfo topo;
        const std::vector<uint32_t> ids{7, 3};
        const std::vector<std::vector<SyncEndpoint>> endpoints(2);
        TopoQuerier querier(root, topo, rank, ids, endpoints, {}, false);
        std::vector<int32_t> routes(2, -1);
        const auto status = manager.PreparePeerRoutes(querier, ids[rank], ids, 2, routes);
        EXPECT_EQ(status, explicit_bitmap ? ACLSHMEM_NOT_SUPPORTED : ACLSHMEM_SUCCESS);
        EXPECT_TRUE(manager.peer_routes_.empty());
        EXPECT_EQ(routes, (std::vector<int32_t>{-1, -1}));

        aclshmemi_bootstrap_handle_t boot{};
        boot.bootstrap_state = &rank;
        boot.allgather = [](const void* send, void* recv, int bytes, aclshmemi_bootstrap_handle_t* handle) -> int {
            if (bytes != static_cast<int>(sizeof(int32_t))) {
                return ACLSHMEM_INVALID_VALUE;
            }
            const auto self = *static_cast<const uint32_t*>(handle->bootstrap_state);
            auto* statuses = static_cast<int32_t*>(recv);
            statuses[0] = ACLSHMEM_SUCCESS;
            statuses[1] = ACLSHMEM_NOT_SUPPORTED;
            statuses[self] = *static_cast<const int32_t*>(send);
            return ACLSHMEM_SUCCESS;
        };
        EXPECT_EQ(aclshmemi_collective_status_gate(status, 2, &boot), ACLSHMEM_NOT_SUPPORTED);
    }
#endif
    void SetUp() override
    {
        saved_handle_ = g_boot_handle;
        saved_mem_reg_ = DlHcommApi::gHcommMemReg;
        saved_mem_unreg_ = DlHcommApi::gHcommMemUnreg;
        saved_endpoint_destroy_ = DlHcommApi::gHcommEndpointDestroy;
        saved_channel_create_ = DlHcommApi::gHcommChannelCreate;
        saved_channel_destroy_ = DlHcommApi::gHcommChannelDestroy;
        saved_config_create_ = DlHcommApi::gHcommChannelConfigCreate;
        saved_config_destroy_ = DlHcommApi::gHcommChannelConfigDestroy;
        saved_config_set_int_ = DlHcommApi::gHcommChannelConfigSetInt;
        saved_channel_create_with_config_ = DlHcommApi::gHcommChannelCreateWithConfig;
        saved_acl_malloc_ = DlAclApi::pAclrtMalloc;
        saved_acl_memset_ = DlAclApi::pAclrtMemset;
        saved_acl_free_ = DlAclApi::pAclrtFree;
        g_boot_handle.npes = 3;
        g_boot_handle.allgather = AllGather;
        lengths_.clear();
        fail_call_ = 0;
        observed_build_ = nullptr;
        observed_name_addresses_.clear();
        mem_reg_endpoints_.clear();
        destroyed_endpoints_.clear();
        channel_endpoints_.clear();
        config_create_calls_ = 0;
        config_set_int_calls_.clear();
        channel_create_with_config_endpoints_.clear();
        legacy_channel_create_calls_ = 0;
        next_handle_ = 1000;
        DlHcommApi::gHcommMemReg = RecordMemReg;
        DlHcommApi::gHcommMemUnreg = SucceedMemUnreg;
        DlHcommApi::gHcommEndpointDestroy = SucceedEndpointDestroy;
        DlHcommApi::gHcommChannelCreate = RecordChannelCreate;
        DlHcommApi::gHcommChannelDestroy = SucceedChannelDestroy;
        // Soft channel-config symbols start null: a test opts in by installing the recorders,
        // so the default state mirrors an old libhcomm.so without the shared-jetty APIs.
        DlHcommApi::gHcommChannelConfigCreate = nullptr;
        DlHcommApi::gHcommChannelConfigDestroy = nullptr;
        DlHcommApi::gHcommChannelConfigSetInt = nullptr;
        DlHcommApi::gHcommChannelCreateWithConfig = nullptr;
        DlAclApi::pAclrtMalloc = nullptr;
        DlAclApi::pAclrtMemset = nullptr;
        DlAclApi::pAclrtFree = nullptr;
    }

    void TearDown() override
    {
        DlHcommApi::gHcommMemReg = saved_mem_reg_;
        DlHcommApi::gHcommMemUnreg = saved_mem_unreg_;
        DlHcommApi::gHcommEndpointDestroy = saved_endpoint_destroy_;
        DlHcommApi::gHcommChannelCreate = saved_channel_create_;
        DlHcommApi::gHcommChannelDestroy = saved_channel_destroy_;
        DlHcommApi::gHcommChannelConfigCreate = saved_config_create_;
        DlHcommApi::gHcommChannelConfigDestroy = saved_config_destroy_;
        DlHcommApi::gHcommChannelConfigSetInt = saved_config_set_int_;
        DlHcommApi::gHcommChannelCreateWithConfig = saved_channel_create_with_config_;
        DlAclApi::pAclrtMalloc = saved_acl_malloc_;
        DlAclApi::pAclrtMemset = saved_acl_memset_;
        DlAclApi::pAclrtFree = saved_acl_free_;
        g_boot_handle = saved_handle_;
    }

    static int AllGather(const void* send, void* recv, int len, aclshmemi_bootstrap_handle_t* handle)
    {
        lengths_.push_back(len);
        if (lengths_.size() == fail_call_) {
            return ACLSHMEM_BOOTSTRAP_ERROR;
        }
        const size_t count = static_cast<size_t>(len) / sizeof(Descriptor);
        const auto* input = static_cast<const Descriptor*>(send);
        auto* output = static_cast<Descriptor*>(recv);
        for (int rank = 0; rank < handle->npes; ++rank) {
            for (size_t idx = 0; idx < count; ++idx) {
                output[rank * count + idx] = input[idx];
            }
        }
        return ACLSHMEM_SUCCESS;
    }

    static int MirrorAllGather(const void* send, void* recv, int len, aclshmemi_bootstrap_handle_t* handle)
    {
        for (int rank = 0; rank < handle->npes; ++rank) {
            std::memcpy(static_cast<uint8_t*>(recv) + static_cast<size_t>(rank) * len, send, len);
        }
        return ACLSHMEM_SUCCESS;
    }

    static Result Gather(uint32_t chunk_count, Exchange& exchange)
    {
        exchange.max_count = 5;
        std::vector<Descriptor> local(exchange.max_count);
        for (uint32_t idx = 0; idx < exchange.max_count; ++idx) {
            local[idx].eid_index = idx;
            local[idx].valid = idx < 4 ? 1 : 0;
            local[idx].listen_port = static_cast<uint16_t>(100 + idx);
        }
        return UdmaTransportManager::GatherEndpointChunks(local, 3, chunk_count, exchange);
    }

    static uint32_t ChunkCount(uint32_t ranks) { return UdmaTransportManager::GetEndpointChunkCount(ranks); }

    static bool GetSize(uint32_t ranks, uint32_t endpoints, size_t& count)
    {
        return UdmaTransportManager::GetEndpointExchangeSize(ranks, endpoints, count);
    }

    static uint32_t MaxEndpoints()
    {
        return std::numeric_limits<int>::max() / sizeof(UdmaTransportManager::ExchangedEndpointDesc);
    }

    static EndpointHandle Handle(uintptr_t value) { return reinterpret_cast<EndpointHandle>(value); }

    static HcommResult RecordMemReg(EndpointHandle endpoint, const char*, CommMem*, HcommMemHandle* mem_handle)
    {
        mem_reg_endpoints_.push_back(endpoint);
        *mem_handle = reinterpret_cast<HcommMemHandle>(next_handle_++);
        return 0;
    }

    static HcommResult SucceedMemUnreg(EndpointHandle, HcommMemHandle) { return 0; }
    static HcommResult SucceedEndpointDestroy(EndpointHandle endpoint)
    {
        destroyed_endpoints_.push_back(endpoint);
        return 0;
    }
    static HcommResult SucceedChannelDestroy(const ChannelHandle*, uint32_t) { return 0; }

    // Shared fake handle recording for the two channel-create recorders below.
    static void RecordChannelHandles(EndpointHandle endpoint, uint32_t count, ChannelHandle* channels)
    {
        for (uint32_t idx = 0; idx < count; ++idx) {
            channel_endpoints_.push_back(endpoint);
            channels[idx] = next_handle_++;
        }
    }

    static HcommResult RecordChannelCreate(
        EndpointHandle endpoint, CommEngine, HcommChannelDesc* descs, uint32_t count, ChannelHandle* channels)
    {
        ++legacy_channel_create_calls_;
        if (observed_build_ != nullptr) {
            for (uint32_t i = 0; i < count; ++i) {
                observed_name_addresses_.emplace_back(
                    reinterpret_cast<uintptr_t>(observed_build_->channel_names.data()),
                    reinterpret_cast<uintptr_t>(descs[i].channelName));
            }
        }
        RecordChannelHandles(endpoint, count, channels);
        return 0;
    }

    // Channel-config API recorders, installed by tests that exercise the shared-jetty path.
    // The config handle is opaque, so a distinct fake pointer per create is enough.
    static HcommResult RecordConfigCreate(HcommChannelConfig* config)
    {
        ++config_create_calls_;
        *config = reinterpret_cast<HcommChannelConfig>(next_handle_++);
        return 0;
    }

    static HcommResult RecordConfigDestroy(HcommChannelConfig) { return 0; }

    static HcommResult RecordConfigSetInt(HcommChannelConfig, HcommChannelConfigType type, uint32_t value)
    {
        config_set_int_calls_.push_back({static_cast<uint32_t>(type), value});
        return 0;
    }

    static HcommResult RecordChannelCreateWithConfig(
        EndpointHandle endpoint, CommEngine, HcommChannelDesc*, uint32_t count, HcommChannelConfig,
        ChannelHandle* channels)
    {
        channel_create_with_config_endpoints_.push_back(endpoint);
        RecordChannelHandles(endpoint, count, channels);
        return 0;
    }

    void InstallChannelConfigApis()
    {
        DlHcommApi::gHcommChannelConfigCreate = RecordConfigCreate;
        DlHcommApi::gHcommChannelConfigDestroy = RecordConfigDestroy;
        DlHcommApi::gHcommChannelConfigSetInt = RecordConfigSetInt;
        DlHcommApi::gHcommChannelCreateWithConfig = RecordChannelCreateWithConfig;
    }

    // ACL stubs backing AllocateAndClearDeviceBuffer: one real host buffer per queue state, so
    // the zeroing memset actually lands and the freed pointers stay valid for later checks.
    static int32_t RecordAclMalloc(void** ptr, size_t size, uint32_t)
    {
        *ptr = new (std::nothrow) uint8_t[size]{};
        return *ptr == nullptr ? 1 : 0;
    }

    static int32_t RecordAclMemset(void* dst, size_t destMax, int32_t value, size_t count)
    {
        std::memset(dst, static_cast<int>(value), count);
        (void)destMax;
        return 0;
    }

    static int RecordAclFree(void* ptr)
    {
        delete[] static_cast<uint8_t*>(ptr);
        return 0;
    }

    void InstallAclAllocApis()
    {
        DlAclApi::pAclrtMalloc = RecordAclMalloc;
        DlAclApi::pAclrtMemset = RecordAclMemset;
        DlAclApi::pAclrtFree = RecordAclFree;
    }

    static void CheckDeviceBufferCleanupRetry()
    {
        static void* fail_once = nullptr;
        static std::vector<void*> frees;
        DlAclApi::pAclrtFree = [](void* ptr) -> int {
            frees.push_back(ptr);
            if (ptr == fail_once) {
                fail_once = nullptr;
                return ACLSHMEM_DL_FUNC_FAILED;
            }
            return ACLSHMEM_SUCCESS;
        };
        int storage[4]{};
        const std::vector<void*> expected{&storage[0], &storage[1], &storage[2], &storage[3]};
        for (auto target : expected) {
            UdmaTransportManager manager;
            manager.udma_info_dev_ = expected[0];
            manager.eid_dev_ = expected[1];
            manager.amo_dev_list_ = {expected[2]};
            manager.queue_state_dev_list_ = {expected[3]};
            fail_once = target;
            frees.clear();

            EXPECT_EQ(manager.CloseDevice(), ACLSHMEM_DL_FUNC_FAILED);
            EXPECT_EQ(manager.CloseDevice(), ACLSHMEM_SUCCESS);
            auto expected_with_retry = expected;
            const auto failed = std::find(expected_with_retry.begin(), expected_with_retry.end(), target);
            expected_with_retry.insert(failed, target);
            EXPECT_EQ(frees, expected_with_retry);
        }
    }

    static void CheckActiveQpListCleanupRetry()
    {
        static void* fail_once = nullptr;
        static std::vector<void*> frees;
        DlAclApi::pAclrtFree = [](void* ptr) -> int {
            frees.push_back(ptr);
            if (ptr == fail_once) {
                fail_once = nullptr;
                return ACLSHMEM_DL_FUNC_FAILED;
            }
            return ACLSHMEM_SUCCESS;
        };
        int storage[2]{};
        auto offsets = reinterpret_cast<uint64_t>(&storage[0]);
        auto indices = reinterpret_cast<uint64_t>(&storage[1]);
        fail_once = &storage[0];
        frees.clear();
        EXPECT_EQ(ReleaseActiveQpList(offsets, indices), ACLSHMEM_DL_FUNC_FAILED);
        EXPECT_EQ(indices, 0U);
        EXPECT_EQ(offsets, reinterpret_cast<uint64_t>(&storage[0]));
        EXPECT_EQ(ReleaseActiveQpList(offsets, indices), ACLSHMEM_SUCCESS);
        EXPECT_EQ(offsets, 0U);
        EXPECT_EQ(frees, (std::vector<void*>{&storage[1], &storage[0], &storage[0]}));
    }

    static SqContext MakeSqContext(uint32_t jfs_id, uint64_t sq_va, uint64_t db_va)
    {
        SqContext context{};
        context.type = SQ_CONTEXT_TYPE_UB_JFS;
        context.contextInfo.ubJfs.jfsID = jfs_id;
        context.contextInfo.ubJfs.sqVa = sq_va;
        context.contextInfo.ubJfs.dbVa = db_va;
        return context;
    }

    static Result ResolveQueueStateBindingForTest(
        UdmaTransportManager& manager, const SqContext& sq_context, uint32_t dst_pe, uint32_t qp_idx, uint64_t slot,
        size_t& state_idx, UdmaTransportManager::JettyStateMaps& jetty_maps)
    {
        return manager.ResolveQueueStateBinding(sq_context, dst_pe, qp_idx, slot, state_idx, jetty_maps);
    }

    static Result BindQueueStateAddrForTest(
        UdmaTransportManager& manager, size_t state_idx, uint64_t slot, uint32_t qp_idx, aclshmemi_udma_wq_ctx_t& wq,
        aclshmemi_udma_cq_ctx_t& cq)
    {
        return manager.BindQueueStateAddr(state_idx, slot, qp_idx, wq, cq);
    }

    static void ConfigureSharedJetty(
        UdmaTransportManager& manager, uint32_t rank, uint32_t ranks, uint32_t qp_num, bool shared_jetty)
    {
        manager.rank_id_ = rank;
        manager.rank_count_ = ranks;
        manager.qp_num_ = qp_num;
        manager.shared_jetty_enabled_ = shared_jetty;
    }

    static size_t QueueStateCount(const UdmaTransportManager& manager) { return manager.queue_state_dev_list_.size(); }

    // Append a raw entry to the manager's state list; only used to model a never-allocated slot.
    static size_t AppendNullQueueState(UdmaTransportManager& manager)
    {
        manager.queue_state_dev_list_.push_back(nullptr);
        return manager.queue_state_dev_list_.size() - 1;
    }

    static void AddEndpoint(UdmaTransportManager& manager, uint32_t eid, uint32_t /*peer*/, uintptr_t handle)
    {
        AddEndpointWithSlot(manager, eid, 0U, handle);
    }

    static void AddEndpointWithSlot(UdmaTransportManager& manager, uint32_t eid, uint32_t qp_slot, uintptr_t handle)
    {
        const auto key = UdmaTransportManager::EndpointKey{eid, qp_slot};
        EndpointDesc desc{};
        manager.endpoint_handle_map_[key] = Handle(handle);
        manager.endpoint_desc_map_[key] = desc;
        manager.endpoint_listen_port_map_[key] = static_cast<uint16_t>(1000 + handle);
    }

    static size_t RegisteredEndpointCount(const UdmaTransportManager& manager, uint64_t addr)
    {
        const auto region = manager.mem_record_map_.find(addr);
        return region == manager.mem_record_map_.end() ? 0U : region->second.size();
    }

    static size_t LogicalEndpointCount(const UdmaTransportManager& manager)
    {
        return manager.endpoint_desc_map_.size();
    }

    static uint32_t PublishedEndpointCount(const UdmaTransportManager& manager)
    {
        return static_cast<uint32_t>(manager.BuildPublishedEndpointDescs().size());
    }

    static void ConfigureManager(UdmaTransportManager& manager, uint32_t rank, uint32_t ranks, uint32_t qp_num)
    {
        manager.rank_id_ = rank;
        manager.rank_count_ = ranks;
        manager.qp_num_ = qp_num;
    }

    static void EnableSharedJetty(UdmaTransportManager& manager) { manager.shared_jetty_enabled_ = true; }

    static void SetLocalEndpointGroups(UdmaTransportManager& manager, std::map<EidIndex, EidIndex> groups)
    {
        manager.local_endpoint_groups_ = std::move(groups);
    }

    static void BuildEndpointGroupsForTest(
        UdmaTransportManager& manager, const RootInfo& root_info, const TopoInfo& topo_info)
    {
        manager.BuildLocalEndpointGroups(root_info, topo_info);
    }

    static std::pair<uint32_t, uint32_t> ResolveResourceKey(
        UdmaTransportManager& manager, uint32_t eid, uint32_t peer, uint32_t qp)
    {
        (void)peer;
        const auto key = manager.ResolveLocalEndpointKey(eid, qp);
        return {key.eid_index, key.qp_slot};
    }

    static void AddRoute(
        UdmaTransportManager& manager, uint32_t peer, uint32_t local_eid, uint32_t remote_eid, uint32_t net_layer)
    {
        auto& routes = manager.peer_routes_[peer];
        routes.selected_qp_indices.push_back(static_cast<uint32_t>(routes.qp_routes.size()));
        routes.qp_routes.push_back(UdmaTransportManager::QpRoute{
            local_eid, remote_eid, NetType::TopoFileDesc, net_layer, "instance", "plane", 1, true});
    }

    static void AddRemoteDescriptor(Exchange& exchange, uint32_t rank, uint32_t index, uint32_t eid)
    {
        AddRemoteDescriptorWithSlot(exchange, rank, index, eid, 0U);
    }

    static void AddRemoteDescriptorWithSlot(
        Exchange& exchange, uint32_t rank, uint32_t index, uint32_t eid, uint32_t qp_slot)
    {
        Descriptor& descriptor = exchange.descs[static_cast<size_t>(rank) * exchange.max_count + index];
        descriptor.valid = 1;
        descriptor.eid_index = eid;
        descriptor.qp_slot = qp_slot;
        descriptor.listen_port = static_cast<uint16_t>(2000 + eid);
    }

    static Result BuildDirect(
        UdmaTransportManager& manager, const Exchange& exchange, std::vector<uint32_t>& slots,
        std::vector<uint32_t>& dst_pes, std::vector<uint32_t>& qp_indices)
    {
        UdmaTransportManager::ChannelBuildState state;
        const Result result = manager.BuildDirectChannels(exchange, state);
        slots = state.slots;
        dst_pes = state.dst_pes;
        qp_indices = state.qp_indices;
        return result;
    }

    static void CheckSparseChannelBuild(UdmaTransportManager& manager)
    {
        ConfigureManager(manager, 0, 3, 4);
        manager.qp_bitmap_ = {true, 3, 1, {0, 5, 1}};
        AddRoute(manager, 1, 0, 0, 0);
        AddRoute(manager, 1, 0, 0, 0);
        AddRoute(manager, 1, 11, 21, 1);
        AddRoute(manager, 2, 0, 0, 0);
        auto& routes = manager.peer_routes_.at(1);
        routes.selected_qp_indices = {0, 2};
        routes.qp_routes[1] = {};
        routes.qp_routes.resize(4);
        manager.peer_routes_.at(2).qp_routes.resize(4);

        // Shared jetty keys include the QP slot, so consuming a hole would add a distinct key
        // even when its default EID matches the real QP0 route.
        manager.shared_jetty_enabled_ = true;
        std::vector<UdmaTransportManager::EndpointKey> keys;
        ASSERT_EQ(manager.AppendRouteEndpointKeys(routes, keys), ACLSHMEM_SUCCESS);
        EXPECT_EQ(keys, (std::vector<UdmaTransportManager::EndpointKey>{{0, 0}, {11, 2}}));
        manager.shared_jetty_enabled_ = false;

        AddEndpoint(manager, 0, 1, 10);
        AddEndpoint(manager, 11, 1, 11);
        TransportMemoryRegion region{};
        region.addr = 0x200000;
        region.size = 0x4000;
        region.flags = REG_MR_FLAG_HBM;
        ASSERT_EQ(manager.RegisterMemoryRegion(region), ACLSHMEM_SUCCESS);

        Exchange exchange;
        exchange.max_count = 2;
        exchange.counts = {0, 2, 1};
        exchange.descs.resize(6);
        AddRemoteDescriptor(exchange, 1, 0, 0);
        AddRemoteDescriptor(exchange, 1, 1, 21);
        AddRemoteDescriptor(exchange, 2, 0, 0);
        BuildState state;
        observed_name_addresses_.clear();
        observed_build_ = &state;
        const auto result = manager.BuildChannels(exchange, state);
        observed_build_ = nullptr;
        ASSERT_EQ(result, ACLSHMEM_SUCCESS);
        EXPECT_EQ(state.dst_pes, (std::vector<uint32_t>{1, 1, 2}));
        EXPECT_EQ(state.qp_indices, (std::vector<uint32_t>{0, 2, 0}));
        EXPECT_EQ(channel_endpoints_, (std::vector<EndpointHandle>{Handle(10), Handle(11), Handle(10)}));
        ASSERT_EQ(state.channel_names.size(), 3U);
        ASSERT_EQ(observed_name_addresses_.size(), state.channel_names.size());
        for (size_t i = 0; i < state.channel_names.size(); ++i) {
            EXPECT_EQ(observed_name_addresses_[i].first, reinterpret_cast<uintptr_t>(state.channel_names.data()));
            EXPECT_EQ(observed_name_addresses_[i].second, reinterpret_cast<uintptr_t>(state.channel_names[i].c_str()));
        }

        uint32_t layer = 99;
        EXPECT_EQ(manager.GetQpNetLayer(ACLSHMEM_DATA_OP_UDMA, 1, 1, layer), ACLSHMEM_INVALID_VALUE);
        EXPECT_EQ(layer, 99U);
        EXPECT_EQ(manager.GetQpNetLayer(ACLSHMEM_DATA_OP_UDMA, 1, 2, layer), ACLSHMEM_SUCCESS);
        EXPECT_EQ(layer, 1U);
    }

    static void CheckInvalidSelectedRoute()
    {
        UdmaTransportManager manager;
        ConfigureManager(manager, 0, 2, 4);
        auto& routes = manager.peer_routes_[1];
        routes.qp_routes.resize(4);
        routes.selected_qp_indices = {0, 1};
        routes.qp_routes[0].valid = true;
        uint32_t layer = 99;
        EXPECT_EQ(manager.GetQpNetLayer(ACLSHMEM_DATA_OP_UDMA, 1, 1, layer), ACLSHMEM_INVALID_VALUE);
        EXPECT_EQ(layer, 99U);
        std::vector<UdmaTransportManager::EndpointKey> keys;
        EXPECT_EQ(manager.AppendRouteEndpointKeys(routes, keys), ACLSHMEM_INVALID_VALUE);
        Exchange exchange;
        BuildState state;
        EXPECT_EQ(manager.BuildChannels(exchange, state), ACLSHMEM_INVALID_VALUE);
        EXPECT_TRUE(state.handles.empty());
        EXPECT_TRUE(channel_endpoints_.empty());
        routes.selected_qp_indices = {1};
        EXPECT_EQ(manager.BuildDirectChannels(exchange, state), ACLSHMEM_INVALID_VALUE);
    }

    static void CheckRouteFailureCleanup()
    {
        UdmaTransportManager manager;
        ConfigureManager(manager, 0, 2, 2);
        manager.qp_bitmap_ = {true, 2, 1, {0, 3}};
        RootInfo root;
        TopoInfo topo;
        const std::vector<uint32_t> ids{7, 3};
        std::vector<std::vector<SyncEndpoint>> endpoints(2);
        for (uint32_t rank = 0; rank < 2; ++rank) {
            for (uint32_t layer = 0; layer < 2; ++layer) {
                const std::string port = std::to_string(rank) + "-" + std::to_string(layer);
                SyncEndpoint ep{
                    layer,
                    "domain",
                    layer == 0 ? NetType::Mesh : NetType::Clos,
                    layer == 0 ? TopoFabric::Mesh : TopoFabric::Clos,
                    "plane",
                    {port},
                    rank * 10 + layer};
                endpoints[rank].push_back(ep);
                if (rank == 0) {
                    auto addr = std::make_shared<RankAddr>();
                    addr->ports = {port};
                    root.eidIndexToRankAddr[ep.eidIndex] = addr;
                    root.portsToRankAddr[port] = addr;
                }
            }
        }
        topo.meshTopoEdges.push_back({7, 3, {"0-0"}, {"1-0"}});
        topo.closTopoEdges.push_back({1, 0, 7, {"0-1"}});
        topo.closTopoEdges.push_back({1, 0, 3, {"1-1"}});
        TopoQuerier querier(root, topo, 0, ids, endpoints, {}, true);
        std::vector<int32_t> route_by_peer(2, -1);
        // Reuse the first route's prepared endpoint, then fail validation of the next route.
        AddEndpoint(manager, 0, 1, 10);
        // QP0 uses remote EID 10, QP1 uses EID 11, outside the supplied slot range.
        EXPECT_EQ(manager.PreparePeerRoutes(querier, 7, ids, 11, route_by_peer), ACLSHMEM_INNER_ERROR);
        ASSERT_EQ(manager.peer_routes_.size(), 1U);
        const auto& routes = manager.peer_routes_.at(1);
        EXPECT_TRUE(routes.default_route.valid);
        ASSERT_EQ(routes.qp_routes.size(), 2U);
        EXPECT_EQ(routes.selected_qp_indices, (std::vector<uint32_t>{0, 1}));
        EXPECT_TRUE(routes.qp_routes[0].valid);
        EXPECT_FALSE(routes.qp_routes[1].valid);
        EXPECT_EQ(route_by_peer, (std::vector<int32_t>{-1, 0}));
        EXPECT_EQ(manager.endpoint_handle_map_.size(), 1U);
        EXPECT_TRUE(channel_endpoints_.empty());

        // The owner closes the manager after a preparation error.
        EXPECT_EQ(manager.CloseDevice(), ACLSHMEM_SUCCESS);
        EXPECT_TRUE(manager.peer_routes_.empty());
        EXPECT_TRUE(manager.endpoint_handle_map_.empty());
        EXPECT_TRUE(manager.endpoint_desc_map_.empty());
        EXPECT_TRUE(manager.endpoint_listen_port_map_.empty());
        EXPECT_FALSE(manager.qp_bitmap_.specified);
        EXPECT_EQ(destroyed_endpoints_, (std::vector<EndpointHandle>{Handle(10)}));
    }

    static void CheckDirectReachability(
        const std::vector<std::vector<uint8_t>>& matrix, const std::vector<bool>& explicit_plans,
        std::vector<uint32_t> checked_ranks = {})
    {
        struct Scenario {
            const std::vector<std::vector<uint8_t>>& matrix;
            const std::vector<bool>& explicit_plans;
            const std::vector<int32_t>& statuses;
            uint32_t self;
            uint32_t first{0};
            uint32_t calls{0};
        };
        const uint32_t ranks = matrix.size();
        std::vector<int32_t> statuses(ranks, ACLSHMEM_SUCCESS);
        for (uint32_t rank = 0; rank < ranks; ++rank) {
            for (uint32_t peer = 0; peer < ranks; ++peer) {
                if (peer == rank || (matrix[rank][peer] && matrix[peer][rank])) {
                    continue;
                }
                if (explicit_plans[rank] || explicit_plans[peer]) {
                    statuses[rank] = ACLSHMEM_NOT_SUPPORTED;
                } else if (matrix[rank][peer] != matrix[peer][rank] && statuses[rank] == ACLSHMEM_SUCCESS) {
                    statuses[rank] = ACLSHMEM_INNER_ERROR;
                }
            }
        }
        const auto failed = std::find_if(statuses.begin(), statuses.end(), [](int32_t status) { return status != 0; });
        const auto expected = failed == statuses.end() ? ACLSHMEM_SUCCESS : *failed;
        if (checked_ranks.empty()) {
            for (uint32_t rank = 0; rank < ranks; ++rank) {
                checked_ranks.push_back(rank);
            }
        }
        for (uint32_t rank : checked_ranks) {
            Scenario scenario{matrix, explicit_plans, statuses, rank};
            g_boot_handle.npes = ranks;
            g_boot_handle.bootstrap_state = &scenario;
            g_boot_handle.allgather = [](const void* send, void* receive, int bytes,
                                         aclshmemi_bootstrap_handle_t* handle) -> int32_t {
                auto& state = *static_cast<Scenario*>(handle->bootstrap_state);
                const uint32_t ranks = state.matrix.size();
                if (state.calls == 0) {
                    EXPECT_EQ(bytes, sizeof(int32_t));
                    EXPECT_EQ(*static_cast<const int32_t*>(send), ACLSHMEM_SUCCESS);
                    std::fill_n(static_cast<int32_t*>(receive), ranks, ACLSHMEM_SUCCESS);
                } else if (state.first < ranks) {
                    const uint32_t width = std::min(ranks - state.first, (8U * 1024 * 1024) / ranks);
                    if (bytes != static_cast<int>(width)) {
                        ADD_FAILURE() << "Unexpected reachability chunk width";
                        return ACLSHMEM_INNER_ERROR;
                    }
                    auto* output = static_cast<uint8_t*>(receive);
                    for (uint32_t peer = 0; peer < ranks; ++peer) {
                        for (uint32_t i = 0; i < width; ++i) {
                            output[static_cast<size_t>(peer) * width + i] =
                                state.matrix[peer][state.first + i] | (state.explicit_plans[peer] ? 2U : 0U);
                        }
                    }
                    EXPECT_EQ(std::memcmp(send, output + static_cast<size_t>(state.self) * width, width), 0);
                    state.first += width;
                } else {
                    EXPECT_EQ(bytes, sizeof(int32_t));
                    EXPECT_EQ(*static_cast<const int32_t*>(send), state.statuses[state.self]);
                    std::copy(state.statuses.begin(), state.statuses.end(), static_cast<int32_t*>(receive));
                }
                ++state.calls;
                return ACLSHMEM_SUCCESS;
            };
            UdmaTransportManager manager;
            ConfigureManager(manager, rank, ranks, 4);
            manager.qp_bitmap_.specified = explicit_plans[rank];
            std::vector<int32_t> local(ranks, -1);
            for (uint32_t peer = 0; peer < ranks; ++peer) {
                if (matrix[rank][peer]) {
                    local[peer] = 0;
                    AddRoute(manager, peer, 0, 0, 0);
                }
            }
            EXPECT_EQ(manager.ConfirmDirectReachability(local), expected);
            EXPECT_EQ(scenario.first, ranks);
            const uint32_t chunk_size = std::min(ranks, (8U * 1024 * 1024) / ranks);
            EXPECT_EQ(scenario.calls, 2U + (ranks + chunk_size - 1) / chunk_size);
        }
    }

    void CheckGroupedSparseChannels()
    {
        InstallChannelConfigApis();
        UdmaTransportManager manager;
        ConfigureManager(manager, 0, 3, 4);
        EnableSharedJetty(manager);
        SetLocalEndpointGroups(manager, {{0, 0}, {1, 0}, {2, 2}});
        for (uint32_t peer : {1U, 2U}) {
            for (uint32_t q = 0; q < 4; ++q) {
                AddRoute(manager, peer, q == 2 ? 2 : 1, peer == 1 ? 20 + q : 30 + q, 1);
            }
            auto& plan = manager.peer_routes_[peer];
            plan.selected_qp_indices = peer == 1 ? std::vector<uint32_t>{0, 2} : std::vector<uint32_t>{0};
            for (uint32_t q : {1U, 3U}) {
                plan.qp_routes[q] = {};
            }
            if (peer == 2) {
                plan.qp_routes[2] = {};
            }
        }
        AddEndpointWithSlot(manager, 0, 0, 10);
        AddEndpointWithSlot(manager, 2, 2, 12);
        TransportMemoryRegion region{};
        region.addr = 0x200000;
        region.size = 0x4000;
        region.flags = REG_MR_FLAG_HBM;
        ASSERT_EQ(manager.RegisterMemoryRegion(region), ACLSHMEM_SUCCESS);
        Exchange exchange;
        exchange.max_count = 2;
        exchange.counts = {0, 2, 1};
        exchange.descs.resize(6);
        AddRemoteDescriptorWithSlot(exchange, 1, 0, 20, 0);
        AddRemoteDescriptorWithSlot(exchange, 1, 1, 22, 2);
        AddRemoteDescriptorWithSlot(exchange, 2, 0, 30, 0);
        BuildState state;
        ASSERT_EQ(manager.BuildChannels(exchange, state), ACLSHMEM_SUCCESS);
        EXPECT_EQ(state.qp_indices, (std::vector<uint32_t>{0, 2, 0}));
        EXPECT_EQ(channel_endpoints_, (std::vector<EndpointHandle>{Handle(10), Handle(12), Handle(10)}));
        std::vector<UdmaTransportManager::EndpointKey> keys;
        ASSERT_EQ(manager.AppendRouteEndpointKeys(manager.peer_routes_.at(1), keys), ACLSHMEM_SUCCESS);
        EXPECT_EQ(keys, (std::vector<UdmaTransportManager::EndpointKey>{{0, 0}, {2, 2}}));
    }

    static bool BuildSyncEndpointsForTest(
        UdmaTransportManager& manager, const RootInfo& root_info, const TopoInfo& topo_info, uint32_t rank_count,
        std::vector<std::vector<SyncEndpoint>>& endpoints)
    {
        return manager.BuildSyncEndpoints(root_info, topo_info, rank_count, endpoints);
    }

    static Result ExchangeDescriptors(UdmaTransportManager& manager, Exchange& exchange)
    {
        return manager.ExchangeEndpointDescriptors(exchange);
    }

    static int GatherEndpointPair(const void* send, void* recv, int len, aclshmemi_bootstrap_handle_t* handle)
    {
        MirrorAllGather(send, recv, len, handle);
        lengths_.push_back(len);
        if (lengths_.size() == 1) {
            // The first allgather exchanges one uint32_t length per rank.
            if (static_cast<size_t>(len) != sizeof(uint32_t) || handle->npes < 2) {
                ADD_FAILURE() << "Unexpected endpoint-length allgather layout: len=" << len
                              << ", expectedLen=" << sizeof(uint32_t) << ", npes=" << handle->npes;
                return ACLSHMEM_BOOTSTRAP_ERROR;
            }
            auto* exchanged_lengths = static_cast<uint32_t*>(recv);
            exchanged_lengths[1] = static_cast<uint32_t>(peer_endpoint_blob_.size());
        } else {
            // The second allgather reserves len bytes per rank; rank 1 carries the peer blob.
            if (static_cast<size_t>(len) < peer_endpoint_blob_.size()) {
                ADD_FAILURE() << "Endpoint blob does not fit in one rank slot: len=" << len
                              << ", blobSize=" << peer_endpoint_blob_.size();
                return ACLSHMEM_BOOTSTRAP_ERROR;
            }
            std::memcpy(static_cast<uint8_t*>(recv) + len, peer_endpoint_blob_.data(), peer_endpoint_blob_.size());
        }
        return ACLSHMEM_SUCCESS;
    }

    aclshmemi_bootstrap_handle_t saved_handle_{};
    HcommMemRegFunc saved_mem_reg_{nullptr};
    HcommMemUnregFunc saved_mem_unreg_{nullptr};
    HcommEndpointDestroyFunc saved_endpoint_destroy_{nullptr};
    HcommChannelCreateFunc saved_channel_create_{nullptr};
    HcommChannelDestroyFunc saved_channel_destroy_{nullptr};
    HcommChannelConfigCreateFunc saved_config_create_{nullptr};
    HcommChannelConfigDestroyFunc saved_config_destroy_{nullptr};
    HcommChannelConfigSetIntFunc saved_config_set_int_{nullptr};
    HcommChannelCreateWithConfigFunc saved_channel_create_with_config_{nullptr};
    aclrtMallocFunc saved_acl_malloc_{nullptr};
    aclrtMemsetFunc saved_acl_memset_{nullptr};
    aclrtFreeFunc saved_acl_free_{nullptr};
    inline static std::vector<int> lengths_;
    inline static size_t fail_call_{0};
    inline static std::vector<EndpointHandle> mem_reg_endpoints_;
    inline static std::vector<EndpointHandle> channel_endpoints_;
    inline static size_t config_create_calls_{0};
    inline static std::vector<std::pair<uint32_t, uint32_t>> config_set_int_calls_;
    inline static std::vector<EndpointHandle> channel_create_with_config_endpoints_;
    inline static size_t legacy_channel_create_calls_{0};
    inline static uintptr_t next_handle_{1000};
    inline static std::vector<EndpointHandle> destroyed_endpoints_;
    inline static BuildState* observed_build_{nullptr};
    inline static std::vector<std::pair<uintptr_t, uintptr_t>> observed_name_addresses_;
    inline static std::vector<uint8_t> peer_endpoint_blob_;
};

TEST_F(UdmaEndpointExchangeTest, RetriesOnlyRemainingDeviceBuffers) { CheckDeviceBufferCleanupRetry(); }

TEST_F(UdmaEndpointExchangeTest, RetriesOnlyRemainingActiveQpList) { CheckActiveQpListCleanupRetry(); }

#if !defined(ACLSHMEM_RELAY_SUPPORT)
TEST_F(UdmaEndpointExchangeTest, BuildsOnlySelectedChannelsAndQueriesSelectedLayers)
{
    UdmaTransportManager manager;
    CheckSparseChannelBuild(manager);
}

TEST_F(UdmaEndpointExchangeTest, RejectsSelectedHoleBeforeCreatingChannels) { CheckInvalidSelectedRoute(); }

TEST_F(UdmaEndpointExchangeTest, CleansPreparedStateAfterInvalidPeerRoute) { CheckRouteFailureCleanup(); }

TEST_F(UdmaEndpointExchangeTest, MixedBitmapModesRejectUnreachablePeerCollectively)
{
    CheckUnreachablePeerStatus(0, false);
    CheckUnreachablePeerStatus(1, true);
}

#endif

#if !defined(ACLSHMEM_RELAY_SUPPORT)
TEST_F(UdmaEndpointExchangeTest, SparseReachabilityHonorsExplicitRequestsAcrossAllRanks)
{
    for (const auto& matrix :
         {std::vector<std::vector<uint8_t>>{{0, 1}, {1, 0}},
          {{0, 1}, {0, 0}},
          {{0, 0}, {0, 0}},
          {{0, 1, 1}, {1, 0, 1}, {0, 1, 0}}}) {
        const size_t count = matrix.size();
        CheckDirectReachability(matrix, std::vector<bool>(count, false));
        CheckDirectReachability(matrix, std::vector<bool>(count, true));
        std::vector<bool> mixed(count, true);
        mixed[0] = false;
        CheckDirectReachability(matrix, mixed);
    }
}

TEST_F(UdmaEndpointExchangeTest, SparseReachabilityChecksFirstMiddleAndLastChunks)
{
    constexpr uint32_t ranks = 4097;
    constexpr uint32_t middle = 2047;
    constexpr uint32_t last = ranks - 1;
    std::vector<std::vector<uint8_t>> matrix(ranks, std::vector<uint8_t>(ranks, 0));
    matrix[0][middle] = matrix[middle][0] = 1;
    matrix[middle][last] = 1;
    CheckDirectReachability(matrix, std::vector<bool>(ranks, false), {0, middle, last});
}

TEST_F(UdmaEndpointExchangeTest, SparseChannelsPreserveSharedEndpointGrouping) { CheckGroupedSparseChannels(); }
#endif

TEST_F(UdmaEndpointExchangeTest, AcceptsBoundaryAndRejectsNextEndpoint)
{
    constexpr uint32_t ranks = 1;
    const uint32_t endpoints = MaxEndpoints();
    size_t count = 0;
    ASSERT_TRUE(GetSize(ranks, endpoints, count));
    EXPECT_EQ(count, static_cast<size_t>(ranks) * endpoints);
    EXPECT_FALSE(GetSize(ranks, endpoints + 1, count));
    EXPECT_EQ(count, 0U);
}

TEST_F(UdmaEndpointExchangeTest, KeepsExplicitClosFabricWhenPortsAlsoMatchMeshTopology)
{
    // PoD may expose an aggregated CLOS EID whose ports also occur in the
    // Mesh topology. The rootinfo CLOS declaration must take precedence;
    // only TOPO_FILE_DESC endpoints infer their fabric from topology ports.
    g_boot_handle.npes = 1;
    g_boot_handle.allgather = MirrorAllGather;

    RootInfo root_info;
    auto level = std::make_shared<LevelInfo>(LevelInfo{1, "clos-domain", NetType::Clos, ""});
    auto rank_addr = std::make_shared<RankAddr>();
    rank_addr->levelInfo = level;
    rank_addr->ports = {"shared-port"};
    root_info.eidIndexToRankAddr.emplace(7, rank_addr);

    TopoInfo topo_info;
    topo_info.meshTopoEdges.push_back({0, 1, {"shared-port"}, {"peer-mesh-port"}});
    topo_info.closTopoEdges.push_back({1, 0, 0, {"shared-port"}});

    UdmaTransportManager manager;
    std::vector<std::vector<SyncEndpoint>> endpoints;
    ASSERT_TRUE(BuildSyncEndpointsForTest(manager, root_info, topo_info, 1, endpoints));
    ASSERT_EQ(endpoints.size(), 1U);
    ASSERT_EQ(endpoints[0].size(), 1U);
    EXPECT_EQ(endpoints[0][0].netType, NetType::Clos);
    EXPECT_EQ(endpoints[0][0].fabric, TopoFabric::Clos);
}

TEST_F(UdmaEndpointExchangeTest, SharedDirectUdmaGroupsOnlyEquivalentEndpointResources)
{
    if constexpr (ACLSHMEM_UDMA_RELAY_ENABLED) {
        GTEST_SKIP() << "Endpoint resource grouping applies to direct builds";
    }
    RootInfo root;
    TopoInfo topo;
    auto first = std::make_shared<RankAddr>();
    first->eidData[0] = 1;
    first->planeId = "plane";
    first->ports = {"0/0", "0/1"};
    first->levelInfo = std::make_shared<LevelInfo>(LevelInfo{0, "local", NetType::Clos, ""});
    root.eidIndexToRankAddr.emplace(0, first);

    auto same_resource = std::make_shared<RankAddr>(*first);
    same_resource->levelInfo = std::make_shared<LevelInfo>(LevelInfo{1, "global", NetType::Clos, ""});
    same_resource->ports = {"0/1", "0/0", "0/1"};
    root.eidIndexToRankAddr.emplace(1, same_resource);
    auto other_eid = std::make_shared<RankAddr>(*same_resource);
    other_eid->eidData[0] = 2;
    root.eidIndexToRankAddr.emplace(2, other_eid);
    auto other_plane = std::make_shared<RankAddr>(*same_resource);
    other_plane->planeId = "other-plane";
    root.eidIndexToRankAddr.emplace(3, other_plane);
    auto other_ports = std::make_shared<RankAddr>(*same_resource);
    other_ports->ports = {"0/1"};
    root.eidIndexToRankAddr.emplace(4, other_ports);
    auto mesh = std::make_shared<RankAddr>(*first);
    mesh->levelInfo = std::make_shared<LevelInfo>(LevelInfo{0, "local", NetType::Mesh, ""});
    root.eidIndexToRankAddr.emplace(5, mesh);
    root.eidIndexToRankAddr.emplace(6, std::make_shared<RankAddr>(*mesh));

    for (bool shared : {false, true}) {
        UdmaTransportManager manager;
        if (shared) {
            EnableSharedJetty(manager);
        }
        BuildEndpointGroupsForTest(manager, root, topo);
        EXPECT_EQ(ResolveResourceKey(manager, 0, 2, 0).first, 0U);
        EXPECT_EQ(ResolveResourceKey(manager, 1, 2, 0).first, shared ? 0U : 1U);
        for (EidIndex index : {2U, 3U, 4U}) {
            EXPECT_EQ(ResolveResourceKey(manager, index, 2, 0).first, index);
        }
        EXPECT_EQ(ResolveResourceKey(manager, 6, 2, 0).first, shared ? 5U : 6U);
    }
}

TEST_F(UdmaEndpointExchangeTest, SharedDirectUdmaGroupsEndpointsWithDifferentNetInstances)
{
    if constexpr (ACLSHMEM_UDMA_RELAY_ENABLED) {
        GTEST_SKIP() << "Endpoint resource grouping applies to direct builds";
    }
    RootInfo root;
    TopoInfo topo;
    auto first = std::make_shared<RankAddr>();
    first->eidData[0] = 1;
    first->planeId = "plane";
    first->ports = {"0/0"};
    first->levelInfo = std::make_shared<LevelInfo>(LevelInfo{1, "instance-a", NetType::Clos, ""});
    root.eidIndexToRankAddr.emplace(0, first);

    auto same_resource = std::make_shared<RankAddr>(*first);
    same_resource->levelInfo = std::make_shared<LevelInfo>(LevelInfo{1, "instance-b", NetType::Clos, ""});
    root.eidIndexToRankAddr.emplace(1, same_resource);

    for (bool shared : {false, true}) {
        UdmaTransportManager manager;
        if (shared) {
            EnableSharedJetty(manager);
        }
        BuildEndpointGroupsForTest(manager, root, topo);
        EXPECT_EQ(ResolveResourceKey(manager, 1, 2, 0).first, shared ? 0U : 1U);
    }
}

TEST_F(UdmaEndpointExchangeTest, LocalEndpointGroupingDoesNotChangeRoutingKeys)
{
    if constexpr (ACLSHMEM_UDMA_RELAY_ENABLED) {
        GTEST_SKIP() << "Endpoint resource grouping applies to direct builds";
    }
    UdmaTransportManager manager;
    ConfigureManager(manager, 0, 3, 2);
    EnableSharedJetty(manager);
    SetLocalEndpointGroups(manager, {{1, 0}});
    EXPECT_EQ(ResolveResourceKey(manager, 1, 2, 0).first, 0U);
    EXPECT_EQ(ResolveResourceKey(manager, 1, 2, 1), std::make_pair(0U, 1U));
}

TEST_F(UdmaEndpointExchangeTest, SyncEndpointWireFormatOmitsLocalGroupIdentity)
{
    SyncEndpoint endpoint;
    endpoint.eidIndex = 1;
    endpoint.netLayer = 2;
    endpoint.netInstanceId = "instance";
    nlohmann::json wire = endpoint;
    EXPECT_FALSE(wire.contains("endpointEidIndex"));
    EXPECT_FALSE(wire.contains("EndpointResourceKey"));
    SyncEndpoint decoded;
    from_json(wire, decoded);
    EXPECT_EQ(decoded.eidIndex, 1U);
    EXPECT_EQ(decoded.netLayer, 2U);
}

TEST_F(UdmaEndpointExchangeTest, MultiRankSyncEndpointGatherNeedsNoGroupMapping)
{
    if constexpr (ACLSHMEM_UDMA_RELAY_ENABLED) {
        GTEST_SKIP() << "Endpoint resource grouping applies to direct builds";
    }
    auto address = std::make_shared<RankAddr>();
    address->eidData[0] = 1;
    address->planeId = "plane";
    address->ports = {"0/0"};
    address->levelInfo = std::make_shared<LevelInfo>(LevelInfo{0, "local", NetType::Clos, ""});
    RootInfo root;
    root.eidIndexToRankAddr = {{0, address}, {1, address}};

    UdmaTransportManager manager;
    EnableSharedJetty(manager);
    ConfigureManager(manager, 0, 2, 2);
    g_boot_handle.npes = 2;
    g_boot_handle.allgather = GatherEndpointPair;
    std::vector<SyncEndpoint> peer{2};
    peer[0].eidIndex = 2;
    peer[1].eidIndex = 3;
    peer_endpoint_blob_ = nlohmann::json::to_msgpack(nlohmann::json(peer));
    lengths_.clear();
    std::vector<std::vector<SyncEndpoint>> endpoints;
    ASSERT_TRUE(BuildSyncEndpointsForTest(manager, root, TopoInfo{}, 2, endpoints));
    ASSERT_EQ(lengths_.size(), 2U);
    EXPECT_EQ(endpoints[0][0].eidIndex, 0U);
    EXPECT_EQ(endpoints[0][1].eidIndex, 1U);
    EXPECT_EQ(endpoints[1][0].eidIndex, 2U);
    EXPECT_EQ(endpoints[1][1].eidIndex, 3U);
    BuildEndpointGroupsForTest(manager, root, TopoInfo{});
    EXPECT_EQ(ResolveResourceKey(manager, 1, 1, 1).first, 0U);
}

TEST_F(UdmaEndpointExchangeTest, SharedEndpointPublishesDescriptorsForOriginalRoutes)
{
    if constexpr (ACLSHMEM_UDMA_RELAY_ENABLED) {
        GTEST_SKIP() << "Endpoint resource grouping applies to direct builds";
    }
    UdmaTransportManager manager;
    ConfigureManager(manager, 0, 3, 2);
    EnableSharedJetty(manager);
    SetLocalEndpointGroups(manager, {{1, 0}, {2, 0}});
    AddEndpointWithSlot(manager, 0, 0, 10);
    AddEndpointWithSlot(manager, 0, 1, 11);
    TransportMemoryRegion region{};
    region.addr = 0x200000;
    region.size = 0x4000;
    region.flags = REG_MR_FLAG_HBM;
    ASSERT_EQ(manager.RegisterMemoryRegion(region), ACLSHMEM_SUCCESS);
    EXPECT_EQ(PublishedEndpointCount(manager), 6U);

    AddRoute(manager, 1, 2, 20, 0);
    AddRoute(manager, 1, 0, 21, 1);

    Exchange exchange;
    lengths_.clear();
    g_boot_handle.npes = 3;
    g_boot_handle.allgather = MirrorAllGather;
    InstallChannelConfigApis();
    ASSERT_EQ(ExchangeDescriptors(manager, exchange), ACLSHMEM_SUCCESS);
    ASSERT_EQ(exchange.max_count, 6U);
    ASSERT_EQ(exchange.counts[0], 6U);
    AddRemoteDescriptorWithSlot(exchange, 1, 0, 20, 0);
    AddRemoteDescriptorWithSlot(exchange, 1, 1, 21, 1);
    std::vector<uint32_t> slots;
    std::vector<uint32_t> dst_pes;
    std::vector<uint32_t> qp_indices;
    ASSERT_EQ(BuildDirect(manager, exchange, slots, dst_pes, qp_indices), ACLSHMEM_SUCCESS);
    EXPECT_EQ(channel_endpoints_, (std::vector<EndpointHandle>{Handle(10), Handle(11)}));
    EXPECT_EQ(slots, (std::vector<uint32_t>{1, 1}));
    EXPECT_EQ(qp_indices, (std::vector<uint32_t>{0, 1}));
}

TEST_F(UdmaEndpointExchangeTest, SharedEndpointFailsWhenRepresentativeEndpointIsMissing)
{
    if constexpr (ACLSHMEM_UDMA_RELAY_ENABLED) {
        GTEST_SKIP() << "Endpoint resource grouping applies to direct builds";
    }
    UdmaTransportManager manager;
    ConfigureManager(manager, 0, 3, 2);
    EnableSharedJetty(manager);
    SetLocalEndpointGroups(manager, {{1, 0}});
    AddRoute(manager, 1, 1, 20, 0);

    Exchange exchange;
    exchange.counts.assign(3, 0);
    std::vector<uint32_t> slots;
    std::vector<uint32_t> dst_pes;
    std::vector<uint32_t> qp_indices;
    EXPECT_EQ(BuildDirect(manager, exchange, slots, dst_pes, qp_indices), ACLSHMEM_INNER_ERROR);
    EXPECT_TRUE(slots.empty());
    EXPECT_TRUE(channel_endpoints_.empty());
}

TEST_F(UdmaEndpointExchangeTest, SharedEndpointFailsWhenRemoteDescriptorIsMissing)
{
    if constexpr (ACLSHMEM_UDMA_RELAY_ENABLED) {
        GTEST_SKIP() << "Endpoint resource grouping applies to direct builds";
    }
    UdmaTransportManager manager;
    ConfigureManager(manager, 0, 3, 2);
    EnableSharedJetty(manager);
    SetLocalEndpointGroups(manager, {{1, 0}});
    AddEndpointWithSlot(manager, 0, 0, 10);
    AddRoute(manager, 1, 1, 20, 0);

    Exchange exchange;
    exchange.counts.assign(3, 1);
    exchange.max_count = 1;
    std::vector<uint32_t> slots;
    std::vector<uint32_t> dst_pes;
    std::vector<uint32_t> qp_indices;
    EXPECT_EQ(BuildDirect(manager, exchange, slots, dst_pes, qp_indices), ACLSHMEM_INNER_ERROR);
    EXPECT_TRUE(slots.empty());
    EXPECT_TRUE(channel_endpoints_.empty());
}

TEST_F(UdmaEndpointExchangeTest, RejectsEmptyAndOverflowingDimensions)
{
    size_t count = 1;
    EXPECT_FALSE(GetSize(0, 1, count));
    EXPECT_EQ(count, 0U);
    EXPECT_FALSE(GetSize(1, 0, count));
    EXPECT_FALSE(GetSize(std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max(), count));
    EXPECT_EQ(count, 0U);
}

TEST_F(UdmaEndpointExchangeTest, AcceptsDescriptorMatricesAboveEightMiB)
{
    size_t count = 0;
    EXPECT_TRUE(GetSize(8, 7, count));
    EXPECT_EQ(count, 56U);
    EXPECT_TRUE(GetSize(256, 255, count));
    EXPECT_EQ(count, 256U * 255U);
    EXPECT_TRUE(GetSize(1024, 1023, count));
    EXPECT_EQ(count, 1024U * 1023U);
    EXPECT_TRUE(GetSize(1024, 8U * 1023U, count));
    EXPECT_EQ(count, 1024U * 8U * 1023U);
}

TEST_F(UdmaEndpointExchangeTest, SplitsLargeClusterMatricesWithoutAllocatingThem)
{
    for (uint32_t ranks : {3493U, 3494U, 4096U, 10000U, 16384U}) {
        size_t count = 0;
        ASSERT_TRUE(GetSize(ranks, ranks - 1, count));
        const uint32_t chunk = ChunkCount(ranks);
        ASSERT_GT(chunk, 0U);
        EXPECT_LT(chunk, ranks - 1);
        // Mirror config_store's int multiplication under UBSan.
        const int bytes = static_cast<int>(chunk * sizeof(Descriptor));
        const int receive_bytes = bytes * static_cast<int>(ranks);
        EXPECT_LE(receive_bytes, 8 * 1024 * 1024);
    }
    EXPECT_EQ(ChunkCount(0), 0U);
}

TEST_F(UdmaEndpointExchangeTest, PreservesRankStridePaddingAndTailAcrossChunks)
{
    Exchange exchange;
    ASSERT_EQ(Gather(2, exchange), ACLSHMEM_SUCCESS);
    EXPECT_EQ(lengths_, (std::vector<int>{2 * sizeof(Descriptor), 2 * sizeof(Descriptor), sizeof(Descriptor)}));
    ASSERT_EQ(exchange.descs.size(), 15U);
    for (uint32_t rank = 0; rank < 3; ++rank) {
        for (uint32_t idx = 0; idx < 5; ++idx) {
            const auto& desc = exchange.descs[rank * 5 + idx];
            EXPECT_EQ(desc.eid_index, idx);
            EXPECT_EQ(desc.valid, idx < 4 ? 1U : 0U);
            EXPECT_EQ(desc.listen_port, 100U + idx);
        }
    }
}

TEST_F(UdmaEndpointExchangeTest, SingleChunkMatchesSplitExchange)
{
    Exchange split;
    ASSERT_EQ(Gather(2, split), ACLSHMEM_SUCCESS);
    lengths_.clear();
    Exchange single;
    ASSERT_EQ(Gather(5, single), ACLSHMEM_SUCCESS);
    EXPECT_EQ(lengths_.size(), 1U);
    ASSERT_EQ(single.descs.size(), split.descs.size());
    for (size_t idx = 0; idx < split.descs.size(); ++idx) {
        EXPECT_EQ(single.descs[idx].eid_index, split.descs[idx].eid_index);
        EXPECT_EQ(single.descs[idx].valid, split.descs[idx].valid);
    }
}

TEST_F(UdmaEndpointExchangeTest, StopsAtFailedChunk)
{
    fail_call_ = 2;
    Exchange exchange;
    EXPECT_EQ(Gather(2, exchange), ACLSHMEM_BOOTSTRAP_ERROR);
    EXPECT_EQ(lengths_.size(), 2U);
}

TEST_F(UdmaEndpointExchangeTest, RegistersOneHeapOnEverySelectedUniqueEndpoint)
{
    UdmaTransportManager manager;
    AddEndpoint(manager, 10, 1, 1);
    AddEndpoint(manager, 11, 1, 2);
    AddEndpoint(manager, 12, 2, 3);

    TransportMemoryRegion region{};
    region.addr = 0x100000;
    region.size = 0x2000;
    region.flags = REG_MR_FLAG_HBM;
    ASSERT_EQ(manager.RegisterMemoryRegion(region), ACLSHMEM_SUCCESS);

    EXPECT_EQ(mem_reg_endpoints_, (std::vector<EndpointHandle>{Handle(1), Handle(2), Handle(3)}));
    EXPECT_EQ(RegisteredEndpointCount(manager, region.addr), 3U);
}

TEST_F(UdmaEndpointExchangeTest, RegistersSharedLocalEidOnlyOnceAcrossPeers)
{
    UdmaTransportManager manager;
    // Same (eid, qp_slot) key: the second/third AddEndpoint calls overwrite the same map slot.
    // This models the same EID reused by routes to multiple peers (eid-only sharing on the
    // upstream keying collapses to the identical (eid, 0) entry here).
    AddEndpoint(manager, 7, 1, 7);
    AddEndpoint(manager, 7, 2, 7);
    AddEndpoint(manager, 7, 3, 7);

    TransportMemoryRegion region{};
    region.addr = 0x100000;
    region.size = 0x2000;
    region.flags = REG_MR_FLAG_HBM;
    ASSERT_EQ(manager.RegisterMemoryRegion(region), ACLSHMEM_SUCCESS);

    EXPECT_EQ(mem_reg_endpoints_, (std::vector<EndpointHandle>{Handle(7)}));
    EXPECT_EQ(RegisteredEndpointCount(manager, region.addr), 1U);
    EXPECT_EQ(LogicalEndpointCount(manager), 1U);
}

TEST_F(UdmaEndpointExchangeTest, BuildsOneChannelForEveryPeerQpFromFinalRoutes)
{
    UdmaTransportManager manager;
    ConfigureManager(manager, 0, 3, 3);

    // Repeated local EIDs model two QPs sharing one endpoint. The channel count
    // must still be peer_count * qp_num, while endpoint/MR resources are reused.
    AddRoute(manager, 1, 10, 20, 0);
    AddRoute(manager, 1, 10, 20, 0);
    AddRoute(manager, 1, 11, 21, 1);
    AddRoute(manager, 2, 12, 22, 0);
    AddRoute(manager, 2, 13, 23, 1);
    AddRoute(manager, 2, 12, 22, 0);
    AddEndpoint(manager, 10, 1, 10);
    AddEndpoint(manager, 11, 1, 11);
    AddEndpoint(manager, 12, 2, 12);
    AddEndpoint(manager, 13, 2, 13);

    TransportMemoryRegion region{};
    region.addr = 0x200000;
    region.size = 0x4000;
    region.flags = REG_MR_FLAG_HBM;
    ASSERT_EQ(manager.RegisterMemoryRegion(region), ACLSHMEM_SUCCESS);
    ASSERT_EQ(mem_reg_endpoints_.size(), 4U);

    Exchange exchange;
    exchange.max_count = 3;
    exchange.counts = {0, 3, 3};
    exchange.descs.resize(9);
    AddRemoteDescriptor(exchange, 1, 0, 20);
    AddRemoteDescriptor(exchange, 1, 1, 21);
    AddRemoteDescriptor(exchange, 2, 0, 22);
    AddRemoteDescriptor(exchange, 2, 1, 23);

    std::vector<uint32_t> slots;
    std::vector<uint32_t> dst_pes;
    std::vector<uint32_t> qp_indices;
    ASSERT_EQ(BuildDirect(manager, exchange, slots, dst_pes, qp_indices), ACLSHMEM_SUCCESS);

    EXPECT_EQ(
        channel_endpoints_,
        (std::vector<EndpointHandle>{Handle(10), Handle(10), Handle(11), Handle(12), Handle(13), Handle(12)}));
    EXPECT_EQ(slots, (std::vector<uint32_t>{1, 1, 1, 2, 2, 2}));
    EXPECT_EQ(dst_pes, (std::vector<uint32_t>{1, 1, 1, 2, 2, 2}));
    EXPECT_EQ(qp_indices, (std::vector<uint32_t>{0, 1, 2, 0, 1, 2}));
}

// Direct-build only: shared jetty is rejected at OpenDevice in relay builds, and BuildChannels
// dispatches to the relay variant there, so this scenario cannot exist.
#if !defined(ACLSHMEM_RELAY_SUPPORT)
TEST_F(UdmaEndpointExchangeTest, BuildsChannelsThroughConfigApisWhenSharedJettyEnabled)
{
    UdmaTransportManager manager;
    ConfigureSharedJetty(manager, 0, 3, 3, true);
    InstallChannelConfigApis();

    // Shared jetty + qp_num > 1 splits one endpoint per (eid, qp_slot), so qp1 reuses eid 10
    // through a distinct key while qp0/qp2 egress on other EIDs.
    AddEndpointWithSlot(manager, 10, 0, 10);
    AddEndpointWithSlot(manager, 10, 1, 11);
    AddEndpointWithSlot(manager, 11, 2, 12);
    AddRoute(manager, 1, 10, 20, 0);
    AddRoute(manager, 1, 10, 20, 1);
    AddRoute(manager, 1, 11, 21, 2);
    AddRoute(manager, 2, 12, 22, 0);
    AddRoute(manager, 2, 13, 23, 1);
    AddRoute(manager, 2, 12, 22, 2);
    AddEndpointWithSlot(manager, 12, 0, 12);
    AddEndpointWithSlot(manager, 13, 1, 13);
    AddEndpointWithSlot(manager, 12, 2, 14);

    TransportMemoryRegion region{};
    region.addr = 0x200000;
    region.size = 0x4000;
    region.flags = REG_MR_FLAG_HBM;
    ASSERT_EQ(manager.RegisterMemoryRegion(region), ACLSHMEM_SUCCESS);

    Exchange exchange;
    exchange.max_count = 3;
    exchange.counts = {0, 3, 3};
    exchange.descs.resize(9);
    AddRemoteDescriptorWithSlot(exchange, 1, 0, 20, 0);
    AddRemoteDescriptorWithSlot(exchange, 1, 1, 20, 1);
    AddRemoteDescriptorWithSlot(exchange, 1, 2, 21, 2);
    AddRemoteDescriptorWithSlot(exchange, 2, 0, 22, 0);
    AddRemoteDescriptorWithSlot(exchange, 2, 1, 23, 1);
    AddRemoteDescriptorWithSlot(exchange, 2, 2, 22, 2);

    std::vector<uint32_t> slots;
    std::vector<uint32_t> dst_pes;
    std::vector<uint32_t> qp_indices;
    ASSERT_EQ(BuildDirect(manager, exchange, slots, dst_pes, qp_indices), ACLSHMEM_SUCCESS);

    // Every batch went through the config path with IS_SHARED_QUEUE = 1; none fell back to the
    // legacy create (which would silently drop the sharing request).
    EXPECT_GT(config_create_calls_, 0U);
    EXPECT_EQ(
        channel_create_with_config_endpoints_,
        (std::vector<EndpointHandle>{Handle(10), Handle(11), Handle(12), Handle(12), Handle(13), Handle(14)}));
    EXPECT_EQ(legacy_channel_create_calls_, 0U);
    for (const auto& call : config_set_int_calls_) {
        EXPECT_EQ(call.first, static_cast<uint32_t>(HCOMM_CHANNEL_CONFIG_TYPE_IS_SHARED_QUEUE));
        EXPECT_EQ(call.second, 1U);
    }
    EXPECT_EQ(slots, (std::vector<uint32_t>{1, 1, 1, 2, 2, 2}));
    EXPECT_EQ(qp_indices, (std::vector<uint32_t>{0, 1, 2, 0, 1, 2}));
}
#endif

TEST_F(UdmaEndpointExchangeTest, KeepsLegacyChannelCreateWhenSharedJettyDisabled)
{
    UdmaTransportManager manager;
    ConfigureSharedJetty(manager, 0, 3, 1, false);
    InstallChannelConfigApis();

    AddRoute(manager, 1, 10, 20, 0);
    AddRoute(manager, 2, 11, 21, 0);
    AddEndpoint(manager, 10, 1, 10);
    AddEndpoint(manager, 11, 2, 11);

    TransportMemoryRegion region{};
    region.addr = 0x200000;
    region.size = 0x4000;
    region.flags = REG_MR_FLAG_HBM;
    ASSERT_EQ(manager.RegisterMemoryRegion(region), ACLSHMEM_SUCCESS);

    Exchange exchange;
    exchange.max_count = 2;
    exchange.counts = {0, 1, 1};
    exchange.descs.resize(6);
    AddRemoteDescriptor(exchange, 1, 0, 20);
    AddRemoteDescriptor(exchange, 2, 0, 21);

    std::vector<uint32_t> slots;
    std::vector<uint32_t> dst_pes;
    std::vector<uint32_t> qp_indices;
    ASSERT_EQ(BuildDirect(manager, exchange, slots, dst_pes, qp_indices), ACLSHMEM_SUCCESS);

    EXPECT_EQ(legacy_channel_create_calls_, 2U);
    EXPECT_EQ(config_create_calls_, 0U);
    EXPECT_EQ(channel_create_with_config_endpoints_.size(), 0U);
}

TEST_F(UdmaEndpointExchangeTest, SkipsPeersWithoutUdmaRoutes)
{
    UdmaTransportManager manager;
    ConfigureManager(manager, 0, 3, 2);

    AddRoute(manager, 1, 10, 20, 0);
    AddRoute(manager, 1, 11, 21, 1);
    // 本地 AddEndpoint 带 qp_slot 兼容参数（peer 位未用），等价于 upstream 的三参形式。
    AddEndpoint(manager, 10, 0, 10);
    AddEndpoint(manager, 11, 0, 11);

    TransportMemoryRegion region{};
    region.addr = 0x200000;
    region.size = 0x4000;
    region.flags = REG_MR_FLAG_HBM;
    ASSERT_EQ(manager.RegisterMemoryRegion(region), ACLSHMEM_SUCCESS);
    ASSERT_EQ(mem_reg_endpoints_.size(), 2U);

    Exchange exchange;
    exchange.max_count = 2;
    exchange.counts = {0, 2, 0};
    exchange.descs.resize(6);
    AddRemoteDescriptor(exchange, 1, 0, 20);
    AddRemoteDescriptor(exchange, 1, 1, 21);

    std::vector<uint32_t> slots;
    std::vector<uint32_t> dst_pes;
    std::vector<uint32_t> qp_indices;
    ASSERT_EQ(BuildDirect(manager, exchange, slots, dst_pes, qp_indices), ACLSHMEM_SUCCESS);

    EXPECT_EQ(channel_endpoints_, (std::vector<EndpointHandle>{Handle(10), Handle(11)}));
    EXPECT_EQ(slots, (std::vector<uint32_t>{1, 1}));
    EXPECT_EQ(dst_pes, (std::vector<uint32_t>{1, 1}));
    EXPECT_EQ(qp_indices, (std::vector<uint32_t>{0, 1}));
}

// The split/duplicate defenses only exist on the direct multi-QP path (the checks are compiled
// out of relay builds); the jetty-key dedup itself is relay-agnostic and covered by the first
// two sections below, so the whole test stays direct-only for a single consistent expectation.
#if !defined(ACLSHMEM_RELAY_SUPPORT)
TEST_F(UdmaEndpointExchangeTest, ResolvesOneQueueStatePerDistinctJetty)
{
    UdmaTransportManager manager;
    ConfigureSharedJetty(manager, 0, 3, 2, true);
    InstallAclAllocApis();

    JettyStateMaps jetty_maps;
    size_t state_a = SIZE_MAX;
    size_t state_b = SIZE_MAX;
    // Same jetty key from two slots of one QP (pe 1 and pe 2 both resolve to jetty (5, 0x1000,
    // 0x2000)): legal sharing, both must land on the same state buffer.
    const SqContext shared_jetty = MakeSqContext(5, 0x1000, 0x2000);
    ASSERT_EQ(ResolveQueueStateBindingForTest(manager, shared_jetty, 1, 0, 1, state_a, jetty_maps), ACLSHMEM_SUCCESS);
    ASSERT_EQ(ResolveQueueStateBindingForTest(manager, shared_jetty, 2, 0, 2, state_b, jetty_maps), ACLSHMEM_SUCCESS);
    EXPECT_EQ(state_a, state_b);
    EXPECT_EQ(QueueStateCount(manager), 1U);

    // A distinct jetty key allocates a second state buffer and gets a different index.
    size_t state_c = SIZE_MAX;
    const SqContext other_jetty = MakeSqContext(6, 0x1800, 0x2800);
    ASSERT_EQ(ResolveQueueStateBindingForTest(manager, other_jetty, 1, 1, 1, state_c, jetty_maps), ACLSHMEM_SUCCESS);
    EXPECT_NE(state_c, state_a);
    EXPECT_EQ(QueueStateCount(manager), 2U);

    // Duplicate (dst_pe, qp_idx) is a fill-twice defect, not sharing: the binding fails and the
    // already-allocated state buffers are released.
    size_t state_dup = SIZE_MAX;
    EXPECT_EQ(
        ResolveQueueStateBindingForTest(manager, shared_jetty, 1, 0, 1, state_dup, jetty_maps), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(QueueStateCount(manager), 0U);
}
#endif

#if !defined(ACLSHMEM_RELAY_SUPPORT)
TEST_F(UdmaEndpointExchangeTest, RejectsJettyMergedAcrossQps)
{
    // The per-QP endpoint split relies on hcomm keeping same-peer QPs on separate jetties. If it
    // merges them anyway, two different QPs would race on one state buffer: the bind must fail.
    UdmaTransportManager manager;
    ConfigureSharedJetty(manager, 0, 3, 2, true);
    InstallAclAllocApis();

    JettyStateMaps jetty_maps;
    const SqContext merged_jetty = MakeSqContext(9, 0x3000, 0x4000);
    size_t state_a = SIZE_MAX;
    size_t state_b = SIZE_MAX;
    ASSERT_EQ(ResolveQueueStateBindingForTest(manager, merged_jetty, 1, 0, 1, state_a, jetty_maps), ACLSHMEM_SUCCESS);
    EXPECT_EQ(
        ResolveQueueStateBindingForTest(manager, merged_jetty, 1, 1, 1, state_b, jetty_maps), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(QueueStateCount(manager), 0U);
}
#endif

TEST_F(UdmaEndpointExchangeTest, BindsWqAndCqToTheSameQueueState)
{
    UdmaTransportManager manager;
    InstallAclAllocApis();

    JettyStateMaps jetty_maps;
    const SqContext sq_context = MakeSqContext(3, 0x5000, 0x6000);
    size_t state_idx = SIZE_MAX;
    ASSERT_EQ(ResolveQueueStateBindingForTest(manager, sq_context, 1, 0, 1, state_idx, jetty_maps), ACLSHMEM_SUCCESS);

    aclshmemi_udma_wq_ctx_t wq{};
    aclshmemi_udma_cq_ctx_t cq{};
    ASSERT_EQ(BindQueueStateAddrForTest(manager, state_idx, 1, 0, wq, cq), ACLSHMEM_SUCCESS);
    EXPECT_NE(wq.state_addr, 0U);
    EXPECT_EQ(wq.state_addr, cq.state_addr);

    // A state slot that never got a buffer (null entry) must fail instead of binding 0.
    const size_t null_state_idx = AppendNullQueueState(manager);
    aclshmemi_udma_wq_ctx_t bad_wq{};
    aclshmemi_udma_cq_ctx_t bad_cq{};
    EXPECT_EQ(BindQueueStateAddrForTest(manager, null_state_idx, 1, 0, bad_wq, bad_cq), ACLSHMEM_INNER_ERROR);
    EXPECT_EQ(QueueStateCount(manager), 0U);
}

TEST_F(UdmaEndpointExchangeTest, ChannelConfigWrappersReportSymbolUnavailable)
{
    // Soft-loaded symbols stay null on an old libhcomm.so; the wrappers must report that instead
    // of crashing, and HasChannelConfigApis must be false until all four resolve.
    DlHcommApi::gHcommChannelConfigCreate = RecordConfigCreate;
    EXPECT_FALSE(DlHcommApi::HasChannelConfigApis());

    HcommChannelConfig config = nullptr;
    EXPECT_EQ(DlHcommApi::HcommChannelConfigDestroy(config), HCOMM_RESULT_SYMBOL_UNAVAILABLE);
    EXPECT_EQ(
        DlHcommApi::HcommChannelConfigSetInt(config, HCOMM_CHANNEL_CONFIG_TYPE_IS_SHARED_QUEUE, 1U),
        HCOMM_RESULT_SYMBOL_UNAVAILABLE);
    EXPECT_EQ(
        DlHcommApi::HcommChannelCreateWithConfig(nullptr, COMM_ENGINE_AIV, nullptr, 0, nullptr, nullptr),
        HCOMM_RESULT_SYMBOL_UNAVAILABLE);

    InstallChannelConfigApis();
    EXPECT_TRUE(DlHcommApi::HasChannelConfigApis());
    EXPECT_EQ(DlHcommApi::HcommChannelConfigCreate(&config), 0);
    EXPECT_NE(config, nullptr);
    EXPECT_EQ(DlHcommApi::HcommChannelConfigSetInt(config, HCOMM_CHANNEL_CONFIG_TYPE_IS_SHARED_QUEUE, 1U), 0);
}

} // namespace device
} // namespace transport
} // namespace shm
