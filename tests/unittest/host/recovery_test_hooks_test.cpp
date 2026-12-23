/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "unittest/recovery_test_hooks.h"

#include <memory>
#include <new>
#include <utility>

#include "host/shmem_host_def.h"
#include "init/backends/shmemi_init_backend.h"
#include "mem_entity_default.h"
#include "recovery/mte_resume.h"
#include "transport_manager.h"

namespace shm {
namespace test {

namespace {
thread_local bool reconnect_hooks_enabled = false;
}

RecoveryTestHooks& recovery_test_hooks()
{
    thread_local RecoveryTestHooks hooks;
    return hooks;
}

void reset_recovery_test_hooks() { recovery_test_hooks() = RecoveryTestHooks{}; }

ScopedReconnectTestHooks::ScopedReconnectTestHooks()
{
    reset_recovery_test_hooks();
    reconnect_hooks_enabled = true;
}

ScopedReconnectTestHooks::~ScopedReconnectTestHooks()
{
    reconnect_hooks_enabled = false;
    reset_recovery_test_hooks();
}

namespace {

class TestTransportManagerProxy final : public transport::TransportManager {
public:
    explicit TestTransportManagerProxy(transport::TransManagerPtr inner) : inner_(std::move(inner)) {}

    Result OpenDevice(const transport::TransportOptions& options) override
    {
        if (reconnect_hooks_enabled) {
            recovery_test_hooks().open_device_called = true;
        }
        return inner_->OpenDevice(options);
    }

    Result CloseDevice() override
    {
        if (!reconnect_hooks_enabled) {
            return inner_->CloseDevice();
        }
        auto& hooks = recovery_test_hooks();
        ++hooks.close_calls;
        if (hooks.fail_close_device) {
            hooks.fail_close_device = false;
            hooks.failure_injected = true;
            return hooks.close_device_status;
        }
        return inner_->CloseDevice();
    }

    Result ConnectWithOptions(const transport::HybmTransPrepareOptions& options) override
    {
        const Result ret = inner_->ConnectWithOptions(options);
        if (!reconnect_hooks_enabled) {
            return ret;
        }
        auto& hooks = recovery_test_hooks();
        if (hooks.fail_connect) {
            hooks.fail_connect = false;
            hooks.failure_injected = true;
            return hooks.connect_status;
        }
        if (ret == ACLSHMEM_SUCCESS && inner_->GetDeviceInfo().rdmaInfoAddress != 0) {
            ++hooks.rdma_connects;
        }
        return ret;
    }

    Result RegisterMemoryRegion(const transport::TransportMemoryRegion& mr) override
    {
        if (!reconnect_hooks_enabled) {
            return inner_->RegisterMemoryRegion(mr);
        }
        auto& hooks = recovery_test_hooks();
        ++hooks.register_calls;
        if (hooks.fail_register_mr) {
            hooks.fail_register_mr = false;
            hooks.failure_injected = true;
            return hooks.register_mr_status;
        }
        return inner_->RegisterMemoryRegion(mr);
    }

    Result UnregisterMemoryRegion(uint64_t addr) override { return inner_->UnregisterMemoryRegion(addr); }

    Result QueryMemoryKey(uint64_t addr, transport::TransportMemoryKey& key) override
    {
        return inner_->QueryMemoryKey(addr, key);
    }

    Result ParseMemoryKey(const transport::TransportMemoryKey& key, uint64_t& addr, uint64_t& size) override
    {
        return inner_->ParseMemoryKey(key, addr, size);
    }

    Result Prepare(const transport::HybmTransPrepareOptions& options) override { return inner_->Prepare(options); }

    Result Connect() override { return inner_->Connect(); }

    Result AsyncConnect() override { return inner_->AsyncConnect(); }

    Result WaitForConnected(int64_t timeoutNs) override { return inner_->WaitForConnected(timeoutNs); }

    Result UpdateRankOptions(const transport::HybmTransPrepareOptions& options) override
    {
        return inner_->UpdateRankOptions(options);
    }

    const std::string& GetNic() const override { return inner_->GetNic(); }

    const void* GetQpInfo() const override { return inner_->GetQpInfo(); }

    transport::TransportDeviceInfo GetDeviceInfo() const override { return inner_->GetDeviceInfo(); }

    Result GetQpNetLayer(data_op_engine_type_t engine, uint32_t peer, uint32_t qpIdx, uint32_t& netLayer) const override
    {
        return inner_->GetQpNetLayer(engine, peer, qpIdx, netLayer);
    }

private:
    transport::TransManagerPtr inner_;
};

} // namespace
} // namespace test
} // namespace shm

extern "C" {

shm::transport::TransManagerPtr real_create_for_data_op_type(uint32_t dataOpType) asm(
    "__real__ZN3shm9transport16TransportManager19CreateForDataOpTypeEj");
shm::transport::TransManagerPtr wrap_create_for_data_op_type(uint32_t dataOpType) asm(
    "__wrap__ZN3shm9transport16TransportManager19CreateForDataOpTypeEj");
int real_update_device_state() asm("__real__Z19update_device_statev");
int wrap_update_device_state() asm("__wrap__Z19update_device_statev");
int real_validate_mte(
    uint64_t id, const aclshmem_device_host_state_t& state, const aclshmem_host_state_t& host,
    const entity_member* entity) asm("__real__ZN3shm8recovery23validate_mte_for_resumeEmRK28aclshmem_device_host_state_"
                                     "tRK21aclshmem_host_state_tPK13entity_member");
int wrap_validate_mte(
    uint64_t id, const aclshmem_device_host_state_t& state, const aclshmem_host_state_t& host,
    const entity_member* entity) asm("__wrap__ZN3shm8recovery23validate_mte_for_resumeEmRK28aclshmem_device_host_state_"
                                     "tRK21aclshmem_host_state_tPK13entity_member");
int real_release_aclshmem_entity(aclshmemi_init_backend* self, uint64_t instanceId) asm(
    "__real__ZN22aclshmemi_init_backend23release_aclshmem_entityEm");
int wrap_release_aclshmem_entity(aclshmemi_init_backend* self, uint64_t instanceId) asm(
    "__wrap__ZN22aclshmemi_init_backend23release_aclshmem_entityEm");

shm::transport::TransManagerPtr wrap_create_for_data_op_type(uint32_t dataOpType)
{
    if (!shm::test::reconnect_hooks_enabled) {
        return real_create_for_data_op_type(dataOpType);
    }
    auto& hooks = shm::test::recovery_test_hooks();
    if (hooks.throw_on_create) {
        hooks.throw_on_create = false;
        hooks.failure_injected = true;
        throw std::bad_alloc{};
    }
    auto inner = real_create_for_data_op_type(dataOpType);
    if (!inner) {
        return nullptr;
    }
    return std::make_shared<shm::test::TestTransportManagerProxy>(std::move(inner));
}

int wrap_update_device_state()
{
    if (!shm::test::reconnect_hooks_enabled) {
        return real_update_device_state();
    }
    auto& hooks = shm::test::recovery_test_hooks();
    ++hooks.publish_calls;
    if (hooks.fail_publish) {
        hooks.fail_publish = false;
        hooks.failure_injected = true;
        return hooks.publish_status;
    }
    return real_update_device_state();
}

int wrap_validate_mte(
    uint64_t id, const aclshmem_device_host_state_t& state, const aclshmem_host_state_t& host,
    const entity_member* entity)
{
    auto& hooks = shm::test::recovery_test_hooks();
    if (shm::test::reconnect_hooks_enabled && hooks.fail_precheck) {
        hooks.fail_precheck = false;
        hooks.failure_injected = true;
        return ACLSHMEM_INNER_ERROR;
    }
    return real_validate_mte(id, state, host, entity);
}

int wrap_release_aclshmem_entity(aclshmemi_init_backend* self, uint64_t instanceId)
{
    auto& hooks = shm::test::recovery_test_hooks();
    if (hooks.fail_backend_release) {
        hooks.fail_backend_release = false;
        return ACLSHMEM_INNER_ERROR;
    }
    return real_release_aclshmem_entity(self, instanceId);
}

} // extern "C"
