/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <random>
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include "acl/acl_rt.h"
#include "shmemi_init_backend.h"
#include "init/shmemi_init_attr_snapshot.h"
#include "../../../host_device/shmemi_common_types.h"
#include "transport_def.h"
#include "transport_manager.h"
#include "shmemi_host_common.h"
#include "host/shmem_host_def.h"
#include "host/mem/shmem_host_heap.h"
#include "utils/shmemi_logger.h"
#include "store_factory.h"
#include "mem_entity_entry.h"
#include "sotre_net.h"
#include "store_net_common.h"
#include "mem_entity_def.h"

namespace {
aclshmemi_device_runtime_config_t& device_runtime_config(const entity_member& elem)
{
    auto* base = reinterpret_cast<uint8_t*>(elem.entity_device_state);
    return *reinterpret_cast<aclshmemi_device_runtime_config_t*>(base + sizeof(aclshmem_device_host_state_t));
}

static_assert(
    sizeof(aclshmem_device_host_state_t) % alignof(aclshmemi_device_runtime_config_t) == 0,
    "The private device configuration must follow an aligned public state");
static_assert(
    sizeof(aclshmem_device_host_state_t) + sizeof(aclshmemi_device_runtime_config_t) <=
        shm::HYBM_DEVICE_USER_CONTEXT_PRE_SIZE,
    "The instance extra context must fit in its metadata slot");

int setup_trusted_pids(entity_member* entity, int32_t npes, aclshmemi_bootstrap_handle_t* handle)
{
    if (entity == nullptr || npes <= 0 || handle == nullptr || handle->allgather == nullptr) {
        return ACLSHMEM_INVALID_PARAM;
    }

    int32_t local_bare_pid = 0;
    auto status = aclrtDeviceGetBareTgid(&local_bare_pid);
    if (status != ACL_SUCCESS) {
        SHM_LOG_ERROR("aclrtDeviceGetBareTgid failed: " << status);
        return ACLSHMEM_DL_FUNC_FAILED;
    }
    try {
        entity->trusted_pids.resize(static_cast<size_t>(npes));
    } catch (const std::bad_alloc&) {
        return ACLSHMEM_MALLOC_FAILED;
    }

    status = handle->allgather(
        &local_bare_pid, entity->trusted_pids.data(), static_cast<int>(sizeof(local_bare_pid)), handle);
    if (status != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("bootstrap allgather bare PID failed: " << status);
        return ACLSHMEM_BOOTSTRAP_ERROR;
    }
    return ACLSHMEM_SUCCESS;
}
} // namespace

aclshmemi_init_backend::aclshmemi_init_backend()
{
    auto status = aclrtGetDevice(&device_id);
    if (status != 0) {
        SHM_LOG_ERROR("Get Device_id error");
    }

    mstx_reg_ptr_ = shm::create_mstx_mem_register_instance();
    if (mstx_reg_ptr_ == nullptr) {
        SHM_LOG_ERROR("create mstx_reg_ptr_ returned nullptr!");
    }
}

aclshmemi_init_backend::~aclshmemi_init_backend()
{
    if (mstx_reg_ptr_ != nullptr) {
        delete mstx_reg_ptr_;
        mstx_reg_ptr_ = nullptr;
    }
}

int aclshmemi_init_backend::bind_aclshmem_entity(
    aclshmemx_init_attr_t* attr, aclshmem_device_host_state_t* state, aclshmemi_bootstrap_handle_t* handle,
    std::unique_ptr<shm::UserBufferHeapInput> user_buffer_heap_input,
    const shm::transport::UdmaQpConfig& udma_qp_config,
    const shm::transport::TransportOptions::RdmaQpConfig& rdma_qp_config, uint32_t sdma_qp_num,
    uint32_t sync_timeout_us)
try {
    std::lock_guard<std::mutex> lock(entity_map_mutex_);
    // fetch entity resources
    int instance_id = attr->instance_id;
    auto owner = std::make_unique<entity_member>();
    auto* elem = owner.get();
    ACLSHMEM_CHECK_RET(shm::SnapshotInitAttr(*attr, elem->entity_attr_storage));
    // Sparse inputs have already been copied into the effective transport configurations.
    elem->entity_attr_storage.runtime_config.udma_qp_config = nullptr;
    elem->entity_attr_storage.runtime_config.rdma_qp_config = nullptr;
    elem->enabled_engine_mask = static_cast<uint32_t>(attr->option_attr.data_op_engine_type);
    elem->entity_host_state = state;
    std::unique_ptr<aclshmem_device_host_state_t, decltype(&std::free)> device_state(
        static_cast<aclshmem_device_host_state_t*>(
            std::calloc(1, sizeof(aclshmem_device_host_state_t) + sizeof(aclshmemi_device_runtime_config_t))),
        &std::free);
    if (device_state == nullptr) {
        SHM_LOG_ERROR("Failed to allocate memory for entity_device_state.");
        return ACLSHMEM_INNER_ERROR;
    }
    elem->entity_device_state = device_state.get();
    device_runtime_config(*elem).sync_timeout_us = sync_timeout_us;
    elem->entity_boot_handle = handle;
    elem->user_buffer_heap_input = std::move(user_buffer_heap_input);
    elem->udma_qp_config = udma_qp_config;
    elem->rdma_qp_config = rdma_qp_config;
    elem->sdma_qp_num = sdma_qp_num;
    if (elem->user_buffer_heap_input != nullptr) {
        const auto ret = setup_trusted_pids(elem, attr->n_pes, handle);
        if (ret != ACLSHMEM_SUCCESS) {
            return ret;
        }
    }

    entity_map_[instance_id] = elem;
    device_state.release();
    owner.release();

    return ACLSHMEM_SUCCESS;
}

catch (const std::bad_alloc&) {
    return ACLSHMEM_MALLOC_FAILED;
}

void* aclshmemi_init_backend::get_buffer_ptr(const void* local_ptr)
{
    if (local_ptr == nullptr || g_instance_ctx == nullptr) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(entity_map_mutex_);
    auto entity_it = entity_map_.find(g_instance_ctx->id);
    if (entity_it == entity_map_.end() || entity_it->second == nullptr) {
        return nullptr;
    }

    const entity_member* entity = entity_it->second;
    if (entity->user_buffer_heap_input == nullptr || entity->entity_host_state == nullptr ||
        entity->entity_host_state->heap_base == nullptr || !entity->entity_host_state->is_aclshmem_initialized) {
        return nullptr;
    }

    const uintptr_t query = reinterpret_cast<uintptr_t>(local_ptr);
    for (const auto& entry : entity->user_buffer_heap_input->entries) {
        const uintptr_t source_base = reinterpret_cast<uintptr_t>(entry.source_base);
        const uintptr_t source_end = source_base + static_cast<uintptr_t>(entry.size);
        if (query < source_base || query >= source_end) {
            continue;
        }
        const uintptr_t inner_offset = query - source_base;
        return static_cast<uint8_t*>(entity->entity_host_state->heap_base) + entry.segment_offset + inner_offset;
    }
    return nullptr;
}

int aclshmemi_init_backend::get_qp_num(uint64_t instance_id, data_op_engine_type_t engine, uint32_t* out)
{
    if (out == nullptr) {
        return ACLSHMEM_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(entity_map_mutex_);
    const auto it = entity_map_.find(instance_id);
    if (it == entity_map_.end() || it->second == nullptr || it->second->entity_host_state == nullptr ||
        !it->second->entity_host_state->is_aclshmem_initialized) {
        return ACLSHMEM_NOT_INITED;
    }
    const auto* entity = it->second;
    if ((entity->enabled_engine_mask & engine) == 0) {
        return ACLSHMEM_NOT_SUPPORTED;
    }
    switch (engine) {
        case ACLSHMEM_DATA_OP_SDMA:
            *out = entity->sdma_qp_num;
            break;
        case ACLSHMEM_DATA_OP_UDMA:
            *out = entity->udma_qp_config.qpNum;
            break;
        case ACLSHMEM_DATA_OP_ROCE:
            *out = entity->rdma_qp_config.qpNum;
            break;
        default:
            return ACLSHMEM_NOT_SUPPORTED;
    }
    return ACLSHMEM_SUCCESS;
}

int aclshmemi_init_backend::get_qp_net_layer(
    uint64_t instance_id, data_op_engine_type_t engine, uint32_t peer, uint32_t qp_idx, uint32_t& net_layer)
{
    std::lock_guard<std::mutex> lock(entity_map_mutex_);
    const auto it = entity_map_.find(instance_id);
    if (it == entity_map_.end() || it->second == nullptr || it->second->hbm_entity == nullptr) {
        return ACLSHMEM_NOT_INITED;
    }
    return hybm_get_qp_net_layer(it->second->hbm_entity, engine, peer, qp_idx, net_layer);
}

void aclshmemi_init_backend::update_rdma_quiet_state(
    const entity_member& elem, const shm::transport::TransportDeviceInfo& info)
{
    auto& quiet = device_runtime_config(elem).quiet;
    quiet.rdma_active_qp_offsets = info.rdmaActiveQpOffsetsAddress;
    quiet.rdma_active_qp_indices = info.rdmaActiveQpIndicesAddress;
}

const entity_member* aclshmemi_init_backend::get_entity_member(uint64_t instance_id)
{
    std::lock_guard<std::mutex> lock(entity_map_mutex_);
    const auto it = entity_map_.find(instance_id);
    if (it == entity_map_.end()) {
        return nullptr;
    }
    return it->second;
}

int aclshmemi_init_backend::release_aclshmem_entity(uint64_t instance_id)
{
    std::lock_guard<std::mutex> lock(entity_map_mutex_);
    // fetch entity_member
    auto it = entity_map_.find(instance_id);
    if (it == entity_map_.end() || it->second == nullptr) {
        SHM_LOG_ERROR("Inner backend find instance context failed !");
        return ACLSHMEM_INNER_ERROR;
    }
    entity_member* elem = it->second;
    if (elem->hbm_entity != nullptr || elem->dram_entity != nullptr) {
        SHM_LOG_ERROR("Cannot release backend state while heap entities still exist.");
        return ACLSHMEM_INNER_ERROR;
    }

    if (elem->entity_host_state != nullptr) {
        elem->entity_host_state->is_aclshmem_created = false;
    }

    if (elem->entity_device_state != nullptr) {
        std::free(elem->entity_device_state);
        elem->entity_device_state = nullptr;
    }

    entity_map_.erase(it);
    delete elem;

    return ACLSHMEM_SUCCESS;
}

int aclshmemi_init_backend::init_device_state(bool dynamic_meta)
{
    // fetch entity_member
    entity_member* elem = nullptr;
    {
        std::lock_guard<std::mutex> lock(entity_map_mutex_);
        auto it = entity_map_.find(g_instance_ctx->id);
        if (it == entity_map_.end() || it->second == nullptr) {
            SHM_LOG_ERROR("Inner backend find instance context failed !");
            return ACLSHMEM_INNER_ERROR;
        }
        elem = it->second;
    }

    const bool first = hybm_init_count == 0;
    const int local_status = first ? hybm_init_with_meta_mode(device_id, 0, dynamic_meta) : ACLSHMEM_SUCCESS;
    const int ret = aclshmemi_collective_status_gate(local_status, elem->entity_attr->n_pes, elem->entity_boot_handle);
    if (ret != ACLSHMEM_SUCCESS) {
        if (first && local_status == ACLSHMEM_SUCCESS) {
            hybm_uninit();
        }
        return ret;
    }

    if (first) {
        mstx_reg_ptr_->add_mem_regions((void*)hybm_get_meta_base(), shm::HYBM_DEVICE_INFO_SIZE, MSTX_GROUP_FOR_STATE);
        mstx_reg_ptr_->mstx_mem_regions_register(MSTX_GROUP_FOR_STATE);
    }
    hybm_init_count++;

    SHM_LOG_INFO("init_device_state success. world_size: " << elem->entity_attr->n_pes);
    return ACLSHMEM_SUCCESS;
}

int aclshmemi_init_backend::create_entity(aclshmem_mem_type_t mem_type)
try {
    uint64_t instance_id = g_instance_ctx->id;
    // fetch entity_member
    entity_member* elem = nullptr;
    {
        std::lock_guard<std::mutex> lock(entity_map_mutex_);
        auto it = entity_map_.find(instance_id);
        if (it == entity_map_.end() || it->second == nullptr) {
            SHM_LOG_ERROR("Inner backend find instance context failed !");
            return ACLSHMEM_INNER_ERROR;
        }
        elem = it->second;
    }

    auto attributes = elem->entity_attr;
    auto host_state = elem->entity_host_state;
    if (attributes == nullptr || host_state == nullptr) {
        SHM_LOG_ERROR("One of entity_member's required fields is null: "
                      "attributes, host_state. Please Check!");
        return ACLSHMEM_INNER_ERROR;
    }

    // 创建entity
    hybm_options options{};
    options.bmType = hybm_type::HYBM_TYPE_AI_CORE_INITIATE;
    options.bmDataOpType = static_cast<hybm_data_op_type>(HYBM_DOP_TYPE_MTE);
    if (attributes->option_attr.data_op_engine_type & ACLSHMEM_DATA_OP_ROCE) {
        auto temp = static_cast<uint32_t>(options.bmDataOpType) | HYBM_DOP_TYPE_DEVICE_RDMA;
        options.bmDataOpType = static_cast<hybm_data_op_type>(temp);
    }
    if (attributes->option_attr.data_op_engine_type & ACLSHMEM_DATA_OP_SDMA) {
        auto temp = static_cast<uint32_t>(options.bmDataOpType) | HYBM_DOP_TYPE_DEVICE_SDMA;
        options.bmDataOpType = static_cast<hybm_data_op_type>(temp);
    }
    if (attributes->option_attr.data_op_engine_type & ACLSHMEM_DATA_OP_UDMA) {
        auto temp = static_cast<uint32_t>(options.bmDataOpType) | HYBM_DOP_TYPE_DEVICE_UDMA;
        options.bmDataOpType = static_cast<hybm_data_op_type>(temp);
    }
    options.bmScope = HYBM_SCOPE_CROSS_NODE;
    options.rankCount = attributes->n_pes;
    options.rankId = attributes->my_pe;
    shm::transport::TransportOptions transport_options;
    transport_options.rankId = attributes->my_pe;
    transport_options.rankCount = attributes->n_pes;
    transport_options.protocol = options.bmDataOpType;
    transport_options.role = hybm_role_type::HYBM_ROLE_PEER;
    transport_options.udmaQpConfig = elem->udma_qp_config;
    transport_options.rdmaQpConfig = elem->rdma_qp_config;
    transport_options.sdmaQpNum = elem->sdma_qp_num;
    if (mem_type == HOST_SIDE) {
        options.memType = hybm_mem_type::HYBM_MEM_TYPE_HOST;
        options.deviceVASpace = 0;
        options.hostVASpace = host_state->heap_size;
    } else {
        options.memType = hybm_mem_type::HYBM_MEM_TYPE_DEVICE;
        options.deviceVASpace = host_state->heap_size;
        options.hostVASpace = 0;
    }
    options.preferredGVA = 0;
    options.role = hybm_role_type::HYBM_ROLE_PEER;
    options.userBufferHeapInput = mem_type == DEVICE_SIDE ? elem->user_buffer_heap_input.get() : nullptr;
    if (mem_type == DEVICE_SIDE && !elem->trusted_pids.empty()) {
        options.trustedPids = elem->trusted_pids.data();
        options.trustedPidCount = static_cast<uint32_t>(elem->trusted_pids.size());
    }
    std::string defaultNic = "10002";
    std::copy_n(defaultNic.c_str(), defaultNic.size() + 1, options.nic);
    transport_options.nic = defaultNic;
    const bool host_heap = mem_type == HOST_SIDE;
    const auto entity_id = (instance_id << 1) + (host_heap ? 1 : 0);
    auto& entity = host_heap ? elem->dram_entity : elem->hbm_entity;
    ACLSHMEM_CHECK_RET(
        hybm_create_entity_with_transport_options(entity_id, &options, &transport_options, 0, entity),
        "Failed to initialize heap entity", ACLSHMEM_SMEM_ERROR);
    return ACLSHMEM_SUCCESS;
}

catch (const std::bad_alloc&) {
    return ACLSHMEM_MALLOC_FAILED;
}

int aclshmemi_init_backend::update_device_state(void* host_ptr, size_t size)
{
    // fetch entity_member
    entity_member* elem = nullptr;
    {
        std::lock_guard<std::mutex> lock(entity_map_mutex_);
        auto it = entity_map_.find(g_instance_ctx->id);
        if (it == entity_map_.end() || it->second == nullptr) {
            SHM_LOG_ERROR("Inner backend find instance context failed !");
            return ACLSHMEM_INNER_ERROR;
        }
        elem = it->second;
    }

    auto hbm_entity = elem->hbm_entity;
    auto host_state = elem->entity_host_state;
    auto device_state = elem->entity_device_state;
    if (hbm_entity == nullptr || host_state == nullptr || device_state == nullptr) {
        SHM_LOG_ERROR("One of entity_member's required fields is null: "
                      "hbm_entity, host_state, device_state. Please Check!");
        return ACLSHMEM_INNER_ERROR;
    }

    int32_t ptr_size = host_state->npes * sizeof(void*);

    ACLSHMEM_CHECK_RET(aclrtMemcpy(
        device_state->p2p_device_heap_base, ptr_size, host_state->p2p_device_heap_base, ptr_size,
        ACL_MEMCPY_HOST_TO_DEVICE));
    ACLSHMEM_CHECK_RET(aclrtMemcpy(
        device_state->rdma_device_heap_base, ptr_size, host_state->rdma_device_heap_base, ptr_size,
        ACL_MEMCPY_HOST_TO_DEVICE));
    ACLSHMEM_CHECK_RET(aclrtMemcpy(
        device_state->sdma_device_heap_base, ptr_size, host_state->sdma_device_heap_base, ptr_size,
        ACL_MEMCPY_HOST_TO_DEVICE));
    if (host_state->host_heap_base != nullptr) {
        ACLSHMEM_CHECK_RET(aclrtMemcpy(
            device_state->p2p_host_heap_base, ptr_size, host_state->p2p_host_heap_base, ptr_size,
            ACL_MEMCPY_HOST_TO_DEVICE));
        ACLSHMEM_CHECK_RET(aclrtMemcpy(
            device_state->rdma_host_heap_base, ptr_size, host_state->rdma_host_heap_base, ptr_size,
            ACL_MEMCPY_HOST_TO_DEVICE));
        ACLSHMEM_CHECK_RET(aclrtMemcpy(
            device_state->sdma_host_heap_base, ptr_size, host_state->sdma_host_heap_base, ptr_size,
            ACL_MEMCPY_HOST_TO_DEVICE));
    }
    auto backup_p2p = device_state->p2p_device_heap_base;
    auto backup_rdma = device_state->rdma_device_heap_base;
    auto backup_sdma = device_state->sdma_device_heap_base;
    auto backup_host_p2p = device_state->p2p_host_heap_base;
    auto backup_host_rdma = device_state->rdma_host_heap_base;
    auto backup_host_sdma = device_state->sdma_host_heap_base;
    std::memcpy(device_state, host_ptr, size);
    device_state->p2p_device_heap_base = backup_p2p;
    device_state->rdma_device_heap_base = backup_rdma;
    device_state->sdma_device_heap_base = backup_sdma;
    device_state->p2p_host_heap_base = backup_host_p2p;
    device_state->rdma_host_heap_base = backup_host_rdma;
    device_state->sdma_host_heap_base = backup_host_sdma;

    auto ret = hybm_set_extra_context(hbm_entity, device_state, size + sizeof(aclshmemi_device_runtime_config_t));
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("hybm_set_extra_context failed, ret: " << ret);
        return ret;
    }
    return ACLSHMEM_SUCCESS;
}

int aclshmemi_init_backend::finalize_device_state(bool* ref_released)
{
    if (ref_released != nullptr) {
        *ref_released = false;
    }
    // fetch entity_member
    entity_member* elem = nullptr;
    {
        std::lock_guard<std::mutex> lock(entity_map_mutex_);
        auto it = entity_map_.find(g_instance_ctx->id);
        if (it == entity_map_.end() || it->second == nullptr) {
            SHM_LOG_ERROR("Inner backend find instance context failed !");
            return ACLSHMEM_INNER_ERROR;
        }
        elem = it->second;
    }

    if (hybm_init_count == 0) {
        if (ref_released != nullptr) {
            *ref_released = true;
        }
        SHM_LOG_INFO("shm hybm backend not initialized yet, skip finalize device state.");
        return ACLSHMEM_SUCCESS;
    }

    hybm_init_count--;
    if (ref_released != nullptr) {
        *ref_released = true;
    }
    if (hybm_init_count == 0) {
        // A failed retirement remains owned by the entity layer's pending
        // arena, independently of this backend and its instance count.
        return hybm_uninit_with_status();
    }

    SHM_LOG_INFO("shmemi uninit finished");
    return ACLSHMEM_SUCCESS;
}

entity_member* aclshmemi_init_backend::current_entity()
{
    if (g_instance_ctx == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(entity_map_mutex_);
    auto it = entity_map_.find(g_instance_ctx->id);
    return it == entity_map_.end() ? nullptr : it->second;
}

bool aclshmemi_init_backend::uses_pcie_host_heap()
{
    auto* elem = current_entity();
    return elem != nullptr && elem->host_heap_backend == host_heap_backend_t::pcie;
}

bool aclshmemi_init_backend::supports_host_heap(bool report_unavailable)
{
    uint32_t access = ACLSHMEM_MEM_ACCESS_NONE;
    const auto ret = get_host_heap_access(access);
    if (ret != ACLSHMEM_SUCCESS) {
        if (report_unavailable && g_instance_ctx != nullptr) {
            SHM_LOG_ERROR("HOST_SIDE access query failed for instance " << g_instance_ctx->id << ", ret: " << ret);
        }
        return false;
    }
    if (report_unavailable && access == ACLSHMEM_MEM_ACCESS_NONE) {
        if constexpr (!HAS_HOST_HEAP_BACKEND) {
            SHM_LOG_ERROR(
                "HOST_SIDE allocation is unavailable. The SHMEM library includes neither Fabric VMM nor PCIe host "
                "memory "
                "support. Refer to the SHMEM documentation to check the environment requirements for your platform.");
        } else {
            SHM_LOG_ERROR(
                "HOST_SIDE is unavailable for this instance. Check the HOST_SIDE initialization logs on all PEs and "
                "verify the platform and environment requirements in the SHMEM documentation.");
        }
    }
    return access != ACLSHMEM_MEM_ACCESS_NONE;
}

int aclshmemi_init_backend::get_host_heap_access(uint32_t& access)
{
    access = ACLSHMEM_MEM_ACCESS_NONE;
    auto* elem = current_entity();
    if (elem == nullptr) {
        SHM_LOG_ERROR("HOST_SIDE heap is unavailable: no entity for the active SHMEM instance");
        return ACLSHMEM_INNER_ERROR;
    }
    if (elem->pcie_host_heap && elem->pcie_host_heap->allocation_disabled) {
        return ACLSHMEM_SMEM_ERROR;
    }
    if (elem->host_heap_backend == host_heap_backend_t::vmm) {
        access = ACLSHMEM_MEM_ACCESS_HOST | ACLSHMEM_MEM_ACCESS_DEVICE;
    } else if (elem->host_heap_backend == host_heap_backend_t::pcie) {
        access = ACLSHMEM_MEM_ACCESS_DEVICE;
    }
    return ACLSHMEM_SUCCESS;
}

int aclshmemi_init_backend::host_heap_status(int local_status)
{
    auto* elem = current_entity();
    if (elem == nullptr) {
        SHM_LOG_ERROR("HOST_SIDE status exchange failed: no entity for the active SHMEM instance");
        return ACLSHMEM_NOT_INITED;
    }
    if (elem->entity_host_state == nullptr || elem->entity_boot_handle == nullptr) {
        SHM_LOG_ERROR("HOST_SIDE status exchange failed: missing host state or bootstrap handle");
        return ACLSHMEM_INNER_ERROR;
    }
    return aclshmemi_collective_status_gate(local_status, elem->entity_host_state->npes, elem->entity_boot_handle);
}

#ifdef DEBUG_MODE
bool aclshmemi_init_backend::check_pcie_request(pcie_host_heap_t::request local)
{
    auto* elem = current_entity();
    if (elem == nullptr || !elem->pcie_host_heap || !elem->entity_boot_handle) {
        SHM_LOG_ERROR("PCIe HOST_SIDE validation requires an active heap and bootstrap");
        return false;
    }
    auto& requests = elem->pcie_host_heap->requests;
    auto* boot = elem->entity_boot_handle;
    const auto ret = boot->allgather(&local, requests.data(), sizeof(local), boot);
    if (ret != ACLSHMEM_SUCCESS || !std::all_of(requests.begin(), requests.end(), [&](const auto& peer) {
            return peer.op == local.op && peer.size == local.size && peer.argument == local.argument;
        })) {
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE collective request mismatch or exchange failure on PE " << elem->entity_attr_storage.my_pe
                                                                                    << ", ret: " << ret);
        return false;
    }
    return true;
}
#endif

int aclshmemi_init_backend::publish_host_heap(int allocator_status)
{
    auto* elem = current_entity();
    if (elem == nullptr || elem->entity_host_state == nullptr) {
        SHM_LOG_ERROR("HOST_SIDE publication failed: missing instance state");
        return ACLSHMEM_INNER_ERROR;
    }
    if (elem->host_heap_backend == host_heap_backend_t::vmm) {
        ACLSHMEM_CHECK_RET(allocator_status);
        return update_device_state(elem->entity_host_state, sizeof(aclshmem_device_host_state_t));
    }
    if (elem->pcie_host_heap == nullptr) {
        return ACLSHMEM_INNER_ERROR;
    }
    auto status = host_heap_status(allocator_status);
    if (status == ACLSHMEM_SUCCESS) {
        // A failed update can still leave device references that rollback must revoke.
        elem->pcie_host_heap->may_be_published = true;
        status = host_heap_status(update_device_state(elem->entity_host_state, sizeof(aclshmem_device_host_state_t)));
    }
    if (status != ACLSHMEM_SUCCESS) {
        const auto cleanup_status = remove_heap(HOST_SIDE, true);
        if (cleanup_status != ACLSHMEM_SUCCESS) {
            SHM_LOG_ERROR("PCIe HOST_SIDE rollback deferred to finalize: " << cleanup_status);
        }
    }
    return status;
}

void* aclshmemi_init_backend::host_heap_cpu_address(const void* ptr, size_t bytes)
{
    auto* elem = current_entity();
    if (elem == nullptr || elem->pcie_host_heap == nullptr) {
        return nullptr;
    }
    return elem->pcie_host_heap->cpu_address(*elem->entity_host_state, ptr, bytes);
}

int aclshmemi_init_backend::reserve_heap(aclshmem_mem_type_t mem_type)
{
    if (mem_type == HOST_SIDE) {
        auto* elem = current_entity();
        if (elem == nullptr) {
            SHM_LOG_ERROR("reserve_heap(HOST_SIDE) failed: no entity for the active SHMEM instance");
            return ACLSHMEM_INNER_ERROR;
        }
        auto status = prepare_host_heap(*elem);
        if (status != ACLSHMEM_SUCCESS) {
            return status;
        }
        if (elem->host_heap_backend != host_heap_backend_t::vmm) {
            return ACLSHMEM_SUCCESS;
        }
    }
    auto ret = create_entity(mem_type);
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("create entity failed, result: " << ret << ", mem_type: " << mem_type << ".");
        return ret;
    }

    // fetch entity_member
    entity_member* elem = nullptr;
    {
        std::lock_guard<std::mutex> lock(entity_map_mutex_);
        auto it = entity_map_.find(g_instance_ctx->id);
        if (it == entity_map_.end() || it->second == nullptr) {
            SHM_LOG_ERROR("Inner backend find instance context failed !");
            return ACLSHMEM_INNER_ERROR;
        }
        elem = it->second;
    }

    auto entity = mem_type == HOST_SIDE ? elem->dram_entity : elem->hbm_entity;
    auto host_state = elem->entity_host_state;
    if (entity == nullptr || host_state == nullptr) {
        SHM_LOG_ERROR("One of entity_member's required fields is null: "
                      "entity, host_state. Please Check!");
        return ACLSHMEM_INNER_ERROR;
    }

    void* gva = nullptr;
    ret = hybm_reserve_mem_space(entity, 0, &gva);
    auto aligned = ALIGN_UP(host_state->heap_size, ACLSHMEM_HEAP_ALIGNMENT_SIZE);
    if (ret != 0 || gva == nullptr) {
        SHM_LOG_ERROR("reserve mem failed, result: " << ret << ", mem_type: " << mem_type << ".");
        return ACLSHMEM_SMEM_ERROR;
    }
    if (mem_type == HOST_SIDE) {
        elem->dram_gva = gva;
        mstx_reg_ptr_->add_mem_regions_multi_pe_align(
            elem->dram_gva, host_state->heap_size, aligned, host_state->npes, MSTX_GROUP_FOR_HOST_HEAP);
        mstx_reg_ptr_->mstx_mem_regions_register(MSTX_GROUP_FOR_HOST_HEAP);
    } else {
        elem->hbm_gva = gva;
        mstx_reg_ptr_->add_mem_regions_multi_pe_align(
            elem->hbm_gva, host_state->heap_size, aligned, host_state->npes, MSTX_GROUP_FOR_DEVICE_HEAP);
        mstx_reg_ptr_->mstx_mem_regions_register(MSTX_GROUP_FOR_DEVICE_HEAP);
    }
    SHM_LOG_INFO("reserve_heap success, mem_type: " << mem_type << ".");
    return ACLSHMEM_SUCCESS;
}

int aclshmemi_init_backend::reach_info_init(void*& gva)
{
    uint64_t instance_id = g_instance_ctx->id;
    // fetch entity_member
    entity_member* elem = nullptr;
    {
        std::lock_guard<std::mutex> lock(entity_map_mutex_);
        auto it = entity_map_.find(instance_id);
        if (it == entity_map_.end() || it->second == nullptr) {
            SHM_LOG_ERROR("Inner backend find instance context failed !");
            return ACLSHMEM_INNER_ERROR;
        }
        elem = it->second;
    }

    auto hbm_entity = elem->hbm_entity;
    auto host_state = elem->entity_host_state;
    if (hbm_entity == nullptr || host_state == nullptr) {
        SHM_LOG_ERROR("One of entity_member's required fields is null: "
                      "hbm_entity, host_state. Please Check!");
        return ACLSHMEM_INNER_ERROR;
    }

    auto aligned = ALIGN_UP(host_state->heap_size, ACLSHMEM_HEAP_ALIGNMENT_SIZE);
    auto* quiet_state = &device_runtime_config(*elem).quiet;
    quiet_state->quiet_transport_mask = 0;
    static_assert(sizeof(aclshmem_device_host_state_t) % 8 == 0, "Private state must be aligned");
    shm::transport::TransportDeviceInfo transport_info;
    ACLSHMEM_CHECK_RET(hybm_get_transport_device_info(elem->hbm_entity, transport_info));
    update_rdma_quiet_state(*elem, transport_info);

    constexpr uint32_t remoteTransportMask =
        HYBM_DOP_TYPE_MTE | HYBM_DOP_TYPE_DEVICE_RDMA | HYBM_DOP_TYPE_DEVICE_SDMA | HYBM_DOP_TYPE_DEVICE_UDMA;

    for (int32_t i = 0; i < host_state->npes; i++) {
        hybm_data_op_type reaches_types;
        auto ret = hybm_entity_reach_types(hbm_entity, i, reaches_types, 0);
        if (ret != 0) {
            SHM_LOG_ERROR("hybm_entity_reach_types failed: " << ret);
            return ACLSHMEM_SMEM_ERROR;
        }
        if (i != host_state->mype &&
            (static_cast<uint32_t>(reaches_types) & remoteTransportMask) == HYBM_DOP_TYPE_DEFAULT) {
            SHM_LOG_ERROR("No reachable transport backend for remote rank " << i);
            return ACLSHMEM_NOT_SUPPORTED;
        }
        host_state->p2p_device_heap_base[i] = (void*)((uintptr_t)gva + aligned * static_cast<uint32_t>(i));
        SHM_LOG_DEBUG("rank " << i << " p2p_heap_base: " << host_state->p2p_device_heap_base[i]);
        if (reaches_types & HYBM_DOP_TYPE_MTE) {
            host_state->topo_list[i] |= ACLSHMEM_TRANSPORT_MTE;
        }
        if (reaches_types & HYBM_DOP_TYPE_DEVICE_RDMA) {
            host_state->topo_list[i] |= ACLSHMEM_TRANSPORT_ROCE;
        }
        if (reaches_types & HYBM_DOP_TYPE_DEVICE_SDMA) {
            host_state->topo_list[i] |= ACLSHMEM_TRANSPORT_SDMA;
        }
        if (reaches_types & HYBM_DOP_TYPE_DEVICE_UDMA) {
            host_state->topo_list[i] |= ACLSHMEM_TRANSPORT_UDMA;
        }

        // SDMA completion drains the current core's queue, which may also contain
        // self-targeted requests. Therefore, include the local PE in its mask.
        if (reaches_types & HYBM_DOP_TYPE_DEVICE_SDMA) {
            quiet_state->quiet_transport_mask |= ACLSHMEM_TRANSPORT_SDMA;
        }

        if (i != host_state->mype) {
            // Record every remote backend that may submit asynchronous operations
            // completed by quiet. MTE needs no per-PE completion action here.
            if (reaches_types & HYBM_DOP_TYPE_DEVICE_UDMA) {
                quiet_state->quiet_transport_mask |= ACLSHMEM_TRANSPORT_UDMA;
            }
            if (reaches_types & HYBM_DOP_TYPE_DEVICE_RDMA) {
                quiet_state->quiet_transport_mask |= ACLSHMEM_TRANSPORT_ROCE;
            }
        }
        host_state->sdma_device_heap_base[i] = nullptr;
    }
    return ACLSHMEM_SUCCESS;
}

int aclshmemi_init_backend::exchange_slice(aclshmem_mem_type_t mem_type)
{
    uint64_t instance_id = g_instance_ctx->id;
    // fetch entity_member
    entity_member* elem = nullptr;
    {
        std::lock_guard<std::mutex> lock(entity_map_mutex_);
        auto it = entity_map_.find(instance_id);
        if (it == entity_map_.end() || it->second == nullptr) {
            SHM_LOG_ERROR("Inner backend find instance context failed !");
            return ACLSHMEM_INNER_ERROR;
        }
        elem = it->second;
    }

    // export memory
    hybm_exchange_info ex_info;
    bzero(&ex_info, sizeof(ex_info));

    auto entity = mem_type == HOST_SIDE ? elem->dram_entity : elem->hbm_entity;
    auto slice = mem_type == HOST_SIDE ? elem->dram_slice : elem->hbm_slice;
    auto host_state = elem->entity_host_state;
    auto boot_handle = elem->entity_boot_handle;

    // silce is input, don't check
    if (entity == nullptr || host_state == nullptr || boot_handle == nullptr) {
        SHM_LOG_ERROR("One of entity_member's required fields is null: "
                      "entity, host_state, boot_handle. Please Check!");
        return ACLSHMEM_INNER_ERROR;
    }

    auto ret = hybm_export(entity, slice, 0, &ex_info);
    if (ret != 0) {
        SHM_LOG_ERROR("hybm export slice failed, result: " << ret);
        return ret;
    }

    hybm_exchange_info all_ex_info[host_state->npes];
    ret = boot_handle->allgather((void*)&ex_info, (void*)all_ex_info, sizeof(hybm_exchange_info), boot_handle);
    if (ret != 0) {
        SHM_LOG_ERROR("hybm gather export slice failed, result: " << ret);
        return ret;
    }

    // import memory
    ret = hybm_import(entity, all_ex_info, host_state->npes, nullptr, 0);
    if (ret != 0) {
        SHM_LOG_ERROR("hybm import failed, result: " << ret);
        return ret;
    }

    ret = aclshmemi_control_barrier_all();
    if (ret != 0) {
        SHM_LOG_ERROR("hybm barrier for slice failed, result: " << ret);
        return ret;
    }
    return ACLSHMEM_SUCCESS;
}

int aclshmemi_init_backend::exchange_user_buffer_heap()
{
    entity_member* elem = nullptr;
    {
        std::lock_guard<std::mutex> lock(entity_map_mutex_);
        auto it = entity_map_.find(g_instance_ctx->id);
        if (it == entity_map_.end() || it->second == nullptr) {
            return ACLSHMEM_INNER_ERROR;
        }
        elem = it->second;
    }
    if (elem->hbm_entity == nullptr || elem->entity_host_state == nullptr || elem->entity_boot_handle == nullptr ||
        elem->user_buffer_heap_input == nullptr) {
        return ACLSHMEM_INNER_ERROR;
    }

    const size_t wireCount = elem->user_buffer_heap_input->entries.size() + 1;
    const size_t allCount = static_cast<size_t>(elem->entity_host_state->npes) * wireCount;
    if (wireCount > std::numeric_limits<uint32_t>::max() || allCount > std::numeric_limits<uint32_t>::max() ||
        wireCount > static_cast<size_t>(std::numeric_limits<int>::max()) / sizeof(hybm_exchange_info)) {
        return ACLSHMEM_INVALID_VALUE;
    }
    std::vector<hybm_exchange_info> localInfos;
    std::vector<hybm_exchange_info> allInfos;
    try {
        localInfos.resize(wireCount);
        allInfos.resize(allCount);
    } catch (const std::bad_alloc&) {
        return ACLSHMEM_MALLOC_FAILED;
    }

    int localStatus =
        hybm_export_user_buffer_heap(elem->hbm_entity, localInfos.data(), static_cast<uint32_t>(wireCount), 0);
    ACLSHMEM_CHECK_RET(
        aclshmemi_collective_status_gate(localStatus, elem->entity_host_state->npes, elem->entity_boot_handle));
    ACLSHMEM_CHECK_RET(elem->entity_boot_handle->allgather(
        localInfos.data(), allInfos.data(), static_cast<int>(wireCount * sizeof(hybm_exchange_info)),
        elem->entity_boot_handle));

    localStatus = hybm_import(elem->hbm_entity, allInfos.data(), static_cast<uint32_t>(allInfos.size()), nullptr, 0);
    ACLSHMEM_CHECK_RET(
        aclshmemi_collective_status_gate(localStatus, elem->entity_host_state->npes, elem->entity_boot_handle));
    localStatus = hybm_mmap(elem->hbm_entity, 0);
    return aclshmemi_collective_status_gate(localStatus, elem->entity_host_state->npes, elem->entity_boot_handle);
}

int aclshmemi_init_backend::exchange_entity(aclshmem_mem_type_t mem_type)
{
    uint64_t instance_id = g_instance_ctx->id;
    // fetch entity_member
    entity_member* elem = nullptr;
    {
        std::lock_guard<std::mutex> lock(entity_map_mutex_);
        auto it = entity_map_.find(instance_id);
        if (it == entity_map_.end() || it->second == nullptr) {
            SHM_LOG_ERROR("Inner backend find instance context failed !");
            return ACLSHMEM_INNER_ERROR;
        }
        elem = it->second;
    }

    // export entity
    auto entity = mem_type == HOST_SIDE ? elem->dram_entity : elem->hbm_entity;
    auto host_state = elem->entity_host_state;
    auto boot_handle = elem->entity_boot_handle;
    if (entity == nullptr || host_state == nullptr || boot_handle == nullptr) {
        SHM_LOG_ERROR("One of entity_member's required fields is null: "
                      "entity, host_state, boot_handle. Please Check!");
        return ACLSHMEM_INNER_ERROR;
    }

    hybm_exchange_info ex_info;
    bzero(&ex_info, sizeof(ex_info));
    auto ret = hybm_export(entity, nullptr, 0, &ex_info);
    if (ret != 0) {
        SHM_LOG_ERROR("hybm export entity failed, result: " << ret);
        return ret;
    }

    if (ex_info.descLen == 0) {
        return ACLSHMEM_SUCCESS;
    }

    hybm_exchange_info all_ex_info[host_state->npes];
    ret = boot_handle->allgather((void*)&ex_info, (void*)all_ex_info, sizeof(hybm_exchange_info), boot_handle);
    if (ret != 0) {
        SHM_LOG_ERROR("hybm gather export entity failed, result: " << ret);
        return ret;
    }
    // import entity
    ret = hybm_import(entity, all_ex_info, host_state->npes, nullptr, 0);
    if (ret != 0) {
        SHM_LOG_ERROR("hybm import entity failed, result: " << ret);
        return ret;
    }

    ret = aclshmemi_control_barrier_all();
    if (ret != 0) {
        SHM_LOG_ERROR("hybm barrier for slice failed, result: " << ret);
        return ret;
    }
    return ACLSHMEM_SUCCESS;
}

int aclshmemi_init_backend::setup_heap(aclshmem_mem_type_t mem_type)
{
    auto* elem = current_entity();
    if (elem == nullptr) {
        SHM_LOG_ERROR("Missing active instance or heap entity");
        return ACLSHMEM_INNER_ERROR;
    }
    if (mem_type == HOST_SIDE) {
        if (elem->host_heap_backend == host_heap_backend_t::disabled) {
            return ACLSHMEM_SMEM_ERROR;
        }
        if (elem->host_heap_backend == host_heap_backend_t::pcie) {
            return elem->pcie_host_heap->setup(
                *elem->entity_host_state, *elem->entity_device_state, elem->entity_boot_handle);
        }
    }
    auto entity = mem_type == HOST_SIDE ? elem->dram_entity : elem->hbm_entity;
    auto mType = mem_type == HOST_SIDE ? hybm_mem_type::HYBM_MEM_TYPE_HOST : hybm_mem_type::HYBM_MEM_TYPE_DEVICE;

    auto host_state = elem->entity_host_state;
    auto attributes = elem->entity_attr;
    auto device_state = elem->entity_device_state;
    if (entity == nullptr || host_state == nullptr || attributes == nullptr || device_state == nullptr) {
        SHM_LOG_ERROR("One of entity_member's required fields is null: "
                      "entity, host_state, attributes, device_state. Please Check!");
        return ACLSHMEM_INNER_ERROR;
    }

    // Even PEs with identical device IDs must join before any PE allocates or exchanges a Fabric host slice.
    if (mem_type == HOST_SIDE) {
        const auto accessStatus = hybm_prepare_host_access(entity);
        ACLSHMEM_CHECK_RET(aclshmemi_collective_status_gate(accessStatus, host_state->npes, elem->entity_boot_handle));
    }

    // alloc memory
    const bool useUserBufferHeap = mem_type == DEVICE_SIDE && elem->user_buffer_heap_input != nullptr;
    auto slice = hybm_alloc_local_memory(entity, mType, host_state->heap_size, 0);
    int localAllocStatus = slice == nullptr ? ACLSHMEM_SMEM_ERROR : ACLSHMEM_SUCCESS;
    if (useUserBufferHeap) {
        ACLSHMEM_CHECK_RET(
            aclshmemi_collective_status_gate(localAllocStatus, host_state->npes, elem->entity_boot_handle));
    } else if (slice == nullptr) {
        SHM_LOG_ERROR("alloc local mem failed, size: " << host_state->heap_size);
        return localAllocStatus;
    }
    if (mem_type == HOST_SIDE) {
        elem->dram_slice = slice;
    } else {
        elem->hbm_slice = slice;
    }
    auto ret = useUserBufferHeap ? exchange_user_buffer_heap() : exchange_slice(mem_type);
    if (ret != 0) {
        SHM_LOG_ERROR("exchange slice failed, result: " << ret);
        return ret;
    }
    ret = exchange_entity(mem_type);
    if (ret != 0) {
        SHM_LOG_ERROR("exchange entity failed, result: " << ret);
        return ret;
    }

    // mmap memory
    if (!useUserBufferHeap) {
        ret = hybm_mmap(entity, 0);
        if (ret != 0) {
            SHM_LOG_ERROR("hybm mmap failed, result: " << ret);
            return ret;
        }
    }
    if (mem_type == HOST_SIDE) {
        auto aligned = ALIGN_UP(host_state->heap_size, ACLSHMEM_HEAP_ALIGNMENT_SIZE);
        host_state->host_heap_base =
            (void*)((uintptr_t)elem->dram_gva + aligned * static_cast<uint32_t>(host_state->mype));
        ACLSHMEM_CHECK_RET(aclrtMallocHost((void**)&host_state->p2p_host_heap_base, host_state->npes * sizeof(void*)));
        ACLSHMEM_CHECK_RET(aclrtMallocHost((void**)&host_state->rdma_host_heap_base, host_state->npes * sizeof(void*)));
        ACLSHMEM_CHECK_RET(aclrtMallocHost((void**)&host_state->sdma_host_heap_base, host_state->npes * sizeof(void*)));

        ACLSHMEM_CHECK_RET(aclrtMalloc(
            (void**)&device_state->p2p_host_heap_base, host_state->npes * sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST));
        ACLSHMEM_CHECK_RET(aclrtMalloc(
            (void**)&device_state->rdma_host_heap_base, host_state->npes * sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST));
        ACLSHMEM_CHECK_RET(aclrtMalloc(
            (void**)&device_state->sdma_host_heap_base, host_state->npes * sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST));
        for (int32_t i = 0; i < host_state->npes; i++) {
            host_state->p2p_host_heap_base[i] = (void*)((uintptr_t)elem->dram_gva + aligned * static_cast<uint32_t>(i));
        }
        SHM_LOG_DEBUG(
            "host side dram heap setup succeeded, host_state->host_heap_base: "
            << (void*)(uintptr_t)host_state->host_heap_base);
        return ACLSHMEM_SUCCESS;
    }
    // device side heap info save
    auto aligned = ALIGN_UP(host_state->heap_size, ACLSHMEM_HEAP_ALIGNMENT_SIZE);
    host_state->heap_base = (void*)((uintptr_t)elem->hbm_gva + aligned * static_cast<uint32_t>(host_state->mype));
    ACLSHMEM_CHECK_RET(aclrtMallocHost((void**)&host_state->p2p_device_heap_base, host_state->npes * sizeof(void*)));
    ACLSHMEM_CHECK_RET(aclrtMallocHost((void**)&host_state->rdma_device_heap_base, host_state->npes * sizeof(void*)));
    ACLSHMEM_CHECK_RET(aclrtMallocHost((void**)&host_state->sdma_device_heap_base, host_state->npes * sizeof(void*)));

    ACLSHMEM_CHECK_RET(aclrtMalloc(
        (void**)&device_state->p2p_device_heap_base, host_state->npes * sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST));
    ACLSHMEM_CHECK_RET(aclrtMalloc(
        (void**)&device_state->rdma_device_heap_base, host_state->npes * sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST));
    ACLSHMEM_CHECK_RET(aclrtMalloc(
        (void**)&device_state->sdma_device_heap_base, host_state->npes * sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST));
    SHM_LOG_DEBUG(
        "device side hbm heap setup succeeded, host_state->heap_base: "
        << (void*)(uintptr_t)host_state->heap_base
        << " p2p_device_heap_base: " << (void*)(uintptr_t)device_state->p2p_device_heap_base);
    ret = reach_info_init(elem->hbm_gva);
    if (ret != 0) {
        SHM_LOG_ERROR("reach_info_init failed, result: " << ret);
        return ret;
    }

    host_state->is_aclshmem_created = true;
    return ACLSHMEM_SUCCESS;
}

int aclshmemi_init_backend::synchronize_host_heap()
{
    if (!uses_pcie_host_heap()) {
        return ACLSHMEM_SUCCESS;
    }
    auto stream = g_state_host.default_stream;
    const auto status = stream == nullptr ? ACLSHMEM_SUCCESS : aclrtSynchronizeStream(stream);
    return host_heap_status(status);
}

int aclshmemi_init_backend::finalize_host_heap_before_hbm(bool collective)
{
    // PCIe revocation needs the HBM tables. VMM follows the regular entity teardown order.
    auto* elem = current_entity();
    if (elem == nullptr || elem->host_heap_backend != host_heap_backend_t::pcie) {
        return ACLSHMEM_SUCCESS;
    }
    aclshmemi_host_memory_manager.reset();
    ACLSHMEM_CHECK_RET(remove_pcie_host_heap(*elem, collective));
    return release_heap(HOST_SIDE);
}

int aclshmemi_init_backend::remove_pcie_host_heap(entity_member& elem, bool collective)
{
    if (!elem.pcie_host_heap) {
        SHM_LOG_ERROR("PCIe HOST_SIDE removal failed: missing pool for PE " << elem.entity_attr_storage.my_pe);
        return ACLSHMEM_INNER_ERROR;
    }
    auto& pool = *elem.pcie_host_heap;
    // A local abort before attachment may still need to release partially built resources.
    if (collective || pool.may_be_published || elem.entity_host_state->host_heap_base != nullptr) {
        pool.allocation_disabled = true;
        pool.detach(*elem.entity_host_state, *elem.entity_device_state);
    }
    if (pool.may_be_published) {
        auto status = update_device_state(elem.entity_host_state, sizeof(aclshmem_device_host_state_t));
        if (collective) {
            status = host_heap_status(status);
        }
        ACLSHMEM_CHECK_RET(status);
        pool.may_be_published = false;
    }
    const auto status = pool.release();
    if (status != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE release failed for PE " << elem.entity_attr_storage.my_pe << ", ret: " << status
                                                    << ", bytes=" << pool.bytes << ", registered=" << pool.registered()
                                                    << "; pool retained for retry");
    }
    return collective ? host_heap_status(status) : status;
}

int aclshmemi_init_backend::remove_heap(aclshmem_mem_type_t mem_type, bool collective)
{
    auto* elem = current_entity();
    if (elem == nullptr) {
        SHM_LOG_ERROR("Missing active instance or heap entity");
        return ACLSHMEM_INNER_ERROR;
    }
    if (mem_type == HOST_SIDE && elem->host_heap_backend == host_heap_backend_t::pcie) {
        return remove_pcie_host_heap(*elem, collective);
    }
    auto entity = mem_type == HOST_SIDE ? elem->dram_entity : elem->hbm_entity;
    if (entity == nullptr) {
        SHM_LOG_DEBUG("entity not create, skip unmap.");
        return ACLSHMEM_SUCCESS;
    }

    ACLSHMEM_CHECK_RET(hybm_close_transport(entity));
    auto host_state = elem->entity_host_state;
    auto device_state = elem->entity_device_state;
    if (host_state == nullptr || device_state == nullptr) {
        SHM_LOG_ERROR("One of entity_member's required fields is null: "
                      "host_state, device_state. Please Check!");
        return ACLSHMEM_INNER_ERROR;
    }

    if (host_state->p2p_device_heap_base != nullptr) {
        if (device_state->p2p_device_heap_base != nullptr) {
            ACLSHMEM_CHECK_RET(aclrtFree(device_state->p2p_device_heap_base));
            device_state->p2p_device_heap_base = nullptr;
        }
        ACLSHMEM_CHECK_RET(aclrtFreeHost(host_state->p2p_device_heap_base));
        host_state->p2p_device_heap_base = nullptr;
    }
    if (host_state->rdma_device_heap_base != nullptr) {
        if (device_state->rdma_device_heap_base != nullptr) {
            ACLSHMEM_CHECK_RET(aclrtFree(device_state->rdma_device_heap_base));
            device_state->rdma_device_heap_base = nullptr;
        }
        ACLSHMEM_CHECK_RET(aclrtFreeHost(host_state->rdma_device_heap_base));
        host_state->rdma_device_heap_base = nullptr;
    }
    if (host_state->sdma_device_heap_base != nullptr) {
        if (device_state->sdma_device_heap_base != nullptr) {
            ACLSHMEM_CHECK_RET(aclrtFree(device_state->sdma_device_heap_base));
            device_state->sdma_device_heap_base = nullptr;
        }
        ACLSHMEM_CHECK_RET(aclrtFreeHost(host_state->sdma_device_heap_base));
        host_state->sdma_device_heap_base = nullptr;
    }
    if (host_state->p2p_host_heap_base != nullptr) {
        if (device_state->p2p_host_heap_base != nullptr) {
            ACLSHMEM_CHECK_RET(aclrtFree(device_state->p2p_host_heap_base));
            device_state->p2p_host_heap_base = nullptr;
        }
        ACLSHMEM_CHECK_RET(aclrtFreeHost(host_state->p2p_host_heap_base));
        host_state->p2p_host_heap_base = nullptr;
    }
    if (host_state->rdma_host_heap_base != nullptr) {
        if (device_state->rdma_host_heap_base != nullptr) {
            ACLSHMEM_CHECK_RET(aclrtFree(device_state->rdma_host_heap_base));
            device_state->rdma_host_heap_base = nullptr;
        }
        ACLSHMEM_CHECK_RET(aclrtFreeHost(host_state->rdma_host_heap_base));
        host_state->rdma_host_heap_base = nullptr;
    }
    if (host_state->sdma_host_heap_base != nullptr) {
        if (device_state->sdma_host_heap_base != nullptr) {
            ACLSHMEM_CHECK_RET(aclrtFree(device_state->sdma_host_heap_base));
            device_state->sdma_host_heap_base = nullptr;
        }
        ACLSHMEM_CHECK_RET(aclrtFreeHost(host_state->sdma_host_heap_base));
        host_state->sdma_host_heap_base = nullptr;
    }

    return hybm_unmap(entity, 0);
}

int aclshmemi_init_backend::release_heap(aclshmem_mem_type_t mem_type)
{
    auto* elem = current_entity();
    if (elem == nullptr) {
        SHM_LOG_ERROR("Heap release failed: missing active instance or entity");
        return ACLSHMEM_INNER_ERROR;
    }
    if (mem_type == HOST_SIDE && elem->host_heap_backend == host_heap_backend_t::pcie) {
        if (!elem->pcie_host_heap) {
            SHM_LOG_ERROR("PCIe HOST_SIDE release failed: missing pool for PE " << elem->entity_attr_storage.my_pe);
            return ACLSHMEM_INNER_ERROR;
        }
        // remove_pcie_host_heap already released the resources. Only drop ownership here.
        elem->pcie_host_heap.reset();
        elem->host_heap_backend = host_heap_backend_t::disabled;
        return ACLSHMEM_SUCCESS;
    }

    auto entity = mem_type == HOST_SIDE ? elem->dram_entity : elem->hbm_entity;
    auto reserved_mem = mem_type == HOST_SIDE ? elem->dram_gva : elem->hbm_gva;
    if (entity == nullptr) {
        SHM_LOG_DEBUG("entity not create, skip release.");
        return ACLSHMEM_SUCCESS;
    }

    ACLSHMEM_CHECK_RET(hybm_unreserve_mem_space(entity, 0, reserved_mem));
    ACLSHMEM_CHECK_RET(hybm_destroy_entity(entity, 0));
    if (mem_type == HOST_SIDE) {
        elem->dram_slice = nullptr;
        elem->dram_gva = nullptr;
        elem->dram_entity = nullptr;
    } else {
        elem->hbm_slice = nullptr;
        elem->hbm_gva = nullptr;
        elem->hbm_entity = nullptr;
    }
    return ACLSHMEM_SUCCESS;
}

int aclshmemi_init_backend::aclshmemi_control_barrier_all() { return g_boot_handle.barrier(&g_boot_handle); }

int aclshmemi_init_backend::is_alloc_size_symmetric(size_t size)
{
    // fetch entity_member
    entity_member* elem = nullptr;
    {
        std::lock_guard<std::mutex> lock(entity_map_mutex_);
        auto iter = entity_map_.find(g_instance_ctx->id);
        if (iter == entity_map_.end() || iter->second == nullptr) {
            SHM_LOG_ERROR("Inner backend find instance context failed !");
            return ACLSHMEM_INNER_ERROR;
        }
        elem = iter->second;
    }

    auto host_state = elem->entity_host_state;
    auto boot_handle = elem->entity_boot_handle;
    if (host_state == nullptr || boot_handle == nullptr) {
        SHM_LOG_ERROR("One of entity_member's required fields is null: "
                      "host_state, boot_handle. Please Check!");
        return ACLSHMEM_INNER_ERROR;
    }

    std::vector<size_t> all_size(host_state->npes, 0);

    int ret = 0;
    ret = boot_handle->allgather(&size, all_size.data(), static_cast<int>(sizeof(size_t)), boot_handle);
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("bootstrap allgather failed, ret: " << ret);
        return ret;
    }

    for (int i = 0; i < host_state->npes; ++i) {
        SHM_LOG_INFO("alloc_size[pe " << i << "]=" << all_size[i]);
    }

    size_t ref = all_size[0];

    auto it =
        std::find_if(all_size.begin() + 1, all_size.end(), [ref](size_t alloc_size) { return alloc_size != ref; });

    if (it != all_size.end()) {
        int bad_pe = std::distance(all_size.begin(), it);
        size_t bad_val = *it;

        SHM_LOG_ERROR(
            "Asymmetric alloc size detected, ref(pe0) = " << ref << ", first detected bad(pe" << bad_pe
                                                          << ")= " << bad_val << ", cur(pe" << host_state->mype
                                                          << ")= " << all_size[host_state->mype]);
        return ACLSHMEM_INVALID_PARAM;
    }
    return ACLSHMEM_SUCCESS;
}
