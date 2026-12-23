/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_INIT_BACKEND_H
#define SHMEMI_INIT_BACKEND_H

#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "host/shmem_host_def.h"
#include "host_device/shmem_common_types.h"

#include "mem/shmemi_mgr.h"

#include "init/bootstrap/shmemi_bootstrap.h"
#include "init/shmemi_user_buffer_heap.h"

#include "hybm_def.h"

#include "utils/mstx/mstx_mem_register.h"

#include "shmemi_pcie_host_heap.h"
#include "transport/transport_manager.h"

enum class host_heap_backend_t { disabled, vmm, pcie };

typedef struct entity_member {
    void* hbm_gva = nullptr;
    void* dram_gva = nullptr;

    hybm_entity_t hbm_entity = nullptr;
    hybm_entity_t dram_entity = nullptr;
    hybm_mem_slice_t hbm_slice = nullptr;
    hybm_mem_slice_t dram_slice = nullptr;

    std::unique_ptr<shm::UserBufferHeapInput> user_buffer_heap_input;
    std::vector<int32_t> trusted_pids;
    std::unique_ptr<pcie_host_heap_t> pcie_host_heap;
    host_heap_backend_t host_heap_backend = host_heap_backend_t::disabled;

    aclshmemx_init_attr_t entity_attr_storage{};
    aclshmemx_init_attr_t* entity_attr = &entity_attr_storage;
    aclshmemi_bootstrap_handle_t* entity_boot_handle;
    aclshmem_device_host_state_t* entity_host_state;
    aclshmem_device_host_state_t* entity_device_state;
    uint32_t enabled_engine_mask{0};
    shm::transport::TransportOptions::RdmaQpConfig rdma_qp_config{};
    uint32_t sdma_qp_num{1};
    shm::transport::UdmaQpConfig udma_qp_config{};
} entity_member;

class aclshmemi_init_backend {
public:
#ifdef USE_ACLRT_MEM_FABRIC_HANDLE
    static constexpr bool HAS_FABRIC_HOST_HEAP = true;
#else
    static constexpr bool HAS_FABRIC_HOST_HEAP = false;
#endif

#ifdef ACLSHMEMI_PCIE_HOST_HEAP_ENABLED
    static constexpr bool HAS_PCIE_HOST_HEAP = true;
#else
    static constexpr bool HAS_PCIE_HOST_HEAP = false;
#endif

    static constexpr bool HAS_HOST_HEAP_BACKEND = HAS_FABRIC_HOST_HEAP || HAS_PCIE_HOST_HEAP;

    aclshmemi_init_backend();
    ~aclshmemi_init_backend();

    int init_device_state(bool dynamic_meta);
    int finalize_device_state(bool* ref_released = nullptr);
    int update_device_state(void* host_ptr, size_t size);

    int reserve_heap(aclshmem_mem_type_t mem_type = DEVICE_SIDE);
    int setup_heap(aclshmem_mem_type_t mem_type = DEVICE_SIDE);
    int remove_heap(aclshmem_mem_type_t mem_type, bool collective);
    int release_heap(aclshmem_mem_type_t mem_type = DEVICE_SIDE);
    bool uses_pcie_host_heap();
    int synchronize_host_heap();
    int finalize_host_heap_before_hbm(bool collective);
    bool supports_host_heap(bool report_unavailable = false);
    int get_host_heap_access(uint32_t& access);
    // Collective across all PEs of the active instance. Requires a bound entity with host state and bootstrap.
    int host_heap_status(int local_status);
#ifdef DEBUG_MODE
    bool check_pcie_request(pcie_host_heap_t::request local);
#endif
    int publish_host_heap(int allocator_status);
    void* host_heap_cpu_address(const void* ptr, size_t bytes);

    int aclshmemi_control_barrier_all();
    int is_alloc_size_symmetric(size_t size);

    int bind_aclshmem_entity(
        aclshmemx_init_attr_t* attr, aclshmem_device_host_state_t* state, aclshmemi_bootstrap_handle_t* handle,
        std::unique_ptr<shm::UserBufferHeapInput> user_buffer_heap_input,
        const shm::transport::UdmaQpConfig& udma_qp_config,
        const shm::transport::TransportOptions::RdmaQpConfig& rdma_qp_config, uint32_t sdma_qp_num,
        uint32_t sync_timeout_us);
    void* get_buffer_ptr(const void* local_ptr);
    int release_aclshmem_entity(uint64_t instance_id);
    int get_qp_num(uint64_t instance_id, data_op_engine_type_t engine, uint32_t* out);
    int get_qp_net_layer(
        uint64_t instance_id, data_op_engine_type_t engine, uint32_t peer, uint32_t qp_idx, uint32_t& net_layer);
    const entity_member* get_entity_member(uint64_t instance_id);
    static void update_rdma_quiet_state(const entity_member& elem, const shm::transport::TransportDeviceInfo& info);

private:
    entity_member* current_entity();
    int prepare_host_heap(entity_member& elem);
    int remove_pcie_host_heap(entity_member& elem, bool collective);
    int reach_info_init(void*& gva);
    int create_entity(aclshmem_mem_type_t mem_type = DEVICE_SIDE);
    int exchange_slice(aclshmem_mem_type_t mem_type = DEVICE_SIDE);
    int exchange_user_buffer_heap();
    int exchange_entity(aclshmem_mem_type_t mem_type = DEVICE_SIDE);

private:
    int device_id;
    int hybm_init_count = 0;

    shm::mstx_mem_register_base* mstx_reg_ptr_ = nullptr;

    std::mutex entity_map_mutex_;
    std::map<uint64_t, entity_member*> entity_map_ = {};
};

#endif // SHMEMI_INIT_BACKEND_H
