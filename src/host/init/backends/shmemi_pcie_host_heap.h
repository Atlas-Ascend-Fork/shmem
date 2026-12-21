/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_PCIE_HOST_HEAP_H
#define SHMEMI_PCIE_HOST_HEAP_H

#include <cstddef>
#include <cstdint>
#include <vector>
#include "host/shmem_host_def.h"
#include "utils/shmemi_host_types.h"

// Each entity_member exclusively owns its PCIe heap. The heap owns the shared memory mapping,
// its device registration and the peer tables. Host and device state hold non-owning references.
// Revoke any published device references before releasing the tables or unregistering the mapping.
struct pcie_host_heap_t {
    // Offset alignment is guaranteed only up to the verified device alias alignment.
    static constexpr size_t ALIAS_ALIGNMENT = 4096;

#ifdef DEBUG_MODE
    // Preallocate before any PE enters a debug collective.
    enum class operation : uint64_t { allocate, calloc, align, release };
    struct request {
        operation op;
        uint64_t size;
        uint64_t argument; // Count, alignment or heap offset, depending on the operation.
    };
    std::vector<request> requests;
#endif
    int first_pe = 0;
    int local_pes = 0;
    size_t stride = 0;
    size_t bytes = 0;
    // Disable HOST_SIDE allocation on setup or publication failure.
    // Normal finalization also disables allocation before detaching the heap.
    bool allocation_disabled = false;
    // Set before publishing device state. Clear only after successful revocation (local on abort).
    // release() is allowed only when this flag is clear.
    bool may_be_published = false;

    int setup(
        aclshmem_device_host_state_t& host, aclshmem_device_host_state_t& device, aclshmemi_bootstrap_handle_t* boot);
    void detach(aclshmem_device_host_state_t& host, aclshmem_device_host_state_t& device);
    int release();
    bool registered() const { return is_registered; }
    void* cpu_address(const aclshmem_device_host_state_t& host, const void* ptr, size_t length) const;

private:
    struct peer_table {
        void** host = nullptr;
        void** device = nullptr;
    };
    struct shared_file;
    int build(
        aclshmem_device_host_state_t& host, aclshmem_device_host_state_t& device, aclshmemi_bootstrap_handle_t* boot);
    bool create_shared_object(int pe, shared_file& file);
    bool open_and_verify_shared_object(int pe, shared_file& file);
    int open_shared_object(
        const aclshmem_device_host_state_t& host, aclshmemi_bootstrap_handle_t* boot, shared_file& file);
    int map_shared_object(
        const aclshmem_device_host_state_t& host, aclshmemi_bootstrap_handle_t* boot, shared_file& file);
    bool register_pool(const aclshmem_device_host_state_t& host);
    bool allocate_peer_table(const aclshmem_device_host_state_t& host, const char* name, peer_table& table);
    int build_peer_tables(
        aclshmem_device_host_state_t& host, aclshmem_device_host_state_t& device, aclshmemi_bootstrap_handle_t* boot,
        bool pool_ready);

    peer_table p2p;
    peer_table rdma;
    peer_table sdma;
    void* cpu = nullptr;
    void* alias = nullptr;
    bool is_registered = false;
};
#endif
