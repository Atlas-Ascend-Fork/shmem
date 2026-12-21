/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstring>
#include <memory>
#include <new>
#include "acl/acl.h"
#include "shmemi_host_common.h"
#include "shmemi_mm.h"
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"

static int32_t create_memory_manager(void* base, uint64_t size, std::shared_ptr<memory_manager>& manager)
{
    // memory_manager's constructor is not noexcept: it fills the range containers, which can throw
    // std::bad_alloc. Convert that into an error code here so it never unwinds through the C API.
    try {
        manager = std::make_shared<memory_manager>(base, size);
        return ACLSHMEM_SUCCESS;
    } catch (const std::bad_alloc&) {
        SHM_LOG_ERROR("Failed to initialize shared memory heap for PE " << g_state.mype << ", size=" << size);
        return ACLSHMEM_MALLOC_FAILED;
    }
}

int32_t memory_manager_initialize(void* base, uint64_t size, aclshmem_mem_type_t mem_type)
{
    return create_memory_manager(
        base, size, mem_type == HOST_SIDE ? aclshmemi_host_memory_manager : aclshmemi_memory_manager);
}

void memory_manager_destroy()
{
    aclshmemi_memory_manager.reset();
    if (aclshmemi_host_memory_manager != nullptr) {
        aclshmemi_host_memory_manager.reset();
    }
}

void* aclshmem_malloc(size_t size)
{
    if (aclshmemi_memory_manager == nullptr) {
        SHM_LOG_ERROR("Memory Heap Not Initialized.");
        return nullptr;
    }

    void* ptr = aclshmemi_memory_manager->allocate(size);
    SHM_LOG_DEBUG("aclshmem_malloc(" << size << ")" << " ptr: " << ptr);
    auto ret = aclshmemi_control_barrier_all();
    if (ret != 0) {
        SHM_LOG_ERROR("malloc mem barrier failed, ret: " << ret);
        if (ptr != nullptr) {
            aclshmemi_memory_manager->release(ptr);
            ptr = nullptr;
        }
    }
#ifdef DEBUG_MODE
    ret = is_alloc_size_symmetric(size);
    if (ret != 0) {
        SHM_LOG_ERROR("asymmetric alloc detected");
        return nullptr;
    }
#endif
    return ptr;
}

void* aclshmem_calloc(size_t nmemb, size_t size)
{
    if (aclshmemi_memory_manager == nullptr) {
        SHM_LOG_ERROR("Memory Heap Not Initialized.");
        return nullptr;
    }
    SHM_ASSERT_MULTIPLY_OVERFLOW(nmemb, size, g_state.heap_size, nullptr);

    auto total_size = nmemb * size;
    auto ptr = aclshmemi_memory_manager->allocate(total_size);
    if (ptr != nullptr) {
        auto ret = aclrtMemset(ptr, total_size, 0, total_size);
        if (ret != 0) {
            SHM_LOG_ERROR("aclshmem_calloc(" << nmemb << ", " << size << ") memset failed: " << ret);
            aclshmemi_memory_manager->release(ptr);
            ptr = nullptr;
        }
    }

    int ctrl_ret = aclshmemi_control_barrier_all();
    if (ctrl_ret != 0) {
        SHM_LOG_ERROR("calloc mem barrier failed, ret: " << ctrl_ret);
        if (ptr != nullptr) {
            aclshmemi_memory_manager->release(ptr);
            ptr = nullptr;
        }
    }

    SHM_LOG_DEBUG("aclshmem_calloc(" << nmemb << ", " << size << ")");
    return ptr;
}

void* aclshmem_align(size_t alignment, size_t size)
{
    if (aclshmemi_memory_manager == nullptr) {
        SHM_LOG_ERROR("Memory Heap Not Initialized.");
        return nullptr;
    }

    auto ptr = aclshmemi_memory_manager->aligned_allocate(alignment, size);
    auto ret = aclshmemi_control_barrier_all();
    if (ret != 0) {
        SHM_LOG_ERROR("aclshmem_align mem barrier failed, ret: " << ret);
        if (ptr != nullptr) {
            aclshmemi_memory_manager->release(ptr);
            ptr = nullptr;
        }
    }
    SHM_LOG_DEBUG("aclshmem_align(" << alignment << ", " << size << ")");
    return ptr;
}

void aclshmem_free(void* ptr)
{
    if (aclshmemi_memory_manager == nullptr) {
        SHM_LOG_ERROR("Memory Heap Not Initialized.");
        return;
    }
    if (ptr == nullptr) {
        return;
    }

    int ctrl_ret = aclshmemi_control_barrier_all();
    if (ctrl_ret != 0) {
        SHM_LOG_ERROR("free mem barrier failed, ret: " << ctrl_ret);
        return;
    }

    auto ret = aclshmemi_memory_manager->release(ptr);
    if (ret != 0) {
        SHM_LOG_ERROR("release failed: " << ret);
    }

    SHM_LOG_DEBUG("aclshmem_free " << ret);
}

int aclshmemx_get_host_heap_access(uint32_t* access)
{
    if (access == nullptr) {
        return ACLSHMEM_INVALID_PARAM;
    }
    *access = ACLSHMEM_MEM_ACCESS_NONE;
    if (init_manager == nullptr || aclshmemx_init_status() != ACLSHMEM_STATUS_IS_INITIALIZED) {
        return ACLSHMEM_NOT_INITED;
    }
    return init_manager->get_host_heap_access(*access);
}

void* aclshmemx_get_heap_base(aclshmem_mem_type_t mem_type)
{
    if (mem_type == HOST_SIDE) {
        if (g_state.host_heap_base == nullptr) {
            SHM_LOG_DEBUG("HOST_SIDE heap base is unavailable. Query after the first successful HOST_SIDE allocation.");
            return nullptr;
        }
        return g_state.host_heap_base;
    }
    if (g_state.heap_base == nullptr) {
        SHM_LOG_ERROR("Memory Heap Not Initialized.");
        return nullptr;
    }
    return g_state.heap_base;
}

void* aclshmemx_get_buffer_ptr(const void* local_ptr)
{
#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
    if (local_ptr == nullptr || init_manager == nullptr) {
        return nullptr;
    }
    return init_manager->get_buffer_ptr(local_ptr);
#else
    (void)local_ptr;
    return nullptr;
#endif
}

bool support_host_mem_type(aclshmem_mem_type_t mem_type)
{
    if (mem_type != HOST_SIDE) {
        return true;
    }
    if (init_manager == nullptr) {
        SHM_LOG_ERROR("HOST_SIDE heap is unavailable: SHMEM initialization manager is missing");
        return false;
    }
    return init_manager->supports_host_heap(true);
}

std::shared_ptr<memory_manager> getory_manager(aclshmem_mem_type_t mem_type)
{
    if (mem_type == HOST_SIDE) {
        if (aclshmemi_host_memory_manager != nullptr) {
            return aclshmemi_host_memory_manager;
        }
        if (init_manager->setup_heap(HOST_SIDE) != ACLSHMEM_SUCCESS) {
            SHM_LOG_ERROR("Host Memory Heap Not Initialized.");
            return nullptr;
        }
        // VMM installs its allocator immediately. PCIe commits only after all PEs publish successfully.
        std::shared_ptr<memory_manager> candidate;
        auto& manager = init_manager->uses_pcie_host_heap() ? candidate : aclshmemi_host_memory_manager;
        const auto status = create_memory_manager(g_state.host_heap_base, g_state.heap_size, manager);
        // Even a failed allocator must participate in collective publication or rollback.
        if (init_manager->publish_host_heap(status) != ACLSHMEM_SUCCESS) {
            return nullptr;
        }
        if (candidate != nullptr) {
            aclshmemi_host_memory_manager = std::move(candidate);
        }
        return aclshmemi_host_memory_manager;
    }
    if (aclshmemi_memory_manager == nullptr) {
        SHM_LOG_ERROR("Memory Heap Not Initialized.");
        return nullptr;
    }
    return aclshmemi_memory_manager;
}

static int complete_symmetric_allocation(aclshmem_mem_type_t mem_type, const void* ptr)
{
    if (mem_type == HOST_SIDE && init_manager->uses_pcie_host_heap()) {
        return init_manager->host_heap_status(ptr != nullptr ? ACLSHMEM_SUCCESS : ACLSHMEM_MALLOC_FAILED);
    }
    return aclshmemi_control_barrier_all();
}

void* aclshmemx_malloc(size_t size, aclshmem_mem_type_t mem_type)
{
    if (!support_host_mem_type(mem_type)) {
        return nullptr;
    }
#ifdef DEBUG_MODE
    if (mem_type == HOST_SIDE && init_manager->uses_pcie_host_heap() &&
        !init_manager->check_pcie_request({pcie_host_heap_t::operation::allocate, size, 0})) {
        return nullptr;
    }
#endif
    auto mem_manager = getory_manager(mem_type);
    if (mem_manager == nullptr) {
        return nullptr;
    }
    void* ptr = mem_manager->allocate(size);
    SHM_LOG_DEBUG("aclshmem_malloc(" << size << ")");
    auto ret = complete_symmetric_allocation(mem_type, ptr);
    if (ret != 0) {
        SHM_LOG_ERROR(
            "aclshmemx_malloc collective completion failed for PE " << g_state.mype << ", bytes=" << size
                                                                    << ", ret: " << ret);
        if (ptr != nullptr) {
            mem_manager->release(ptr);
            ptr = nullptr;
        }
    }
    return ptr;
}

void* aclshmemx_calloc(size_t nmemb, size_t size, aclshmem_mem_type_t mem_type)
{
    if (!support_host_mem_type(mem_type)) {
        return nullptr;
    }
    const bool is_pcie_host = mem_type == HOST_SIDE && init_manager->uses_pcie_host_heap();
    if (is_pcie_host) {
#ifdef DEBUG_MODE
        if (!init_manager->check_pcie_request({pcie_host_heap_t::operation::calloc, size, nmemb})) {
            return nullptr;
        }
#endif
        SHM_ASSERT_MULTIPLY_OVERFLOW(nmemb, size, g_state.heap_size, nullptr);
    }
    auto mem_manager = getory_manager(mem_type);
    if (mem_manager == nullptr) {
        return nullptr;
    }
    if (!is_pcie_host) {
        SHM_ASSERT_MULTIPLY_OVERFLOW(nmemb, size, g_state.heap_size, nullptr);
    }
    auto total_size = nmemb * size;
    auto ptr = mem_manager->allocate(total_size);
    if (ptr != nullptr) {
        int ret = ACLSHMEM_SUCCESS;
        if (is_pcie_host) {
            auto* cpu = init_manager->host_heap_cpu_address(ptr, total_size);
            if (cpu == nullptr) {
                ret = ACLSHMEM_INVALID_PARAM;
                SHM_LOG_ERROR(
                    "PCIe HOST_SIDE calloc CPU address translation failed for PE "
                    << g_state.mype << ", bytes=" << total_size << ", ret: " << ret);
            } else {
                std::memset(cpu, 0, total_size);
            }
        } else {
            ret = aclrtMemset(ptr, total_size, 0, total_size);
        }
        if (ret != 0) {
            if (!is_pcie_host) {
                SHM_LOG_ERROR("aclshmem_calloc(" << nmemb << ", " << size << ") memset failed: " << ret);
            }
            mem_manager->release(ptr);
            ptr = nullptr;
        }
    }
    int ctrl_ret = complete_symmetric_allocation(mem_type, ptr);
    if (ctrl_ret != 0) {
        SHM_LOG_ERROR(
            "aclshmemx_calloc collective completion failed for PE " << g_state.mype << ", bytes=" << total_size
                                                                    << ", ret: " << ctrl_ret);
        if (ptr != nullptr) {
            mem_manager->release(ptr);
            ptr = nullptr;
        }
    }

    SHM_LOG_DEBUG("aclshmem_calloc(" << nmemb << ", " << size << ")");
    return ptr;
}

void* aclshmemx_align(size_t alignment, size_t size, aclshmem_mem_type_t mem_type)
{
    if (!support_host_mem_type(mem_type)) {
        return nullptr;
    }
    if (mem_type == HOST_SIDE && init_manager->uses_pcie_host_heap()) {
#ifdef DEBUG_MODE
        if (!init_manager->check_pcie_request({pcie_host_heap_t::operation::align, size, alignment})) {
            return nullptr;
        }
#endif
        const bool valid_alignment =
            alignment != 0 && alignment <= pcie_host_heap_t::ALIAS_ALIGNMENT && (alignment & (alignment - 1)) == 0;
        if (!valid_alignment) {
            SHM_LOG_ERROR(
                "PCIe HOST_SIDE alignment must be a power of two up to " << pcie_host_heap_t::ALIAS_ALIGNMENT);
            return nullptr;
        }
    }
    auto mem_manager = getory_manager(mem_type);
    if (mem_manager == nullptr) {
        return nullptr;
    }
    auto ptr = mem_manager->aligned_allocate(alignment, size);
    auto ret = complete_symmetric_allocation(mem_type, ptr);
    if (ret != 0) {
        SHM_LOG_ERROR(
            "aclshmemx_align collective completion failed for PE " << g_state.mype << ", alignment=" << alignment
                                                                   << ", bytes=" << size << ", ret: " << ret);
        if (ptr != nullptr) {
            mem_manager->release(ptr);
            ptr = nullptr;
        }
    }
    SHM_LOG_DEBUG("aclshmem_align(" << alignment << ", " << size << ")");
    return ptr;
}

#ifdef DEBUG_MODE
static bool check_pcie_free(void* ptr)
{
    // Compare heap offsets because each PE can have a different device alias.
    uint64_t size = 0;
    const bool valid = ptr && aclshmemi_host_memory_manager && aclshmemi_host_memory_manager->allocated_size(ptr, size);
    uint64_t offset = 0;
    if (valid) {
        offset = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(g_state.host_heap_base);
    } else if (ptr != nullptr) {
        SHM_LOG_ERROR("PCIe HOST_SIDE free requires a live allocation");
        offset = UINT64_MAX;
    }
    return init_manager->check_pcie_request({pcie_host_heap_t::operation::release, size, offset}) && valid;
}
#endif

void aclshmemx_free(void* ptr, aclshmem_mem_type_t mem_type)
{
    if (!support_host_mem_type(mem_type)) {
        return;
    }
#ifdef DEBUG_MODE
    if (mem_type == HOST_SIDE && init_manager->uses_pcie_host_heap()) {
        if (check_pcie_free(ptr)) {
            const auto ret = aclshmemi_host_memory_manager->release(ptr);
            if (ret != ACLSHMEM_SUCCESS) {
                SHM_LOG_ERROR("PCIe HOST_SIDE release failed after validation, ret: " << ret);
            }
        }
        return;
    }
#endif
    if (ptr == nullptr) {
        return;
    }
    if (mem_type == HOST_SIDE && (aclshmemi_host_memory_manager == nullptr)) {
        SHM_LOG_ERROR("Host Memory Heap Not Initialized.");
        return;
    }
    if (mem_type == DEVICE_SIDE && aclshmemi_memory_manager == nullptr) {
        SHM_LOG_ERROR("Memory Heap Not Initialized.");
        return;
    }

    int ctrl_ret = aclshmemi_control_barrier_all();
    if (ctrl_ret != 0) {
        SHM_LOG_ERROR("free mem barrier failed, ret: " << ctrl_ret);
        return;
    }

    auto ret =
        mem_type == HOST_SIDE ? aclshmemi_host_memory_manager->release(ptr) : aclshmemi_memory_manager->release(ptr);
    if (ret != 0) {
        SHM_LOG_ERROR("release failed: " << ret);
    }

    SHM_LOG_DEBUG("aclshmemx_free " << ret);
}
