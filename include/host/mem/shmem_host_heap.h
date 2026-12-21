/**
 * @cond IGNORE_COPYRIGHT
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * @endcond
 */
#ifndef SHMEM_HOST_HEAP_H
#define SHMEM_HOST_HEAP_H

#include "host/shmem_host_def.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Flags indicating where an address returned by a successful HOST_SIDE allocation is valid.
 * @note A flag does not guarantee that all data transfer methods on that side support the address.
 */
enum aclshmem_mem_access_t : uint32_t {
    ACLSHMEM_MEM_ACCESS_NONE = 0,
    ACLSHMEM_MEM_ACCESS_HOST = 1U << 0,   ///< The CPU can directly dereference the returned address.
    ACLSHMEM_MEM_ACCESS_DEVICE = 1U << 1, ///< The device can access the address through supported operations.
};

/**
 * @brief Query access to HOST_SIDE allocation addresses in the active instance.
 * @param access [out] Bitwise OR of aclshmem_mem_access_t flags, or NONE if HOST_SIDE is disabled.
 * @return ACLSHMEM_SUCCESS, ACLSHMEM_INVALID_PARAM for a null output, ACLSHMEM_NOT_INITED before
 *         initialization, or an error if the instance or heap is in a failed state.
 * @note This local query does not allocate memory or guarantee allocation success or PE reachability.
 *       Synchronize with instance changes, heap setup and teardown. Currently Fabric VMM returns
 *       HOST | DEVICE. PCIe returns DEVICE only and supports explicit AIV MTE within one local pool.
 *       PCIe aliases do not support scalar p/g or aclrtMemcpy.
 * @note Callers must select a transfer method supported by the mapping and target PE.
 *       Data plane APIs do not enforce all access restrictions at runtime.
 */
ACLSHMEM_HOST_API int aclshmemx_get_host_heap_access(uint32_t* access);

/**
 * @brief allocate <i>size</i> bytes and returns a pointer to the allocated memory. The memory is not initialized.
 *        If <i>size</i> is 0, then <b>aclshmem_malloc()</b> returns NULL.
 *
 * @param size             [in] bytes to be allocated
 * @return pointer to the allocated memory.
 */
ACLSHMEM_HOST_API void* aclshmem_malloc(size_t size);
#define shmem_malloc aclshmem_malloc

/**
 * @brief allocate memory for an array of <i>nmemb</i> elements of <i>size</i> bytes each and returns a pointer to the
 *        allocated memory. The memory is set to zero. If <i>nmemb</i> or <i>size</i> is 0, then
 * <b>aclshmem_calloc()</b> returns either NULL.
 *
 * @param nmemb            [in] elements count
 * @param size             [in] each element size in bytes
 * @return pointer to the allocated memory.
 */
ACLSHMEM_HOST_API void* aclshmem_calloc(size_t nmemb, size_t size);
#define shmem_calloc aclshmem_calloc

/**
 * @brief allocate <i>size</i> bytes and returns a pointer to the allocated memory. The memory address will be a
 *        multiple of <i>alignment</i>, which must be a power of two.
 *
 * @param alignment        [in] memory address alignment
 * @param size             [in] bytes allocated
 * @return pointer to the allocated memory.
 */
ACLSHMEM_HOST_API void* aclshmem_align(size_t alignment, size_t size);
#define shmem_align aclshmem_align

/**
 * @brief Free the memory space pointed to by <i>ptr</i>, which must have been returned by a previous call to
 *       <b>aclshmem_malloc()</b>, <b>aclshmem_calloc()</b> or <b>aclshmem_align()</b>. If <i>ptr</i> is NULL,
 *       no operation is performed.
 * @param ptr              [in] point to memory block to be free.
 */
ACLSHMEM_HOST_API void aclshmem_free(void* ptr);
#define shmem_free aclshmem_free

/**
 * @brief Allocates a block of ACLSHMEM symmetric memory, the data in this memory is uninitialized
 *
 * @param size          [in] Memory allocation size (in bytes)
 * @param mem_type      [in] Allocation location of symmetric memory (Host/Device)
 * @return Pointer to the symmetric memory
 * @note With the PCIe HOST_SIDE backend, all PEs in the instance must call this function in matching
 *       collective order with the same size. This also applies to calloc and align, including count
 *       and alignment. Debug builds compare requests across PEs. In Release, mismatched arguments
 *       may block peers or break heap symmetry. If all PEs complete the status exchange and any PE
 *       reports an allocation failure, all PEs return NULL and release any blocks obtained.
 *       The result is a device alias for explicit AIV MTE operations within one local shared pool.
 *       Do not dereference the alias on the CPU or use it with aclrtMemcpy or scalar p/g.
 *       Before issuing a transfer, verify that both PEs belong to the same pool. Pool members
 *       must have contiguous PE IDs, read the same host Linux boot ID, and have read/write
 *       access to the same POSIX shared memory object, including across containers.
 *       Complete MTE operations and the issuing stream before handing off the data or freeing the allocation.
 *
 */
ACLSHMEM_HOST_API void* aclshmemx_malloc(size_t size, aclshmem_mem_type_t mem_type = DEVICE_SIDE);

/**
 * @brief Allocates a block of SHMEM symmetric memory and initializes all content to zero
 * @note With the PCIe HOST_SIDE backend, all PEs in the instance must call this function in matching
 *       collective order with the same valid count and size. If all PEs complete the status exchange
 *       and any PE reports an allocation or zeroing failure, all PEs return NULL and release any blocks
 *       obtained. For use of the returned address, see aclshmemx_malloc().
 *
 * @param count         [in] Number of elements
 * @param size          [in] Number of bytes occupied by each element
 * @param mem_type      [in] Allocation location of symmetric memory (Host/Device)
 * @return Pointer to the symmetric memory
 */
ACLSHMEM_HOST_API void* aclshmemx_calloc(size_t count, size_t size, aclshmem_mem_type_t mem_type = DEVICE_SIDE);

/**
 * @brief Allocates a block of SHMEM symmetric memory with alignment to the specified length
 * @note With the PCIe HOST_SIDE backend, all PEs in the instance must call this function in matching
 *       collective order with the same alignment and size. Alignment must be a power of two no greater
 *       than 4096 bytes. Invalid alignment is rejected locally. If all PEs complete the status exchange
 *       and any PE reports allocation failure, all PEs return NULL and release any blocks obtained.
 *       For use of the returned address, see aclshmemx_malloc().
 *
 * @param alignment     [in] Alignment length (in bytes)
 * @param size          [in] Memory allocation size (in bytes)
 * @param mem_type      [in] Allocation location of symmetric memory (Host/Device)
 * @return Pointer to the symmetric memory
 */
ACLSHMEM_HOST_API void* aclshmemx_align(size_t alignment, size_t size, aclshmem_mem_type_t mem_type = DEVICE_SIDE);

/**
 * @brief Frees the allocated symmetric memory
 *
 * @param ptr           [in] Pointer to the memory to be freed
 * @param mem_type      [in] Allocation location of the symmetric memory (Host/Device)
 * @note For PCIe HOST_SIDE, complete outstanding accesses first. All PEs must collectively free
 *       the same live allocation using their local base pointers, or all pass NULL for a no-op.
 *       Debug builds check allocation offsets. In Release, invalid or mismatched pointers (including
 *       a mix of NULL and non-NULL) may block peers or break heap symmetry.
 */
ACLSHMEM_HOST_API void aclshmemx_free(void* ptr, aclshmem_mem_type_t mem_type = DEVICE_SIDE);

/**
 * @brief Returns the start address (heap_base) of the local symmetric memory heap.
 *        DEVICE_SIDE returns the device heap base after successful ACLSHMEM initialization.
 *        HOST_SIDE returns the device-facing base of the host-backed heap, which is created lazily
 *        on the first HOST_SIDE allocation. Query after the first successful HOST_SIDE allocation.
 *
 * @param mem_type      [in] Allocation location of symmetric memory (Host/Device)
 * @return Local heap base, or NULL if ACLSHMEM is uninitialized or the selected heap is unavailable.
 * @note Concurrent reads are supported while the selected heap is stable. Callers must synchronize
 *       HOST_SIDE queries with first-time heap setup and rollback, and all queries with finalization.
 * @note Remote visibility: The returned address is local-only, not directly accessible by remote PEs.
 */
ACLSHMEM_HOST_API void* aclshmemx_get_heap_base(aclshmem_mem_type_t mem_type = DEVICE_SIDE);

/**
 * @brief Translate a pointer in a caller-provided source buffer to the corresponding local symmetric pointer.
 *
 * The query uses the current active ACLSHMEM instance initialized by aclshmemx_init_attr_with_buffers(). An interior
 * source pointer retains its byte offset within the matching source buffer. The result identifies the same byte in
 * the local symmetric heap and can be used as a local symmetric-address argument to SHMEM APIs.
 *
 * @param local_ptr [in] Pointer in one of the source intervals supplied during initialization.
 * @return The corresponding local symmetric pointer, or NULL if no active user-buffer-heap instance or interval
 *         matches local_ptr.
 * @note Execution domain: Host only. This query is non-collective and does not perform communication.
 * @note Thread safety: Concurrent read-only queries are supported after initialization. Do not race this call with
 *       finalization of the active instance.
 */
ACLSHMEM_HOST_API void* aclshmemx_get_buffer_ptr(const void* local_ptr);

#ifdef __cplusplus
}
#endif
#endif
