/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <new>
#include "transport_manager.h"

#include "shmemi_logger.h"
#include "mem_entity_inter.h"
#include "dl_api.h"
#include "dl_hal_api.h"
#include "dl_acl_api.h"
#include "dl_comm_def.h"
#include "devmm_svm_gva.h"
#include "devmm_cmd.h"
#include "hybm_ex_info_transfer.h"
#include "mem_entity_factory.h"
#include "mem_entity_def.h"
#include "acl/acl.h"
#include "acl/acl_rt.h"

#include "runtime/kernel.h"
#include "runtime/mem.h"
#include "runtime/dev.h"
#include "runtime/rt_ffts.h"

#include "host_device/shmemi_host_meta.h"
#include "mem_entity_entry.h"

using namespace shm;

namespace {
static uint64_t g_baseAddr = 0ULL;
bool initialized = false;
int32_t inited_device_id = -1;
int32_t initedLogicDeviceId = -1;
drv_mem_handle_t* alloc_handle = nullptr;
AscendSocType soc_type = ASCEND_UNKNOWN;

std::mutex initMutex;
bool dynamicMeta = false;
// Keep failed cleanup reachable even after its instance/backend is destroyed.
bool metaCleanupPending = false;
bool fixedMetaModern = false;
bool fixedMetaMapped = false;
bool fixedMetaGvaAllocated = false;

int32_t CleanupMetaLocked()
{
    // Callers hold initMutex and have either an active or pending arena.
    int32_t current = -1;
    int ret = aclrtGetDevice(&current);
    if (ret != ACL_SUCCESS) {
        SHM_LOG_ERROR("cannot query device to retire dynamic meta, ACL ret=" << ret);
        return ACLSHMEM_INNER_ERROR;
    }
    if (current != inited_device_id) {
        SHM_LOG_ERROR("cannot retire dynamic meta on device " << current << "; expected " << inited_device_id);
        return ACLSHMEM_INNER_ERROR;
    }
    // As with other SHMEM resources, callers must finish all users before finalize.
    ret = aclrtSynchronizeDevice();
    if (ret == ACL_SUCCESS)
        ret = aclshmemi_meta_publish(0);
    if (ret == ACL_SUCCESS)
        ret = aclrtFree(reinterpret_cast<void*>(g_baseAddr));
    if (ret != ACL_SUCCESS) {
        SHM_LOG_ERROR(
            "cannot retire dynamic meta memory; retry init/finalize on device " << inited_device_id << ", ret=" << ret);
        return ret > ACL_SUCCESS ? ACLSHMEM_INNER_ERROR : ret;
    }
    g_baseAddr = 0;
    initialized = false;
    metaCleanupPending = false;
    dynamicMeta = false;
    return ACLSHMEM_SUCCESS;
}

int32_t CleanupFixedMetaLocked()
{
    int32_t firstErr = ACLSHMEM_SUCCESS;
    auto recordErr = [&](int32_t ret, const char* op) {
        if (ret == ACLSHMEM_SUCCESS) {
            return;
        }
        SHM_LOG_ERROR(op << " failed, ret=" << ret);
        if (firstErr == ACLSHMEM_SUCCESS) {
            firstErr = ACLSHMEM_INNER_ERROR;
        }
    };

    if (fixedMetaModern) {
        if (fixedMetaMapped) {
            const int ret = shm::DlHalApi::HalMemUnmap(reinterpret_cast<void*>(HYBM_DEVICE_META_ADDR));
            SHM_LOG_INFO("unmap meta info res: " << ret);
            if (ret == ACLSHMEM_SUCCESS) {
                fixedMetaMapped = false;
            } else {
                recordErr(ret, "HalMemUnmap meta info");
            }
        }
        if (!fixedMetaMapped && alloc_handle != nullptr) {
            const int ret = shm::DlHalApi::HalMemRelease(alloc_handle);
            SHM_LOG_INFO("release meta memory handle res: " << ret);
            if (ret == ACLSHMEM_SUCCESS) {
                alloc_handle = nullptr;
            } else {
                recordErr(ret, "HalMemRelease meta memory handle");
            }
        }
        if (!fixedMetaMapped && g_baseAddr != 0ULL) {
            const int ret = shm::DlHalApi::HalMemAddressFree(reinterpret_cast<void*>(g_baseAddr));
            SHM_LOG_INFO("free meta memory res: " << ret);
            if (ret == ACLSHMEM_SUCCESS) {
                g_baseAddr = 0ULL;
            } else {
                recordErr(ret, "HalMemAddressFree meta memory");
            }
        }
        if (fixedMetaMapped || alloc_handle != nullptr || g_baseAddr != 0ULL) {
            metaCleanupPending = true;
            return firstErr != ACLSHMEM_SUCCESS ? firstErr : ACLSHMEM_INNER_ERROR;
        }
    } else {
        if (fixedMetaGvaAllocated) {
            const int ret = drv::HalGvaFree(HYBM_DEVICE_META_ADDR, HYBM_DEVICE_INFO_SIZE);
            SHM_LOG_INFO("free legacy meta memory res: " << ret);
            if (ret == ACLSHMEM_SUCCESS) {
                fixedMetaGvaAllocated = false;
            } else {
                recordErr(ret, "HalGvaFree meta memory");
            }
        }
        if (!fixedMetaGvaAllocated && g_baseAddr != 0ULL) {
            const int ret = drv::HalGvaUnreserveMemory(g_baseAddr);
            SHM_LOG_INFO("unreserve legacy meta memory res: " << ret);
            if (ret == ACLSHMEM_SUCCESS) {
                g_baseAddr = 0ULL;
            } else {
                recordErr(ret, "HalGvaUnreserveMemory meta memory");
            }
        }
        if (fixedMetaGvaAllocated || g_baseAddr != 0ULL) {
            metaCleanupPending = true;
            return firstErr != ACLSHMEM_SUCCESS ? firstErr : ACLSHMEM_INNER_ERROR;
        }
    }

    fixedMetaModern = false;
    initialized = false;
    metaCleanupPending = false;
    SHM_LOG_INFO("uninitialize GVA memory return: " << ACLSHMEM_SUCCESS);
    return ACLSHMEM_SUCCESS;
}

int32_t CleanupPendingMetaLocked() { return dynamicMeta ? CleanupMetaLocked() : CleanupFixedMetaLocked(); }
} // namespace

int32_t hybm_retry_pending_meta(void)
{
    std::unique_lock<std::mutex> lockGuard{initMutex};
    return metaCleanupPending ? CleanupPendingMetaLocked() : ACLSHMEM_SUCCESS;
}

int32_t aclshmemi_get_init_device_id() { return inited_device_id; }

uint64_t hybm_get_meta_base(void) { return dynamicMeta ? g_baseAddr : HYBM_DEVICE_META_ADDR; }

static inline int hybm_load_library()
{
    auto ret = shm::DlApi::LoadLibrary();
    SHM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "load library from path failed: " << ret);
    return 0;
}

static inline int32_t init_meta_memory_for_modern(void** globalMemoryBase, size_t allocSize)
{
    size_t alignSize = ALIGN_UP(allocSize, DEVMM_HEAP_SIZE);
    uint64_t va = (HYBM_DEVICE_VA_START + HYBM_DEVICE_VA_SIZE - DEVMM_HEAP_SIZE) - alignSize;
    auto ret = shm::DlHalApi::HalMemAddressReserve(globalMemoryBase, alignSize, 0, reinterpret_cast<void*>(va), 0);
    if (ret != 0) {
        shm::DlApi::CleanupLibrary();
        SHM_LOG_ERROR("prepare virtual memory size(" << alignSize << ") failed. ret: " << ret);
        return ACLSHMEM_MALLOC_FAILED;
    }
    drv_mem_prop memprop;
    memprop.side = MEM_DEV_SIDE;
    memprop.devid = initedLogicDeviceId;
    memprop.module_id = 0;
    memprop.pg_type = MEM_NORMAL_PAGE_TYPE;
    memprop.mem_type = MEM_HBM_TYPE;
    memprop.reserve = 0;
    ret = shm::DlHalApi::HalMemCreate(&alloc_handle, allocSize, &memprop, 0);
    if (ret != ACLSHMEM_SUCCESS) {
        shm::DlHalApi::HalMemAddressFree(*globalMemoryBase);
        shm::DlApi::CleanupLibrary();
        SHM_LOG_ERROR("HalMemCreate failed: " << ret);
        return ACLSHMEM_DL_FUNC_FAILED;
    }
    ret = shm::DlHalApi::HalMemMap(reinterpret_cast<void*>(HYBM_DEVICE_META_ADDR), allocSize, 0, alloc_handle, 0);
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("HalMemMap failed: " << ret);
        shm::DlHalApi::HalMemRelease(alloc_handle);
        shm::DlHalApi::HalMemAddressFree(*globalMemoryBase);
        shm::DlApi::CleanupLibrary();
        alloc_handle = nullptr;
        return ACLSHMEM_DL_FUNC_FAILED;
    }
    return ACLSHMEM_SUCCESS;
}

static inline int32_t init_meta_memory_for_legacy(void** globalMemoryBase, size_t allocSize, uint64_t flags)
{
    drv::DevmmInitialize(initedLogicDeviceId, shm::DlHalApi::GetFd());
    auto ret = drv::HalGvaReserveMemory((uint64_t*)globalMemoryBase, allocSize, initedLogicDeviceId, flags);
    if (ret != ACLSHMEM_SUCCESS) {
        shm::DlApi::CleanupLibrary();
        SHM_LOG_ERROR("initialize mete memory with size: " << allocSize << ", flag: " << flags << " failed: " << ret);
        return ACLSHMEM_INNER_ERROR;
    }
    ret = drv::HalGvaAlloc(HYBM_DEVICE_META_ADDR, allocSize, 0);
    if (ret != ACLSHMEM_SUCCESS) {
        int32_t hal_ret = drv::HalGvaUnreserveMemory((uint64_t)*globalMemoryBase);
        shm::DlApi::CleanupLibrary();
        SHM_LOG_ERROR("HalGvaAlloc hybm meta memory failed: " << ret << ", un-reserve memory " << hal_ret);
        return ACLSHMEM_MALLOC_FAILED;
    }
    return ACLSHMEM_SUCCESS;
}

int32_t hybm_init_with_meta_mode(int32_t deviceId, uint64_t flags, bool dynamic)
{
    std::unique_lock<std::mutex> lockGuard{initMutex};
    if (metaCleanupPending) {
        int ret = CleanupPendingMetaLocked();
        if (ret != ACLSHMEM_SUCCESS)
            return ret;
    }
    if (initialized) {
        SHM_LOG_ERROR("meta allocation is still active; retire it before initializing again");
        return ACLSHMEM_INNER_ERROR;
    }
    SHM_LOG_ERROR_RETURN_IT_IF_NOT_OK(HalGvaPrecheck(), "the current version of ascend driver does not support!");
    SHM_LOG_ERROR_RETURN_IT_IF_NOT_OK(hybm_load_library(), "load library failed");
    auto ret = shm::DlAclApi::RtGetLogicDevIdByUserDevId(deviceId, &initedLogicDeviceId);
    if (ret != 0 || initedLogicDeviceId < 0) {
        shm::DlApi::CleanupLibrary();
        SHM_LOG_ERROR("fail to get logic device id " << deviceId << ", ret=" << ret);
        return ACLSHMEM_INNER_ERROR;
    }
    SHM_LOG_INFO("success to get logic device user id=" << deviceId << ", logic deviceId = " << initedLogicDeviceId);
    ret = shm::DlAclApi::AclrtSetDevice(deviceId);
    if (ret != ACLSHMEM_SUCCESS) {
        shm::DlApi::CleanupLibrary();
        SHM_LOG_ERROR("set device id to be " << deviceId << " failed: " << ret);
        return ACLSHMEM_INNER_ERROR;
    }

    void* globalMemoryBase = nullptr;
    size_t allocSize = HYBM_DEVICE_INFO_SIZE; // 申请meta空间
    soc_type = shm::DlApi::GetAscendSocType();
    if (dynamic) {
        if (!shm::DlAclApi::HasAclrtGetSymbolAddress()) {
            SHM_LOG_ERROR("Dynamic metadata requires aclrtGetSymbolAddress in the loaded ACL library.");
            shm::DlApi::CleanupLibrary();
            return ACLSHMEM_NOT_SUPPORTED;
        }
        // Legacy data-heap mappers still need the device/fd setup even though
        // metadata itself no longer uses the legacy GVA allocation path.
        if (soc_type != AscendSocType::ASCEND_950 && aclshmemi_get_gva_version() != HYBM_GVA_V4) {
            drv::DevmmInitialize(initedLogicDeviceId, shm::DlHalApi::GetFd());
        }
        ret = aclrtMalloc(&globalMemoryBase, allocSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            SHM_LOG_ERROR("cannot allocate dynamic meta memory, size=" << allocSize << ", ret=" << ret);
            shm::DlApi::CleanupLibrary();
            return ACLSHMEM_MALLOC_FAILED;
        }
        // Record ownership immediately, including memset/publication failures.
        // The instance/backend may be destroyed by its init rollback guard.
        g_baseAddr = reinterpret_cast<uint64_t>(globalMemoryBase);
        initialized = true;
        dynamicMeta = true;
        metaCleanupPending = true;
        inited_device_id = deviceId;
        ret = aclrtMemset(globalMemoryBase, allocSize, 0, allocSize);
        if (ret == ACL_SUCCESS) {
            ret = aclshmemi_meta_publish(g_baseAddr);
        } else {
            SHM_LOG_ERROR("cannot zero dynamic meta memory, ACL ret=" << ret);
            ret = ACLSHMEM_INNER_ERROR;
        }
        if (ret != ACL_SUCCESS) {
            const int cleanup = CleanupMetaLocked();
            if (cleanup == ACLSHMEM_SUCCESS) {
                shm::DlApi::CleanupLibrary();
                return ret;
            }
            SHM_LOG_ERROR("dynamic meta cleanup pending: init status=" << ret << ", cleanup status=" << cleanup);
            return cleanup;
        }
        metaCleanupPending = false;
    } else {
        const bool modern = (soc_type == AscendSocType::ASCEND_950) || (aclshmemi_get_gva_version() == HYBM_GVA_V4);
        if (modern) {
            ret = init_meta_memory_for_modern(&globalMemoryBase, allocSize);
        } else {
            ret = init_meta_memory_for_legacy(&globalMemoryBase, allocSize, flags);
        }
        if (ret != ACLSHMEM_SUCCESS)
            return ret;
        inited_device_id = deviceId;
        initialized = true;
        dynamicMeta = false;
        fixedMetaModern = modern;
        fixedMetaMapped = modern;
        fixedMetaGvaAllocated = !modern;
        g_baseAddr = reinterpret_cast<uint64_t>(globalMemoryBase);
    }
    SHM_LOG_INFO("hybm_init end device id " << deviceId << ", logic device id " << initedLogicDeviceId);
    SHM_LOG_INFO("hybm init successfully.");
    return 0;
}

HYBM_API int32_t hybm_init(int32_t deviceId, uint64_t flags)
{
    return hybm_init_with_meta_mode(deviceId, flags, false);
}

int32_t hybm_uninit_with_status(void)
{
    std::unique_lock<std::mutex> lockGuard{initMutex};
    if (!initialized && !metaCleanupPending) {
        SHM_LOG_WARN("hybm not initialized.");
        return ACLSHMEM_SUCCESS;
    }
    metaCleanupPending = true;
    return CleanupPendingMetaLocked();
}

HYBM_API void hybm_uninit(void) { (void)hybm_uninit_with_status(); }

HYBM_API hybm_entity_t hybm_create_entity(uint16_t id, const hybm_options* options, uint32_t flags)
{
    hybm_entity_t entity = nullptr;
    if (hybm_create_entity_with_transport_options(id, options, nullptr, flags, entity) != ACLSHMEM_SUCCESS) {
        if (entity != nullptr) {
            const auto status = hybm_destroy_entity(entity, flags);
            if (status != ACLSHMEM_SUCCESS) {
                SHM_LOG_ERROR("entity initialization rollback failed: " << status);
            }
        }
        return nullptr;
    }
    return entity;
}

int32_t hybm_create_entity_with_transport_options(
    uint16_t id, const hybm_options* options, const transport::TransportOptions* transport_options, uint32_t flags,
    hybm_entity_t& result)
{
    auto& factory = shm::MemEntityFactory::Instance();
    auto entity = factory.GetOrCreateEngine(id, flags);
    if (entity == nullptr) {
        SHM_LOG_ERROR("create entity failed.");
        return ACLSHMEM_SMEM_ERROR;
    }

    // The caller owns cleanup even when Initialize only partially succeeds.
    result = entity.get();
    return entity->Initialize(options, transport_options);
}

int32_t hybm_get_transport_device_info(hybm_entity_t e, shm::transport::TransportDeviceInfo& out)
{
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    if (entity == nullptr) {
        return ACLSHMEM_INVALID_PARAM;
    }
    out = entity->GetTransportDeviceInfo();
    return ACLSHMEM_SUCCESS;
}

HYBM_API int32_t hybm_destroy_entity(hybm_entity_t e, uint32_t flags)
{
    SHM_ASSERT_RETURN(e != nullptr, ACLSHMEM_INVALID_PARAM);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);
    ACLSHMEM_CHECK_RET(entity->UnInitialize());
    shm::MemEntityFactory::Instance().RemoveEngine(e);
    return ACLSHMEM_SUCCESS;
}

HYBM_API int32_t hybm_reserve_mem_space(hybm_entity_t e, uint32_t flags, void** reservedMem)
{
    SHM_ASSERT_RETURN(e != nullptr, ACLSHMEM_INVALID_PARAM);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);
    SHM_ASSERT_RETURN(reservedMem != nullptr, ACLSHMEM_INVALID_PARAM);
    return entity->ReserveMemorySpace(reservedMem);
}

HYBM_API int32_t hybm_unreserve_mem_space(hybm_entity_t e, uint32_t flags, void* reservedMem)
{
    SHM_ASSERT_RETURN(e != nullptr, ACLSHMEM_INVALID_PARAM);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);
    return entity->UnReserveMemorySpace();
}

HYBM_API void* hybm_get_memory_ptr(hybm_entity_t e, hybm_mem_type mType)
{
    auto entity = static_cast<shm::MemEntity*>(e);
    SHM_ASSERT_RETURN(entity != nullptr, nullptr);
    return entity->GetReservedMemoryPtr(mType);
}

int32_t hybm_prepare_host_access(hybm_entity_t e)
{
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    return entity == nullptr ? ACLSHMEM_INVALID_PARAM : entity->PrepareHostAccess();
}

HYBM_API hybm_mem_slice_t hybm_alloc_local_memory(hybm_entity_t e, hybm_mem_type mType, uint64_t size, uint32_t flags)
{
    SHM_ASSERT_RETURN(e != nullptr, nullptr);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, nullptr);
    hybm_mem_slice_t slice;
    auto ret = entity->AllocLocalMemory(size, mType, flags, slice);
    if (ret != 0) {
        SHM_LOG_ERROR("allocate slice with size: " << size << " failed: " << ret);
        return nullptr;
    }

    return slice;
}

HYBM_API int32_t hybm_free_local_memory(hybm_entity_t e, hybm_mem_slice_t slice, uint32_t count, uint32_t flags)
{
    SHM_ASSERT_RETURN(e != nullptr, ACLSHMEM_INVALID_PARAM);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);
    SHM_ASSERT_RETURN(slice != nullptr, ACLSHMEM_INVALID_PARAM);
    return entity->FreeLocalMemory(slice, flags);
}

HYBM_API hybm_mem_slice_t
hybm_register_local_memory(hybm_entity_t e, hybm_mem_type mType, const void* ptr, uint64_t size, uint32_t flags)
{
    SHM_ASSERT_RETURN(e != nullptr, nullptr);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, nullptr);

    hybm_mem_slice_t slice;
    auto ret = entity->RegisterLocalMemory(ptr, size, flags, slice);
    if (ret != 0) {
        SHM_LOG_ERROR("register slice with size: " << size << " failed: " << ret);
        return nullptr;
    }

    return slice;
}

HYBM_API int32_t hybm_export(hybm_entity_t e, hybm_mem_slice_t slice, uint32_t flags, hybm_exchange_info* exInfo)
{
    SHM_ASSERT_RETURN(e != nullptr, ACLSHMEM_INVALID_PARAM);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);
    SHM_ASSERT_RETURN(exInfo != nullptr, ACLSHMEM_INVALID_PARAM);

    shm::ExchangeInfoWriter writer(exInfo);
    auto ret = entity->ExportExchangeInfo(slice, writer, flags);
    if (ret != 0) {
        SHM_LOG_ERROR("export slices failed: " << ret);
        return ret;
    }

    return ACLSHMEM_SUCCESS;
}

HYBM_API int32_t
hybm_export_user_buffer_heap(hybm_entity_t e, hybm_exchange_info infos[], uint32_t count, uint32_t flags)
{
    SHM_ASSERT_RETURN(e != nullptr, ACLSHMEM_INVALID_PARAM);
    SHM_ASSERT_RETURN(infos != nullptr && count > 0, ACLSHMEM_INVALID_PARAM);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);

    std::vector<shm::ExchangeInfoWriter> writers;
    try {
        writers.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            writers.emplace_back(&infos[i]);
        }
    } catch (const std::bad_alloc&) {
        return ACLSHMEM_MALLOC_FAILED;
    }
    return entity->ExportUserBufferHeap(writers.data(), count, flags);
}

HYBM_API int32_t hybm_export_slice_size(hybm_entity_t e, size_t* size)
{
    SHM_ASSERT_RETURN(e != nullptr, ACLSHMEM_INVALID_PARAM);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);
    SHM_ASSERT_RETURN(size != nullptr, ACLSHMEM_INVALID_PARAM);

    auto ret = entity->GetExportSliceInfoSize(*size);
    return ret;
}

HYBM_API int32_t
hybm_import(hybm_entity_t e, const hybm_exchange_info allExInfo[], uint32_t count, void* addresses[], uint32_t flags)
{
    SHM_ASSERT_RETURN(e != nullptr, ACLSHMEM_INVALID_PARAM);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);
    SHM_ASSERT_RETURN(allExInfo != nullptr, ACLSHMEM_INVALID_PARAM);
    std::vector<shm::ExchangeInfoReader> readers(count);
    for (auto i = 0U; i < count; i++) {
        if (allExInfo[i].descLen > sizeof(allExInfo[i].desc)) {
            SHM_LOG_ERROR(
                "import info(" << i << ") descLen(" << allExInfo[i].descLen << ") exceeds capacity("
                               << sizeof(allExInfo[i].desc) << ").");
            return ACLSHMEM_INVALID_PARAM;
        }
        readers[i].Reset(allExInfo + i);
    }

    return entity->ImportExchangeInfo(readers.data(), count, addresses, flags);
}

HYBM_API int32_t hybm_mmap(hybm_entity_t e, uint32_t flags)
{
    SHM_ASSERT_RETURN(e != nullptr, ACLSHMEM_INVALID_PARAM);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);
    return entity->Mmap();
}

HYBM_API int32_t hybm_entity_reach_types(hybm_entity_t e, uint32_t rank, hybm_data_op_type& reachTypes, uint32_t flags)
{
    auto entity = (shm::MemEntity*)e;
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);

    reachTypes = entity->CanReachDataOperators(rank);
    return ACLSHMEM_SUCCESS;
}

HYBM_API int32_t hybm_get_qp_net_layer(
    hybm_entity_t e, data_op_engine_type_t engine, uint32_t peer, uint32_t qp_idx, uint32_t& net_layer)
{
    auto entity = static_cast<shm::MemEntity*>(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);
    return entity->GetQpNetLayer(engine, peer, qp_idx, net_layer);
}

HYBM_API int32_t hybm_remove_imported(hybm_entity_t e, uint32_t rank, uint32_t flags)
{
    SHM_ASSERT_RETURN(e != nullptr, ACLSHMEM_INVALID_PARAM);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);

    std::vector<uint32_t> ranks = {rank};
    return entity->RemoveImported(ranks);
}

HYBM_API int32_t hybm_set_extra_context(hybm_entity_t e, const void* context, uint32_t size)
{
    SHM_ASSERT_RETURN(e != nullptr, ACLSHMEM_INVALID_PARAM);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);
    SHM_ASSERT_RETURN(context != nullptr, ACLSHMEM_INVALID_PARAM);
    auto ret = entity->SetExtraContext(context, size);
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("SetExtraContext failed, ret: " << ret);
        return ret;
    }
    return ACLSHMEM_SUCCESS;
}

int32_t hybm_close_transport(hybm_entity_t e)
{
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    return entity == nullptr ? ACLSHMEM_INVALID_PARAM : entity->CloseTransport();
}

HYBM_API int32_t hybm_unmap(hybm_entity_t e, uint32_t flags)
{
    SHM_ASSERT_RETURN(e != nullptr, ACLSHMEM_INVALID_PARAM);
    auto entity = shm::MemEntityFactory::Instance().FindEngineByPtr(e);
    SHM_ASSERT_RETURN(entity != nullptr, ACLSHMEM_INVALID_PARAM);
    return entity->Unmap();
}
