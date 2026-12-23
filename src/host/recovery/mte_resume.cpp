/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "recovery/mte_resume.h"

#include <cstddef>

#include "dl_acl_api.h"
#include "entity/mem_entity_def.h"
#include "entity/mem_entity_entry.h"
#include "entity/mem_entity_factory.h"
#include "init/shmemi_init.h"
#include "shmemi_host_common.h"
#include "team/shmemi_team.h"

namespace shm {
namespace recovery {

static bool hybm_check_address_in_entity(hybm_entity_t handle, const void* ptr, uint64_t length)
{
    auto entity = MemEntityFactory::Instance().FindEngineByPtr(handle);
    return entity && entity->CheckAddressInEntity(ptr, length);
}

int32_t validate_mte_for_resume(
    uint64_t instance_id, const aclshmem_device_host_state_t& state, const aclshmem_host_state_t& host_state,
    const entity_member* entity_elem)
{
    if (entity_elem == nullptr || entity_elem->hbm_entity == nullptr || entity_elem->hbm_gva == nullptr) {
        SHM_LOG_ERROR("[RESUME][MTE] instance=" << instance_id << " missing HBM entity or GVA mapping.");
        return ACLSHMEM_INNER_ERROR;
    }
    if (state.heap_base == nullptr || state.heap_size == 0U || state.npes <= 0 || state.npes > ACLSHMEM_MAX_PES ||
        state.mype < 0 || state.mype >= state.npes) {
        SHM_LOG_ERROR("[RESUME][MTE] instance=" << instance_id << " invalid heap or rank metadata.");
        return ACLSHMEM_INNER_ERROR;
    }
    if (state.sync_pool == 0U || state.sync_counter == 0U || state.core_sync_pool == 0U ||
        state.core_sync_counter == 0U || state.signal_addr == 0U) {
        SHM_LOG_ERROR("[RESUME][MTE] instance=" << instance_id << " library-private sync/signal buffers invalid.");
        return ACLSHMEM_INNER_ERROR;
    }

    // Confirm local default stream is quiesced before inspecting/mutating state.
    if (host_state.default_stream != nullptr) {
        const int32_t sync_ret = DlAclApi::AclrtSynchronizeStream(host_state.default_stream);
        if (sync_ret != ACLSHMEM_SUCCESS) {
            SHM_LOG_ERROR(
                "[RESUME][MTE] instance=" << instance_id
                                          << " default stream synchronize failed before resume, ret=" << sync_ret);
            return ACLSHMEM_INNER_ERROR;
        }
    }

    // Check the recorded local heap address range; mapping validity is a caller precondition.
    // For user-buffer heaps (multi-segment layout), validate each registered user segment and the
    // library-owned tail segment (containing sync_pool) individually since ResolveUserBufferHeapRange
    // requires each query to stay within a single segment.
    if (entity_elem->user_buffer_heap_input != nullptr) {
        const auto* base_bytes = static_cast<const uint8_t*>(state.heap_base);
        for (const auto& entry : entity_elem->user_buffer_heap_input->entries) {
            if (entry.size == 0U || entry.segment_offset > state.heap_size ||
                entry.size > state.heap_size - entry.segment_offset ||
                !hybm_check_address_in_entity(entity_elem->hbm_entity, base_bytes + entry.segment_offset, entry.size)) {
                SHM_LOG_ERROR(
                    "[RESUME][MTE] instance=" << instance_id << " user-buffer segment no longer valid in entity.");
                return ACLSHMEM_INNER_ERROR;
            }
        }
        const size_t signal_bytes = aclshmemi_signal_region_size(state.npes);
        if (!hybm_check_address_in_entity(
                entity_elem->hbm_entity, reinterpret_cast<const void*>(state.sync_pool), SYNC_POOL_SIZE) ||
            !hybm_check_address_in_entity(
                entity_elem->hbm_entity, reinterpret_cast<const void*>(state.sync_counter), SYNC_COUNTERS_SIZE) ||
            !hybm_check_address_in_entity(
                entity_elem->hbm_entity, reinterpret_cast<const void*>(state.signal_addr), signal_bytes)) {
            SHM_LOG_ERROR(
                "[RESUME][MTE] instance=" << instance_id << " sync or signal range is invalid in user-buffer entity.");
            return ACLSHMEM_INNER_ERROR;
        }
    } else if (!hybm_check_address_in_entity(entity_elem->hbm_entity, state.heap_base, state.heap_size)) {
        SHM_LOG_ERROR("[RESUME][MTE] instance=" << instance_id << " local symmetric heap no longer valid in entity.");
        return ACLSHMEM_INNER_ERROR;
    }

    // Check cached peer addresses are present; this does not prove their mappings remain valid.
    if (state.p2p_device_heap_base == nullptr) {
        SHM_LOG_ERROR("[RESUME][MTE] instance=" << instance_id << " p2p_device_heap_base table is null.");
        return ACLSHMEM_INNER_ERROR;
    }
    for (int32_t pe = 0; pe < state.npes; ++pe) {
        if ((state.topo_list[pe] & ACLSHMEM_TRANSPORT_MTE) == 0U) {
            continue;
        }
        if (state.p2p_device_heap_base[pe] == nullptr) {
            SHM_LOG_ERROR("[RESUME][MTE] instance=" << instance_id << " missing P2P heap base for MTE peer=" << pe);
            return ACLSHMEM_INNER_ERROR;
        }
    }

    // Verify device-side HybmDeviceMeta for entity_id = instance_id << 1 matches host expectations.
    const uint64_t entity_id = instance_id << 1U;
    const uint64_t meta_dev_addr =
        hybm_get_meta_base() + HYBM_DEVICE_GLOBAL_META_SIZE + entity_id * HYBM_DEVICE_PRE_META_SIZE;
    HybmDeviceMeta dev_meta{};
    const int32_t copy_ret = DlAclApi::AclrtMemcpy(
        &dev_meta, sizeof(dev_meta), reinterpret_cast<const void*>(meta_dev_addr), sizeof(dev_meta),
        ACL_MEMCPY_DEVICE_TO_HOST);
    if (copy_ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("[RESUME][MTE] instance=" << instance_id << " failed to read HybmDeviceMeta, ret=" << copy_ret);
        return ACLSHMEM_INNER_ERROR;
    }
    if (dev_meta.entityId != entity_id || dev_meta.rankId != static_cast<uint32_t>(state.mype) ||
        dev_meta.rankSize != static_cast<uint32_t>(state.npes) || dev_meta.symmetricSize == 0U) {
        SHM_LOG_ERROR(
            "[RESUME][MTE] instance=" << instance_id << " HybmDeviceMeta mismatch: dev_entity=" << dev_meta.entityId
                                      << " dev_rank=" << dev_meta.rankId << " dev_size=" << dev_meta.rankSize
                                      << " dev_sym=" << dev_meta.symmetricSize);
        return ACLSHMEM_INNER_ERROR;
    }

    return ACLSHMEM_SUCCESS;
}

int32_t reset_mte_for_resume(
    uint64_t instance_id, const aclshmem_device_host_state_t& state, const aclshmem_host_state_t& host_state)
{
    // Reset library-private team sync pool (both even and odd generation banks), sync counters,
    // intra-NPU core sync pool/counter, and instance-0 team exchange rounds/buffer.
    int32_t ret = aclshmemi_team_reset_for_resume(instance_id);
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("[RESUME][MTE] instance=" << instance_id << " failed to reset team sync state, ret=" << ret);
        return ret;
    }

    // Reset library-private signal buffer to initial zero value.
    const size_t signal_bytes = aclshmemi_signal_region_size(state.npes);
    ret = DlAclApi::AclrtMemset(reinterpret_cast<void*>(state.signal_addr), signal_bytes, 0, signal_bytes);
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("[RESUME][MTE] instance=" << instance_id << " failed to reset signal_addr, ret=" << ret);
        return ACLSHMEM_INNER_ERROR;
    }

    if (host_state.default_stream != nullptr) {
        ret = DlAclApi::AclrtSynchronizeStream(host_state.default_stream);
        if (ret != ACLSHMEM_SUCCESS) {
            SHM_LOG_ERROR(
                "[RESUME][MTE] instance=" << instance_id << " stream sync after MTE reset failed, ret=" << ret);
            return ACLSHMEM_INNER_ERROR;
        }
    }

    return ACLSHMEM_SUCCESS;
}

} // namespace recovery
} // namespace shm
