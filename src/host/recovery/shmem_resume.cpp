/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "recovery/shmem_resume.h"

#include <array>
#include <new>
#include <vector>
#include "dl_acl_api.h"
#include "entity/mem_entity_factory.h"
#include "init/shmemi_init.h"
#include "init/shmemi_user_buffer_heap.h"
#include "recovery/mte_resume.h"
#include "shmemi_host_common.h"
#include "utils/exception/shmem_exception_report.h"

namespace shm {
namespace recovery {
namespace {
struct Proposal {
    uint64_t instance;
    uint32_t mode;
    uint32_t engines;
    uint32_t udma_qps;
};

struct Peer {
    EntityExportInfo endpoint{};
    SliceExportTransportKey key{};
};

struct UdmaRoute {
    int32_t status;
    uint32_t layer;
};

int32_t capture_udma_routes(uint64_t instance_id, uint32_t qp_count, std::vector<UdmaRoute>& routes)
{
    size_t index = 0;
    for (int32_t peer = 0; peer < g_state.npes; ++peer) {
        if (peer == g_state.mype) {
            continue;
        }
        for (uint32_t qp = 0; qp < qp_count; ++qp) {
            uint32_t layer = 0;
            int32_t ret = init_manager->get_qp_net_layer(instance_id, ACLSHMEM_DATA_OP_UDMA, peer, qp, layer);
            if (ret != ACLSHMEM_SUCCESS && ret != ACLSHMEM_INVALID_VALUE) {
                return ret;
            }
            routes[index++] = {ret, ret == ACLSHMEM_SUCCESS ? layer : 0U};
        }
    }
    return ACLSHMEM_SUCCESS;
}

#if defined(ACLSHMEM_UNIT_TEST)
thread_local RecoveryStatusHook g_recovery_status_hook = nullptr;
#endif

int32_t recovery_status_gate(const char* stage, int32_t status)
{
#if defined(ACLSHMEM_UNIT_TEST)
    status = observe_recovery_stage_for_test(stage, status);
#endif
    const int32_t result = aclshmemi_collective_status_gate(public_resume_status(status), g_state.npes, &g_boot_handle);
    if (result != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("Reconnect stage " << stage << " failed, local=" << status << ", world=" << result);
    }
    return public_resume_status(result);
}

int32_t agree_recovery_plan(Proposal local)
{
    // Protected by the instance mutex. No allocation before the first collective.
    static std::array<Proposal, ACLSHMEM_MAX_PES> proposals{};
    if (g_boot_handle.allgather(&local, proposals.data(), sizeof(local), &g_boot_handle) != 0) {
        return ACLSHMEM_BOOTSTRAP_ERROR;
    }
    for (int pe = 0; pe < g_state.npes; ++pe) {
        const auto& other = proposals[pe];
        if (other.instance != local.instance || other.mode != local.mode || other.engines != local.engines ||
            other.udma_qps != local.udma_qps) {
            return ACLSHMEM_INVALID_PARAM;
        }
    }
    return ACLSHMEM_SUCCESS;
}

int32_t prepare_reconnect_peers(const std::vector<Peer>& peers, transport::HybmTransPrepareOptions& options)
try {
    for (size_t rank = 0; rank < peers.size(); ++rank) {
        const auto& peer = peers[rank];
        if (peer.endpoint.rankId != rank || peer.key.rankId != rank || !peer.key.address ||
            peer.endpoint.version != EXPORT_INFO_VERSION || peer.endpoint.magic != ENTITY_EXPORT_INFO_MAGIC ||
            peer.key.magic != HBM_SLICE_EXPORT_INFO_MAGIC || peer.endpoint.nic[sizeof(peer.endpoint.nic) - 1] != 0) {
            return ACLSHMEM_INNER_ERROR;
        }
        auto& target = options.options[rank];
        target.nic = peer.endpoint.nic;
        target.role = static_cast<hybm_role_type>(peer.endpoint.role);
        target.memKeys.emplace_back(peer.key.key);
    }
    return ACLSHMEM_SUCCESS;
} catch (const std::bad_alloc&) {
    return ACLSHMEM_MALLOC_FAILED;
}

int32_t rebuild_transport(MemEntityDefault& entity, hybm_mem_slice_t slice, std::vector<Peer>& peers)
{
    ACLSHMEM_CHECK_RET(recovery_status_gate("retire", entity.CloseTransport()));
    ACLSHMEM_CHECK_RET(recovery_status_gate("create", entity.PrepareTransportForReconnect(slice)));
    Peer local{};
    ACLSHMEM_CHECK_RET(recovery_status_gate("register", entity.ReopenTransport(slice, local.endpoint, local.key)));
    if (g_boot_handle.allgather(&local, peers.data(), sizeof(local), &g_boot_handle) != 0) {
        return ACLSHMEM_BOOTSTRAP_ERROR;
    }
    transport::HybmTransPrepareOptions options;
    ACLSHMEM_CHECK_RET(recovery_status_gate("exchange", prepare_reconnect_peers(peers, options)));
    return recovery_status_gate("connect", entity.ConnectTransport(options));
}

int32_t publish_recovery_state(MemEntityDefault& entity, const entity_member& elem, bool network)
{
    (void)elem;
    if (network) {
        ACLSHMEM_CHECK_RET(entity.PublishTransport());
    }
    ACLSHMEM_CHECK_RET(update_device_state());
    if (g_state_host.default_stream != nullptr) {
        ACLSHMEM_CHECK_RET(DlAclApi::AclrtSynchronizeStream(g_state_host.default_stream));
    }
    return ACLSHMEM_SUCCESS;
}
} // namespace

#if defined(ACLSHMEM_UNIT_TEST)
void set_recovery_status_hook_for_test(RecoveryStatusHook hook) { g_recovery_status_hook = hook; }

int32_t observe_recovery_stage_for_test(const char* stage, int32_t status)
{
    return g_recovery_status_hook ? g_recovery_status_hook(stage, status) : status;
}
#endif

int32_t public_resume_status(int32_t status)
{
    switch (status) {
        case ACLSHMEM_SUCCESS:
        case ACLSHMEM_INVALID_PARAM:
        case ACLSHMEM_INVALID_VALUE:
        case ACLSHMEM_SMEM_ERROR:
        case ACLSHMEM_INNER_ERROR:
        case ACLSHMEM_NOT_INITED:
        case ACLSHMEM_BOOTSTRAP_ERROR:
        case ACLSHMEM_TIMEOUT_ERROR:
        case ACLSHMEM_MALLOC_FAILED:
        case ACLSHMEM_DL_FUNC_FAILED:
        case ACLSHMEM_INNER_TIMEOUT:
        case ACLSHMEM_UNDER_API_UNLOAD:
        case ACLSHMEM_NOT_SUPPORTED:
            return status;
        default:
            return ACLSHMEM_INNER_ERROR;
    }
}

int32_t reconnect_locked(ResumeState& state, aclshmemx_resume_mode_t mode)
{
    if (!g_boot_handle.allgather || g_boot_handle.npes != g_state.npes || g_state.npes <= 0 ||
        g_state.npes > ACLSHMEM_MAX_PES) {
        return ACLSHMEM_BOOTSTRAP_ERROR;
    }
    const auto id = g_instance_ctx->id;
    const auto* elem = init_manager->get_entity_member(id);
    const uint32_t engines = elem ? elem->enabled_engine_mask : 0U;
    const uint32_t udma_qps = elem && (engines & ACLSHMEM_DATA_OP_UDMA) ? elem->udma_qp_config.qpNum : 0U;
    ACLSHMEM_CHECK_RET(agree_recovery_plan({id, static_cast<uint32_t>(mode), engines, udma_qps}));
    if (mode != ACLSHMEMX_RESUME_RECONNECT) {
        return ACLSHMEM_NOT_SUPPORTED;
    }
    const bool network = g_state.npes > 1 && (engines & (ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_ROCE));
    auto entity = elem ? MemEntityFactory::Instance().FindEngineByPtr(elem->hbm_entity) : nullptr;
    int32_t status = ACLSHMEM_SUCCESS;
    if (!entity || !elem->entity_device_state || state.retired) {
        status = ACLSHMEM_INNER_ERROR;
    } else if (
        (engines & ACLSHMEM_DATA_OP_SDMA) || (id && (engines & ACLSHMEM_DATA_OP_ROCE)) ||
        // D2H reserves an empty entity at init. Only a materialized host slice has its own live channels.
        (network && (!elem->hbm_slice || elem->user_buffer_heap_input || elem->dram_slice))) {
        status = ACLSHMEM_NOT_SUPPORTED;
    }
    ACLSHMEM_CHECK_RET(recovery_status_gate("state", status));

    std::vector<Peer> peers;
    std::vector<UdmaRoute> previous_routes;
    std::vector<UdmaRoute> new_routes;
    try {
        if (network) {
            peers.resize(g_state.npes);
        }
        if (network && (engines & ACLSHMEM_DATA_OP_UDMA)) {
            const auto count = static_cast<size_t>(g_state.npes - 1) * elem->udma_qp_config.qpNum;
            previous_routes.resize(count);
            new_routes.resize(count);
            status = capture_udma_routes(id, elem->udma_qp_config.qpNum, previous_routes);
        }
        if (status == ACLSHMEM_SUCCESS) {
            status = validate_mte_for_resume(id, g_state, g_state_host, elem);
        }
    } catch (const std::bad_alloc&) {
        status = ACLSHMEM_MALLOC_FAILED;
    }
    ACLSHMEM_CHECK_RET(recovery_status_gate("precheck", status));

    // The report path holds this lock while dereferencing device metadata. Withdraw
    // both addresses before retiring any transport resource and keep reports blocked
    // until publication or failure, including on every early return.
    std::lock_guard<std::mutex> report_lock(aclshmemi_exception_report_mutex());
    if (network) {
        aclshmemi_exception_report_set_udma_info_address(0);
        g_state.qp_info = 0;
    }
    // From here a partial failure requires finalization. Never issue a second destroy on retry.
    state.retired = true;
    if (network) {
        ACLSHMEM_CHECK_RET(rebuild_transport(*entity, elem->hbm_slice, peers));
    }
    if (network && (engines & ACLSHMEM_DATA_OP_UDMA)) {
        status = capture_udma_routes(id, elem->udma_qp_config.qpNum, new_routes);
        if (status == ACLSHMEM_SUCCESS) {
            bool needs_udma_info = false;
            for (size_t i = 0; i < previous_routes.size(); ++i) {
                if (previous_routes[i].status != new_routes[i].status ||
                    previous_routes[i].layer != new_routes[i].layer) {
                    const size_t peer_ordinal = i / udma_qps;
                    const size_t peer =
                        peer_ordinal >= static_cast<size_t>(g_state.mype) ? peer_ordinal + 1 : peer_ordinal;
                    SHM_LOG_ERROR(
                        "Reconnect route changed: instance="
                        << id << ", peer=" << peer << ", qp=" << (i % udma_qps)
                        << ", old status=" << previous_routes[i].status << ", new status=" << new_routes[i].status
                        << ", old layer=" << previous_routes[i].layer << ", new layer=" << new_routes[i].layer);
                    status = ACLSHMEM_INNER_ERROR;
                    break;
                }
                needs_udma_info |= new_routes[i].status == ACLSHMEM_SUCCESS;
            }
            if (status == ACLSHMEM_SUCCESS && needs_udma_info && !entity->HasUdmaTransportInfo()) {
                status = ACLSHMEM_INNER_ERROR;
            }
        }
        ACLSHMEM_CHECK_RET(recovery_status_gate("route", status));
    }
    ACLSHMEM_CHECK_RET(recovery_status_gate("sync", reset_mte_for_resume(id, g_state, g_state_host)));
    ACLSHMEM_CHECK_RET(recovery_status_gate("publish", publish_recovery_state(*entity, *elem, network)));
    state.retired = false;
    return ACLSHMEM_SUCCESS;
}
} // namespace recovery
} // namespace shm
