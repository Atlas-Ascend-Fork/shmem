/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "transport_manager.h"
#include "dl_acl_api.h"

#include "shmemi_logger.h"
#include "composite_transport_manager.h"
#include "transport_def.h"
#include "device_rdma_transport_manager.h"
#if defined(ACLSHMEM_RDMA_V2_SUPPORT) || defined(ACLSHMEM_IN_DIE_HCOMM_SUPPORT)
#include "device_rdma_transport_manager_v2.h"
#include "dl_api.h"
#endif
#include "device_sdma_transport_manager.h"
#if defined(ACLSHMEM_SOC_950)
#include "device_udma_transport_manager.h"
#endif

namespace shm {
namespace transport {

Result ReleaseActiveQpList(uint64_t& offsets, uint64_t& indices) noexcept
{
    if (indices != 0) {
        ACLSHMEM_CHECK_RET(DlAclApi::AclrtFree(reinterpret_cast<void*>(indices)));
        indices = 0;
    }
    if (offsets != 0) {
        ACLSHMEM_CHECK_RET(DlAclApi::AclrtFree(reinterpret_cast<void*>(offsets)));
        offsets = 0;
    }
    return ACLSHMEM_SUCCESS;
}

Result PublishActiveQpList(const std::vector<std::vector<uint32_t>>& peers, uint64_t& offsets, uint64_t& indices)
try {
    std::vector<uint64_t> prefix(peers.size() + 1, 0);
    std::vector<uint32_t> active;
    for (size_t p = 0; p < peers.size(); ++p) {
        active.insert(active.end(), peers[p].begin(), peers[p].end());
        prefix[p + 1] = active.size();
    }
    ACLSHMEM_CHECK_RET(ReleaseActiveQpList(offsets, indices));
    void* new_offsets = nullptr;
    void* new_indices = nullptr;
    const size_t prefix_bytes = prefix.size() * sizeof(uint64_t);
    const size_t active_bytes = active.size() * sizeof(uint32_t);
    auto ret = DlAclApi::AclrtMalloc(&new_offsets, prefix_bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret == 0) {
        ret = DlAclApi::AclrtMemcpy(new_offsets, prefix_bytes, prefix.data(), prefix_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    if (ret == 0 && active_bytes != 0) {
        ret = DlAclApi::AclrtMalloc(&new_indices, active_bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (ret == 0) {
            ret = DlAclApi::AclrtMemcpy(
                new_indices, active_bytes, active.data(), active_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        }
    }
    offsets = reinterpret_cast<uint64_t>(new_offsets);
    indices = reinterpret_cast<uint64_t>(new_indices);
    if (ret != 0) {
        (void)ReleaseActiveQpList(offsets, indices);
        return ACLSHMEM_DL_FUNC_FAILED;
    }
    return ACLSHMEM_SUCCESS;
}

catch (const std::bad_alloc&) {
    return ACLSHMEM_MALLOC_FAILED;
}

std::shared_ptr<TransportManager> TransportManager::Create(TransportType type)
{
    switch (type) {
        case TT_HCCP:
#if defined(ACLSHMEM_RDMA_V2_SUPPORT)
            return std::make_shared<device::RdmaTransportManagerV2>();
#elif defined(ACLSHMEM_IN_DIE_HCOMM_SUPPORT)
            if (DlApi::UseHcommForInDieRdma()) {
                return std::make_shared<device::RdmaTransportManagerV2>();
            }
#endif
            return std::make_shared<device::RdmaTransportManager>();
        case TT_SDMA:
            return std::make_shared<device::SdmaTransportManager>();
#if defined(ACLSHMEM_SOC_950)
        case TT_UDMA:
            return std::make_shared<device::UdmaTransportManager>();
#endif
        default:
            SHM_LOG_ERROR("Invalid trans type: " << type);
            return nullptr;
    }
}

std::shared_ptr<TransportManager> TransportManager::CreateForDataOpType(uint32_t dataOpType)
{
    std::vector<TransportType> order;
    // SDMA STARS/AICPU initialization must run before RDMA/ROCE opens device resources.
    if ((dataOpType & HYBM_DOP_TYPE_DEVICE_SDMA) != 0) {
        order.push_back(TT_SDMA);
    }
    if ((dataOpType & HYBM_DOP_TYPE_DEVICE_RDMA) != 0) {
        order.push_back(TT_HCCP);
    }
    if ((dataOpType & HYBM_DOP_TYPE_DEVICE_UDMA) != 0) {
        order.push_back(TT_UDMA);
    }

    if (order.empty()) {
        return nullptr;
    }
    if (order.size() == 1) {
        return Create(order.front());
    }
    return std::make_shared<CompositeTransportManager>(std::move(order));
}

const void* TransportManager::GetQpInfo() const
{
    SHM_LOG_DEBUG("Not Implement GetQpInfo()");
    return nullptr;
}

TransportDeviceInfo TransportManager::GetDeviceInfo() const
{
    TransportDeviceInfo info;
    info.rdmaInfoAddress = reinterpret_cast<uint64_t>(GetQpInfo());
    return info;
}

Result TransportManager::GetQpNetLayer(data_op_engine_type_t, uint32_t, uint32_t, uint32_t&) const
{
    return ACLSHMEM_NOT_SUPPORTED;
}

Result TransportManager::ConnectWithOptions(const HybmTransPrepareOptions& options)
{
    SHM_LOG_DEBUG("ConnectWithOptions now connected=" << connected_);
    if (!connected_) {
        auto ret = Prepare(options);
        if (ret != ACLSHMEM_SUCCESS) {
            SHM_LOG_ERROR("prepare connection failed: " << ret);
            return ret;
        }

        ret = Connect();
        if (ret != ACLSHMEM_SUCCESS) {
            SHM_LOG_ERROR("connect failed: " << ret);
            return ret;
        }

        connected_ = true;
        return ACLSHMEM_SUCCESS;
    }

    return UpdateRankOptions(options);
}

} // namespace transport
} // namespace shm
