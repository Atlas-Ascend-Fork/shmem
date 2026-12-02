/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_QP_PLAN_H
#define SHMEMI_QP_PLAN_H
#include <algorithm>
#include <cstdint>
#include <new>
#include <vector>
#include "shmemi_user_buffer_heap.h"
#include "transport_def.h"
#include "shmemi_host_common.h"
namespace shm {
inline void append_qp_plan_word(std::vector<uint8_t>& bytes, uint64_t value, uint32_t width)
{
    for (uint32_t i = 0; i < width; ++i) {
        bytes.push_back(static_cast<uint8_t>(value >> (8 * i)));
    }
}

inline int32_t ConfirmRuntimeQpPlan(
    uint32_t N, uint32_t me, uint32_t sdma_q, const shm::transport::UdmaQpConfig& udma,
    const shm::transport::TransportOptions::RdmaQpConfig& rdma, uint32_t engines,
    aclshmemi_bootstrap_handle_t& bootstrap)
{
    std::vector<uint8_t> header;
    std::vector<uint8_t> gathered;
    int32_t header_status = ACLSHMEM_SUCCESS;
    try {
        for (uint32_t value :
             {1U, N, engines, sdma_q, udma.qpNum, rdma.qpNum, static_cast<uint32_t>(udma.netLayerPolicy.size()),
              (udma.qpBitmap.specified ? 1U : 0U) | (rdma.qpBitmap.specified ? 2U : 0U)}) {
            append_qp_plan_word(header, value, 4);
        }
        gathered.resize(static_cast<size_t>(N) * header.size());
    } catch (const std::bad_alloc&) {
        header_status = ACLSHMEM_MALLOC_FAILED;
    }
    ACLSHMEM_CHECK_RET(aclshmemi_collective_status_gate(header_status, N, &bootstrap));
    ACLSHMEM_CHECK_RET(bootstrap.allgather(header.data(), gathered.data(), header.size(), &bootstrap));
    uint32_t explicit_engines = 0;
    for (uint32_t p = 0; p < N; ++p) {
        explicit_engines |= gathered[static_cast<size_t>(p) * header.size() + 28];
        const auto start = gathered.begin() + static_cast<size_t>(p) * header.size();
        if (!std::equal(header.begin(), header.begin() + 4, start)) {
            return ACLSHMEM_NOT_SUPPORTED;
        }
        if (!std::equal(header.begin(), header.end() - 4, start)) {
            return ACLSHMEM_INVALID_VALUE;
        }
    }
    if (!udma.netLayerPolicy.empty()) {
        std::vector<uint8_t> policy;
        int32_t policy_status = ACLSHMEM_SUCCESS;
        try {
            for (const auto& item : udma.netLayerPolicy) {
                append_qp_plan_word(policy, item.first, 4);
                append_qp_plan_word(policy, item.second, 4);
            }
            gathered.resize(static_cast<size_t>(N) * policy.size());
        } catch (const std::bad_alloc&) {
            policy_status = ACLSHMEM_MALLOC_FAILED;
        }
        ACLSHMEM_CHECK_RET(aclshmemi_collective_status_gate(policy_status, N, &bootstrap));
        ACLSHMEM_CHECK_RET(bootstrap.allgather(policy.data(), gathered.data(), policy.size(), &bootstrap));
        for (uint32_t p = 0; p < N; ++p) {
            if (!std::equal(policy.begin(), policy.end(), gathered.begin() + static_cast<size_t>(p) * policy.size())) {
                return ACLSHMEM_INVALID_VALUE;
            }
        }
    }
    for (auto engine : {ACLSHMEM_DATA_OP_UDMA, ACLSHMEM_DATA_OP_ROCE}) {
        if ((engines & engine) == 0) {
            continue;
        }
        const uint32_t flag = engine == ACLSHMEM_DATA_OP_UDMA ? 1U : 2U;
        if ((explicit_engines & flag) == 0) {
            continue; // All ranks use the same dense plan; no matrix exchange is needed.
        }
        const uint32_t Q = engine == ACLSHMEM_DATA_OP_UDMA ? udma.qpNum : rdma.qpNum;
        const auto& bitmap = engine == ACLSHMEM_DATA_OP_UDMA ? udma.qpBitmap : rdma.qpBitmap;
        const uint32_t W = static_cast<uint32_t>((uint64_t{Q} + 63) / 64);
        const size_t peer_bytes = static_cast<size_t>(W) * sizeof(uint64_t);
        // Leave 2 MiB of the 10 MiB response limit for config-store framing/rank prefixes.
        constexpr size_t response_budget = 8UL * 1024 * 1024;
        const uint32_t peers_per_chunk = static_cast<uint32_t>(std::min<size_t>(N, response_budget / N / peer_bytes));
        if (peers_per_chunk == 0) {
            return ACLSHMEM_INVALID_VALUE;
        }
        auto word_at = [&](uint32_t peer, uint32_t w) {
            if (bitmap.specified) {
                return bitmap.words[static_cast<size_t>(peer) * W + w];
            }
            uint64_t value = peer == me ? 0 : ~uint64_t{0};
            if (w == W - 1 && Q % 64 != 0) {
                value &= (uint64_t{1} << (Q % 64)) - 1;
            }
            return value;
        };
        std::vector<uint8_t> row;
        std::vector<uint8_t> matrix;
        int32_t allocation_status = ACLSHMEM_SUCCESS;
        try {
            row.reserve(static_cast<size_t>(peers_per_chunk) * peer_bytes);
            matrix.resize(static_cast<size_t>(N) * peers_per_chunk * peer_bytes);
        } catch (const std::bad_alloc&) {
            allocation_status = ACLSHMEM_MALLOC_FAILED;
        }
        ACLSHMEM_CHECK_RET(aclshmemi_collective_status_gate(allocation_status, N, &bootstrap));
        int32_t symmetry_status = ACLSHMEM_SUCCESS;
        for (uint32_t first = 0; first < N; first += peers_per_chunk) {
            const uint32_t count = std::min(peers_per_chunk, N - first);
            row.clear();
            for (uint32_t peer = first; peer < first + count; ++peer) {
                for (uint32_t w = 0; w < W; ++w) {
                    append_qp_plan_word(row, word_at(peer, w), 8);
                }
            }
            ACLSHMEM_CHECK_RET(bootstrap.allgather(row.data(), matrix.data(), row.size(), &bootstrap));
            // Each rank checks its column against its own row; the final gate combines all results.
            if (me >= first && me < first + count) {
                for (uint32_t peer = 0; peer < N; ++peer) {
                    for (uint32_t w = 0; w < W; ++w) {
                        const size_t offset = static_cast<size_t>(peer) * row.size() +
                                              static_cast<size_t>(me - first) * peer_bytes + w * 8;
                        const uint64_t expected = word_at(peer, w);
                        for (uint32_t byte = 0; byte < 8; ++byte) {
                            if (matrix[offset + byte] != static_cast<uint8_t>(expected >> (byte * 8))) {
                                symmetry_status = ACLSHMEM_INVALID_VALUE;
                            }
                        }
                    }
                }
            }
        }
        ACLSHMEM_CHECK_RET(aclshmemi_collective_status_gate(symmetry_status, N, &bootstrap));
    }

    return ACLSHMEM_SUCCESS;
}

} // namespace shm
#endif // SHMEMI_QP_PLAN_H
