# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Byte budgets, protocol values and library limits shared by the Benchmark layers."""

KIB = 1 << 10
MIB = 1 << 20
GIB = 1 << 30
UINT32_MAX = (1 << 32) - 1
UINT64_MAX = (1 << 64) - 1

# Mirrors ACLSHMEM_MAX_AIV_PER_NPU, ACLSHMEM_MAX_PES and ACLSHMEM_MAX_LOCAL_SIZE
# in include/host_device/shmem_common_types.h. AIV count is a software ceiling.
MAX_AIV_PER_NPU = 72
MAX_INSTANCE_PES = 16384
MAX_LOCAL_SIZE = 40 * GIB
# ACLSHMEM_MAX_QP_NUM in include/host/shmem_host_def.h, per peer for UDMA/RDMA.
MAX_QP_PER_PEER = 56

# AIV user UB ends at the barrier scratch offset in include/device/shmem_def.h.
MTE_USER_UB_BYTES = 188 * KIB
# Launch capacity multiple shared by the Benchmark validators, in bytes.
UB_STAGING_ALIGNMENT_BYTES = 32
QP_WORKSPACE_ALIGNMENT_BYTES = 64
# A single DataBlock is the current ordinary MTE staging floor.
MTE_MIN_STAGING_BYTES = 32
# Ordinary SDMA ub_size contract in include/device/gm2gm/engine/shmem_device_sdma.h.
SDMA_MIN_STAGING_BYTES = 64
# include/host_device/shmem_common_types.h declares separate ordinary MTE staging sizes.
UDMA_MIN_STAGING_BYTES = 128  # ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE
RDMA_MIN_STAGING_BYTES = 128  # ACLSHMEM_RDMA_MTE_STAGING_UB_SIZE
STAGING_BYTES = {"mte": MTE_MIN_STAGING_BYTES, "sdma": SDMA_MIN_STAGING_BYTES,
                 "udma": UDMA_MIN_STAGING_BYTES, "rdma": RDMA_MIN_STAGING_BYTES}
ATOMIC_STAGING_BYTES = {"mte": 0, "rdma": RDMA_MIN_STAGING_BYTES, "udma": 0}

# DataCopyExtParams blockCount and byte blockLen (CANN 9.1 beta2 reference).
MTE_MAX_BLOCK_COUNT = 4095
MTE_MAX_BLOCK_BYTES = 0x1FFFFF
# UB_ALIGN_SIZE in include/device/shmem_def.h is the MTE UB DataBlock in bytes.
MTE_UB_DATABLOCK_BYTES = 32

# Physical SQ in WQEBBs, from UDMA_SQ_BASKBLK_CNT in src/host_device/shmemi_host_device_constant.h.
UDMA_SQ_WQEBB_COUNT = 8192 * 4
# Bytes per staged MTE3 data-mover request in src/device/gm2gm/engine/shmem_device_udma.hpp.
UDMA_AGGREGATE_STAGING_BYTES_PER_OP = 64
# Put/Get request byte limit in include/device/gm2gm/engine/shmem_device_udma.h.
UDMA_MAX_REQUEST_BYTES = 256 * MIB

# ACLSHMEM_ROCE_QP_AGGREGATE_MAX_OPS and the UB formula in include/device/gm2gm/engine/shmem_device_rdma.h.
# IN_DIE also has its own runtime SQ-depth contract.
RDMA_AGGREGATE_MAX_OPS = 1023
RDMA_AGGREGATE_HEADER_BYTES = 64
RDMA_AGGREGATE_STAGING_BYTES_PER_OP = 128

# Mirror the AIV duration-slot layout in suite/device/benchmark_types.h.
CACHE_LINE = 64
# Host rounds each symmetric heap request to this increment in suite/host/common/buffer_layout.h.
HEAP_REQUEST_GRANULARITY_BYTES = GIB
# Mirrors P2P_SIGNAL_BASE in suite/p2p_types.h. Both 32-bit words are nonzero.
P2P_SIGNAL_BASE = 0x100000001
