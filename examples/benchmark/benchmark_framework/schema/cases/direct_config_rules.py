# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Static input relations shared by the three native WORLD collectives."""
from ...common import DTYPE_BYTES, configured_queues, require
from ...common.buffer_layout import align_up
from ...common.constants import (MAX_AIV_PER_NPU, MAX_INSTANCE_PES, MAX_QP_PER_PEER, MIB, MTE_USER_UB_BYTES,
                                 STAGING_BYTES, UB_STAGING_ALIGNMENT_BYTES, UDMA_MAX_REQUEST_BYTES)
from ..config_rules import validate_staging

# aclshmemx_roce_sync_all requires strictly more than 128 B (include/device/gm2gm/engine/shmem_device_rdma.h).
RDMA_WORLD_SYNC_MIN_STAGING_BYTES = align_up(128 + 1, UB_STAGING_ALIGNMENT_BYTES)


def validate_direct(raw):
    case, world = raw["case_config"], raw["launch"]["world_size"]
    engine, params = raw["engine"], raw["engine_config"]
    resources = raw["resources"]
    require(world <= MAX_INSTANCE_PES and case["participants_list"] == list(range(world)),
            f"case_config.participants_list: ordered complete WORLD of 2..{MAX_INSTANCE_PES} PEs required")
    require(params["mode"] == "plain" and resources["completion_every"] == 1,
            "engine_config.mode/resources.completion_every: team kernels use plain per-edge completion")
    cores, queues = resources["cores"], configured_queues(raw)
    require(cores == queues, "resources.cores: must equal the configured team queue count (one AIV for MTE)")
    require(queues <= (MAX_AIV_PER_NPU if engine == "sdma" else MAX_QP_PER_PEER),
            "engine_config: native team queue count limit exceeded")
    require(not params.get("udma_shared_jetty"), "engine_config: team requires no shared jetty")
    if engine in ("udma", "sdma") or cores > 1:
        require(raw["api_variant"] == "qp", "api_variant: team SDMA/UDMA or multi-AIV transfers require explicit QPs")
    require(cores == 1 or params.get("qp_mapping") != "fixed_owner",
            "engine_config.qp_mapping: fixed_owner cannot map multiple AIVs to separate QPs")
    concurrency = resources.get("peer_concurrency")
    require(concurrency is None or concurrency < world,
            "resources.peer_concurrency: must be in 1..world_size-1")
    if raw["case"] == "alltoall":
        require(case["algorithm"] != "pairwise" or concurrency in (None, 1),
                "resources.peer_concurrency: pairwise requires 1")
    else:
        require(case["root"] in case["participants_list"], "case_config.root: must be a participant")
        require(concurrency is None or world == 2, "resources.peer_concurrency: flat root has no tunable groups")
    minimum = RDMA_WORLD_SYNC_MIN_STAGING_BYTES if engine == "rdma" else STAGING_BYTES[engine]
    validate_staging(resources, minimum, MTE_USER_UB_BYTES)
    width = DTYPE_BYTES[case["dtype"]]
    peers = world - 1
    split = case["size_scope"] == "per_rank_total"
    for size in case["sizes_bytes"]:
        require(size % width == 0, "case_config.sizes_bytes: must be dtype aligned")
        edge = ((size // width + peers - 1) // peers) * width if split else size
        require(engine != "udma" or edge <= UDMA_MAX_REQUEST_BYTES,
                f"case_config.sizes_bytes: UDMA edge exceeds {UDMA_MAX_REQUEST_BYTES // MIB} MiB")
