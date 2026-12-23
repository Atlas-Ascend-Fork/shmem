# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pure planning geometry for contiguous explicit-QP AIV transfers."""
from itertools import accumulate, chain

from . import is_contiguous_gm_rma, p2p_attributes, require
from .constants import (MAX_AIV_PER_NPU, MAX_QP_PER_PEER, QP_WORKSPACE_ALIGNMENT_BYTES,
                        RDMA_AGGREGATE_HEADER_BYTES, RDMA_AGGREGATE_STAGING_BYTES_PER_OP,
                        STAGING_BYTES, UDMA_AGGREGATE_STAGING_BYTES_PER_OP, UINT64_MAX)

# Native still advertises qp-map-v3. The launcher no longer supplies workspace strides.
P2P_EXECUTION_CONTRACT = "qp-map-v3+host-workspace-v1"


def uses_qp_layout(config):
    return (config["case"] == "p2p" and config["api_variant"] == "qp" and
            config["engine"] in ("sdma", "udma", "rdma") and config["operation"] in ("put", "get") and
            config["launch"]["world_size"] == 2 and
            is_contiguous_gm_rma(p2p_attributes(config)))


def qp_slice(elements, slice_count, slice_index):
    equal, extra = divmod(elements, slice_count)
    return slice_index * equal + min(slice_index, extra), equal + int(slice_index < extra)


def normalize_qp_mapping(config):
    """Bind every logical slice to an explicit QP, in user-specified core and issue order."""
    engine, params = config["engine"], config["engine_config"]
    key = "local_qps" if engine == "sdma" else "qps_per_peer"
    cores = config["resources"]["cores"]
    mapping = params.get("core_qp_map")
    queues = params.get(key, cores if mapping is None else sum(map(len, mapping)))
    limit = MAX_AIV_PER_NPU if engine == "sdma" else MAX_QP_PER_PEER
    require(cores <= MAX_AIV_PER_NPU, f"resources.cores={cores}: native AIV core count limit {MAX_AIV_PER_NPU}")
    require(queues <= limit, f"engine_config.{key}={queues}: native queue count limit {limit}")
    require(queues >= cores, f"engine_config.{key}={queues}: need at least one QP for each of {cores} cores; "
            "for identity, cores must equal the configured queue count")
    if mapping is None:
        mapping = []
        for core in range(cores):
            first, count = qp_slice(queues, cores, core)
            mapping.append(list(range(first, first + count)))
    else:
        require(len(mapping) == cores, f"engine_config.core_qp_map: expected {cores} core lists")
        ids = list(chain.from_iterable(mapping))
        require(len(ids) == queues and set(ids) == set(range(queues)),
                f"engine_config.core_qp_map: expected every QP in [0, {queues}) exactly once")
    params[key] = queues
    params["core_qp_map"] = mapping


def core_payload_bytes(size, width, offsets):
    """Effective bytes per core for one logical round, excluding gaps and padding."""
    equal, extra = divmod(size // width, offsets[-1])
    return [width * ((end - first) * equal + min(end, extra) - min(first, extra))
            for first, end in zip(offsets, offsets[1:])]


def multi_qp_core_gap(size, width, offsets, minimum_stride):
    return max(0, minimum_stride - min(core_payload_bytes(size, width, offsets)))


def payload_size(requested_size, scope, queues):
    size = requested_size * queues if scope == "per_qp" else requested_size
    require(size <= UINT64_MAX, f"case_config.sizes_bytes: {requested_size} with {queues} QPs exceeds uint64")
    return size


def is_identity_mapping(mapping):
    return all(qps == [core] for core, qps in enumerate(mapping))


def aggregate_staging_bytes(engine, batch):
    """UB required per queue for an admitted UDMA or RDMA aggregate batch."""
    if engine == "rdma":
        return RDMA_AGGREGATE_HEADER_BYTES + RDMA_AGGREGATE_STAGING_BYTES_PER_OP * batch
    return UDMA_AGGREGATE_STAGING_BYTES_PER_OP * batch


def qp_plan(config):
    params, res = config["engine_config"], config["resources"]
    mapping, capacity = params["core_qp_map"], res["ub_bytes_per_owner"]
    offsets = [0, *accumulate(map(len, mapping))]
    identity = is_identity_mapping(mapping)
    strides = [capacity] * len(mapping)
    if not identity:
        minimum = STAGING_BYTES[config["engine"]]
        if params["mode"] == "aggregate":
            minimum = max(minimum, aggregate_staging_bytes(config["engine"], res["completion_every"]))
        for core, qps in enumerate(mapping):
            count = len(qps)
            stride = capacity // count
            strides[core] = stride - stride % QP_WORKSPACE_ALIGNMENT_BYTES
            require(strides[core] >= minimum,
                    f"resources.ub_bytes_per_owner: core {core}, k={count}, QP workspace {strides[core]} B "
                    f"requires at least {minimum} B")
    return {"core_qp_offsets": offsets, "qp_ids": [qp for qps in mapping for qp in qps],
            "channel": "gm" if identity else "multi_qp",
            "workspace_bytes_per_qp_by_core": strides}
