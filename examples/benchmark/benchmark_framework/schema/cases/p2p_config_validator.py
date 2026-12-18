# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate P2P input semantics; never expand tasks or query devices."""
from ...common import DTYPE_BYTES, is_contiguous_gm_rma, p2p_attributes, require
from ...common.buffer_layout import align_up
from ...common.constants import (KIB, MAX_AIV_PER_NPU, MAX_QP_PER_PEER, MTE_MAX_BLOCK_BYTES, MTE_MAX_BLOCK_COUNT,
                                 MTE_UB_DATABLOCK_BYTES, MTE_USER_UB_BYTES, RDMA_AGGREGATE_HEADER_BYTES,
                                 RDMA_AGGREGATE_MAX_OPS, RDMA_AGGREGATE_STAGING_BYTES_PER_OP, STAGING_BYTES,
                                 UDMA_AGGREGATE_STAGING_BYTES_PER_OP, UDMA_SQ_WQEBB_COUNT, UINT32_MAX)
from ...common.p2p_qp_layout import aggregate_staging_bytes, is_identity_mapping
from ...common.p2p_schedule import p2p_schedule
from ..config_rules import validate_staging


def _validate_endpoints_and_layout(raw, case, width):
    source = case.get("source_memory", "HBM")
    destination = case.get("destination_memory", "HBM")
    has_ub = "UB" in (source, destination)
    ub_bytes = raw["resources"]["ub_bytes_per_owner"]
    layout = case.get("layout")
    if not has_ub and layout is None:
        return
    require(raw["engine"] == "mte", "engine: P2P with a UB endpoint or layout requires MTE")
    if has_ub:
        expected = ("UB", "HBM") if raw["operation"] == "put" else ("HBM", "UB")
        require((source, destination) == expected,
                f"case_config: {raw['operation']} with UB requires source_memory={expected[0]} "
                f"and destination_memory={expected[1]}")
    require(ub_bytes <= MTE_USER_UB_BYTES,
            f"resources.ub_bytes_per_owner: MTE user UB is limited to {MTE_USER_UB_BYTES // KIB} KiB")
    if has_ub and layout is None:
        for index, size in enumerate(case["sizes_bytes"]):
            required = align_up(size, MTE_UB_DATABLOCK_BYTES)
            require(required <= ub_bytes,
                    f"case_config.sizes_bytes[{index}]={size} B: payload must fit the UB endpoint "
                    f"(requires {required} B, resources.ub_bytes_per_owner={ub_bytes} B)")
    if layout is not None:
        length = layout["length"]
        for pitch in ("src_ld", "dst_ld"):
            require(layout[pitch] >= length, f"case_config.layout.{pitch}: must be at least length")
            require((layout[pitch] - length) * width <= UINT32_MAX,
                    f"case_config.layout.{pitch}: byte gap exceeds the MTE 32-bit stride")
        row = length * width
        repeats = layout["repeat"]
        require(repeats <= MTE_MAX_BLOCK_COUNT and row <= MTE_MAX_BLOCK_BYTES,
                "case_config.layout: MTE row count or byte length is too large")
        if has_ub:
            pitch = layout["src_ld" if raw["operation"] == "put" else "dst_ld"] * width
            require(repeats == 1 or pitch % MTE_UB_DATABLOCK_BYTES == 0,
                    f"case_config.layout: UB row starts must be {MTE_UB_DATABLOCK_BYTES}-byte aligned")
            staging = (repeats - 1) * pitch + align_up(row, MTE_UB_DATABLOCK_BYTES)
        else:
            staging = repeats * align_up(row, MTE_UB_DATABLOCK_BYTES)
        require(staging <= ub_bytes,
                f"resources.ub_bytes_per_owner={ub_bytes} B: MTE layout requires {staging} B")
        payload = repeats * row
        require(case["sizes_bytes"] == [payload],
                f"case_config.sizes_bytes: this layout transfers {payload} bytes per message")


def validate_config(raw):
    case = raw["case_config"]
    attributes = p2p_attributes(raw)
    minimum_stride = case.get("core_min_stride_bytes", 0)
    if minimum_stride:
        require(raw["operation"] in ("put", "get") and is_contiguous_gm_rma(attributes),
                "case_config.core_min_stride_bytes: requires contiguous HBM-to-HBM AIV P2P PUT/GET")
    participants = case["participants_list"]
    require(set(participants) == set(range(raw["launch"]["world_size"])),
            "case_config.participants_list: must cover the complete launch world")
    # JSON Schema fixes the world size and a single pair of distinct endpoints.
    pair = case["pairs"][0]
    require(all(pe in participants for pe in pair), "case_config.pairs[0]: endpoints must belong to participants_list")
    width = DTYPE_BYTES[case["dtype"]]
    require(minimum_stride % width == 0,
            f"case_config.core_min_stride_bytes: must be divisible by dtype width {width}")
    for index, requested in enumerate(case["sizes_bytes"]):
        require(requested % width == 0,
                f"case_config.sizes_bytes[{index}]: {requested} must be divisible by dtype width {width}")
    _validate_endpoints_and_layout(raw, case, width)
    _validate_data_schedule(raw, attributes)
    validation = raw["validation"]
    if validation["mode"] == "full":
        rounds, window = validation["correctness_iterations"], validation["window_epochs"]
        fixed_endpoint = attributes["protocol"] == "l2" or "UB" in (
            attributes["source_memory"], attributes["destination_memory"])
        require(not fixed_endpoint or window == 1,
                f"validation.window_epochs={window}: expected 1 for UB or L2")
        schedule = p2p_schedule(raw, True, attributes)
        batch = schedule["window_rounds"]
        require(window >= rounds or window % batch == 0,
                f"validation.window_epochs={window}: expected a multiple of the correctness batch size {batch} "
                "before the final window")
    if "enable_l2" in case or raw["operation"] == "put_signal" or case.get("algorithm") == "relay":
        _validate_guarded(raw)
    elif case["direction"] == "unidirectional":
        expected = [1, 0] if raw["operation"] == "get" else [0, 1]
        require(pair == expected, f"case_config.pairs[0]: {raw['operation']} requires {expected} (PE0 issues)")


def _validate_data_schedule(raw, attributes):
    res, engine, measure = (raw[k] for k in ("resources", "engine_config", "measurement"))
    backend, queues, cores = (attributes[key] for key in ("backend", "qp_per_peer", "cores"))
    mapping = engine.get("core_qp_map")
    if mapping is not None:
        if not is_identity_mapping(mapping):
            require(not engine.get("udma_shared_jetty"),
                    "engine_config.udma_shared_jetty: requires an identity core_qp_map")
            require(engine.get("qp_mapping", "rank_qp") == "rank_qp",
                    "engine_config.qp_mapping: nonidentity core_qp_map requires omitted or rank_qp")
    elif (backend == "mte" and raw["operation"] in ("put", "get")
            and raw["api_variant"] == "default" and engine["mode"] == "plain"
            and is_contiguous_gm_rma(attributes)):
        require(cores <= MAX_AIV_PER_NPU, "resources.cores: native AIV core count limit exceeded")
    else:
        require(cores == queues, "resources.cores: must equal the configured queue count")

    if backend in ("udma", "rdma", "sdma"):
        require(cores == 1 or raw["api_variant"] == "qp",
                "api_variant: multi-core P2P requires the explicit QP API")
    # UDMA and RDMA use ACLSHMEM_MAX_QP_NUM. SDMA uses ACLSHMEM_MAX_AIV_PER_NPU.
    require(queues <= (MAX_QP_PER_PEER if backend in ("udma", "rdma") else MAX_AIV_PER_NPU),
            "engine_config: native queue count limit exceeded")
    ub = res["ub_bytes_per_owner"]
    validate_staging(res, STAGING_BYTES[backend], MTE_USER_UB_BYTES)
    aggregate = attributes["submit_kind"] == "aggregate"
    interval = res["completion_every"]
    rounds = measure["iterations"]
    batch = min(rounds, interval)
    if aggregate:
        require(backend in ("udma", "rdma") and interval == batch and batch >= 2,
                "engine_config.mode=aggregate: requires UDMA/RDMA and a complete batch of at least two operations")
        require(queues == 1 or raw["api_variant"] == "qp",
                "api_variant: multi-QP aggregate requires the explicit QP API")
        staging = aggregate_staging_bytes(backend, batch)
        if backend == "udma":
            require(batch < UDMA_SQ_WQEBB_COUNT and ub >= staging,
                    f"resources.completion_every: UDMA aggregate requires B<{UDMA_SQ_WQEBB_COUNT} "
                    f"and UB >= {UDMA_AGGREGATE_STAGING_BYTES_PER_OP}*B")
        else:
            require(batch <= RDMA_AGGREGATE_MAX_OPS and ub >= staging,
                    f"resources.completion_every: RDMA aggregate requires B<={RDMA_AGGREGATE_MAX_OPS} "
                    f"and UB >= {RDMA_AGGREGATE_HEADER_BYTES}+{RDMA_AGGREGATE_STAGING_BYTES_PER_OP}*B")
        require(raw["validation"]["mode"] != "full" or raw["validation"]["correctness_iterations"] >= batch,
                "validation.correctness_iterations: aggregate requires at least one full batch")
    if backend == "sdma":
        for check in (False, True) if raw["validation"]["mode"] == "full" else (False,):
            window = p2p_schedule(raw, check, attributes)["window_rounds"]
            require(window == 1, f"SDMA: QP workspace must be kept unchanged until quiet; effective window is {window}")
    per_core_qp = cores > 1 and (aggregate or raw["api_variant"] == "qp")
    require(not per_core_qp or engine.get("qp_mapping") != "fixed_owner",
            "engine_config.qp_mapping: fixed_owner cannot map multiple issuing cores to separate QPs")


def _validate_guarded(raw):
    case, res, params = (raw[k] for k in ("case_config", "resources", "engine_config"))
    relay = case.get("algorithm") == "relay"
    signal = raw["operation"] == "put_signal"
    require(sum((relay, signal, "enable_l2" in case)) == 1,
            "case_config: algorithm=relay, operation=put_signal and enable_l2 are exclusive")
    expected_engine = "udma" if relay or signal else "mte"
    require(raw["engine"] == expected_engine and (relay or signal or case["dtype"] == "int8"),
            "engine/dtype: Relay and PutSignal require UDMA, enable_l2 requires MTE signed int8")
    require(raw["api_variant"] == ("qp" if signal else "default"), "api_variant: native specialized API mismatch")
    require(params.get("mode", "plain") == "plain" or relay, "engine_config.mode: aggregate requires relay")
    require(res["cores"] == 1, "resources.cores: specialized P2P requires one core and QP0")
    pair = case["pairs"][0]
    require(case["direction"] == "unidirectional" and pair[1 if raw["operation"] == "get" else 0] == 0,
            "case_config.pairs/direction: specialized P2P requires PE0 as the single issuer")
    require(case["source_memory"] == case["destination_memory"] == "HBM" and "layout" not in case,
            "case_config: specialized P2P requires contiguous HBM endpoints")
