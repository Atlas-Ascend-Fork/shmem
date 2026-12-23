# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Decode the frozen grid in point order. A failed check stops its dependent trials."""
from ..common import (DTYPE_BYTES, TEAM_SCOPES, UDMA_SELECTOR_FIELDS, configured_queues, p2p_attributes,
                      supports_p2p_shared_jetty)
from ..common.buffer_layout import p2p_buffer_layout
from ..common.p2p_schedule import p2p_result_schedule, p2p_schedule


def _p2p(config, layout, check):
    attrs = p2p_attributes(config)
    case, engine = config["case_config"], config["engine_config"]
    schedule = p2p_schedule(config, check, attrs)
    fields = dict(cores=attrs["cores"], qp_per_peer=attrs["qp_per_peer"], mode=attrs["submit_kind"],
                  size_scope=case["size_scope"],
                  warmup_iterations=0 if check else config["measurement"]["warmup"],
                  correctness_epochs=schedule["logical_rounds"] if check else 0,
                  schedule=p2p_result_schedule(attrs, schedule))
    if layout["qp"]:
        fields["qp_plan"] = layout["qp"]
    if attrs["backend"] == "udma":
        fields.update({k: engine[k] for k in UDMA_SELECTOR_FIELDS})
    if supports_p2p_shared_jetty(config, attrs):
        fields["udma_shared_jetty"] = engine["udma_shared_jetty"]
    if attrs["protocol"] == "relay":
        fields["relay_pe"], = set(case["participants_list"]) - set(case["pairs"][0])
    return attrs["operation"], fields


def team_edges(config, size):
    """One ordered peer vector, shared by every All-to-All source. Zero edges issue no message."""
    peers = config["launch"]["world_size"] - 1
    case = config["case_config"]
    if case["size_scope"] != "per_rank_total":
        return [size] * peers
    width = DTYPE_BYTES[case["dtype"]]
    length, tail = divmod(size // width, peers)
    return [(length + (i < tail)) * width for i in range(peers)]


def sizes(config):
    # Atomic has one point per request and no payload size in native receipts.
    return [None] if config["case"] == "atomic" else config["case_config"]["sizes_bytes"]


def _phase(config, layout, check):
    if layout:
        return _p2p(config, layout, check)
    case, measure = config["case_config"], config["measurement"]
    epochs = config["validation"]["correctness_iterations"] if check else 0
    warmup = 0 if check else measure["warmup"]
    rounds = measure["iterations"]
    if config["case"] == "atomic":
        # One native invocation per trial. Each check epoch repeats all measured groups.
        mode = "latency" if measure["atomic_mode"] == "lat" else "batch"
        fields = dict(mode=mode, batch=case["atomic_batch"], iterations=rounds, repetitions=1,
                      warmup=warmup, correctness_epochs=epochs)
        return case["atomic_operation"], fields
    engine, res = config["engine"], config["resources"]
    fields = dict(rounds=1 if check else rounds, warmup_rounds=warmup, correctness_epochs=epochs,
                  cores=res["cores"], api_variant=config["api_variant"], scenario="gm_contiguous",
                  timer_rank=case.get("root", 0), ub_size_bytes=res["ub_bytes_per_owner"],
                  qp_count=None if engine == "mte" else configured_queues(config),
                  qp_scope={"mte": "none", "sdma": "local"}.get(engine, "per_peer"),
                  sync_api="aclshmemx_roce_sync_all" if engine == "rdma" else "aclshmemx_sync_vec_all")
    if config["case"] == "alltoall":
        width = 1 if case["algorithm"] == "pairwise" else config["launch"]["world_size"] - 1
        fields.update(algorithm=case["algorithm"], size_scope=case["size_scope"],
                      peer_concurrency=res.get("peer_concurrency", width))
    else:
        fields["root"] = case["root"]
    return config["operation"], fields


def tasks(plan):
    config, layout = plan["config"], plan["layout"]
    phases = [True, False] if config["validation"]["mode"] == "full" else [False]
    templates = [_phase(config, layout, check) for check in phases]
    for index, size in enumerate(sizes(config)):
        point = layout["points"][index] if layout else None
        edges = team_edges(config, size) if config["case"] in TEAM_SCOPES else None
        for check, (op, fields) in zip(phases, templates):
            if point:
                fields = dict(fields, requested_size_bytes=size)
                if "core_offset_bytes" in point:
                    fields["core_offset_bytes"] = point["core_offset_bytes"]
                    fields["schedule"] = dict(fields["schedule"], **p2p_buffer_layout(config, point, check=check))
            phase = "correctness" if check else "measurement"
            for trial in [None] if check else range(config["measurement"]["repetitions"]):
                key = f"p{index}.check" if check else f"p{index}.t{trial}"
                task = dict(id=key, point=index, trial=trial, phase=phase, operation=op,
                            size=point["size_bytes"] if point else size, execution=fields)
                if edges:
                    task["edges"] = edges
                yield task
