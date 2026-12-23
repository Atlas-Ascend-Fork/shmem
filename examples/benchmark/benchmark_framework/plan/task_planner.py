# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compose a Plan from validated inputs; perform no probes, builds or launches."""

from copy import deepcopy

from ..common import DTYPE_BYTES, TEAM_SCOPES, fingerprint, is_contiguous_gm_rma, p2p_attributes, require
from ..common.buffer_layout import align_up, check_arena_budget, check_buffer_budget, p2p_buffer_layout
from ..common.constants import ATOMIC_STAGING_BYTES, CACHE_LINE, UDMA_MAX_REQUEST_BYTES, UINT32_MAX, UINT64_MAX
from ..common.p2p_qp_layout import multi_qp_core_gap, payload_size, qp_plan, qp_slice
from ..common.project_paths import BENCHMARK_ROOT
from .tasks import sizes, team_edges
from .build.spec import create_build_spec, resolve_build_environment


def task_count(config):
    return len(sizes(config)) * (config["measurement"]["repetitions"] + (config["validation"]["mode"] == "full"))


def execution_layout(config):
    """Materialize only ordinary AIV P2P layout. Reuse this derivation for frozen Plan verification."""
    if config["case"] != "p2p":
        return None
    case = config["case_config"]
    attributes = p2p_attributes(config)
    backend, queues, cores = (attributes[key] for key in ("backend", "qp_per_peer", "cores"))
    width = DTYPE_BYTES[case["dtype"]]
    plan = qp_plan(config) if "core_qp_map" in config["engine_config"] else None
    request_limit = UDMA_MAX_REQUEST_BYTES if backend == "udma" else UINT32_MAX
    slices = queues if plan is not None else cores
    points = []
    contiguous = is_contiguous_gm_rma(attributes)
    minimum_stride = case.get("core_min_stride_bytes", 0)
    for i, requested in enumerate(case["sizes_bytes"]):
        size = payload_size(requested, case["size_scope"], queues)
        elements = size // width
        point = {"size_bytes": size}
        if contiguous:
            gap = max(0, minimum_stride - size // cores)
            if minimum_stride and plan and queues > cores:
                gap = multi_qp_core_gap(size, width, plan["core_qp_offsets"], minimum_stride)
            elif minimum_stride:
                require(elements % cores == 0,
                        f"case_config.sizes_bytes[{i}]: core_min_stride_bytes requires equal whole-element core slices")
            require(size + cores * gap <= UINT64_MAX,
                    f"case_config.sizes_bytes[{i}]: payload plus core gaps exceeds uint64")
            point["core_offset_bytes"] = gap
        points.append(point)
        _, largest_count = qp_slice(elements, slices, 0)
        largest = largest_count * width
        require(elements >= slices and largest <= request_limit,
                f"case_config.sizes_bytes[{i}]: transfer slice is empty or exceeds the engine request limit")
    return dict(points=points, qp=plan)


def _geometry(config, layout):
    case, res = config["case_config"], config["resources"]
    worker, engine = config["case"], config["engine"]
    budget = res["max_arena_bytes"]
    measure, check = config["measurement"], config["validation"]
    rounds = measure["iterations"]
    epochs = check["correctness_iterations"] if check["mode"] == "full" else 0
    limit = UINT64_MAX // max(rounds, epochs)
    if worker == "atomic":
        batch = case["atomic_batch"]
        require(rounds * batch * max(1, epochs) <= UINT64_MAX, "Atomic operation count exceeds uint64")
        target = batch * DTYPE_BYTES[case["dtype"]]
        check_buffer_budget(target, 0, CACHE_LINE, budget, worker)
        return ATOMIC_STAGING_BYTES[engine]
    if worker in TEAM_SCOPES:
        world = config["launch"]["world_size"]
        sources = world if worker == "alltoall" else 1
        require(sources * (world - 1) <= 262144, "logical flow expansion exceeds planner budget")
        for size in sizes(config):
            require(size <= UINT32_MAX, "team --size exceeds uint32")
            edges = team_edges(config, size)
            require(sum(edges) * sources <= limit, "team payload or messages exceed uint64")
            dst = size if worker == "broadcast" else (world - 1) * align_up(edges[0], CACHE_LINE)
            src = dst if worker == "alltoall" else size
            check_buffer_budget(dst, src, CACHE_LINE, budget, worker)
    else:
        directions = 2 if case["direction"] == "bidirectional" else 1
        check_slots = epochs > 0 and is_contiguous_gm_rma(p2p_attributes(config))
        for point in layout["points"]:
            size = point["size_bytes"]
            require(size * directions <= limit, "P2P payload exceeds uint64")
            # Special paths may need larger spans, slots and signals. Host checks the final allocation.
            buffers = p2p_buffer_layout(config, point, check=check_slots)
            check_arena_budget(buffers["arena_bytes"], budget, f"P2P size={size}")
    return res["ub_bytes_per_owner"]


def check_resources(config, layout, devices):
    count = task_count(config)
    require(count <= 4096, f"task expansion: {count} tasks exceed the planner limit 4096")
    ub = _geometry(config, layout)
    # Only PE0 issues Atomic operations and needs staging space.
    for device in devices[:1] if config["case"] == "atomic" else devices:
        caps = device["capabilities"]
        observed = caps.get("ub_bytes", {})
        if observed.get("status") == "observed":
            require(ub <= observed["value"], f"PE {device['pe']}, runtime device {device['device_id']} needs "
                    f"{ub} B of UB per owner, observed {observed['value']} B ({observed['source']})")
        cores = caps.get("vector_cores", {})
        if layout and layout["qp"] and config["engine"] == "sdma" and cores.get("status") == "observed":
            queues = config["engine_config"]["local_qps"]
            require(queues <= cores["value"], f"PE {device['pe']}: local_qps={queues} exceeds observed capacity")


def _environment_summary(environment, target):
    """Keep provenance shared by every execution; device facts stay in target."""
    summary = {key: environment[key] for key in ("collected_at", "host", "software") if key in environment}
    if target.get("rdma_backend"):
        summary["rdma_devices"] = [
            {"name": nic["name"], "backend": nic["backend"],
             "ports": [{"port": port.get("port"), "state": port.get("state")} for port in nic.get("ports", [])]}
            for nic in environment["rdma_devices"]
            if nic["backend"] == target["rdma_backend"]
        ]
    return summary


def create_plan(resolved, *, environment, soc_type=None, rdma_backend=None, build_dir=None):
    config = resolved["config"]
    target = resolve_build_environment(config, environment, soc_type=soc_type, rdma_backend=rdma_backend)
    layout = execution_layout(config)
    check_resources(config, layout, target["devices"])
    build = create_build_spec(config, target, environment, build_dir or BENCHMARK_ROOT / "artifacts/build")
    plan = deepcopy(dict(config=config, layout=layout, build=build, target=target,
                         environment=_environment_summary(environment, target)))
    return dict(format="plan", plan_hash=fingerprint(plan), plan=plan, stage_state="frozen", build=None)
