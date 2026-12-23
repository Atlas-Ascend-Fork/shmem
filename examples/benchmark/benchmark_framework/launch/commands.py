# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Encode the frozen task directly in the existing Native ABI."""
from ..common import P2P_PATH_FIELDS


def _p2p(config, task):
    case, resources = config["case_config"], config["resources"]
    fields = task["execution"]
    schedule = fields["schedule"]
    args = {key: schedule[key] for key in P2P_PATH_FIELDS}
    args.update(operation=task["operation"], cores=fields["cores"], datatype=case["dtype"],
                requested_size_bytes=fields["requested_size_bytes"], size_scope=fields["size_scope"])
    if "qp_plan" in fields:
        qp = fields["qp_plan"]
        args.update(core_qp_offsets=qp["core_qp_offsets"], qp_ids=qp["qp_ids"], qp_channel=qp["channel"])
    if schedule["layout_kind"] == "contiguous":
        args["size"] = task["size"]
    if fields.get("core_offset_bytes"):
        args["core_offset_bytes"] = fields["core_offset_bytes"]
    args.update(qp_per_peer=fields["qp_per_peer"], ub_size=resources["ub_bytes_per_owner"],
                warmup_iterations=fields["warmup_iterations"], correctness_epochs=fields["correctness_epochs"],
                validate=config["validation"]["mode"])
    for key in ("logical_rounds", "window_rounds", "correctness_window", "completion_every_requested",
                "measurement_mode", "mode_source"):
        args[key] = schedule[key]
    args["max_arena_bytes"] = resources["max_arena_bytes"]
    if config["engine"] == "udma":
        args.update(udma_wqe_pipe=fields["udma_wqe_pipe"], udma_order=fields["udma_order"],
                    udma_fence=int(fields["udma_fence"]))
    if "udma_shared_jetty" in fields:
        args["shared_jetty"] = int(fields["udma_shared_jetty"])
    if schedule["layout_kind"] == "strided":
        args["layout"] = ",".join(str(case["layout"][k]) for k in ("repeat", "length", "src_ld", "dst_ld"))
    elif schedule["protocol"] == "l2":
        args["enable_l2"] = int(case["enable_l2"])
    elif schedule["protocol"] == "relay":
        args["relay_pe"] = fields["relay_pe"]
    return args


def _options(worker, config, task):
    if worker == "p2p":
        return _p2p(config, task)
    case, ex = config["case_config"], task["execution"]
    if worker == "atomic":
        return dict(atomic_operation=task["operation"], datatype=case["dtype"], atomic_batch=ex["batch"],
                    atomic_mode=ex["mode"], iterations=ex["iterations"], repetitions=ex["repetitions"],
                    warmup=ex["warmup"], correctness_epochs=ex["correctness_epochs"])
    args = dict(operation=task["operation"], datatype=case["dtype"], size=task["size"], ub_size=ex["ub_size_bytes"],
                cores=ex["cores"], qp_per_peer=ex["qp_count"] or 1, rounds=ex["rounds"], warmup=ex["warmup_rounds"],
                correctness_epochs=ex["correctness_epochs"], validate=config["validation"]["mode"])
    if worker == "alltoall":
        args.update(size_scope=ex["size_scope"], algorithm=ex["algorithm"], peer_concurrency=ex["peer_concurrency"])
    else:
        args["root"] = ex["root"]
    return args


def commands(plan, task, endpoint):
    build, config = plan["build"], plan["config"]
    engine, worker = build["backend"], build["case"]
    args = ["--case", worker, "--pes", str(config["launch"]["world_size"]), "--ipport", endpoint, "--backend", engine]
    for name, value in _options(worker, config, task).items():
        args.extend(["--" + name.replace("_", "-"), " ".join(map(str, value)) if isinstance(value, list) else str(value)])
    return [[build["binaries"][engine], "--pe-id", str(d["pe"]), "--fnpu", str(d["device_id"]),
             "--vector-capacity", "runtime", *args] for d in plan["target"]["devices"]]
