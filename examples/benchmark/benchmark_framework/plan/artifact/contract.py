# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify untrusted Plan inputs without probing the machine or reselecting a build."""
import re

from ...common import fingerprint, read_json, require, require_format
from ...common.p2p_qp_layout import P2P_EXECUTION_CONTRACT
from ...environment.environment_json_validator import validate_capabilities, validate_device_ids, validate_host_software
from ...schema import resolve
from ..build.spec import (BUILD_TARGET, LIBRARIES, _build_feature, _validate_target, binary_path,
                          build_identity, local_ranks)
from ..task_planner import check_resources, execution_layout


def verify_plan(artifact):
    require_format(artifact, "plan")
    plan = artifact["plan"]
    require(artifact["plan_hash"] == fingerprint(plan), "plan_hash mismatch")
    config, target, env, build = (plan[k] for k in ("config", "target", "environment", "build"))
    require(set(plan) == {"config", "layout", "environment", "build", "target"}, "unexpected Plan fields")
    worker, engine = config["case"], config["engine"]
    if worker == "p2p":
        require(build.get("p2p_execution_contract") == P2P_EXECUTION_CONTRACT,
                "incompatible P2P launch contract; re-plan and rebuild from the original configuration")
    resolved = resolve(config)
    require(fingerprint(resolved["config"]) == fingerprint(config)
            and fingerprint(execution_layout(config)) == fingerprint(plan["layout"]),
            "plan: inconsistent resolved request or layout")
    validate_host_software(env)
    cann = env["software"].get("cann", {})
    _validate_target(config, target["soc_type"], target["rdma_backend"])
    binary = binary_path(build)
    suffix = (worker, engine, fingerprint(build_identity(build)), "bin", BUILD_TARGET)
    require(binary.is_absolute() and binary.parts[-5:] == suffix and set(build["binaries"]) == {engine}
            and build["case"] == worker and build["backend"] == engine
            and build["soc"] == target["soc_type"] and build["rdma"] == target["rdma_backend"]
            and build["feature"] == _build_feature(config) and build["cann_home"] == cann.get("home")
            and build["cann_version"] == cann.get("version"), "plan: build identity differs from request or target")
    if artifact["stage_state"] == "ready":
        products = artifact["build"]["sha256"]
        require(products.keys() == {BUILD_TARGET, *LIBRARIES} and
                all(re.fullmatch("[0-9a-f]{64}", digest) for digest in products.values()), "invalid ready build evidence")
    ranks = local_ranks(env["host"], config["launch"])
    devices = target["devices"]
    require(len(ranks) == len(devices), "plan: invalid local WORLD")
    validate_device_ids(devices, env["host"])
    for rank, device in zip(ranks, devices):
        validate_capabilities(device["capabilities"])
        cores = device["capabilities"].get("vector_cores", {})
        observed = cores.get("status") == "observed"
        require(all(type(device[k]) is type(rank[k]) and rank[k] == device[k] for k in ("pe", "host", "device_id"))
                and device["soc_type"] == target["soc_type"]
                and device["vector_capacity"] == ("observed" if observed else "runtime")
                and (not observed or config["resources"]["cores"] <= cores["value"]),
                "plan: invalid PE/device binding or capacity")
    check_resources(config, plan["layout"], devices)
    return artifact


def load_plan(path):
    return verify_plan(read_json(path))


def ready_hash(artifact):
    return fingerprint([artifact["plan_hash"], artifact["build"]["sha256"]])
