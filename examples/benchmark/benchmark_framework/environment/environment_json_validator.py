# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate an environment JSON snapshot without querying the machine."""
from ..common import (
    COMMUNICATION_VARIABLES,
    RDMA_BACKENDS,
    require,
)


def validate_capabilities(capabilities):
    require(isinstance(capabilities, dict) and set(capabilities) <= {"vector_cores", "ub_bytes"},
            "environment: invalid device capabilities")
    for name, fact in capabilities.items():
        require(isinstance(fact, dict) and fact.get("status") in ("observed", "unknown", "unsupported"),
                f"environment: invalid {name} capability status")
        if fact["status"] == "observed":
            require(type(fact.get("value")) is int and fact["value"] > 0
                    and isinstance(fact.get("source"), str) and fact["source"],
                    f"environment: {name} requires a positive integer and evidence source")
        else:
            require(fact.get("value") is None, f"environment: unknown {name} must have null value")


def validate_host_software(value):
    """The execution-relevant snapshot fields are also present in a frozen Plan."""
    require(isinstance(value.get("host"), dict) and isinstance(value.get("software"), dict),
            "environment: host and software must be objects")
    for name in ("cann", "hdk", "shmem"):
        details = value["software"].get(name, {})
        require(isinstance(details, dict), f"environment: software.{name} must be an object")
        keys = ("branch", "commit") if name == "shmem" else ("version", "source")
        for key in keys:
            require(details.get(key) is None or isinstance(details[key], str),
                    f"environment: software.{name}.{key} must be a string or null")
        if name == "shmem":
            require(details.get("dirty") is None or isinstance(details["dirty"], bool),
                    "environment: software.shmem.dirty must be a boolean or null")
    visible = value["host"].get("ascend_rt_visible_devices")
    require(visible is None or isinstance(visible, str), "environment: invalid device visibility")
    library_path = value["host"].get("ld_library_path")
    require(library_path is None or isinstance(library_path, str), "environment: invalid library path")
    communication = value["host"].get("communication_environment", {})
    require(isinstance(communication, dict) and set(communication) <= set(COMMUNICATION_VARIABLES)
            and all(isinstance(item, str) for item in communication.values()),
            "environment: invalid communication environment")
    cann = value["software"].get("cann", {})
    require(isinstance(cann, dict) and (cann.get("home") is None or isinstance(cann["home"], str)),
            "environment: invalid CANN home")


def validate_environment(value):
    """Check the independent snapshot contract; unknown facts remain null."""
    require(isinstance(value, dict), "environment snapshot must be an object")
    require(isinstance(value.get("collected_at"), str) and value["collected_at"], "environment: missing collected_at")
    validate_host_software(value)
    for name in ("devices", "rdma_devices"):
        require(isinstance(value.get(name), list), f"environment: {name} must be an array")
    ids = []
    for device in value["devices"]:
        require(isinstance(device, dict) and type(device.get("device_id")) is int and device["device_id"] >= 0,
                "environment: invalid NPU device_id")
        ids.append(device["device_id"])
        require("soc_type" in device and (device["soc_type"] is None or isinstance(device["soc_type"], str)),
                "environment: missing or invalid device SoC")
        require(isinstance(device.get("memory", {}), dict) and isinstance(device.get("roce", {}), dict),
                "environment: device memory/roce must be objects")
        validate_capabilities(device.get("capabilities", {}))
    require(len(ids) == len(set(ids)), "environment: duplicate device_id")
    names = []
    for nic in value["rdma_devices"]:
        require(isinstance(nic, dict) and isinstance(nic.get("name"), str) and nic["name"],
                "environment: invalid RDMA device name")
        names.append(nic["name"])
        require("backend" in nic and nic["backend"] in (None,) + RDMA_BACKENDS, "environment: invalid RDMA backend")
        require(isinstance(nic.get("ports"), list), "environment: RDMA ports must be an array")
        for port in nic["ports"]:
            require(isinstance(port, dict) and "state" in port and
                    (port["state"] is None or isinstance(port["state"], str)), "environment: invalid RDMA port state")
    require(len(names) == len(set(names)), "environment: duplicate RDMA device name")
    return value
