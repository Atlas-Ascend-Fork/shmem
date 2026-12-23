# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate layered requests and resolve fixed defaults before Plan."""

from copy import deepcopy

from jsonschema import Draft7Validator, validators

from .cases import CASES
from ..common import BenchmarkError, fingerprint, read_json, require, require_format
from ..common.p2p_qp_layout import normalize_qp_mapping, uses_qp_layout
from .config_rules import validate_engine_config, validate_launch_config

from ..common.project_paths import CONFIG_ROOT as CONFIG_DIR
CONFIG_SCHEMA = read_json(CONFIG_DIR / "benchmark_config.schema.json")
BLOCKS = ("launch", "case_config", "resources", "engine_config", "measurement", "validation")
StrictValidator = validators.extend(Draft7Validator, type_checker=
    Draft7Validator.TYPE_CHECKER.redefine("integer", lambda checker, value: type(value) is int))


def _block_schema(config, name):
    definition = name
    if name == "case_config":
        definition = "case_" + config["case"]
    elif name == "engine_config":
        definition = "engine_" + config["engine"]
    elif name == "measurement" and config["case"] != "p2p":
        definition = "measurement_atomic" if config["case"] == "atomic" else "measurement_team"
    return CONFIG_SCHEMA["definitions"][definition]


def resolve(raw):
    """Check an external request and fill the defaults consumed by all later stages."""
    error = next(StrictValidator(CONFIG_SCHEMA).iter_errors(raw), None)
    if error is not None:
        path = ".".join(map(str, error.absolute_path)) or "$"
        raise BenchmarkError(f"{path}: {error.message}")

    config = dict(raw)
    for name in BLOCKS:
        block = config[name] = raw[name].copy()
        for key, rule in _block_schema(config, name)["properties"].items():
            if key in block:
                continue
            if "$ref" in rule:
                rule = CONFIG_SCHEMA["definitions"][rule["$ref"].rsplit("/", 1)[1]]
            if "default" in rule:
                block[key] = deepcopy(rule["default"])

    case = config["case_config"]
    if uses_qp_layout(config):
        normalize_qp_mapping(config)
    elif config["case"] == "p2p":
        require(case["size_scope"] != "per_qp", "case_config.size_scope=per_qp: requires ordinary explicit QP P2P")

    validate_launch_config(config)
    CASES[config["case"]](config)
    validate_engine_config(config)
    case.pop("chunk_bytes", None)
    return {"format": "resolved", "config": config}


def load_resolved(path):
    saved = read_json(path)
    require_format(saved, "resolved")
    require("config" in saved, "missing resolved request")
    resolved = resolve(saved["config"])
    require(fingerprint(resolved) == fingerprint(saved), "noncanonical resolved request")
    return resolved
