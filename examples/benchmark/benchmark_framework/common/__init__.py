# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared JSON, artifact and error helpers for the benchmark stages."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

TEAM_SCOPES = {"broadcast": "root_team_window", "incast": "root_team_window", "alltoall": "team_window"}
P2P_PATH_FIELDS = ("source_memory", "destination_memory", "layout_kind", "submit_kind", "protocol")
UDMA_SELECTOR_FIELDS = ("udma_wqe_pipe", "udma_order", "udma_fence")

DTYPE_BYTES = {"float": 4, "int8": 1, "int16": 2, "int32": 4, "int64": 8,
               "uint8": 1, "uint16": 2, "uint32": 4, "uint64": 8}


class BenchmarkError(ValueError):
    """A configuration or stage error suitable for displaying to the caller."""


class BenchmarkTimeout(BenchmarkError):
    """A real process/bootstrap deadline expired."""


def configured_queues(config):
    params = config["engine_config"]
    return params.get("local_qps", params.get("qps_per_peer", 1))


def p2p_attributes(config):
    case = config["case_config"]
    operation = config["operation"]
    protocol = "rma"
    if case.get("algorithm") == "relay":
        protocol = "relay"
    elif operation == "put_signal":
        protocol, operation = "signal", "put"
    elif "enable_l2" in case:
        protocol = "l2"
    if case.get("direction") == "bidirectional":
        operation = "bi_" + operation
    return dict(source_memory=case.get("source_memory", "HBM"),
                destination_memory=case.get("destination_memory", "HBM"),
                layout_kind="strided" if "layout" in case else "contiguous",
                submit_kind=config["engine_config"].get("mode", "plain"), protocol=protocol,
                backend=config["engine"], operation=operation, cores=config["resources"]["cores"],
                qp_per_peer=configured_queues(config))


def is_contiguous_gm_rma(attributes):
    return (attributes["protocol"] == "rma" and attributes["layout_kind"] == "contiguous"
            and attributes["source_memory"] == attributes["destination_memory"] == "HBM")


def supports_p2p_shared_jetty(config, attributes=None):
    """Find ordinary two-PE AIV UDMA P2P requests with a native Shared Jetty option."""
    return (config["case"] == "p2p" and config["engine"] == "udma"
            and config["launch"]["world_size"] == 2
            and config["operation"] in ("put", "get")
            and is_contiguous_gm_rma(attributes if attributes is not None else p2p_attributes(config)))


def require(condition, message):
    if not condition:
        raise BenchmarkError(message)


def require_format(value, kind):
    require(isinstance(value, dict) and value.get("format") == kind,
            f"expected {kind} artifact, incompatible format")


def fingerprint(value):
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
    except ValueError as exc:
        raise BenchmarkError(f"cannot fingerprint JSON: {exc}") from exc
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BenchmarkError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def finite_float(token):
    value = float(token)
    require(math.isfinite(value), f"nonfinite JSON number: {token}")
    return value


def parse_json(text):
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=finite_float, parse_float=finite_float)


def read_json(path):
    try:
        return parse_json(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"cannot read JSON {path}: {exc}") from exc


@contextmanager
def atomic_output(path, *, replace=False, newline=None):
    """Publish one closed sibling file, exclusively unless replacement was requested."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, newline=newline, delete=False) as stream:
            temporary = Path(stream.name)
            yield stream
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_json(path, value, *, replace=True):
    with atomic_output(path, replace=replace) as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


COMMUNICATION_VARIABLES = ("HCCL_RDMA_TC", "HCCL_RDMA_SL", "IBV_EXTEND_DRIVERS")
RDMA_BACKENDS = ("XSCALE", "HNS_1825")


def parse_device_visibility(visible):
    if not visible:
        return []
    parts = visible.split(",")
    require(all(re.fullmatch(r"[0-9]+", part.strip()) for part in parts),
            "environment: invalid ASCEND_RT_VISIBLE_DEVICES")
    mapping = [int(part) for part in parts]
    require(len(mapping) == len(set(mapping)), "environment: ASCEND_RT_VISIBLE_DEVICES has duplicate devices")
    return mapping


def map_visible_device_ids(visible_devices, device_ids):
    require(all(type(index) is int and index >= 0 for index in device_ids)
            and len(set(device_ids)) == len(device_ids),
            "environment: runtime device IDs must be unique nonnegative integers")
    mapping = parse_device_visibility(visible_devices)
    if not mapping:
        return list(device_ids)
    require(all(index < len(mapping) for index in device_ids),
            "environment: ASCEND_RT_VISIBLE_DEVICES cannot map the required runtime devices")
    return [mapping[index] for index in device_ids]
