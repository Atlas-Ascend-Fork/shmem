# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Static engine and launch relations shared by every layered request."""
from ..common import UDMA_SELECTOR_FIELDS, is_contiguous_gm_rma, p2p_attributes, require, supports_p2p_shared_jetty
from ..common.constants import UB_STAGING_ALIGNMENT_BYTES


def validate_staging(resources, minimum, maximum=None):
    capacity = resources["ub_bytes_per_owner"]
    limit = resources["max_ub_bytes_per_owner"]
    if maximum is not None:
        limit = min(limit, maximum)
    require(minimum <= capacity <= limit and capacity % UB_STAGING_ALIGNMENT_BYTES == 0,
            f"resources.ub_bytes_per_owner={capacity} B: need {UB_STAGING_ALIGNMENT_BYTES}-byte alignment "
            f"and {minimum}..{limit} B")


def validate_engine_config(raw):
    """Validate engine parameter relations without inspecting hardware."""
    engine, params = raw["engine"], raw["engine_config"]
    require(engine != "mte" or raw["api_variant"] == "default",
            "api_variant: MTE only exposes the default API")
    if params.get("udma_shared_jetty"):
        require(supports_p2p_shared_jetty(raw),
                "engine_config.udma_shared_jetty: requires ordinary two-PE AIV UDMA P2P")
        require(params.get("qp_mapping") == "rank_qp",
                "engine_config.qp_mapping: the shared-jetty configuration policy requires rank_qp")
    if engine == "udma":
        attributes = p2p_attributes(raw) if raw["case"] == "p2p" else None
        has_udma_selector = attributes is not None and is_contiguous_gm_rma(attributes)
        if has_udma_selector and attributes["submit_kind"] == "aggregate":
            require(params["udma_wqe_pipe"] == "mte3",
                    "engine_config.udma_wqe_pipe: aggregate requires mte3")
        if not has_udma_selector:
            for field, default in zip(UDMA_SELECTOR_FIELDS, ("mte3", "no", False)):
                require(params[field] == default,
                        f"engine_config.{field}: only ordinary AIV UDMA P2P supports a nondefault selector")


def validate_launch_config(raw):
    """Check static launch mappings and control-channel configuration."""
    launch = raw["launch"]
    ranks = launch["rank_map"]
    require(len(ranks) == launch["world_size"], "launch.rank_map: length must equal world_size")
    require(sorted(item["pe"] for item in ranks) == list(range(launch["world_size"])),
            "launch.rank_map: PE IDs must uniquely cover 0..world_size-1")
    groups = {}
    for item in ranks:
        host = "localhost" if launch["launcher"] == "local" else item["host"]
        groups.setdefault(host, []).append(item)
    for host, local in groups.items():
        require(sorted(item["local_rank"] for item in local) == list(range(len(local))),
                f"launch.rank_map: local_rank on {host!r} must uniquely cover 0..local_size-1")
        require(len({item["device_id"] for item in local}) == len(local),
                f"launch.rank_map: duplicate device binding on {host!r}")
    transport, endpoint = launch.get("control_transport"), launch.get("coordinator_endpoint")
    if transport == "tcp":
        require(endpoint is not None, "launch.coordinator_endpoint: required for tcp control")
        host, separator, port = endpoint.rpartition(":")
        require(bool(host and separator and port.isdecimal()) and 1 <= int(port) <= 65535,
                "launch.coordinator_endpoint: expected host:port with port in 1..65535")
    else:
        require(endpoint is None, "launch.coordinator_endpoint: only valid with tcp control")
    require(transport != "parent_ipc" or launch["launcher"] == "local",
            "launch.control_transport: parent_ipc requires launcher=local")
