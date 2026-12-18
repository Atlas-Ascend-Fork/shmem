# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Freeze logical AIV P2P scheduling before native allocation."""
from . import P2P_PATH_FIELDS


def p2p_schedule(config, is_check, attributes):
    measurement = config["measurement"]
    measured_rounds = measurement["iterations"]
    rounds = config["validation"]["correctness_iterations"] if is_check else measured_rounds
    is_aggregate = attributes["submit_kind"] == "aggregate"
    has_ub = "UB" in (attributes["source_memory"], attributes["destination_memory"])
    interval = config["resources"]["completion_every"]
    mode = measurement.get("mode", "bandwidth" if is_aggregate or min(interval, measured_rounds) > 1 else "latency")
    window = interval if is_aggregate else 1 if mode == "latency" else min(measured_rounds, interval)
    correctness_window = 0
    if is_check:
        correctness_window = config["validation"]["window_epochs"]
        if has_ub or attributes["protocol"] == "l2":
            window = 1
        elif not is_aggregate:
            window = min(rounds, window)
    return dict(logical_rounds=rounds, window_rounds=window, tail_rounds=rounds % window,
                correctness_window=correctness_window, completion_every_requested=interval,
                aggregate_depth=window if is_aggregate else 0,
                measurement_mode=mode, mode_source="explicit" if "mode" in measurement else "legacy_inferred")


def p2p_result_schedule(attributes, schedule):
    """Keep the native result v1 schedule shape, including the path display fields."""
    return {**schedule, **{field: attributes[field] for field in P2P_PATH_FIELDS}}
