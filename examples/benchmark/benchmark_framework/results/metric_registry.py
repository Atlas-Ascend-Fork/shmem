# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Metric names, units and completion preconditions shared with the offline UI."""

from ..common import DTYPE_BYTES
from ..common.p2p_qp_layout import core_payload_bytes

_OVERALL = '该方向总有效载荷除以该方向最长核耗时'
_CORE_SUM = '该方向内，每核按自己的载荷和耗时算带宽，再相加'
_LATENCY = '该方向最长核耗时除以正式轮数'
METRICS = {
    'aggregate_bandwidth_gbps': ('双向整体带宽之和', 'GB/s', True, '两个方向分别计算整体带宽后相加'),
    'bidirectional_sum_core_bandwidth_gbps': ('双向各核带宽之和', 'GB/s', True, '两个方向的各核带宽相加，每核独立计时'),
    'diagnostic_gbps': ('双向总吞吐（按较长方向耗时）', 'GB/s', True, '双向总有效载荷除以两个方向中较长的耗时'),
    'direction_0_bandwidth_gbps': ('方向 0 整体带宽', 'GB/s', True, _OVERALL),
    'direction_1_bandwidth_gbps': ('方向 1 整体带宽', 'GB/s', True, _OVERALL),
    'sum_core_bandwidth_gbps': ('各核带宽之和', 'GB/s', True, _CORE_SUM),
    'direction_0_sum_core_bandwidth_gbps': ('方向 0 各核带宽之和', 'GB/s', True, _CORE_SUM),
    'direction_1_sum_core_bandwidth_gbps': ('方向 1 各核带宽之和', 'GB/s', True, _CORE_SUM),
    'direction_0_latency_us': ('方向 0 每轮时延', 'µs', False, _LATENCY),
    'direction_1_latency_us': ('方向 1 每轮时延', 'µs', False, _LATENCY),
}


def _gibps_key(key):
    return key.replace("_gbps", "_gibps")


def _add_gibps(values):
    values.update({_gibps_key(k): v * 1e9 / 2**30 for k, v in values.items() if k.endswith("_gbps")})


def catalog(summaries):
    available = set()
    for point in summaries:
        available.update(point["metric_statistics"])
    entries = {}
    for key, (label, unit, higher, description) in METRICS.items():
        if key not in available:
            continue
        entries[key] = dict(label=label, unit=unit, higher_is_better=higher, description=description)
        if unit == "GB/s":
            entries[_gibps_key(key)] = dict(entries[key], unit="GiB/s")
    return entries


def _cores(samples, hz, payloads, rounds):
    """Explicit QP layouts report all core timers, including one-to-one mappings."""
    for sample in samples:
        index, cycles = sample["core_id"], sample["cycles"]
        core = dict(core_id=index, duration_us=cycles / (hz / 1e6))
        if payloads:
            payload = payloads[index] * rounds
            core.update(payload_bytes=payload, bandwidth_gbps=payload * hz / cycles / 1e9)
            _add_gibps(core)
        yield core


def measure(task, samples):
    """Compute each rate from the corresponding direction or core timer."""
    timer = samples[0]
    timing = timer["timing"]
    fields = task["execution"]
    schedule = fields["schedule"]
    rounds, window = schedule["logical_rounds"], schedule["window_rounds"]
    qp = fields.get("qp_plan")
    multi_qp = fields["qp_per_peer"] > fields["cores"]
    payloads = None
    if multi_qp:
        payloads = core_payload_bytes(task["size"], DTYPE_BYTES[timer["dtype"]], qp["core_qp_offsets"])

    hz = timing["frequency_hz"]
    direction_bytes = task["size"] * rounds
    both = len(timing["directions"]) == 2
    metrics, details = {}, []
    for direction in timing["directions"]:
        index = direction["direction_id"]
        prefix = f"direction_{index}_"
        duration = direction["total_cycles"] / (hz / 1e6)
        metrics[prefix + "latency_us"] = duration / rounds
        detail = dict(direction_id=index)
        if schedule["aggregate_depth"]:
            detail["batch_latency_us"] = duration / ((rounds + window - 1) // window)
        if qp:
            detail["cores"] = list(_cores(direction["core_samples"], hz, payloads, rounds))
        if multi_qp:
            key = prefix + "sum_core_bandwidth_gbps" if both else "sum_core_bandwidth_gbps"
            metrics[key] = sum(c["bandwidth_gbps"] for c in detail["cores"])
        else:
            metrics[prefix + "bandwidth_gbps"] = direction_bytes * hz / direction["total_cycles"] / 1e9
        details.append(detail)

    payload = len(details) * direction_bytes
    if both:
        if multi_qp:
            metrics["bidirectional_sum_core_bandwidth_gbps"] = (
                metrics["direction_0_sum_core_bandwidth_gbps"] + metrics["direction_1_sum_core_bandwidth_gbps"])
        else:
            metrics["aggregate_bandwidth_gbps"] = (
                metrics["direction_0_bandwidth_gbps"] + metrics["direction_1_bandwidth_gbps"])
            metrics["diagnostic_gbps"] = payload * hz / timing["total_cycles"] / 1e9
    _add_gibps(metrics)
    return dict(metrics=metrics, directions=details, payload_bytes=payload)


def p2p_counts(task):
    """Adapter requests are derived. Native API counts and actual QP activity remain unknown."""
    fields = task["execution"]
    schedule = fields["schedule"]
    count, window = schedule["logical_rounds"], schedule["window_rounds"]
    full, tail = divmod(count, window)
    windows = full + bool(tail)
    directions = 2 if task["operation"].startswith("bi_") else 1
    issuers = directions * (fields["qp_per_peer"] if "qp_plan" in fields else fields["cores"])
    counts = dict(source="derived_from_completed_schedule", window_rounds=window, full_batches=full, tail_rounds=tail,
                  batch_lengths_mixed=bool(full and tail), completed_windows_per_owner=windows,
                  payload_adapter_requests=issuers * count, channel_completions=directions * fields["cores"] * windows,
                  aggregate_submits=issuers * windows if schedule["aggregate_depth"] else 0,
                  aggregate_defers=issuers * (count - windows) if schedule["aggregate_depth"] else 0)
    if "qp_plan" in fields:
        counts["qp_quiet_calls"] = issuers * windows
    return counts
