# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Bind native receipts and validation summaries to frozen tasks and WORLD ranks."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

from ..common import BenchmarkError, TEAM_SCOPES, fingerprint, require
from ..common.buffer_layout import check_arena_budget
from ..common.constants import CACHE_LINE, P2P_SIGNAL_BASE
from .worker_evidence import atomic
from .result_parser import ValidationFailure, expect_counts, expect_fields, integer, parse_log


# This table is also compiled into the native writer via measurement.h.
@lru_cache(maxsize=1)
def _soc_timer_rates():
    table = Path(__file__).resolve().parents[1] / 'common' / 'soc_timer_rates.h'
    source = table.read_text(encoding='utf-8')
    rates = {}
    for soc in ('Ascend910B', 'Ascend950'):
        symbol = f'k{soc}TimerHz'
        values = re.findall(rf'^\s*constexpr\s+uint64_t\s+{symbol}\s*=\s*(\d+)\s*;', source, re.M)
        require(len(values) == 1 and int(values[0]) > 0, f'{table}: expected one positive {symbol}')
        rates[soc] = int(values[0])
    return rates


def log_digest(entry):
    return sha256(entry["text"].encode(entry.get("encoding", "utf-8"))).hexdigest()


def read_logs(jobs, base):
    """Keep diagnostic bytes even for a failed job. Only read sibling PE files."""
    logs = {}
    for job in jobs:
        for process in job["processes"]:
            name = process.get("log")
            path = base / name
            require(len(Path(name).parts) == 2 and not Path(name).anchor and path.parent.parent == base
                    and ".." not in Path(name).parts and not path.parent.is_symlink() and not path.is_symlink(),
                    "expected a relative local PE log")
            try:
                require(path.stat().st_nlink == 1, "independent tasks require distinct per-PE logs")
                data = path.read_bytes()
            except OSError:
                continue  # The affected job will identify the missing PE log.
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                logs[name] = dict(text=data.decode("latin-1"), encoding="latin-1")
            else:
                logs[name] = dict(text=text)
    return logs


def _p2p(plan, task, row, messages):
    config, point = plan['config'], task['execution']
    rank = row['rank']
    observation = row['details'].get('udma_jetty_observation')
    require(observation is None or isinstance(observation, dict), 'invalid UDMA Jetty observation')
    execution, details = row['execution'], row['details']
    check = task['phase'] == 'correctness'
    attributes = point['schedule']
    protocol, engine = attributes['protocol'], config['engine']
    relay = protocol == 'relay'
    slots = (min(point['correctness_epochs'], attributes['correctness_window']) if check
             else attributes['window_rounds'] if protocol in ('signal', 'relay') else 1)
    expect_fields(execution['schedule'], slot_capacity=slots)
    qp = config['api_variant'] == 'qp'
    expect_fields(execution, api_variant=config['api_variant'],
                  ub_size_bytes=config['resources']['ub_bytes_per_owner'], validate=config['validation']['mode'])
    if not check:
        issuer = rank == 0 or row['operation'].startswith('bi_')
        mechanism = None
        if issuer:
            mechanism = 'pipeline_barrier' if engine == 'mte' else ('qp_quiet' if qp else 'engine_quiet')
        expect_fields(execution, completion_effective='engine_complete', completion_mechanism=mechanism)
        if engine == 'mte':
            expect_fields(execution, completion_apis=['AscendC::PipeBarrier<PIPE_ALL>'] if issuer else [])
        else:
            engine_api = {'sdma': 'sdma', 'udma': 'udma', 'rdma': 'roce'}[engine]
            quiet = 'aclshmemx_' + engine_api + ('_qp' if qp else '') + '_quiet'
            expect_fields(execution, completion_apis=[quiet] if issuer else [])
    if engine == 'rdma':
        expect_fields(execution, rdma_backend=plan['target']['rdma_backend'] or 'IN_DIE')
    case = config['case_config']
    if protocol in ('signal', 'l2', 'relay'):
        source, destination = case['pairs'][0]
        expect_fields(execution, source_pe=source, destination_pe=destination)
    if attributes['layout_kind'] == 'strided':
        expect_fields(execution['layout'], **case['layout'])
    expect_fields(execution, source_memory=attributes['source_memory'],
                  destination_memory=attributes['destination_memory'])
    if protocol == 'l2':
        expect_fields(execution, enable_l2=case['enable_l2'])
    if relay:
        mid = point['relay_pe']
        role = (
            'issuer' if rank == 0 else 'relay' if rank == mid else
            'source' if row['operation'] == 'get' else 'target'
        )
        expect_fields(execution, actual_pe=3-mid, route_slot=(3-mid)*3+mid, role=role)
    counts = row['counts']
    require(counts is None or all(v is None for k, v in counts.items() if k not in ('scope', 'interval', 'source')),
            'unavailable P2P API counts')
    if not check:
        verified = config['validation']['mode'] == 'full'
        expected = ('pass' if messages else 'not_applicable') if verified else 'not_requested'
        checked = slots if messages and verified else 0
        expect_fields(row['validation'], status=expected, checked_messages=checked,
                      checked_bytes=checked * row['size_bytes'], failures=0)
    if protocol == 'signal' and messages and (check or config['validation']['mode'] == 'full'):
        epoch = row['epoch'] if check else config['measurement']['warmup'] + attributes['logical_rounds'] - 1
        expect_fields(details, checked_signals=messages if check else slots,
                      final_signal=P2P_SIGNAL_BASE + epoch)


def validate_direction_samples(timing, count, cores=None):
    directions = timing['directions']
    require([d['direction_id'] for d in directions] == list(range(count)), 'wrong native direction samples')
    if count:
        expect_fields(timing, total_cycles=max(d['total_cycles'] for d in directions))
    if cores is not None:
        for direction in directions:
            samples = direction.get('core_samples')
            require(isinstance(samples, list) and [s['core_id'] for s in samples] == list(range(cores)),
                    'missing or misordered P2P core samples')
            expect_fields(direction, total_cycles=max(s['cycles'] for s in samples))


def _team(plan, task, row):
    case, rank, edges = row["worker"], row["rank"], task["edges"]
    ex = task["execution"]
    if row["engine"] == "rdma":
        expect_fields(row["execution"], rdma_backend=plan["target"]["rdma_backend"] or "IN_DIE")
    # All-to-All sources below this rank skip themselves before the destination.
    peers, size = len(edges), task["size"]
    if case == "alltoall":
        left = edges[rank - 1] if rank else 0
        right = edges[rank] if rank < peers else 0
        messages = rank * bool(left) + (peers - rank) * bool(right)
        received = rank * left + (peers - rank) * right
    else:
        messages = int(rank != ex["root"]) if case == "broadcast" else peers * int(rank == ex["root"])
        received = messages * size
    checked = plan["config"]["validation"]["mode"] == "full"
    expect_fields(row["validation"], status="pass" if checked else "not_requested",
                  checked_messages=messages if checked else 0, checked_bytes=received if checked else 0, failures=0)
    if row["timing"] is None:
        require(row["counts"] is None, "unexpected repeated team counters")
    else:
        groups = ex["rounds"] * (peers + 1 if case == "alltoall" else 1)
        payload = sum(edges) * groups
        expect_counts(row["counts"], scope="team", source="native_software_accounting", interval="measurement",
                      useful_remote_bytes=payload, source_payload_bytes=size * groups if case == "broadcast" else payload,
                      logical_messages=sum(map(bool, edges)) * groups)


def _identity(plan, task, row, rank, epoch):
    config, fields = plan["config"], task["execution"]
    case, worker = config["case_config"], plan["build"]["case"]
    expect_fields(row, rank=rank, phase=task["phase"], worker=worker, world_size=config["launch"]["world_size"],
                  engine=config["engine"], dtype=case["dtype"], operation=task["operation"], size_bytes=task["size"],
                  epoch=epoch)
    execution = row["execution"]
    for key, expected in fields.items():
        if key == "schedule":
            expect_fields(execution[key], **expected)
        elif key == "qp_plan":
            require(fingerprint(execution[key]) == fingerprint(expected), "native QP ownership or workspace differs")
        else:
            expect_fields(execution, **{key: expected})
    require(("qp_plan" in execution) == ("qp_plan" in fields), "unexpected QP mapping")
    timing = row["timing"]
    timed = rank == fields.get("timer_rank", 0) and epoch is None
    require((timing is not None) == timed, "wrong timing publisher or missing timer")
    if timed:
        directions = 0
        if worker in TEAM_SCOPES:
            scope, sample = TEAM_SCOPES[worker], "single_timing_rank"
        elif worker == "atomic":
            scope, sample = "device_protocol", "atomic_issuer_interval"
        else:
            scope, sample = "max_core_duration", "active_direction_spans"
            directions = 2 if task["operation"].startswith("bi_") else 1
        expect_fields(timing, scope=scope, sample_scope=sample,
                      source="AscendC::GetSystemCycle", frequency_source="native_soc_cycles_per_microsecond",
                      frequency_hz=_soc_timer_rates()[plan["target"]["soc_type"]])
        validate_direction_samples(timing, directions, fields["cores"] if "qp_plan" in fields else None)
        for direction in timing["directions"]:
            if "frequency_hz" in direction:
                expect_fields(direction, frequency_hz=timing["frequency_hz"])
    if worker == "atomic":
        atomic(row)
    elif worker in TEAM_SCOPES:
        _team(plan, task, row)
    else:
        messages = int(case["direction"] == "bidirectional" or rank == case["pairs"][0][1])
        if epoch is not None:
            expect_fields(row["validation"], status="pass" if messages else "not_applicable",
                          checked_messages=messages, checked_bytes=messages * task["size"], failures=0)
        _p2p(plan, task, row, messages)


def _checked_layout(config, task, schedule):
    """Use one Host layout across all PEs and epochs for paths not planned exactly."""
    layout = {k: schedule[k] for k in ("slot_stride_bytes", "signal_offset_bytes", "arena_bytes")}
    require(all(integer(n) and n % CACHE_LINE == 0 for n in layout.values()), "invalid Host layout")
    arena = layout["arena_bytes"]
    require(arena >= task["size"] and layout["signal_offset_bytes"] < arena, "invalid Host arena")
    check_arena_budget(arena, config["resources"]["max_arena_bytes"], task["id"])
    return layout


def collect(plan, task, job, logs):
    """Bind the complete WORLD to this task before admitting any sample."""
    devices, entries = plan["target"]["devices"], job["processes"]
    require(len(entries) == len(devices), "missing or duplicate WORLD process")
    check = task["phase"] == "correctness"
    expected = plan["config"]["validation"]["correctness_iterations"] if check else 1
    result, errors = [], []
    validation_failed = False
    layout = None
    for rank, (device, process) in enumerate(zip(devices, entries)):
        try:
            expect_fields(process, pe=rank, device_id=device["device_id"])
            path = process["log"]
            entry = logs.get(path)
            if entry is None:
                errors.append(f"missing rank {rank} log {path}")
                continue
            require("encoding" not in entry, "invalid UTF-8 native log")
            if job["state"] == "completed":
                expect_fields(process, log_sha256=log_digest(entry))
            records = parse_log(entry["text"])
            failed = False
            for tag, row in records:
                if tag == "BENCH_FAILURE":
                    require(process.get("started") is not False, "failure from a PE that was not started")
                    expect_fields(row, rank=rank, worker=plan["build"]["case"], phase=task["phase"])
                    failed = True
                    validation_failed |= row["kind"] == "fail_validation"
                    errors.append(f"rank {rank}: " + json.dumps(row, ensure_ascii=False))
            if failed:
                continue
            if process.get("started") is not True or not integer(process.get("returncode")) or process["returncode"]:
                errors.append(f"rank {rank} has no successful exit (code={process.get('returncode')})")
                continue
            require(len(records) == expected, "missing or extra native receipts")
            totals = Counter()
            for index, (_, row) in enumerate(records):
                _identity(plan, task, row, rank, index if check else None)
                if row["worker"] == "p2p" and "arena_bytes" not in task["execution"]["schedule"]:
                    schedule = row["execution"]["schedule"]
                    if layout is None:
                        layout = _checked_layout(plan["config"], task, schedule)
                    else:
                        expect_fields(schedule, **layout)
                if check:
                    totals.update({k: v for k, v in row["details"].items() if k.startswith("checked_") and integer(v)})
                    totals.update(checked_messages=row["validation"]["checked_messages"],
                                  checked_bytes=row["validation"]["checked_bytes"])
                else:
                    result.append(row)
            if check:
                summary = dict(rank=rank, checked_epochs=expected, **totals)
                if "schedule" in task["execution"]:
                    observed = row["execution"]["schedule"]
                    summary.update(slot_capacity=observed["slot_capacity"],
                                   checked_window_rounds=observed["window_rounds"])
                result.append(summary)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f"rank {rank}: {exc}")
    if errors:
        error = ValidationFailure if validation_failed else BenchmarkError
        order = " (PE order, chronology unknown)" if len(errors) > 1 else ""
        raise error(f"{task['id']}{order}, " + " | ".join(errors))
    return result
