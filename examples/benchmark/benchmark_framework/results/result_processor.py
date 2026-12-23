# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Adapted from the original benchmark by huangxiaolan.
"""Offline Result stage: frozen Plan + Launch receipts -> results, evidence and coverage."""
import argparse
from contextlib import suppress
import csv
import json
from pathlib import Path
from ..common import atomic_output, fingerprint, parse_json, read_json, require, require_format, write_json
from ..launch.commands import commands
from ..launch.runtime_environment import build_runtime_environment
from ..plan.artifact.contract import load_plan, ready_hash, verify_plan
from ..plan.tasks import tasks
from ..plan.task_planner import task_count
from .metric_registry import measure, p2p_counts, team_counts
from .result_parser import ValidationFailure
from .result_validator import collect, read_logs


def _status(job, launch):
    if job["state"] == "pending":
        return "not_run", launch.get("error") or "no start recorded at snapshot"
    if job["state"] == "completed":
        require(not job.get("failure_kind") and not job.get("error"), "completed job records failure")
        return None, None
    kind = job.get("failure_kind")
    if (job["state"] == "running" and not (kind or job.get("error") or launch.get("error"))
            and all(p.get("returncode") is None for p in job["processes"])):
        return "running", None
    status = kind if kind in ("fail_validation", "timeout", "interrupted") else "runtime_error"
    if job["state"] == "interrupted":
        status = "interrupted"
    return status, job.get("error") or launch.get("error") or "incomplete execution"


def _samples(plan, task, job, launch, logs):
    status, reason = _status(job, launch)
    if status in ("not_run", "timeout", "interrupted"):
        return dict(status=status, reason=reason), None
    try:
        require(isinstance(job["endpoint"], str) and job.get("argv_sha256") == fingerprint(commands(plan, task, job["endpoint"])),
                "recorded argv differs from Plan")
        if status == "running":
            return dict(status=status, reason="in progress at snapshot"), None
        samples = collect(plan, task, job, logs)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        detail = str(exc)
        if isinstance(exc, ValidationFailure) and job.get("failure_kind") != "startup_error":
            status = "fail_validation"
        elif status == "running":
            status = "runtime_error"
        if reason and reason != detail:
            detail = f"{reason} | {detail}"
        return dict(status=status or "runtime_error", reason=detail), None
    if status:
        return dict(status=status, reason=reason), None
    return dict(status="pass"), samples


def _jobs(artifact, launch):
    require_format(launch, "launch")
    require(artifact["stage_state"] == "ready", "results require a ready Plan")
    require(launch["ready_hash"] == ready_hash(artifact),
            "Launch belongs to another Plan or build")
    expected = build_runtime_environment(artifact["plan"])
    actual = launch["runtime_environment"]
    prefix = expected.pop("LD_LIBRARY_PATH")
    search = actual["LD_LIBRARY_PATH"]
    require(all(actual[k] == v for k, v in expected.items()) and
            (search == prefix or search.startswith(prefix + ":")), "Launch environment differs from Plan")
    jobs = launch["jobs"]
    config = artifact["plan"]["config"]
    require(len(jobs) == task_count(config), "Launch job count differs from Plan")
    states = [j["state"] for j in jobs]
    done = states.count("completed")
    require(states[:done] == ["completed"] * done and all(s == "pending" for s in states[done+1:]),
            "out-of-order Launch state")
    state = launch["state"]
    if state == "completed":
        require(done == len(jobs) and not launch.get("error"), "incomplete Launch")
    elif state == "prepared":
        require(all(s == "pending" for s in states), "invalid dry run")
    else:
        require(state in ("failed", "running", "interrupted") and done < len(jobs) and states[done] == state,
                "inconsistent Launch state")
    if state != "prepared":
        require(isinstance(launch.get("run_id"), str) and launch["run_id"], "missing Run identity")
    grid = list(tasks(artifact["plan"]))
    for task, job in zip(grid, jobs):
        require(job["id"] == task["id"], "Launch job order differs from Plan")
        for process in job["processes"]:
            require(Path(process["log"]).name == f"{job['id']}.pe{process['pe']}.log",
                    "log path differs from task or PE")
    return grid, jobs


def analyze(artifact, launch, *, base=None, logs=None):
    """Each planned measurement produces one coverage record, including blocked trials."""
    plan = artifact["plan"]
    records, checks, counts = [], {}, {}
    grid, jobs = _jobs(artifact, launch)
    if base is not None:
        logs = read_logs(jobs, base)
    for task, job in zip(grid, jobs):
        point = task["point"]
        fact, samples = _samples(plan, task, job, launch, logs)
        if task["trial"] is None:
            fact["id"] = task["id"]
            if samples:
                fact["ranks"] = samples
                if "schedule" in task["execution"]:
                    fact.update(slot_capacity=samples[0]["slot_capacity"],
                                checked_window_rounds=samples[0]["checked_window_rounds"])
            checks[point] = fact
            continue
        check = checks.get(point)
        if check and check["status"] not in ("pass", "not_run", "running") and (samples or fact["status"] == "not_run"):
            fact = dict(status="runtime_error" if samples else "not_run", reason=f"blocked by {check['id']}")
            samples = None
        if samples:
            fact.update(measure(task, samples))
            if "edges" in task and point not in counts:
                counts[point] = team_counts(task, samples[0])
            elif "schedule" in task["execution"] and point not in counts:
                counts[point] = p2p_counts(task)
                if check:
                    check["covers_measured_window"] = min(
                        check["checked_window_rounds"], check["slot_capacity"]) >= counts[point]["window_rounds"]
        records.append(dict(id=task["id"], point_id=point, trial_id=task["trial"], **fact, ranks=samples))
    return dict(records=records, checks=checks, counts=counts), logs


def trial_rows(data):
    # Raw rank evidence already lives in the logs. Never persist a second copy of it.
    return [{k: v for k, v in r.items() if k != "ranks"} for r in data["records"]]


def _write(path, rows):
    if path.suffix == ".json":
        write_json(path, rows, replace=False)
        return
    with atomic_output(path, newline="") as stream:
        if path.suffix == ".jsonl":
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        else:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, allow_nan=False, ensure_ascii=False) for k, v in row.items()})


def collect_results(artifact, launch, output, *, base, encoding="jsonl"):
    require(not output.exists(), "result output already exists")
    data, logs = analyze(artifact, launch, base=base)
    run = dict(format="results", artifact=artifact, launch=launch, logs=logs, processor_revision=_suite_revision())
    header = dict(run=run, digest=fingerprint(run))
    output.mkdir(parents=True)
    try:
        _write(output / ("results." + encoding), [header, *trial_rows(data)])
    except BaseException:
        with suppress(OSError):
            output.rmdir()  # Never remove a published file or another writer's contents.
        raise
    return run, data


def read_results(path):
    """Replay the same evidence gate, without touching any recorded paths."""
    if path.suffix.lower() == ".csv":
        limit = csv.field_size_limit(path.stat().st_size + 1)
        try:
            with path.open(newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                require(reader.fieldnames and reader.fieldnames[:2] == ["run", "digest"],
                        "expected results CSV, incompatible header")
                rows = [{k: parse_json(v) for k, v in r.items() if v != ""} for r in reader]
        finally:
            csv.field_size_limit(limit)
    elif path.suffix.lower() == ".json":
        rows = read_json(path)
    else:
        rows = [parse_json(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    require(isinstance(rows, list) and rows and isinstance(rows[0], dict), "expected results archive, incompatible structure")
    header = rows[0]
    run = header.get("run")
    require_format(run, "results")
    require(header["digest"] == fingerprint(run), "Run evidence digest mismatch")
    data, _ = analyze(verify_plan(run["artifact"]), run["launch"], logs=run["logs"])
    require(fingerprint(trial_rows(data)) == fingerprint(rows[1:]),
            "result digest, trials or metrics differ from native evidence")
    return run, data


def _suite_revision():
    import subprocess
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[3],
                                       stderr=subprocess.DEVNULL, timeout=5).decode().strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--launch", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--format", choices=("json", "jsonl", "csv"), default="jsonl")
    args = parser.parse_args(argv)
    try:
        _, data = collect_results(load_plan(args.plan), read_json(args.launch), args.output,
                                  base=args.launch.resolve().parent, encoding=args.format)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error) as error:
        parser.exit(2, "results: " + str(error) + "\n")
    rows = data["records"]
    print(f"results: {args.output}; trials={len(rows)}")
    statuses = {r["status"] for r in rows} | {c["status"] for c in data["checks"].values()}
    if "timeout" in statuses:
        return 5
    if statuses & {"runtime_error", "fail_validation", "interrupted"}:
        return 4
    return 0 if statuses == {"pass"} else 3
