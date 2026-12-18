# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Adapted from the original benchmark by huangxiaolan.
"""Read a ready Plan, prepare all jobs, then run them without modifying the Plan."""
import math
import socket
import sys
from pathlib import Path

from ..common import BenchmarkError, fingerprint, read_json, require, write_json
from ..plan.tasks import tasks
from ..plan.artifact.contract import ready_hash
from ..plan.build.executor import outputs, use_build_directory, verify_build_outputs
from ..results.result_parser import ValidationFailure
from ..results.result_validator import collect, log_digest, read_logs
from .commands import commands
from .process_runner import run_processes
from .runtime_environment import apply_environment, build_runtime_environment


def _endpoint():
    # The native bootstrap binds this port after we close the selection socket.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.bind(("127.0.0.1", 0))
        return "tcp://127.0.0.1:" + str(connection.getsockname()[1])


def check_timeout(timeout_s):
    require(math.isfinite(timeout_s) and timeout_s > 0, "timeout-s must be finite and positive")


def _overlaps(path, other):
    return path == other or path in other.parents or other in path.parents


def launch_plan(artifact, *, plan_path, output, dry_run=False, timeout_s=120, popen=None):
    """Launch a Plan created locally or loaded by the stage entry point."""
    plan = artifact["plan"]
    check_timeout(timeout_s)
    with use_build_directory(plan["build"]):
        verify_build_outputs(artifact)
        output = Path(output)
        require(not output.is_symlink() or output.exists(), "Launch output is a dangling link")
        output, plan_path = output.resolve(), Path(plan_path).resolve()
        protected = {plan_path, *(path.resolve() for path in outputs(plan["build"]))}
        if artifact["build"].get("log"):
            protected.add(Path(artifact["build"]["log"]).resolve())
        require(not any(_overlaps(output, path) for path in protected),
                "Launch output must differ from Plan and build files")
        overrides = build_runtime_environment(plan)
        return _execute_tasks(artifact, output, protected, overrides,
                              dry_run=dry_run, timeout_s=timeout_s, popen=popen)


def _execute_tasks(artifact, output, protected, overrides, *, dry_run, timeout_s, popen):
    """Bind every native PE group to this exact set of ready products."""
    plan = artifact["plan"]
    jobs = []
    log_path = output.parent / (output.stem + "_logs")
    logs = log_path.resolve()
    require(not any(_overlaps(logs, path) for path in protected | {output}),
            "Launch log directory conflicts with an input or output")
    from uuid import uuid4
    grid = list(tasks(plan))
    for task in grid:
        entries = [dict(pe=d["pe"], device_id=d["device_id"],
                        log=f"{log_path.name}/{task['id']}.pe{d['pe']}.log")
                   for d in plan["target"]["devices"]]
        jobs.append(dict(id=task["id"], state="pending", processes=entries))
        if dry_run:
            for command in commands(plan, task, "<allocated-at-launch>"):
                print(command)
    result = dict(format="launch", ready_hash=ready_hash(artifact), state="prepared",
                  runtime_environment=overrides, jobs=jobs)
    require(not log_path.is_symlink() and not log_path.exists(), "Launch log directory already exists")
    try:
        write_json(output, result, replace=False)
    except FileExistsError:
        require(read_json(output) == result, "Launch output already records an executed or different run")
    if dry_run:
        return result
    logs.mkdir()
    result["run_id"] = uuid4().hex
    env, result["runtime_environment"] = apply_environment(overrides)
    result["state"] = "running"
    current = None
    try:
        # At most eight full progress snapshots. Console progress is still per task.
        step = (len(jobs) + 7) // 8
        for index, (task, current) in enumerate(zip(grid, jobs)):
            endpoint = _endpoint()
            argv = commands(plan, task, endpoint)
            current.update(state="running", endpoint=endpoint, argv_sha256=fingerprint(argv))
            if index % step == 0:
                write_json(output, result)
            print(f"[{index + 1}/{len(jobs)}] {task['id']}", flush=True)
            entries = (dict(command=cmd, log=output.parent / p["log"]) for cmd, p in zip(argv, current["processes"]))
            outcome = run_processes(entries, cwd=plan["build"]["cwd"], env=env, timeout_s=timeout_s,
                                    popen=popen, bootstrap_port=int(endpoint.rsplit(":", 1)[1]))
            codes = outcome.pop("returncodes")
            for pe, process in enumerate(current["processes"]):
                process["started"] = pe < len(codes)
                if process["started"]:
                    process["returncode"] = codes[pe]
            if outcome["failure_kind"] == "interrupted":
                raise KeyboardInterrupt
            if outcome["error"]:
                current.update(outcome)
                raise BenchmarkError(outcome["error"])
            try:
                receipts = read_logs([current], output.parent)
                for process in current["processes"]:
                    entry = receipts.get(process["log"])
                    require(entry and entry["text"], f"missing or empty PE log: {process['log']}")
                    process["log_sha256"] = log_digest(entry)
                if task["phase"] == "correctness":
                    collect(plan, task, current, receipts)
            except (ValueError, OSError) as exc:
                current["failure_kind"] = "fail_validation" if isinstance(exc, ValidationFailure) else "runtime_error"
                current["error"] = str(exc)
                raise
            current["state"] = "completed"
    except (OSError, ValueError, KeyboardInterrupt) as exc:
        result["state"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        result["error"] = str(exc) or "interrupted"
        if current is not None:
            current["state"] = result["state"]
            current["failure_kind"] = (
                "interrupted" if isinstance(exc, KeyboardInterrupt) else current.get("failure_kind") or "startup_error"
            )
        try:
            write_json(output, result)
        except OSError as write_error:
            print(f"Cannot save Launch failure to {output}: {write_error}", file=sys.stderr)
        if isinstance(exc, KeyboardInterrupt):
            raise
        location = ", ".join(entry["log"] for entry in current["processes"]) if current else str(logs)
        raise BenchmarkError(f"{exc}; PE logs: {location}; launch record: {output}") from exc
    result["state"] = "completed"
    write_json(output, result)
    return result
