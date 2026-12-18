# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Adapted from the original benchmark by huangxiaolan.
"""Supervise native PE processes, passive readiness and their separate logs."""
import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path

from ..common import BenchmarkError, BenchmarkTimeout, require


def _check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise BenchmarkTimeout("task exceeded timeout")


def _sleep_until_next_poll(deadline):
    remaining = deadline - time.monotonic()
    if remaining > 0:
        time.sleep(min(0.05, remaining))


def _wait_rank_zero(process, deadline, message):
    code = process.poll()
    _check_deadline(deadline)
    if code:
        raise subprocess.CalledProcessError(code, "rank0")
    require(code is None, message)
    _sleep_until_next_poll(deadline)


def wait_rank_zero_ready(process, log_path, deadline):
    """Passive rank0 device/bootstrap readiness; never sends protocol probes."""
    while "BENCH_DEVICE_READY 0\n" not in log_path.read_text(encoding="utf-8", errors="replace"):
        _wait_rank_zero(process, deadline, f"rank0 exited before readiness; inspect {log_path}")
    _check_deadline(deadline)


def wait_bootstrap_listener(process, port, deadline):
    """Observe rank0's listening socket; do not inject bytes into its protocol."""
    proc = Path("/proc")
    if not (proc / "net/tcp").exists():
        return
    while True:
        inodes = set()
        for table in (proc / "net/tcp", proc / "net/tcp6"):
            if not table.exists():
                continue
            for line in table.read_text().splitlines()[1:]:
                parts = line.split()
                if len(parts) > 9 and parts[3] == "0A" and int(parts[1].rsplit(":", 1)[1], 16) == port:
                    inodes.add("socket:[" + parts[9] + "]")
        try:
            for fd in (proc / str(process.pid) / "fd").iterdir():
                try:
                    if os.readlink(fd) in inodes:
                        _check_deadline(deadline)
                        return
                except FileNotFoundError:
                    continue
        except (FileNotFoundError, PermissionError):
            # The pid may already belong to another process: the child exited
            # and its pid was reused. The poll check below reports that case
            # with a clear message instead of a /proc permission error.
            pass
        _wait_rank_zero(process, deadline, "rank0 exited before bootstrap listener became ready")


def _stop(processes):
    failures = []
    for process in processes:
        try:
            if process.poll() is None:
                process.terminate()
        except (OSError, KeyboardInterrupt) as exc:
            failures.append(f"terminate {process.pid}: {exc!r}")
    deadline = time.monotonic() + 2
    for process in processes:
        try:
            process.wait(timeout=max(0.01, deadline - time.monotonic()))
            continue
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            pass  # A second Ctrl+C must not leave a peer alive during cleanup.
        except OSError as exc:
            failures.append(f"wait {process.pid}: {exc}")
        try:
            process.kill()
            process.wait()
        except (OSError, KeyboardInterrupt) as exc:
            failures.append(f"kill/wait {process.pid}: {exc!r}")
    return failures


def run_processes(entries, *, cwd, env, timeout_s, popen=None, bootstrap_port=None):
    popen = popen or subprocess.Popen
    processes, error, failure_kind = [], None, None
    with contextlib.ExitStack() as files:
        try:
            deadline = time.monotonic() + timeout_s
            for entry in entries:
                path = entry["log"]
                log = files.enter_context(path.open("x", encoding="utf-8"))
                _check_deadline(deadline)
                processes.append(popen(entry["command"], cwd=cwd, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, shell=False))
                _check_deadline(deadline)
                if bootstrap_port is not None and len(processes) == 1:
                    wait_rank_zero_ready(processes[-1], path, deadline)
                    wait_bootstrap_listener(processes[-1], bootstrap_port, deadline)
            while True:
                codes = [process.poll() for process in processes]
                _check_deadline(deadline)
                if any(code is not None and code != 0 for code in codes):
                    error, failure_kind = "a PE exited unsuccessfully", "nonzero_exit"
                    break
                if all(code is not None for code in codes):
                    break
                _sleep_until_next_poll(deadline)
        except KeyboardInterrupt:
            error, failure_kind = "interrupted", "interrupted"
        except subprocess.CalledProcessError as exc:
            error, failure_kind = str(exc), "nonzero_exit"
        except (OSError, BenchmarkError) as exc:
            error = str(exc)
            failure_kind = "timeout" if isinstance(exc, BenchmarkTimeout) else "startup_error"
        finally:
            # Includes startup failure, Ctrl+C and a peer failing while the other waits.
            failures = _stop(processes)
            if failures:
                diagnostic = "PE cleanup failed: " + "; ".join(failures)
                print(diagnostic, file=sys.stderr)
                if error is None:
                    error, failure_kind = diagnostic, "runtime_error"
    return dict(error=error, failure_kind=failure_kind, returncodes=[child.returncode for child in processes])
