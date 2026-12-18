# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile frozen plans and verify their recorded build outputs."""

from contextlib import contextmanager
import os
import subprocess
import sys
from pathlib import Path

from ...common import BenchmarkError, file_hash, read_json, require, write_json
from ...environment.cann_environment_detector import cann_version
from ..artifact.contract import verify_plan
from .spec import BUILD_TARGET, LIBRARIES, binary_path, build_command, source_digest


@contextmanager
def use_build_directory(spec, *, compiling=False):
    """Keep a concurrent benchmark build from replacing files used by live PEs."""
    directory = Path(binary_path(spec)).parent.parent.resolve()
    if compiling:
        directory.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        import fcntl
        try:
            fd = os.open(directory, os.O_RDONLY)
        except FileNotFoundError as exc:
            raise BenchmarkError(f"missing build output directory: {directory}") from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if compiling else fcntl.LOCK_SH)
            yield fd
        finally:
            os.close(fd)
        return

    # Windows cannot flock a read-only directory handle. Its named mutex also
    # survives file replacement and is released if the owner process exits.
    import ctypes
    from ctypes import wintypes
    from hashlib import sha256
    name = "Global\\SHMEM_Benchmark_" + sha256(os.fsencode(os.path.normcase(directory))).hexdigest()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.ReleaseMutex.argtypes = kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.CreateMutexW(None, False, name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        while True:
            status = kernel.WaitForSingleObject(handle, 250)
            if status in (0, 0x80):  # acquired or previous owner exited
                break
            if status != 0x102:  # timed out; allow Python to deliver Ctrl+C
                raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            kernel.ReleaseMutex(handle)
    finally:
        kernel.CloseHandle(handle)


def outputs(spec):
    root = Path(binary_path(spec)).parent.parent
    return [root / "bin" / BUILD_TARGET, *(root / "lib" / name for name in LIBRARIES)]


def _digests(spec):
    """Measure the fixed product set under the build lock."""
    result = {}
    for path in outputs(spec):
        require(path.is_file() and path.stat().st_size, f"missing or empty build output: {path}")
        require(path.name != BUILD_TARGET or os.name == "nt" or os.access(path, os.X_OK),
                f"built binary is not executable: {path}")
        result[path.name] = file_hash(path)
    return result


def _verify_source_identity(spec, source):
    """Check frozen inputs under the build lock before use and before publishing."""
    require(source_digest(spec["cwd"]) == spec["source"], "compile inputs differ from the frozen Plan")
    if spec["compiler"]:
        require(file_hash(Path(spec["cann_home"]) / "bin/bisheng") == spec["compiler"],
                "CANN compiler differs from the frozen Plan")
    current = cann_version(spec["cann_home"])
    require((source, spec["cann_version"]) == (current["source"], current["version"]),
            f"CANN version changed: {source} ({spec['cann_version']}) -> "
            f"{current['source']} ({current['version']}); re-plan before building")


def build_paths(output):
    require(not output.is_symlink() or output.exists(), "Plan output is a dangling link")
    output = output.resolve()
    log = output.parent / "build.log"
    require(output != log, "Plan output conflicts with build.log")
    return output, log


def build_plan(artifact, output, *, run_command=None):
    require(artifact["stage_state"] == "frozen", "Build requires a frozen Plan")
    output, log_path = build_paths(Path(output))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        log = log_path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise BenchmarkError(f"{log_path} exists; choose another Plan output directory") from exc
    run_command = run_command or subprocess.run
    spec = artifact["plan"]["build"]
    result = dict(artifact, stage_state="building", build=None)
    try:
        write_json(output, result, replace=False)
        try:
            with use_build_directory(spec, compiling=True) as lock_fd:
                directory = Path(binary_path(spec)).parent.parent
                cache_file = directory / "benchmark-build.json"
                is_cache_hit = cache_file.is_file()
                env = os.environ.copy()
                require((Path(spec["cwd"]) / "CMakeLists.txt").is_file(),
                        f"build source is missing CMakeLists.txt: {spec['cwd']}")
                home = spec["cann_home"]
                if not home:
                    raise BenchmarkError(
                        "environment.software.cann.home is unknown; collect the snapshot after setting CANN"
                    )
                source = artifact["plan"]["environment"]["software"]["cann"].get("source")
                _verify_source_identity(spec, source)
                env.update(spec["compile_environment"], ASCEND_HOME_PATH=home, ASCEND_TOOLKIT_HOME=home)
                env["PATH"] = str(Path(home) / "bin") + os.pathsep + env.get("PATH", "")
                log.write("Recorded CANN home: " + home + "\n")
                log.flush()
                if is_cache_hit:
                    cached = read_json(cache_file)
                    digests = _digests(spec)
                    require(cached == dict(key=directory.name, sha256=digests),
                            f"build cache identity or digest mismatch; clear build cache directory {directory} and retry")
                    log.write("Verified build cache hit " + directory.name + "\n")
                else:
                    child_options = {}
                    if lock_fd is not None:
                        child_options["pass_fds"] = (lock_fd,)
                        env["BENCHMARK_BUILD_LOCK_FD"] = str(lock_fd)
                    completed = run_command(build_command(spec), cwd=spec["cwd"], stdout=log, stderr=subprocess.STDOUT,
                                            check=True, shell=False, env=env, **child_options)
                    if completed.returncode:
                        raise BenchmarkError(f"build command failed with exit code {completed.returncode}")
                    digests = _digests(spec)
                    _verify_source_identity(spec, source)
                    write_json(cache_file, dict(key=directory.name, sha256=digests))
            result.update(stage_state="ready", build=dict(sha256=digests, log=str(log_path), cache_hit=is_cache_hit))
        except (OSError, subprocess.SubprocessError, BenchmarkError) as exc:
            result.update(stage_state="build_failed", build={"log": str(log_path), "error": str(exc)})
            try:
                write_json(output, result)
            except OSError as write_error:
                print(f"Cannot save build failure to {output}: {write_error}", file=sys.stderr)
            try:
                log.write(f"\nPlan build failure: {exc}\n")
            except OSError as write_error:
                print(f"Cannot log build failure to {log_path}: {write_error}", file=sys.stderr)
            raise BenchmarkError(f"build failed; see {log_path}: {exc}") from exc
    finally:
        try:
            log.close()
        except OSError as close_error:
            if result["stage_state"] == "ready":
                raise
            print(f"Cannot close {log_path}: {close_error}", file=sys.stderr)
    write_json(output, result)
    return result


def verify_build_outputs(artifact):
    """Check the ready paths while holding the shared build lock."""
    verify_plan(artifact)
    require(artifact["stage_state"] == "ready", "build is not ready; compile the frozen Plan first")
    require(_digests(artifact["plan"]["build"]) == artifact["build"]["sha256"], "build output digest mismatch")
