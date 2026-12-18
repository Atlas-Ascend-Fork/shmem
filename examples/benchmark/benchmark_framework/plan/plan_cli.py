# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Load raw or resolved inputs, freeze a Plan, and optionally execute its build."""
import argparse
import sys
from pathlib import Path

from ..common import BenchmarkError, require, write_json
from ..cli import pipeline
from .build.executor import build_paths, build_plan
from .task_planner import task_count


def add_cli_arguments(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="raw p2p-v1 request")
    source.add_argument("--resolved-config", type=Path, help="resolved JSON from schema.py")
    parser.add_argument("--environment", type=Path, help="snapshot required with --resolved-config")
    parser.add_argument("--output", required=True, type=Path, help="plan JSON file")
    parser.add_argument("--plan-only", action="store_true", help="freeze commands without compiling")
    parser.add_argument("--build-dir", type=Path,
                        help="optional shared build directory; default: artifacts/build")
    parser.add_argument("--soc-type", choices=("Ascend910B", "Ascend950"),
                        help="optional expected platform; must match the snapshot")
    parser.add_argument("--rdma-backend", choices=("XSCALE", "HNS_1825"))


def check_plan_paths(args, *additional):
    """Reject aliases before the combined entry writes resolved inputs or a snapshot."""
    paths = [args.config, args.environment, args.output, *additional]
    for path in (args.output, *additional):
        if path is not None and path != args.resolved_config:
            require(not path.exists() and not path.is_symlink(), f"output already exists: {path}")
    if not args.plan_only:
        _, log = build_paths(args.output)
        require(not log.exists() and not log.is_symlink(), f"{log} exists; choose another Plan output directory")
        paths.append(log)
    seen = set()
    for path in paths:
        if path is None:
            continue
        try:
            info = path.stat()
            key = info.st_dev, info.st_ino
        except FileNotFoundError:
            require(not path.is_symlink(), f"dangling link: {path}")
            key = path.resolve()
        require(key not in seen, f"Plan input and output paths must differ: {path}")
        seen.add(key)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_cli_arguments(parser)
    args = parser.parse_args(argv)
    if args.resolved_config and not args.environment:
        parser.error("--resolved-config requires --environment")
    try:
        resolved = args.resolved_config or args.output.parent / "resolved_config.json"
        snapshot = None if args.environment else args.output.parent / "environment.json"
        check_plan_paths(args, resolved, snapshot)
        artifact = pipeline.prepare_plan(
            args.config, resolved_path=resolved, environment_path=snapshot, environment_source=args.environment,
            build_dir=args.build_dir, soc_type=args.soc_type, rdma_backend=args.rdma_backend)
        if args.plan_only:
            write_json(args.output, artifact, replace=False)
        else:
            artifact = build_plan(artifact, args.output)
    except (BenchmarkError, OSError) as exc:
        print(f"plan: {exc}", file=sys.stderr)
        return 2
    print(f"{artifact['stage_state']}: {args.output}; tasks={task_count(artifact['plan']['config'])}")
    return 0
