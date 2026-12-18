# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Launch the saved binary directly; no build.sh or run.sh invocation."""
import argparse
import signal
import sys
from pathlib import Path

from ..plan.artifact.contract import load_plan
from .launch_executor import launch_plan


def _interrupt(signum, frame):
    raise KeyboardInterrupt()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path, help="ready Plan from plan.py")
    parser.add_argument("--output", type=Path, help="Launch record; default: plan directory/launch.json")
    parser.add_argument("--dry-run", action="store_true", help="save commands without starting any PE")
    parser.add_argument("--timeout-s", type=float, default=120, help="maximum seconds per task (default 120)")
    args = parser.parse_args(argv)
    output = args.output or args.plan.parent / "launch.json"
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        result = launch_plan(load_plan(args.plan), plan_path=args.plan, output=output,
                             dry_run=args.dry_run, timeout_s=args.timeout_s)
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        print(f"launch: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"launch: interrupted; see {output}", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(f"{result['state']}: {output}; tasks={len(result['jobs'])}")
    return 0
