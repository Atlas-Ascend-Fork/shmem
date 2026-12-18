# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Read a request file, resolve it, and write the Schema artifact."""
import argparse
import sys
from pathlib import Path

from ..common import BenchmarkError, read_json, require, write_json
from .config_validator import resolve


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="layered p2p-v1 request JSON")
    parser.add_argument("--output", type=Path, required=True, help="resolved_config JSON artifact")
    args = parser.parse_args(argv)
    try:
        require(args.config.resolve() != args.output.resolve(), "config and output must be different files")
        artifact = resolve(read_json(args.config))
        write_json(args.output, artifact, replace=False)
    except (BenchmarkError, OSError) as exc:
        print(f"schema: {exc}", file=sys.stderr)
        return 2
    print(f"resolved_config: {args.output}; case_id={artifact['config']['case_id']}")
    return 0
