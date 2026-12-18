# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Collect the environment and save an independent JSON snapshot."""
import argparse
import sys
from pathlib import Path

from ..common import BenchmarkError, map_visible_device_ids, require, write_json
from .environment_json_validator import validate_environment
from .machine_environment_collector import collect_environment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="environment JSON snapshot")
    parser.add_argument("--device-ids", nargs="+", type=int,
                        help="ACL-visible device IDs to probe; omitted probes all discovered visible devices")
    args = parser.parse_args(argv)
    try:
        if args.device_ids is not None:
            require(all(index >= 0 for index in args.device_ids) and len(set(args.device_ids)) == len(args.device_ids),
                    "device-ids must be nonnegative and unique")
        snapshot = collect_environment(device_ids=args.device_ids)
        write_json(args.output, snapshot, replace=False)
        validate_environment(snapshot)
    except (BenchmarkError, OSError) as exc:
        print(f"environment: {exc}", file=sys.stderr)
        return 2
    cann = snapshot['software'].get('cann', {})
    print(f"environment: {args.output}; devices={len(snapshot['devices'])}; warnings={len(snapshot['warnings'])}; "
          f"CANN home={cann.get('home') or 'unknown'}; version={cann.get('version') or 'unknown'}")
    errors = []
    if not cann.get('home') or not cann.get('version'):
        errors.append('CANN home/version unavailable; checked ASCEND_HOME_PATH, ASCEND_TOOLKIT_HOME and PATH bisheng. '
                      'Source the selected CANN set_env.sh in this shell before collecting.')
    if not snapshot['devices']:
        probe = snapshot['probes'].get('npu_smi', {})
        errors.append('NPU inventory unavailable: ' +
                      (probe.get('error') or probe.get('stderr') or 'no recognized device rows'))
    elif args.device_ids is not None:
        try:
            used = map_visible_device_ids(snapshot['host'].get('ascend_rt_visible_devices'), args.device_ids)
            missing = sorted(set(used) - {device['device_id'] for device in snapshot['devices']})
            if missing:
                errors.append('requested inventory devices not observed: ' + str(missing))
        except BenchmarkError as exc:
            errors.append(str(exc))
    if errors:
        print(f'environment: collection incomplete; diagnostic snapshot saved to {args.output}', file=sys.stderr)
        for error in errors:
            print('environment: ' + error, file=sys.stderr)
        return 2
    return 0
