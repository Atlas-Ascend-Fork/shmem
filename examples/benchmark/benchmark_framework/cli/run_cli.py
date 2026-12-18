# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Adapted from the original benchmark by huangxiaolan.
"""Run a ready Plan, or resolve, collect, build and run one request."""
import argparse
import csv
import signal
import sys
from pathlib import Path

from ..common import read_json, require, write_json


def _save_state(output, manifest, state):
    manifest['state'] = state
    write_json(output / 'manifest.json', manifest)


def run_benchmark(args):
    """Compose stage APIs; keep each stage independently callable and preserve failures."""
    from ..launch.launch_executor import check_timeout, launch_plan
    from ..plan.artifact.contract import load_plan
    from ..results.result_processor import collect_results

    check_timeout(args.timeout_s)
    require(args.plan is None or all(getattr(args, name) is None for name in
            ('environment', 'build_dir', 'soc_type', 'rdma_backend')),
            'environment/build/platform overrides apply only to --config')
    output = args.output.resolve()
    require(not output.exists(), 'run output already exists; choose a new directory')
    output.mkdir(parents=True)
    manifest = {'format': 'run', 'source': str((args.plan or args.config).resolve())}
    artifact = produced = None
    try:
        _save_state(output, manifest, 'planning')
        plan_path = output / 'plan.json'
        if args.plan is not None:
            artifact = load_plan(args.plan)
            write_json(plan_path, artifact)
        else:
            from . import pipeline
            from ..plan.build.executor import build_plan

            artifact = pipeline.prepare_plan(
                args.config, resolved_path=output / 'resolved_config.json',
                environment_path=output / 'environment.json', environment_source=args.environment,
                build_dir=args.build_dir,
                soc_type=args.soc_type, rdma_backend=args.rdma_backend)
            _save_state(output, manifest, 'building')
            artifact = build_plan(artifact, plan_path)
        manifest['plan_hash'] = artifact['plan_hash']
        _save_state(output, manifest, 'running')
        launch = launch_plan(artifact, plan_path=plan_path, output=output / 'launch.json',
                             timeout_s=args.timeout_s)
        manifest['run_id'] = launch['run_id']
        _save_state(output, manifest, 'collecting')
        produced = collect_results(artifact, launch, output / 'results', base=output)
        rows = produced[1]['records']
        require(all(r['status'] == 'pass' for r in rows), 'one or more result trials are invalid; see coverage')
        manifest['result_count'] = len(rows)
        _save_state(output, manifest, 'rendering')
        _render_run(output, produced)
        manifest['state'] = 'finalizing'
        write_json(output / 'manifest.json', dict(manifest, state='completed'))
        return rows
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, csv.Error, KeyboardInterrupt) as error:
        manifest['failed_stage'] = manifest['state']
        manifest['error'] = str(error) or 'interrupted'
        manifest['state'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        try:
            write_json(output / 'manifest.json', manifest)
            if manifest['failed_stage'] not in ('rendering', 'finalizing'):
                _report_failure(output, manifest, artifact, produced)
        except OSError as write_error:
            print(f"Cannot save run failure in {output}: {write_error}", file=sys.stderr)
        raise


def _report_failure(output, manifest, artifact, produced):
    """Recover a partial launch once. Never retry the stage that failed."""
    try:
        if manifest['failed_stage'] == 'running' and (output / 'launch.json').is_file():
            from ..results.result_processor import collect_results
            launch = read_json(output / 'launch.json')
            manifest['run_id'] = launch.get('run_id')
            write_json(output / 'manifest.json', manifest)
            produced = collect_results(artifact, launch, output / 'results', base=output)
        _render_run(output, produced)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, csv.Error) as diagnostic:
        manifest['report_error'] = str(diagnostic)
        write_json(output / 'manifest.json', manifest)


def _render_run(output, produced):
    from ..report.report_model import load_model
    from ..report.html_renderer import render_html
    model = load_model([output], produced=produced)
    render_html(model, output / 'report.html')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ['--list']:
        from .example_list_cli import list_examples
        return list_examples()
    parser = argparse.ArgumentParser(description=__doc__, epilog='Use --list alone to show example configs.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--plan', type=Path, help='ready frozen Plan; no rebuild')
    source.add_argument('--config', type=Path, help='raw request; run Schema, environment collection and Plan first')
    parser.add_argument('--environment', type=Path)
    parser.add_argument('--build-dir', type=Path)
    parser.add_argument('--soc-type', choices=('Ascend910B', 'Ascend950'))
    parser.add_argument('--rdma-backend', choices=('XSCALE', 'HNS_1825'))
    parser.add_argument('--output', required=True, type=Path, help='new run directory')
    parser.add_argument('--timeout-s', type=float, default=120)
    args = parser.parse_args(argv)

    def interrupt(signum, frame):
        raise KeyboardInterrupt()

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        rows = run_benchmark(args)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, csv.Error) as error:
        parser.exit(2, 'run: ' + str(error) + '\n')
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    print('completed: ' + str(args.output) + '; trials=' + str(len(rows)))
    return 0
