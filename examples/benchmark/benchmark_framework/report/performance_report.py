# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Adapted from the original benchmark by huangxiaolan.
"""Write an offline batch-mean summary and per-point coverage."""
import argparse
import csv
import html
from pathlib import Path

from ..common import atomic_output, require, write_json


def write_report(model, output):
    rows, coverage = model["summaries"], model["coverage"]
    require(not output.exists(), "report output already exists")
    if output.suffix.lower() == ".json":
        write_json(output, dict(summaries=rows, coverage=coverage), replace=False)
        return
    columns = ["run_id", "case_id", "engine", "requested_size_bytes", "size_scope", "size_bytes",
               "completion", "timing_scope", "sample_scope", "samples", "correctness"]

    def line(values):
        return "| " + " | ".join(html.escape(str(v)).replace("|", r"\|").replace("\n", "<br>") for v in values) + " |\n"

    with atomic_output(output) as stream:
        stream.write("# SHMEM Benchmark\n\nMedians of valid trials. Diagnostic only.\n\n")
        stream.write("## Coverage\n\nCounts refer to trials. Failed checks are counted separately. "
                     "Point status is independent of run_state. Null means unknown.\n\n")
        keys = list(coverage[0])
        stream.write(line(keys) + line(["---"] * len(keys)))
        for point in coverage:
            stream.write(line(["null" if point[k] is None else point[k] for k in keys]))
        if not rows:
            stream.write("\nNo valid measurements.\n")
            return
        stream.write("\n## Performance\n\n")
        catalog = model["metric_catalog"]
        previous = None
        for row in rows:
            stats = row["metric_statistics"]
            metrics = [k for k in catalog if k in stats]
            if metrics != previous:
                names = columns + [f"{key} ({catalog[key]['unit']})" for key in metrics]
                stream.write("\n" + line(names) + line(["---"] * len(names)))
                previous = metrics
            stream.write(line([row.get(k) for k in columns] + [stats[k]["median"] for k in metrics]))
        if any(row["core_duration_us"] for row in rows):
            stream.write("\n## Per-core duration (us, all measured rounds per trial)\n\n")
            keys = ["direction_id", "core_id", "n", "median", "min", "max"]
            stream.write(line(["run_id", "point_id", *keys]) + line(["---"] * (len(keys) + 2)))
            for row in rows:
                for core in row["core_duration_us"]:
                    stream.write(line([row["run_id"], row["point_id"], *(core[k] for k in keys)]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, action='append', type=Path,
                        help='run directory or results; repeat for multiple runs')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        require(not args.output.exists(), 'report output already exists')
        from .report_model import load_model
        model = load_model(args.input)
        if args.output.suffix.lower() in ('.md', '.json'):
            write_report(model, args.output)
        else:
            from .html_renderer import render_html
            render_html(model, args.output)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error) as error:
        parser.exit(2, 'report: '+str(error)+'\n')
    print('report: '+str(args.output)+'; conditions='+str(len(model['summaries'])))
    return 0
