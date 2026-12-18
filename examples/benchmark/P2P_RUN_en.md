# Run AIV P2P benchmarks

First follow the "Plan and build" section in `examples/benchmark/README_en.md`.
Run the commands below from `examples/benchmark` in the same shell so that
`$out` and `$cfg` keep their values.
List the available examples with `python3 benchmark.py --list`.
Use a ready Plan and its verified build outputs, even for `--dry-run`.
The first command prints the PE commands to the terminal and saves a launch
record in the `prepared` state to `preview.json`. The second runs the benchmark.

```sh
python3 launch.py --plan "$out/ready.json" --dry-run --output "$out/preview.json"
python3 benchmark.py --plan "$out/ready.json" --output "$out/run"
```

For a single command, use `python3 benchmark.py --config "$cfg" --environment "$out/env.json" --output "$out/another-run"`.

## Read results

Open `$out/run/report.html` or regenerate a report from a single archive.
Keep the PE logs beside their launch record when collecting results again.

```sh
python3 report.py --input "$out/run/results/results.jsonl" --output "$out/summary.html"
python3 results.py --plan "$out/run/plan.json" --launch "$out/run/launch.json" \
  --format csv --output "$out/csv"
python3 report.py --input "$out/csv/results.csv" --output "$out/from-csv.html"
```

JSONL is the default. `results.py --format json` and `--format csv` also produce
self-contained results archives. CSV downloads in the HTML report contain selected
views only. For a separate summary, choose `.md` or run the following command.

```sh
python3 report.py --input "$out/run" --output "$out/summary.json"
```

Each artifact's `format` identifies its type as `resolved`, `plan`, `launch`,
`run` or `results`. Only the current contract is accepted. For incompatible
artifacts, start from the original request and plan, build and run again.

The JSON summary is an object with
`summaries` (valid measurements only) and `coverage` (planned, passed, failed,
running and unstarted trials per point, with failed checks counted separately).
In a progress snapshot, a running task needs no final receipts and does not
count as a failure. A point undergoing a correctness check has status `running`
while its pending trials remain unstarted. Passed trials retain their metrics.

Multiple PE errors appear in
rank order. Independent logs cannot establish which PE failed first.

A point can pass even if report generation or final publication fails. Supply
the Run directory to include `run_state`, `failed_stage` and `run_error` from
its manifest. These fields are unknown (null) for a standalone results archive.
The initial HTML captures the rendering stage. The final manifest is published
after the HTML and records completion. Re-export from the Run directory to see
the final state. Unknown trial counts remain null.

Standalone `results.py` writes the archive before reporting the outcome of
the planned measurements and correctness checks. You can replay a partial
archive, inspect failures and plot valid measurements even when the command
returns a nonzero status.

| Exit code | Meaning |
| --- | --- |
| 0 | All planned measurements and checks passed. |
| 2 | Input validation, collection or archive writing failed. |
| 3 | The plan is incomplete (`prepared` or `running`) with no recorded failure. |
| 4 | A runtime error, validation failure or execution interruption was recorded. |
| 5 | A timeout was recorded. This takes priority over other execution failures. |

An interruption of `benchmark.py` itself returns 130.

Archive each run separately. After an interrupted collection choose a fresh
Results directory. A damaged archive cannot be replayed as an empty run.

Native workers emit `BENCH_RESULT` v1 records per PE. Native P2P advertises
`qp-map-v3`. Framework requires `qp-map-v3+host-workspace-v1`. Host computes
the workspace and reports it for verification. This value is a Host calculation.
Results replay requires matching Plan and command evidence.

## Read the performance metrics

Choose a condition group to see its measured directions. Per-round latency
divides that direction's longest core duration by the measured round count.
Warmup is excluded. Independent core timers cannot measure job wall time.

Explicit QP mappings provide `directions[].cores[].duration_us`. The report
summarizes each direction and core separately in `core_duration_us`.

When QPs outnumber cores, Results sum the rates calculated from each core's
own payload and duration. Otherwise, Results divide the direction's total
payload by its longest core duration. Bidirectional runs sum the two rates
using the same rule. They also report combined throughput only when the QP
count is at most the core count. This metric divides the total payload of
both directions by the longer direction duration.

Results store each available bandwidth in both GB/s (`*_gbps`, 10^9 bytes per
second) and GiB/s (`*_gibps`, 2^30 bytes per second), including per-core rates.
The HTML lists each metric once. The unit switch selects the stored values for
charts, trial details and the statistics CSV.
