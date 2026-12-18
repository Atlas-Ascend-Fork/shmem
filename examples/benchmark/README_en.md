# SHMEM P2P benchmark

Run these commands from `examples/benchmark`. The Python tools validate AIV P2P
requests, select processing elements (PEs) and prepare the native build.
Building requires a Linux host with CANN and a SHMEM checkout with the P2P Suite,
its build script and the `shmem_benchmark` and `shmem_benchmark_kernel` targets.
The five examples cover MTE, SDMA, UDMA (including multi-QP) and RDMA.
Ordinary transfers use two local PEs. UDMA Relay uses three local PEs on Ascend950.
Platform and engine restrictions apply. A successfully planned request does
not establish device support or RDMA network connectivity.
The planner accepts local execution only. Verify RDMA and Ascend910B
paths on the target hardware before relying on their results.

## Choose a request

```sh
python3 -m pip install -r requirements-benchmark.txt
out=$(mktemp -d)
cfg=config/examples/p2p_mte.json
python3 schema.py --config "$cfg" --output "$out/resolved.json"
```

The examples cover selected configurations. Check `launch.rank_map` against the
visible device IDs before collecting the environment. The example above uses
devices 0 and 1 and disables correctness checks. For this ordinary MTE example, replace the
entire `validation` object with the following to run a separate correctness check.

```json
{"mode": "full", "correctness_iterations": 2, "window_epochs": 2}
```

Use `window_epochs` with full validation and omit it for mode `none`. A failed
check blocks the dependent measurements. Remove any top-level `required` field
from an older request and regenerate its artifacts from the original request.

## Plan and build

Source the installed CANN `set_env.sh` on the target host first. Use a new output
directory for each run. A saved environment snapshot also permits offline planning.

```sh
python3 environment.py --device-ids 0 1 --output "$out/env.json"
python3 plan.py --resolved-config "$out/resolved.json" --environment "$out/env.json" \
  --plan-only --output "$out/frozen.json"
```

Schema saves a normalized request. Plan derives the payload, QP ownership,
workspace expectation and core gaps. An empty or oversized slice, invalid stride
or excess arena can therefore fail during planning. Plan checks the aligned peak
for ordinary contiguous P2P. Special paths such as L2, strided, Signal and Relay
still need the final Host arena check. Plan-only success cannot guarantee
allocation or worker availability.

A frozen Plan describes the tasks. Omit `--plan-only` to build or reuse the
selected worker and record the hashes of its executable and libraries.

```sh
python3 plan.py --resolved-config "$out/resolved.json" --environment "$out/env.json" \
  --build-dir "$out/build" --output "$out/ready.json"
```

For a standalone diagnostic build, use `bash build.sh --soc-type Ascend950 --case p2p --engine mte --build-dir "$out/manual"`.
The manual build alone does not create a ready Plan. Ascend950 RDMA needs a
matching backend such as `--rdma-backend XSCALE`. See `bash build.sh --help` for build options.
