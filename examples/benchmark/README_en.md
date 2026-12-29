# SHMEM P2P, Team and Atomic benchmarks

[Environment and build](#environment-and-build) | [P2P run guide](P2P_RUN_en.md) | [Native P2P tests](#native-p2p-tests) | [Native Team tests](#native-team-tests) | [Native Atomic tests](#native-atomic-tests)

[P2P metrics](#p2p-report-metrics) | [Team metrics](#team-report-metrics) | [Atomic metrics](#atomic-report-metrics)

The Python tools validate AIV P2P, Team and Atomic requests, select processing elements (PEs) and prepare the native build.
`config/examples/` contains five P2P and six Team and Atomic examples. All runs use a single host.

## Environment and build

### Prerequisites

Use a complete SHMEM checkout on Linux with Bash, CMake 3.16 or later and CANN for the target SoC.
Run all commands from `examples/benchmark`. Adjust the CANN script path to your installation.
The last command installs the Python framework dependencies. Skip it if you only need to compile a native worker.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
test -x "$ASCEND_HOME_PATH/bin/bisheng"
npu-smi info
bash build.sh --help
python3 -m pip install -r requirements-benchmark.txt
```

- In `launch.rank_map`, environment snapshots and Plans, `device_id` is the process-local ID. With `ASCEND_RT_VISIBLE_DEVICES=4,7`, IDs 0 and 1 map to logical IDs (`logical_id`) 4 and 7. Snapshots and Plans also record `physical_id`, or `null` if unavailable. Regenerate old snapshots and Plans.
- Check network connectivity before running RDMA.
- For Team or Atomic, check the `--case` options in `bash build.sh --help`. If only `p2p` appears, use a checkout with the corresponding Suite, build script and CMake targets.
- Ascend950 builds require nlohmann/json v3.11.3. The script looks for `3rdparty/json/single_include/nlohmann/json.hpp` under the repository root and uses Git to fetch the dependency if its directory is absent. Provide it in advance for offline builds.

### Build options

`python3 benchmark.py --config ...` builds or reuses the native worker as needed.
Use `bash build.sh` for a standalone build. This step does not generate an execution plan.

| `build.sh` option | Values and usage |
|---|---|
| `--soc-type` | `Ascend910B` or `Ascend950` |
| `--case` | `p2p`, `broadcast`, `incast`, `alltoall` or `atomic`. For Team, use the specific case name |
| `--engine` | Select `mte`, `sdma`, `udma` or `rdma` from the supported scenarios for the case |
| `--rdma-backend` | Ascend950 RDMA requires `XSCALE` or `HNS_1825`. Atomic RDMA requires `XSCALE`. Omit this option for Ascend910B RDMA, which selects IN_DIE automatically |
| `--enable-relay` | Ascend950 P2P UDMA Relay only. The default is direct UDMA |
| `--build-dir` | Defaults to `artifacts/build/<case>/<engine>-<variant>`. Use a separate directory for each case, SoC, engine and build variant |
| `--target` | Defaults to `shmem_benchmark`, which also builds its dependency `shmem_benchmark_kernel` |
| `--enable-mssanitizer` | Instrument the device kernel for msSanitizer |

### Build examples

These commands build P2P MTE, AllToAll UDMA and Atomic RDMA XSCALE on Ascend950.

```bash
BUILD=$(mktemp -d)
bash build.sh --soc-type Ascend950 --case p2p --engine mte --build-dir "$BUILD/p2p"
bash build.sh --soc-type Ascend950 --case alltoall --engine udma --build-dir "$BUILD/alltoall"
bash build.sh --soc-type Ascend950 --case atomic --engine rdma --rdma-backend XSCALE \
    --build-dir "$BUILD/atomic"
```

### Build outputs

Each build directory contains the worker at `bin/shmem_benchmark` and the kernel, SHMEM library and bootstrap plugin under `lib/`.
Use `--native-features` to check the case, engine, SoC and any RDMA backend or Relay flag.
For the Atomic worker above, `--list-configs` also shows the build status (`compiled`) and `reason` for each combination.

```bash
export LD_LIBRARY_PATH="$BUILD/atomic/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
WORKER="$BUILD/atomic/bin/shmem_benchmark"
"$WORKER" --native-features
"$WORKER" --case atomic --list-configs
```

## Choose a P2P request

```sh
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

For P2P, use `window_epochs` with full validation and omit it for mode `none`. A failed
check blocks the dependent measurements. Remove any top-level `required` field
from an older request and regenerate its artifacts from the original request.

## Plan and build P2P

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

For standalone worker builds, see [Build examples](#build-examples).

## Run Team and Atomic benchmarks

Each benchmark command below takes a raw request and uses a new directory for planning, building, checks and measurements.

```sh
python3 benchmark.py --list
out=$(mktemp -d)
python3 benchmark.py --config config/examples/incast_mte.json --output "$out/incast"
python3 benchmark.py --config config/examples/atomic_udma.json --output "$out/atomic"
python3 report.py --input "$out/incast" --input "$out/atomic" --output "$out/compare.html"
```

Both examples run on Ascend950. Each run writes its own `report.html`.
The last command combines saved runs offline. Keep `schema_version=p2p-v1`.
For Team and Atomic, use `validation.correctness_iterations` for independent
checks and omit `window_epochs`.

| Example | Workload |
| --- | --- |
| `broadcast_mte.json` | Two PEs. PE0 distributes the source payload with PUT. |
| `incast_mte.json` | Two PEs. PE1 fetches a message from each sender with GET. |
| `alltoall_mte.json` | Four PEs. Each PE splits 4096 bytes into 1366, 1365 and 1365 bytes. |
| `atomic_mte.json`, `atomic_rdma.json` | Single-slot add latency. RDMA requires XSCALE. Select it with `--rdma-backend XSCALE`. |
| `atomic_udma.json` | One batch of fetch_add operations over 64 uint64 slots. |

See [Native Team tests](#native-team-tests) and [Native Atomic tests](#native-atomic-tests) for supported engines, operations and resources.

To run UDMA AllToAll on Ascend950 with four cores per PE and four QPs per peer,
generate a configuration from `alltoall_mte.json`. This keeps the original four
PEs and `peer_concurrency=2`.

```sh
out=$(mktemp -d)
python3 - <<'PY' > "$out/alltoall_udma.json"
import json

with open("config/examples/alltoall_mte.json") as f:
    cfg = json.load(f)
cfg.update(case_id="alltoall_udma", engine="udma", api_variant="qp")
cfg["resources"]["cores"] = 4
cfg["engine_config"] = {"qps_per_peer": 4, "qp_mapping": "rank_qp"}
print(json.dumps(cfg, indent=2))
PY
python3 benchmark.py --config "$out/alltoall_udma.json" --output "$out/alltoall"
```

Each PE divides its three peers into two groups. Two cores issue transfers in the first group and one in the second. All four cores synchronize at the end of each group.

## P2P report metrics

Each direction has its own timer. Let `R = schedule.logical_rounds` be the measured
round count and `W = schedule.window_rounds` the rounds per completion window.
`S` is the useful bytes per direction per round. For `total`, use the configured
size. For `per_qp`, multiply that size by the QP count in the direction.
Exclude gaps, guards, warmup traffic and control transfers.

Core `i` transfers `S_i` bytes per round and takes `T_i = cycles_i / frequency_hz`
seconds over all measured rounds. Both values cover every QP assigned to that core.
Total size is split in whole elements, with extra elements going to the first
logical slices. Changing physical QP IDs preserves slice sizes. The direction
time `T = max(T_i)` equals the direction's `total_cycles / frequency_hz`.

| Metric | Calculation per direction | When it applies |
| --- | --- | --- |
| Latency per round (microseconds) | `T * 10^6 / R` | All configurations |
| Latency per batch (microseconds) | `T * 10^6 / ceil(R / W)` | Aggregate, including a partial final batch. See `directions[].batch_latency_us`. |
| Overall direction bandwidth (GB/s) | `S * R / T / 10^9` | MTE, default QP or one QP per core, including crossed mappings |
| Core bandwidth (GB/s) | `S_i * R / T_i / 10^9` | More QPs than cores. See `directions[].cores[]`. |
| Sum of core bandwidths (GB/s) | `sum(S_i * R / T_i) / 10^9` | More QPs than cores, including multiple QPs on one core |

For bidirectional traffic, add the two independently calculated rates. When
QPs outnumber cores, add the two sums of core bandwidths. Otherwise, add the two
overall direction bandwidths and also compute total throughput as
`2 * S * R / max(T_dir0, T_dir1) / 10^9`, where `T_dir0` and `T_dir1` are direction times in seconds.
Replace `10^9` with `2^30` for GiB/s. The report displays the median of each
metric across passing trials at each test point.

For example, suppose bidirectional MTE transfers 1,280 B per direction per round.
If 100 rounds take 128 and 256 microseconds in the two directions, latency per
round is 1.28 and 2.56 microseconds respectively. The bandwidths add up to
`1 + 0.5 = 1.5` GB/s. Total throughput uses the longer interval and is 1 GB/s.

## Team report metrics

Each trial covers `R = measurement.iterations` measured rounds, excluding warmup.
Each issuing core times its own work. The report uses the longest interval among
cores that transfer data. The root reports this interval for Broadcast and Incast.
PE0 reports it for AllToAll, including the synchronization at the end of every group,
even the last one.

Let `T = total_cycles / frequency_hz` be the interval in seconds and `D` the total
useful bytes delivered to remote PEs per round. The report computes both metrics
for each trial and displays the median of each metric across passing trials at the same test point.

| Metric | Calculation |
| --- | --- |
| Mean time per round (microseconds) | `T * 10^6 / R` |
| Effective bandwidth | `D * R / T / 10^9` (GB/s) or `D * R / T / 2^30` (GiB/s) |

Let `P` be the PE count and `S` the configured size in bytes. PUT and GET use the same byte counts.

| Case | Meaning of `S` | Useful remote bytes per round `D` |
| --- | --- | --- |
| Broadcast | One copy of the data at the root | `(P - 1) * S` |
| Incast | Data contributed by each non-root PE | `(P - 1) * S` |
| AllToAll with `per_message` | One message from a PE to one other PE | `P * (P - 1) * S` |
| AllToAll with `per_rank_total` | Total bytes each PE distributes among the other PEs | `P * S` |

For example, a four-PE AllToAll with 64 B per message delivers `4 * 3 * 64 = 768` B
per round. If 100 rounds take 1 ms, the mean time per round is 10 microseconds
and the effective bandwidth is 0.0768 GB/s.

Trial details show the useful remote payload `D * R`, source payload and logical
message count. The source payload is `S * R` for Broadcast and `D * R` otherwise.
Only nonempty one-way messages in measured rounds count. The recorded interval
is `max(1, round(T * 10^9))` ns. Diagnostic throughput (GB/s) divides the useful
remote payload by this integer number of nanoseconds. Rounding can cause a small
difference from the effective bandwidth computed from the original cycle count.

## Atomic report metrics

PE0 issues operations to PE1. Each trial has `G = measurement.iterations` groups.
Each group performs one operation on each of `B = case_config.atomic_batch` slots.
PE0 times all measured groups, including any end-of-group `quiet` required by
the backend. Warmup and independent correctness checks are outside the interval.
The report converts cycles to integer nanoseconds before computing each trial's
metrics and displays the median across passing trials at the same test point.

| Metric | Result field | Calculation |
| --- | --- | --- |
| Recorded interval (ns) | `elapsed_ns` | `N = max(1, round(total_cycles * 10^9 / frequency_hz))` |
| Atomic operations | `atomic_operations` | `A = G * B` |
| Mean group completion time (microseconds) | `operation_completion_us` | `N / G / 1000` |
| Amortized time per operation (microseconds) | `atomic_operation_amortized_us` | `N / A / 1000` |
| Operation rate (Mops/s) | `atomic_mops` | `A * 1000 / N` |

In `lat` mode, `B = 1`, so the group and per-operation times are equal.
In `bw` mode, `G = 1`. For example, 64 operations completed in 8,000 ns take
8 microseconds per group and 0.125 microseconds per operation at 8 Mops/s.
The amortized time describes the whole group and cannot establish the latency
distribution of individual operations.

## Native P2P tests

The P2P Suite checks the correctness of Put/Get transfers between Ascend devices and uses device cycles to measure latency and effective bandwidth.
It includes the Host driver, correctness and measurement Device Kernels, P2P adapters, build script, native worker and two-device smoke test.
The framework validates configuration and resource limits. Use the two-device smoke script below to check the native worker directly.

### Supported scenarios

The tables list **Suite source capabilities**. Device validation requires receipts for the specific combination. Ordinary transfers use two PEs and contiguous global memory (GM, backed by HBM) in one or both directions.
For one-way traffic, PE0 writes to its peer with Put or reads from it with Get. Both PEs issue transfers in bidirectional mode. The two-device smoke test covers only the basic paths in the platform table's **Smoke operation** column.
In the two matrices below, ✓ means supported subject to platform, resource and scenario constraints, × means unsupported and — means not applicable.

| Backend | Ascend910B | Ascend950 | Submission and resource limits | Smoke operation |
|---|---|---|---|---|
| MTE | Put/Get | Put/Get | Plain, one or more cores, default API, logical QP0 | Put |
| SDMA | Put/Get | Get | Plain, explicit QPs, one or more cores | Put on 910B, Get on 950 |
| UDMA direct | — | Put/Get | Explicit QPs. Plain supports MTE3 or S pipe, Aggregate uses MTE3 | Put |
| UDMA relay | — | Relay Put/Get | Separate three-PE build. PE0 initiates the one-way transfer, and the other PEs act as relay and endpoint. One core, QP0, contiguous GM, default selector, Plain or Aggregate | Outside smoke coverage |
| RDMA IN_DIE | Put/Get | — | Default API, one core and QP0, Plain or Aggregate | Put on one core |
| RDMA XSCALE | — | Put/Get | Explicit QPs, multiple cores and QPs, Plain or Aggregate | Put |
| RDMA HNS_1825 | — | Put/Get | Explicit QPs, multiple cores and QPs, Plain only | Put |

For an Aggregate batch of `n` operations per QP, each QP's UB workspace must meet the backend's staging minimum and hold at least `64 × n` B for UDMA or `64 + 128 × n` B for RDMA.

#### Core/QP resource support

| Scenario | 1 core, 1 QP | N cores, N QPs | N cores, M QPs (M > N) |
|---|:---:|:---:|:---:|
| SDMA Plain | ✓ | ✓ | ✓ |
| UDMA direct Plain | ✓ | ✓ | ✓ |
| UDMA direct Aggregate | ✓ | ✓ | ✓ |
| UDMA Shared Jetty | ✓ | ✓ | × |
| UDMA PutSignal | ✓ | × | × |
| UDMA Relay Plain | ✓ | × | × |
| UDMA Relay Aggregate | ✓ | × | × |
| RDMA IN_DIE Plain | ✓ | × | × |
| RDMA IN_DIE Aggregate | ✓ | × | × |
| RDMA XSCALE Plain | ✓ | ✓ | ✓ |
| RDMA XSCALE Aggregate | ✓ | ✓ | ✓ |
| RDMA HNS_1825 Plain | ✓ | ✓ | ✓ |

- N is the number of AIV cores per PE. M counts local QPs for SDMA (up to 72) or QPs per peer for UDMA/RDMA (up to 56), subject to device resources. MTE uses no physical QP.
- The N-core, N-QP column has `N > 1` and one QP per core. The `M > N ≥ 1` column includes one core with multiple QPs and applies only to ordinary two-PE contiguous GM RMA with explicit QPs.
- Each core owns at least one QP exclusively, which rules out `M < N`. Automatic balancing assigns consecutive QP IDs, with extra QPs going to the first cores. An explicit mapping can distribute eight QPs across three cores as `[1, 5, 2]` with nonconsecutive QP IDs. Each core's logical slices are consecutive, and changing only the QP IDs preserves slice addresses and lengths.
- UDMA Shared Jetty requires the `rank_qp` identity mapping with matching core and QP IDs.

#### Communication scenario constraints

| Scenario | Unidirectional | Bidirectional | Multiple cores | Inter-core gap | Aggregate |
|---|:---:|:---:|:---:|:---:|:---:|
| MTE contiguous GM Put/Get | ✓ | ✓ | ✓ | ✓ | × |
| MTE strided GM Put/Get | ✓ | ✓ | × | × | × |
| MTE contiguous UB Put/Get | ✓ | ✓ | × | × | × |
| MTE strided UB Put/Get | ✓ | ✓ | × | × | × |
| MTE L2 Put/Get | ✓ | × | × | × | × |
| SDMA contiguous GM Put/Get | ✓ | ✓ | ✓ | ✓ | × |
| UDMA direct RMA | ✓ | ✓ | ✓ | ✓ | ✓ |
| UDMA PutSignal | ✓ | × | × | × | × |
| UDMA Relay Put/Get | ✓ | × | × | × | ✓ |
| RDMA IN_DIE | ✓ | ✓ | × | — | ✓ |
| RDMA XSCALE | ✓ | ✓ | ✓ | ✓ | ✓ |
| RDMA HNS_1825 | ✓ | ✓ | ✓ | ✓ | × |

- Multiple cores means at least two AIV cores per PE. An inter-core gap changes the physical spacing between core slices in ordinary contiguous GM RMA. Each request remains contiguous. IN_DIE uses one core, so an inter-core gap is inapplicable. Trailing padding is still allowed.
- MTE strided transfers and UB endpoints use the default API. UB Put goes from UB to GM and UB Get from GM to UB. L2 is limited to contiguous GM and `int8`, with L2 enabled or disabled. UDMA PutSignal uses direct one-way Put, explicit QP0 and the default selector.
- Ordinary transfers support `float` and signed or unsigned 8/16/32/64-bit integers. The smoke test uses **total size**, the useful bytes per direction per round. Multiplying **per-QP size** by the QP count gives the direction total.

`--ub-size` specifies the total UB workspace capacity per core in multiples of 32 B, up to 188 KiB. Ordinary staging requires at least 32 B for MTE, 64 B for SDMA and 128 B for UDMA/RDMA.

- An MTE UB endpoint must hold its full local span. For a contiguous transfer, round the payload up to a multiple of 32 B. For a strided transfer, round each row length up the same way. The required span is `(rows - 1) × local pitch + padded row bytes`. Pitch is in bytes and must be a multiple of 32 B for multiple rows. Strided GM-to-GM staging must hold all padded rows.
- The identity-mapped GM path uses the full per-core capacity. The non-identity Multi-QP path divides each core's capacity equally among its assigned QPs and rounds each share down to a 64-byte boundary. The native worker's output-only field `execution.qp_plan.workspace_bytes_per_qp_by_core` lists the derived per-QP workspace capacities in core order. The upper-level Framework checks per-QP capacity and Aggregate staging requirements.

### Smoke test

In addition to the [prerequisites](#prerequisites), the P2P smoke test uses the Python 3 standard library and `ss` from iproute2 to select a local port, identify the listener and check receipts.
For explicit QPs, the P2P worker also reports `p2p_execution_contract=qp-map-v3` in `--native-features`.

Run the following from `examples/benchmark` to build and test MTE on Ascend950. Adjust the CANN environment script path to your installation.
Use `npu-smi info` to find two idle, connected local devices. Set `DEV0` and `DEV1` to their process-local IDs. For example, with `ASCEND_RT_VISIBLE_DEVICES=4,7`, keep 0 and 1 below.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
DEV0=0
DEV1=1
BUILD=$(mktemp -d)
bash build.sh --soc-type Ascend950 --case p2p --engine mte \
    --build-dir "$BUILD"
export LD_LIBRARY_PATH="$BUILD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
WORKER="$BUILD/bin/shmem_benchmark"
"$WORKER" --native-features
LOGS="$BUILD/smoke"
bash tests/suite/smoke_p2p_native.sh \
    "$WORKER" "$DEV0" "$DEV1" "$LOGS" --backend mte
```

The four positional arguments are the executable worker, PE0 device ID, PE1 device ID and **a new log directory**. Device IDs must be distinct nonnegative integers. The script creates the log directory and requires its parent to exist.

| Smoke option | Default | Unit and limits |
|---|---|---|
| `--backend` | `mte` | `mte`, `sdma`, `udma` or `rdma`. Must match the worker. UDMA uses direct mode |
| `--size` | 4096 | Total bytes per direction per round. Use a positive multiple of 4 B with at least one `float` per core |
| `--cores` | 1 | Positive AIV core count per PE, bounded by the available AIVs and QP limits above. IN_DIE requires 1 |
| `--core-offset-bytes` | 0 | Physical gap in bytes after each core's payload, including the last. Use a nonnegative multiple of 4 B. For a nonzero gap, the element count must be divisible by the core count |

The inter-core gap changes the physical spacing between core slices. Each communication request remains contiguous. A strided request uses the row pitch to access data within a single transfer.

The script runs two PEs, one direction, contiguous HBM-to-HBM, `float`, Plain and 4096 B of UB per core. MTE uses logical QP0 and IN_DIE uses QP0. For explicit-QP workers the script passes an identity mapping with one QP per core and matching core and QP IDs. UDMA selects MTE3, no ordering and fence 0.
The correctness phase checks epochs 0 and 1 in one two-round window without warmup. On success the smoke script restarts both PEs and passes `--window-rounds 1` to the worker for two warmup rounds and ten measured rounds. Each phase has a 90-second timeout and a 1 GiB symmetric arena budget.

**Success criteria.** The script exits 0. Both PEs exit 0 in both phases. Each PE emits two correctness receipts and one measurement receipt. Each receiving-side receipt reports Size bytes checked and zero failures.
Measurement cycles and frequency on PE0 must be positive and their ratio finite. Other PEs and correctness receipts have null `timing`. No log contains `BENCH_FAILURE`.

`features.txt` records the build capabilities. Each phase writes `<phase>.listener` and, for each PE, `<phase>.rank<N>.cmd`, `<phase>.rank<N>.log` and `<phase>.rank<N>.rc` for the command, output and exit code.
`<phase>` is `correctness` or `measurement` and `N` is 0 or 1. On failure inspect the matching `.rc` and `.log`.

### Correctness and native timing

During correctness testing, ordinary GM transfers use a separate slot for each round in a window. UB endpoints and L2 use fixed endpoints, so full validation is limited to one round per window. The Host reads back the buffers and checks the source, destination, gaps and guards.

The ordinary data pattern is `1 + (source PE + epoch + logical element index) % 127`. Epochs or elements 127 apart can have identical values. With a non-identity QP mapping, a second pass checks each slice using `QP ID + 1`. Readback alone cannot identify the physical queue used. PutSignal also checks the signal value.

#### Timing

After warmup and start synchronization, each issuing core calls `AscendC::GetSystemCycle()` to record its cumulative cycle count across all measured rounds. This interval includes communication submissions, completion waits and the necessary scheduling overhead. Parameter initialization, UB data preparation, cycle publication and collection, UB writeback and Host validation take place outside the timed interval.

Each direction uses the largest cycle count among its issuing cores. The cycle count for the whole bidirectional measurement is the larger of the two direction totals.

Ordinary contiguous GM transfers using explicit QPs also retain each issuing core's raw cycle count for per-core bandwidth calculations. When a core owns multiple QPs, its timer covers all of them together. There is no separate timing for individual QPs.

#### Native receipts

`BENCH_RESULT` reports raw fields including `phase`, `rank`, `epoch`, `validation` and `timing`. `BENCH_FAILURE` reports the failed phase, rank and error details.

For an explicit QP execution plan, `execution.qp_plan` echoes the per-core group boundaries in `core_qp_offsets` and the actual `qp_ids` in logical slice order.

During measurement, PE0 reports each core's `core_id` and raw `cycles` for each direction in `timing.directions[].core_samples`. Both identity and crossed mappings retain these samples. The default QP path reports direction totals only.

Each direction's `total_cycles` is the largest core cycle count in that direction for every QP mapping.

### Current limitations

- The two-device smoke test covers the basic path described under Smoke test. Crossed mappings, multiple QPs per core, bidirectional traffic, strided layouts, UB endpoints, L2, Aggregate, PutSignal and three-PE Relay are additional Suite capabilities. The upper-level Framework handles their configuration, scheduling and result aggregation.
- Confirming device validation for a combination supported in the source requires receipts for that SoC, backend and settings.

## Native Team tests

### Supported Team scenarios

Let `P = launch.world_size`. Team uses at least two local PEs. Set `case_config.participants_list` to the entire WORLD in order, `[0, 1, ..., P-1]`.
All three cases support PUT and GET with contiguous HBM-to-HBM transfers.

| Case | PUT | GET | `case_config.size_scope` |
|---|---|---|---|
| `broadcast` | The root writes the same payload to every other PE | Each non-root PE reads the same payload from the root | `source_payload`, the size of one copy at the root |
| `incast` | Each non-root PE writes one message to the root | The root reads one message from each non-root PE | `per_message`, the size of one message |
| `alltoall` | Each PE writes a message to each other PE | Each PE reads its message from each other PE | `per_message` by default, or `per_rank_total` |

- Broadcast and Incast use `case_config.algorithm=flat_push`. Set `case_config.root` to a participating PE.
- For AllToAll, `per_message` specifies the one-way message size between two distinct PEs. With `per_rank_total`, each source divides its total send size into whole elements across the other PEs. In ascending destination PE order, skip self and give one extra element to each of the first destinations until the remainder is exhausted. Both PUT and GET skip empty messages.
- AllToAll defaults to `concurrent_direct`. Set `resources.peer_concurrency` to the maximum number of peers per group, from 1 to `P-1` (default `P-1`). The `pairwise` algorithm uses one peer per group. Group width and core count are independent.
- `case_config.dtype` accepts `float` and signed or unsigned 8/16/32/64-bit integers. Each entry in `sizes_bytes` must be a multiple of the element size in bytes. UDMA allows up to 256 MiB per message.

### Team platforms and resources

| Backend | Ascend910B | Ascend950 | `api_variant` | AIV cores and QPs per PE | Minimum UB per core |
|---|:---:|:---:|---|---|---:|
| MTE | ✓ | ✓ | `default` | One core, no physical QP | 32 B |
| SDMA | ✓ | × | `qp` | `cores = local_qps`, 1 to 72 local QPs per PE | 64 B |
| UDMA direct | × | ✓ | `qp` | `cores = qps_per_peer`, 1 to 56 QPs per peer | 128 B |
| RDMA IN_DIE | ✓ | × | `default` | One core, QP0 only per peer | 160 B |
| RDMA XSCALE | × | ✓ | `qp` | `cores = qps_per_peer`, 1 to 56 QPs per peer | 160 B |
| RDMA HNS_1825 | × | ✓ | `qp` | `cores = qps_per_peer`, 1 to 56 QPs per peer | 160 B |

- With explicit QPs, `resources.cores` must match the queue count in `engine_config` and fit the device's available AIV cores. Each core uses the QP with the same index.
- For multiple cores, set `engine_config.qp_mapping` to `chunk_mod_q` for RDMA. UDMA accepts `rank_qp` or `chunk_mod_q`.
- Use `engine_config.mode=plain` and `resources.completion_every=1`. Team excludes Aggregate, Relay and shared Jetty.
- `resources.ub_bytes_per_owner` maps to the native `--ub-size` option. Use a multiple of 32 B up to 188 KiB, also subject to `resources.max_ub_bytes_per_owner` (64 KiB by default). RDMA WORLD synchronization requires more than 128 B, so the aligned minimum is 160 B.

### Team correctness and timing

With `validation.mode=full`, the worker runs `validation.correctness_iterations` independent checks of one round each, without warmup. The host verifies the data at each receiver.
During measurement, each issuing core times all `measurement.iterations` rounds together after warmup. The reported duration is the maximum of these cycle counts across all PEs.

- For Broadcast and Incast, the root reports `root_team_window`. Phase boundary synchronization falls outside the timed interval.
- For AllToAll, PE0 reports `team_window`. All cores synchronize at the end of each group. Timing includes every group synchronization, including the last.

See [Team report metrics](#team-report-metrics) for the time and effective bandwidth formulas.

## Native Atomic tests

### Supported Atomic scenarios

The Atomic benchmark currently requires Ascend950 and two PEs (`participants_list=[0, 1]`). One AIV core on PE0 issues operations on PE1.
Use `api_variant=default`, `engine_config.mode=plain` and `resources.completion_every=1`.
MTE uses no physical QP. UDMA direct and RDMA XSCALE each use one private QP.
Atomic excludes SDMA, Relay, shared Jetty, RDMA IN_DIE and HNS_1825.

Select the primitive with `case_config.atomic_operation`. MTE supports eight primitives. UDMA direct and RDMA XSCALE each support all 14.

| Primitive | MTE | UDMA direct | RDMA XSCALE | Returns old value |
|---|:---:|:---:|:---:|:---:|
| `fetch` | ✓ | ✓ | ✓ | ✓ |
| `set` | ✓ | ✓ | ✓ | × |
| `swap` | ✓ | ✓ | ✓ | ✓ |
| `compare_swap` | ✓ | ✓ | ✓ | ✓ |
| `inc` | ✓ | ✓ | ✓ | × |
| `add` | ✓ | ✓ | ✓ | × |
| `fetch_inc` | ✓ | ✓ | ✓ | ✓ |
| `fetch_add` | ✓ | ✓ | ✓ | ✓ |
| `and` | × | ✓ | ✓ | × |
| `or` | × | ✓ | ✓ | × |
| `xor` | × | ✓ | ✓ | × |
| `fetch_and` | × | ✓ | ✓ | ✓ |
| `fetch_or` | × | ✓ | ✓ | ✓ |
| `fetch_xor` | × | ✓ | ✓ | ✓ |

### Atomic modes and data types

Each group performs one atomic operation on each of `case_config.atomic_batch` slots. Set `measurement.iterations` to the number of timed groups and `measurement.repetitions` to the number of trials.

| `measurement.atomic_mode` | Native mode | Constraint | MTE / UDMA `dtype` | RDMA XSCALE `dtype` |
|---|---|---|---|---|
| `lat` (default) | `latency` | `atomic_batch=1` | `uint32`, `uint64` | `uint32`, `uint64`, `int32`, `int64` |
| `bw` | `batch` | `iterations=1` | `uint64` | `uint64` |

### Atomic correctness and timing

The host resets the target slots before each phase. With `validation.mode=full`, the worker first runs `validation.correctness_iterations` independent checks. Each check runs all `iterations` groups without warmup.

- PE1 verifies all target slots and reports their count in `checked_batch_slots`. PE0 checks the completed group count (`completed_groups`) and whether the primitive returns an old value (`has_old`). For returning primitives, `last_old_bits` records the old value of the last slot in the final group.
- Only PE0 times the measured groups. Timing includes any required end-of-group `quiet`. MTE calls it for all supported primitives, UDMA only for `inc` and `add`, and RDMA XSCALE for primitives that return no old value.

See [Build outputs](#build-outputs) to query the combinations compiled into a worker and [Atomic report metrics](#atomic-report-metrics) for latency, operation rate and amortized time.
