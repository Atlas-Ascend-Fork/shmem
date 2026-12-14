# SHMEM Native P2P Benchmark Guide

[中文](P2P_README.md)

## 1. Overview

The P2P Suite checks the correctness of Put/Get transfers between Ascend devices and uses device cycles to measure latency and effective bandwidth.
It includes the Host driver, correctness and measurement Device Kernels, P2P adapters, build script, native worker and two-device smoke test.
The separately distributed Benchmark Framework validates scenario and resource settings. The native smoke script is the run entry point covered here.

## 2. Supported scenarios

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

### Core/QP resource support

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

### Communication scenario constraints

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

## 3. Environment and build

Build from a complete SHMEM source tree on Linux with Bash, CMake 3.16 or later and CANN for the target SoC. After sourcing the CANN environment, check that `$ASCEND_HOME_PATH/bin/bisheng` is executable.
On Ascend950 the SHMEM library depends on nlohmann/json v3.11.3. The build script reuses existing headers or fetches them with Git. Provide this version in advance for an offline build. The P2P worker has its own receipt writer.
The smoke test also uses the Python 3 standard library and `ss` from iproute2 to select a local port, identify the listener and check receipts.

| Build option | Selection |
|---|---|
| `--soc-type`, `--case`, `--engine` | Select `Ascend910B` or `Ascend950`, `p2p`, and one of `mte/sdma/udma/rdma` from the table |
| `--rdma-backend` | Required for Ascend950 RDMA. Select `XSCALE` or `HNS_1825`. Ascend910B RDMA selects IN_DIE automatically. Omit the option there |
| `--enable-relay` | Ascend950 UDMA only. The default build is direct |
| `--build-dir`, `--target` | By default the script creates a backend- and variant-specific directory under `artifacts/build/p2p/` beside the script. The default target is `shmem_benchmark`. Use a new directory when changing SoC, backend or variant |

The build produces `$BUILD/bin/shmem_benchmark` and places the Kernel library, SHMEM libraries and bootstrap plugin under `$BUILD/lib`.
Query the worker with `--native-features` for `case`, `backend`, `soc` and any applicable RDMA backend or Relay feature. Explicit-QP workers also report the mapping contract `p2p_execution_contract=qp-map-v3`.

## 4. Smoke test

Run the following from the repository root to build and test MTE on Ascend950. Adjust the CANN environment script path to your installation.
Use `npu-smi info` to find two idle, connected local devices and replace 0 and 1 below. If device visibility is restricted, pass the logical device IDs visible to the process.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
DEV0=0
DEV1=1
BUILD=$(mktemp -d)
bash examples/benchmark/build.sh --soc-type Ascend950 --case p2p --engine mte \
    --build-dir "$BUILD"
export LD_LIBRARY_PATH="$BUILD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
WORKER="$BUILD/bin/shmem_benchmark"
"$WORKER" --native-features
LOGS="$BUILD/smoke"
bash examples/benchmark/tests/suite/smoke_p2p_native.sh \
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

## 5. Correctness and performance statistics

During correctness testing, ordinary GM transfers use a separate slot for each round in a window. UB endpoints and L2 use fixed endpoints, so full validation is limited to one round per window. The Host reads back the buffers and checks the source, destination, gaps and guards.

The ordinary data pattern is `1 + (source PE + epoch + logical element index) % 127`. Epochs or elements 127 apart can have identical values. With a non-identity QP mapping, a second pass checks each slice using `QP ID + 1`. Readback alone cannot identify the physical queue used. PutSignal also checks the signal value.

### 5.1 Timing

After warmup and start synchronization, each issuing core calls `AscendC::GetSystemCycle()` to record its cumulative cycle count across all measured rounds. This interval includes communication submissions, completion waits and the necessary scheduling overhead. Parameter initialization, UB data preparation, cycle publication and collection, UB writeback and Host validation take place outside the timed interval.

Each direction uses the largest cycle count among its issuing cores. The cycle count for the whole bidirectional measurement is the larger of the two direction totals.

Ordinary contiguous GM transfers using explicit QPs also retain each issuing core's raw cycle count for per-core bandwidth calculations. When a core owns multiple QPs, its timer covers all of them together. There is no separate timing for individual QPs.

### 5.2 Native receipts

`BENCH_RESULT` reports raw fields including `phase`, `rank`, `epoch`, `validation` and `timing`. `BENCH_FAILURE` reports the failed phase, rank and error details.

For an explicit QP execution plan, `execution.qp_plan` echoes the per-core group boundaries in `core_qp_offsets` and the actual `qp_ids` in logical slice order.

During measurement, PE0 reports each core's `core_id` and raw `cycles` for each direction in `timing.directions[].core_samples`. Both identity and crossed mappings retain these samples. The default QP path reports direction totals only.

Each direction's `total_cycles` is the largest core cycle count in that direction for every QP mapping.

### 5.3 Calculating performance metrics

Let R be the number of measured rounds, W the completion window in rounds, F the timer frequency in Hz and S the useful payload in bytes per direction per round. Core i transfers Sᵢ useful bytes per round and records Dᵢ cycles over all measured rounds.

| Metric | Calculation |
|---|---|
| Time for core i, Tᵢ (seconds) | Dᵢ / F |
| Direction time, T (seconds) | max(Tᵢ) |
| Average latency per round (µs) | T × 10⁶ / R |
| Average latency per batch (µs) | T × 10⁶ / ceil(R/W), including the final partial batch |
| Direction bandwidth (GB/s) | S × R / T / 10⁹ |
| Direction bandwidth (GiB/s) | S × R / T / 2³⁰ |
| Bandwidth of core i (GB/s) | Sᵢ × R / Tᵢ / 10⁹ |
| Sum of core bandwidths for one direction (GB/s) | Σ(Sᵢ × R / Tᵢ / 10⁹) |

Each core's useful payload comes from its assigned logical slices. Total size is split in whole elements, with extra elements going to the first logical slices. In per-QP size mode, each QP transfers the same configured amount. Changing physical QP IDs preserves logical slice sizes.

Useful payload excludes gaps, guards, warmup traffic and control transfers.

### 5.4 Metrics by Core/QP configuration

| Resource configuration | Metrics based on the longest core time | Sum of core bandwidths |
|---|---|---|
| 1 core, 1 QP | Supported | — |
| N cores, N QPs | Supported | — |
| N cores, M QPs (M > N) | Supported | Supported |
| MTE and default QP paths | Supported | — |

With N cores and N QPs, both identity and crossed mappings use the existing direction bandwidth and average latency per round.

With N cores and M QPs (M > N), the existing metrics still apply. The additional metric sums the per-core bandwidths, each calculated from that core's useful payload and independently measured time.

For bidirectional traffic, calculate bandwidth independently in each direction, then add the two rates using the same metric. For whole-measurement throughput, divide the total useful bytes in both directions by the longer direction time.

The sum of core bandwidths and the direction bandwidth based on the longest core time measure different quantities. They can differ when cores finish at different times and should be interpreted separately.

The native worker reports raw cycle counts, resource mappings and useful payload. The upper-level Framework calculates derived performance metrics.

## 6. Current limitations

- The two-device smoke test covers the basic path in section 4. Crossed mappings, multiple QPs per core, bidirectional traffic, strided layouts, UB endpoints, L2, Aggregate, PutSignal and three-PE Relay are additional Suite capabilities. The upper-level Framework handles their configuration, scheduling and result aggregation.
- Confirming device validation for a combination supported in the source requires receipts for that SoC, backend and settings.
