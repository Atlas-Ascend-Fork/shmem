# Direct UDMA Sparse QP Example

This example uses public SHMEM Host and Device APIs to demonstrate sparse QP configuration and PUT, GET, and PUT_SIGNAL. Each device runs one PE.

## Version and Platform Support

- This example supports only Ascend 950PR&950DT products. Every pair of selected devices must have a direct UDMA path.
- This example requires CANN 9.1.0 or later. CANN 9.1.0 provides the HCOMM resource APIs required by UDMA, including `HcommEndpointCreate`, `HcommMemReg`, `HcommChannelCreate`, and `HcommChannelGetStatus`. Install the toolkit and ops packages that match your device model and CANN version. For version 9.1.0, see the [CANN 9.1.0 resources](https://www.hiascend.com/developer/download/community/result?module=cann&cann=9.1.0).
- This example always configures 4 or 8 logical QPs, so the HCOMM `HcommChannelDesc` structure must support the `channelName` field. This requirement applies even when `-plan qp0` enables only QP0.
- Run `source /usr/local/Ascend/ascend-toolkit/set_env.sh` before building the direct variant with `-soc_type Ascend950`. For a custom installation, use the corresponding `set_env.sh`. Initialization loads and checks the required HCOMM symbols and fails if the runtime library or any required symbol is missing.

## Glossary

| Term | Meaning |
| --- | --- |
| PE (Processing Element) | One participant per device. A peer is another PE. Logs use `peer` for its global PE ID. |
| QP (Queue Pair) | A send queue and a receive queue used for communication with a peer. |
| `Q`, `q` | `Q` is the logical QP count (`qp_num`), including disabled positions. `q` is a zero-based index from 0 to `Q - 1`. QP2 means `q = 2`. |
| Bitmap | Each row corresponds to a PE. In a peer row, bit `q`, counting from the least significant bit, enables QP `q` when set. |
| Hole | A disabled position in a peer row. With `Q = 4`, bitmap `0b0101` enables QP0 and QP2 and leaves holes at indices 1 and 3. |

## Configuration and Validation

The example configures each peer's QP bitmap at initialization and communicates only over established QPs. The logical QP count, `qp_num` (written as `Q` below), defaults to 4. Use `-qp_count 8` to set it to 8.

In each PE's explicit bitmap, rows are indexed by global PE ID. Each row selects the logical QPs to establish with that PE. Set the local PE's row to zero and enable at least QP0 in every peer's row. PE A and PE B must select exactly the same logical QPs for each other.

Each run verifies:

1. Query the effective `qp_num` and verify it matches `-qp_count`.
2. Query each peer's QPs. Queries for selected QPs should succeed. When a layer is explicitly requested, compare it with the resolved layer. Holes and `q == Q` should return `ACLSHMEM_INVALID_VALUE` and leave the output unchanged.
3. Perform PUT, GET, and PUT_SIGNAL between every pair of PEs, and call quiet on the corresponding QP.
4. Validate each peer's payload, which identifies the sender, receiver, QP index `q`, and iteration.
5. Verify that the data slices for the local PE and unselected QPs retain `0xA5`. Signals for selected QPs encode the sender, QP index `q`, and iteration. Signals for the local PE and holes remain zero.
6. Run two iterations by default to exercise repeated operations on the same channels and queues. Use `-iterations` to adjust the count.

## Sample Implementation

### Host Implementation

[main.cpp](main.cpp) initializes ACL, selects the device, and builds a logical QP bitmap for each peer. With two PEs and Q=4, for example, PE 0 supplies `{0, 0b0101}` and PE 1 supplies `{0b0101, 0}`. The Host fills the row count, row width, and bitmap pointer in `aclshmem_udma_qp_config_t`, then passes it to `aclshmemx_init_attr` through `attr.runtime_config.udma_qp_config`. Keep the block and array valid until synchronous initialization returns.

On success, `aclshmemx_get_qp_num` still reports Q=4. `aclshmemx_get_qp_net_layer` can query the actual network layer of the peer's QP0 and QP2. Queries for QP1 and QP3 return an error. The Host passes the target peer's bitmap when launching the kernel.

### Kernel Implementation

[udma_sparse_demo_kernel.cpp](udma_sparse_demo_kernel.cpp) launches one block per logical QP. Each block checks its bit before submitting work and uses its original QP index to compute data offsets. Selected blocks call `aclshmemx_udma_qp_put_nbi`, `aclshmemx_udma_qp_get_nbi`, or `aclshmemx_udma_qp_put_signal_nbi`, then wait for the same peer and QP with `aclshmemx_udma_qp_quiet`. The Host synchronizes the stream before validating data and signals.

## Data Layout and Synchronization

Each PE's data buffer uses `[PE count][Q][4096 bytes]`, and its signal buffer uses `[PE count][Q]`. PUT and PUT_SIGNAL receive rows are indexed by the sending PE. GET local result rows are indexed by the source peer, so multiple senders do not overwrite the same data region.

The kernel launches Q AIV blocks. Block `q` uses the QP with index `q`. Unselected blocks return without submitting work or calling quiet. QP2 uses slice index 2 even when QP1 is disabled. The sentinel checks verify that this workload accesses only selected QPs. They do not establish that the Device automatically rejects arbitrary invalid QP indices.

The example reserves a slice for every logical QP so it can check that destination slices for holes retain their initial value. Applications can distribute the entire payload across established QPs. For example, with QP0 and QP2 enabled, split a contiguous payload into two pieces and transfer them using QP0 and QP2. The application chooses the data offsets and submits using the original logical QP indices.

The Host launches peer kernels in sequence and waits for quiet and stream synchronization before processing the next peer. Phase barriers prevent races between receiving data, validating results, and resetting buffers for the next phase.

## Build and Run

For environment setup, see [Quick Start](../../docs/en/quick_start.md).

`run.sh` requires GNU `timeout`. The `DEMO_TIMEOUT` environment variable sets the time limit, in seconds, for the entire run. It must be a positive integer and defaults to 180. On timeout, the launcher sends `TERM` to the process group and sends `KILL` if it is still running 10 seconds later.

This example is built only when `SOC_TYPE=Ascend950` and `ACLSHMEM_RELAY_SUPPORT=OFF`.

Source the matching CANN `set_env.sh` and build the direct variant from the repository root. For single-host runs, the script automatically selects a loopback bootstrap port.

You can also build with `bash scripts/build.sh -examples -soc_type Ascend950 -multi_link`. Both builds support the sparse run commands below, selecting logical QPs with the same bitmap.

```bash
bash scripts/build.sh -examples -soc_type Ascend950

# Two PEs, Q=4, sparse plan, two iterations.
bash examples/udma_sparse_demo/run.sh -device_ids 0,1

# Three PEs on nonconsecutive logical device IDs.
bash examples/udma_sparse_demo/run.sh -device_ids 1,3,6

# Eight PEs and Q=8, accessing every peer with varied bitmaps, high QP indices, and holes.
bash examples/udma_sparse_demo/run.sh -pes 8 -qp_count 8

# Q=8 with only QP0 selected for each peer.
bash examples/udma_sparse_demo/run.sh -device_ids 0,1 -qp_count 8 -plan qp0

# Mix default dense and explicit dense plans.
bash examples/udma_sparse_demo/run.sh -device_ids 0,1 -plan mixed

# Run the explicit dense comparison.
bash examples/udma_sparse_demo/run.sh -device_ids 0,1 -plan full

```

Optional arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `-device_ids` | Consecutive logical device IDs starting at `0` | Logical device IDs on this host, listed in local PE order. IDs may be nonconsecutive. |
| `-pes` | Number of listed devices, or `2` if no devices are listed | Total number of PEs across all hosts. Also sets the local device count when `-device_ids` is omitted. |
| `-fpe` | `0` | First global PE ID on this host. In multi-host runs, the local ranges must cover all global PEs without overlap. |
| `-qp_count` | `4` | Logical QP count for this example. Only `4` or `8` is accepted. Both the script and the C++ entry point validate this range. |
| `-plan` | `sparse` | sparse / qp0 / dense / full / mixed |
| `-config` | `instance-instance` | process-process / process-instance / instance-process / instance-instance |
| `-layers` | `DEFAULT` | DEFAULT / MESH / CLOS / BOTH. Input is case-insensitive. |
| `-iterations` | `2` | 1–100 iterations. Each iteration runs all three transfers. |
| `-ipport` | Automatically selected local port for single-host runs | Bootstrap address in `tcp://IPv4:PORT` format. Multi-host runs require a common address reachable by all PEs. |

### Bitmap Plans, Configuration Sources, and Layer Selection

`-plan` selects which QPs to establish for each peer. Explicit plans use an instance bitmap. The first part of `-config` selects the source of `qp_num`, and the second selects the source of `qp_net_layer`. Use `process` for process presets or `instance` for instance initialization attributes. `-layers` specifies the requested network layers.

#### QP Bitmap (`-plan`)

The default `-plan sparse` selects logical QP indices for each peer using `(self + peer) % 3`. A remainder of `0` selects `{0}`, `1` selects `{0, Q/2}`, and `2` selects `{0, 1, Q-1}`. Here `self` and `peer` are the global IDs of the local PE and its peer. With two devices and `qp_num=4`, PE0 and PE1 give a remainder of 1, so both use bitmap `0x5` and enable only QP0 and QP2.

Other plans include `qp0` (enable only QP0), `full` (explicitly select all QPs), `dense` (omit the bitmap and use the default all-QP plan), and `mixed` (combine default and explicit all-QP plans).

#### Configuration Sources (`-config`)

| `-config` | `qp_num` source | `qp_net_layer` source |
| --- | --- | --- |
| `process-process` | Inherits the process preset Q | Process setter |
| `process-instance` | Inherits the process preset Q | Instance layer array |
| `instance-process` | Instance requests Q, overriding the process preset Q+1 | Process setter, inheriting entries within the instance's effective QP range |
| `instance-instance` | Instance requests Q | Instance layer array |

#### Network Layer Selection (`-layers`)

`-layers MESH` requests MESH, and `-layers CLOS` requests CLOS. With `BOTH`, even QPs request MESH and odd QPs request CLOS. For `MESH` or `BOTH`, use same-domain devices with the requested routes. Use the `full` or `dense` plan to exercise both layers in one launch. Sparse plans check the resolved layers of established QPs only.

Cross-domain peers ignore explicit layer requests and use CLOS. The example strictly compares the resolved layer against the explicit request for each established QP, so requesting MESH for a cross-domain QP fails validation. Use `-layers DEFAULT` for cross-domain runs to see the resolved layers.

#### Combined Example

For example, `bash examples/udma_sparse_demo/run.sh -config process-instance -plan sparse -qp_count 8 -layers MESH` inherits Q=8 from the process preset and supplies the MESH layer policy and sparse bitmap through the initialization attributes. Use `-layers DEFAULT` for default routing.

## Expected Output

Check the query results and the PUT, GET, PUT_SIGNAL and signal checks for each PE. After all local PEs finish and release resources, each launcher must print a final PASS and exit with status 0. For example, a successful run with two local PEs ends with:

```text
[PASS] sparse UDMA demo: all 2 local PEs passed all checks
```

The count is per host. For a multi-host run, check every launcher's output and exit status.

If the executable is missing, the launcher exits with a nonzero status and prints:

```text
Build first: bash scripts/build.sh -examples -soc_type Ascend950
```

Each row shows a separate failure on device 0 for PE 0. `<status>` stands for the nonzero integer returned by the API.

| Failure stage | Example output |
| --- | --- |
| SHMEM initialization | `[FAIL] pe=0 device=0: aclshmemx_init_attr failed, status: <status>` |
| Explicit layer validation | `[FAIL] pe=0 device=0: explicit layer mismatch on peer=1, q=0` |
| PUT_SIGNAL signal validation | `[FAIL] pe=0 device=0: signal mismatch: peer=1, q=0` |

For other errors, check the terminal output and runtime logs to identify which stage failed and investigate the cause.

## FAQ

| Symptom | What to check |
| --- | --- |
| `Build first` | Source the CANN `set_env.sh`, run the build command above from the repository root, and verify that relay support is off. |
| `explicit layer mismatch` | Use `peer` and `q` in the error to identify the peer and QP index. Check that the route supports the requested layer. For cross-domain traffic, use `-layers DEFAULT`. |
| Initialization times out | Check that all PEs started and that the bootstrap port is available. On multiple hosts, pass the same reachable `-ipport tcp://IPv4:PORT` to every launcher. |
