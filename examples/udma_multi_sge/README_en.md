# Multi-SGE RMA Sample

## Version and Platform Support

Ascend 950PR&950DT products only; CANN 9.1.0 or later.

## Overview

This sample demonstrates the multi-SGE (Scatter-Gather Entry) overloads of the low-level UDMA RMA APIs:

- `aclshmemx_udma_put_nbi`: gathers local segments in SGE array order into one contiguous remote region.
- `aclshmemx_udma_get_nbi`: scatters one contiguous remote region into local segments in SGE array order.
- `aclshmemx_udma_put_signal_nbi`: performs the same gather write and updates a remote signal word in one WQE.

Each PE owns three non-contiguous local segments (lengths `{32, 16, 24}` B, stride 64 B) and runs put / get / put_signal against every other PE. The host validates data bytes, gap guards and the signal value.

The sample uses the default `PIPE_MTE3` path with 256 B of UB scratch.

## Usage

1. Build in the shmem/ directory:

    ```bash
    bash scripts/build.sh -clean -examples -soc_type Ascend950
    ```

2. Run in the shmem/ directory:

    ```bash
    bash examples/udma_multi_sge/run.sh # 2 PEs by default
    bash examples/udma_multi_sge/run.sh -pes 4 # 4 PEs
    # Multi-node: run on both machines with the same -pes and a node-0-reachable -ipport (replace with the actual PE0 address)
    bash examples/udma_multi_sge/run.sh -pes 8 -gnpus 4 -fpe 0 -fnpu 0 -ipport tcp://192.168.1.10:8899 # node 0
    bash examples/udma_multi_sge/run.sh -pes 8 -gnpus 4 -fpe 4 -fnpu 0 -ipport tcp://192.168.1.10:8899 # node 1
    ```

3. `run.sh` command-line parameters:

    ```bash
    bash examples/udma_multi_sge/run.sh [-pes N] [-gnpus N] [-fpe ID] [-fnpu ID] [-ipport ADDR]
    ```

| Option | Default | Description |
|--------|---------|-------------|
| `-pes <N>` | `2` | Number of global PEs, range 2..16384 |
| `-gnpus <N>` | Same as `-pes` | Number of PEs/NPUs on this machine; must satisfy `-fpe + -gnpus <= -pes` |
| `-fpe <ID>` | `0` | First global PE ID used on this machine |
| `-fnpu <ID>` | `0` | First NPU card ID used on this machine |
| `-ipport <ADDR>` | `tcp://127.0.0.1:8899` | SHMEM initialization address, in `tcp://<IP>:<port>` or `<IP>:<port>` format; port range 1025..65535 |

Each PE prints `[INFO] check transport result success, pe=<id>` and `[INFO] [SUCCESS] demo run success in pe <id>` on success.

A missing option value, unknown option, or invalid argument prints an error and exits non-zero.

Each PE process times out after 180 seconds by default; override it with the `DEMO_TIMEOUT` environment variable.

## API and Constraints

See [`include/device/gm2gm/engine/shmem_device_udma.h`](../../include/device/gm2gm/engine/shmem_device_udma.h) for interface declarations and contracts:

- SGE entry counts: put 1..13, get 1..6, put_signal 1..11; every `len` must be positive and the total length must not exceed 256 MB.
- `PIPE_MTE3` needs a 32-byte-aligned UB scratch of at least 256 bytes; `PIPE_S` ignores it.
- `pe` must be a connected non-self remote PE; call `aclshmemx_udma_quiet(pe)` before reusing source or destination buffers.
- The normal runtime path relies on caller preconditions; release builds do not validate invalid input and diagnostics require device debug checks.
