# Sample Description

## Version and Platform Support

This sample is supported only on Ascend 950PR&950DT products and requires CANN 9.1.0 or later.

## Sample Overview

This sample demonstrates low-level UDMA inline value write, reduce write, and reduce read operations:

- `aclshmemx_udma_put_value_nbi<T>`: writes one `value` to a remote symmetric address inline in the WRITE WQE. No local source buffer is required.
- `aclshmemx_udma_put_reduce_nbi<T, REDUCE_OP>`: reduces the local `src` vector into a remote symmetric address using `ADD`, `MAX`, or `MIN`.
- `aclshmemx_udma_get_reduce_nbi<T, REDUCE_OP>`: reads the remote symmetric `src` vector and reduces it element by element into the existing elements of the local destination using `ADD`, `MAX`, or `MIN` (`dst[i] = dst[i] OP src[i]`).

Each PE writes one `uint64_t` inline value and three sets of 16-element `int32_t` put_reduce ADD, MAX, and MIN results into the symmetric memory of every other PE; it also reads the `src` slot of every other PE and reduces 16-element `int32_t` vectors into its local get_reduce ADD, MAX, and MIN destinations. The MAX/MIN initial values are pre-seeded one below, equal to, or one above the source per element, so the source-wins, equal, and destination-wins branches are covered for each comparison; with multiple PEs, the host computes the final reduction result in read order. After the kernel finishes, the host validates every element.

## Usage

1. Build in the shmem/ directory:

    ```bash
    bash scripts/build.sh -examples -soc_type Ascend950
    ```

2. Run in the shmem/ directory:

    ```bash
    bash examples/udma_value_reduce/run.sh
    bash examples/udma_value_reduce/run.sh -pes 4 -fnpu 4 # 4 PEs starting from NPU 4
    # Multi-node: run on both machines with the same -pes and a node-0-reachable -ipport (replace with the actual PE0 address)
    bash examples/udma_value_reduce/run.sh -pes 8 -gnpus 4 -fpe 0 -fnpu 0 -ipport tcp://192.168.1.10:8899 # node 0
    bash examples/udma_value_reduce/run.sh -pes 8 -gnpus 4 -fpe 4 -fnpu 0 -ipport tcp://192.168.1.10:8899 # node 1
    ```

3. `run.sh` command-line parameters:

    ```bash
    bash examples/udma_value_reduce/run.sh [-pes N] [-gnpus N] [-fpe ID] [-fnpu ID] [-ipport ADDR]
    ```

| Option | Default | Description |
|--------|---------|-------------|
| `-pes <N>` | `2` | Number of global PEs, range 2..16384 |
| `-gnpus <N>` | Same as `-pes` | Number of PEs/NPUs on this machine; must satisfy `-fpe + -gnpus <= -pes` |
| `-fpe <ID>` | `0` | First global PE ID used on this machine |
| `-fnpu <ID>` | `0` | First NPU card ID used on this machine |
| `-ipport <ADDR>` | `tcp://127.0.0.1:8899` | SHMEM initialization address, in `tcp://<IP>:<port>` or `<IP>:<port>` format; port range 1025..65535 |

On success each PE prints `check transport result success, pe=<id>` and `[SUCCESS] demo run success in pe <id>`.

A missing option value, unknown option, or invalid argument prints an error and exits non-zero.

Each PE process times out after 180 seconds by default; override it with the `DEMO_TIMEOUT` environment variable.

## API and Constraints

See [`include/device/gm2gm/engine/shmem_device_udma.h`](../../include/device/gm2gm/engine/shmem_device_udma.h) for interface declarations and supported types:

- `aclshmemx_udma_put_value_nbi<T>` supports `int8_t`, `uint8_t`, `int16_t`, `uint16_t`, `half`, `bfloat16_t`, `int32_t`, `uint32_t`, `float`, `int64_t`, `uint64_t`, and `double`, with `sizeof(T) <= 8` bytes.
- `aclshmemx_udma_put_reduce_nbi<T, REDUCE_OP>` and `aclshmemx_udma_get_reduce_nbi<T, REDUCE_OP>` support `int8_t`, `int16_t`, `int32_t`, `uint32_t`, `half`, `float`, and `bfloat16_t`; one request must not exceed 256 MB. `REDUCE_OP` supports ADD, MAX, and MIN. For `get_reduce`, `dst` is the accumulation side of the reduction and must hold valid initial values before the call; `src` must reside in SHMEM symmetric memory.
- All three APIs are non-blocking; call `aclshmemx_udma_quiet(pe)` before reading the destination or reusing the source buffer. `pe` must be a connected non-self remote PE; UDMA does not support concurrent RMA/AMO operations to the same PE.
- The normal runtime path relies on caller preconditions and release builds do not validate invalid input; debug builds terminate the kernel on a self-send.
