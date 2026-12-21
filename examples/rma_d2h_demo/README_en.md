## Overview

This example calls `aclshmemx_get_host_heap_access(&access)` to identify which processors can access HOST_SIDE addresses in the active instance. It handles the two currently supported combinations.

| Flags (without the `ACLSHMEM_MEM_ACCESS_` prefix) | Example behavior |
|---|---|
| `HOST` and `DEVICE` | Fabric VMM uses aclrtMemcpy and device scalar p/g. |
| `DEVICE` only | PCIe supports only explicit AIV MTE within one shared pool. CPU dereferencing, aclrtMemcpy and scalar p/g are unsupported. |

The query is local and can run after initialization before any allocation. `NONE` means HOST_SIDE is disabled. The flags do not guarantee allocation success or peer reachability.

## Supported Product Models

- Atlas A3 products(requires CANN 8.5.0 or later)
- Ascend 950PR&950DT products (requires CANN 9.0.0 or later)

The PCIe path currently supports Ascend 950PR. When SHMEM selects the PCIe host heap at initialization, this example uses explicit AIV MTE to verify single-host D2H and H2D transfers. When Fabric VMM is selected, including on Atlas A3, the example follows the scalar put/get workflow below.

For PCIe, add the internal reservation to each PE’s requested heap size, round up to the next multiple of 1 GiB, then multiply by the number of PEs in the local pool. This example requests 1 GiB per PE, which rounds up to 2 GiB after the reservation. Ensure `/dev/shm` has enough free space for the entire pool (16 GiB for 8 local PEs).

## Example Implementation

Each PE initializes [ACL](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/850/API/appdevgapi/aclcppdevg_03_0022.html) and [SHMEM](../../README_en.md), allocates `HOST_SIDE` memory, and selects a transfer path based on the address access flags. The target PE is `peer = (mype + 1) % npes`. After verification, each PE releases its resources and exits.

### PCIe HostRegister path (AIV MTE)

#### Test Case Implementation

(1) `run_mte_transfer` prepares two 32-byte buffers in local HBM, copies the PE's test data into the send buffer, and clears the receive buffer.

(2) Call `aclshmem_barrier_all()` to wait for all PEs to be ready. Launch `transfer` twice, first for D2H and then for H2D. After each launch, call `aclrtSynchronizeStream()` to wait for local completion, then `aclshmem_barrier_all()` to synchronize all PEs.

(3) Copy the receive buffer back to the CPU and compare all 32 bytes with the original test data.

#### Kernel Implementation

(1) On the first launch, `put = true`. Call `aclshmemx_mte_put_nbi` to write the local HBM send buffer to the target PE's host heap (D2H).

(2) On the second launch, `put = false`. Call `aclshmemx_mte_get_nbi` to read from the same remote address into the local HBM receive buffer (H2D).

(3) Both launches use the on-core UB as a temporary buffer and call `aclshmemx_mte_quiet()` before returning to wait for the transfer to complete.

### Fabric VMM path (scalar put/get)

#### Test Case Implementation

(1) `run_scalar_transfer` initializes `input` in the local host heap to 0 and `output` in local HBM to the calling PE's ID.

(2) Call `aclshmem_barrier_all()` to wait for all PEs to be ready. Launch `kernel_test` once through `run_demo_scalar`. Call `aclrtSynchronizeStream()` to wait for local completion, then `aclshmem_barrier_all()` to synchronize all PEs.

(3) Copy local `output` back to the CPU and check that it equals the target PE ID. With two PEs, PE 0 writes 1 to PE 1 and reads back 1. PE 1 writes 0 to PE 0 and reads back 0.

#### Kernel Implementation

(1) Call `aclshmem_int32_p(input, peer, peer)` to write the target PE ID to that PE's `input`.

(2) Call `aclshmem_int32_g(input, peer)` to read the same remote `input` and store the result in local `output`.

(3) The kernel repeats the write and read sequence 10 times. After each write and each read, `aclshmem_quiet()` waits for the calling PE's operations to complete. The host calls `aclshmem_barrier_all()` to synchronize all PEs.

## Build and Execution

For details about environment configuration, see [Quick Start](../../docs/en/quick_start.md). After the environment is configured, run the following commands to verify the function:

```bash
# Build on Atlas A3 products.
bash scripts/build.sh -examples -cann

# Build on Ascend 950PR&950DT products.
bash scripts/build.sh -soc_type Ascend950 -examples -cann

cd examples/rma_d2h_demo
# Run the case.
bash run.sh
```

Each PE prints `[SUCCESS] run success in pe <my_pe>` after successful verification. The suffix `(MTE)` identifies the PCIe path and `(scalar)` identifies the Fabric VMM path.

## Restrictions

### PCIe HostRegister

**All PEs in this example must belong to one shared pool.** Each PE writes to the next PE's host slot and reads the data back into local HBM for verification. The last PE targets PE 0. The ring cannot span pools, even on one physical host.

- **Environment**: Use Ascend 950PR, CANN Toolkit 9.1 or later, and Linux 5.11 or later. Use the default instance and a SHMEM-managed heap. All PEs must have equal heap sizes, PCIe links, and AIV mapping support.
- **Grouping**: Pool members must have contiguous PE IDs and read the same 36-character host boot ID from `/proc/sys/kernel/random/boot_id`. This ID is used for initial grouping only. A read failure or invalid length disables PCIe for the instance. Different IDs can split containers or VMs on one host into separate pools.
- **Containers**: The first PE creates a POSIX shared memory object with mode `0600`. Container users must map to the same host UID and have read and write access to the same object through `/dev/shm`. Mount namespaces may differ. Docker containers can share an IPC namespace. Containers in one Kubernetes Pod can mount the same memory-backed `emptyDir` (`medium: Memory`) at `/dev/shm`.
- **Data access**: All PEs must allocate and free in matching order with matching allocation sizes and alignments. Use the device alias only for explicit AIV MTE transfers. The example stages input and output through local HBM and completes MTE operations and synchronizes the issuing stream before handoff or release.

Check the `PCIe HOST_SIDE group` INFO log first. For this example, every PE should report `first_pe=0` and equal values for `local_pes` and `npes`. This log only confirms backend selection. The first allocation also checks the object's device number, inode, and size. If pool creation fails, check the shared mount, permissions, and capacity.

### Ascend 950PR&950DT products Runtime Requirements

 If initialization reports `aclrtMemSetAccess failed`, verify that the driver, firmware, CANN Toolkit, and ops package are compatible versions.

### Querying the Available Memory Size of Atlas A3 products SuperPoD

Run the [check_support.py](./check_support.py) script to scan the available physical memory.

```bash
python3 check_support.py
```

![Example of the memory query result](image.png)

In this example, the default host memory size is 1 GB. The total available memory must be greater than 1 GB.

### Configuration Requirements for the Atlas A3 products SuperPoD Server ID

When running this example in the Atlas A3 products SuperPoD environment, ensure that the Server ID configuration on each server is correct. Especially after faulty hardware is replaced, the Server ID may not be correctly configured, which will cause the example to fail to run.

#### How to Query the Server ID

Use the npu-smi tool to query the Server ID configuration of the current server.

```bash
npu-smi info -t spod-info -i 0 -c 0
```

Example output:

```bash
SDID : 16777216
Super Pod Size : 384
Super Pod ID : 0
Server Index : 4
```

`Server Index` indicates the Server ID of the current server. Ensure that it is identical for all NPUs within a single compute node.

#### How to Configure the Server ID

If the Server ID is incorrect, you can modify it using the following method:

1. **Through the Redfish API**
   - Reference: [Redfish API documentation](https://support.huawei.com/enterprise/en/doc/EDOC1100401665/1f8efb4e?idPath=23710424|251366513|22892968|252309113|261207247)
