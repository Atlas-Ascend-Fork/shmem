# SHMEM Usage Restrictions

1. High-level RMA operations of GM2GM use the default buffer, and concurrent operations are not supported. Otherwise, data may be overwritten. If concurrent operations are required, it is recommended that you use low-level APIs.
2. The barrier API must currently be used in the Mix Kernel (including mmad and GM2UB/UB2GM operations). For details, see the example. This restriction will be removed after the compiler is updated.
3. Before using the high-level RDMA APIs, use the `aclshmemx_rdma_config` API to configure the UB Buffer, sync_id, and other information. Ensure that the reserved UB Buffer size is greater than or equal to 128 bytes. If not configured, the default UB Buffer at 190 KB and EVENT_ID0 are used as the internal synchronization EVENT_ID of the APIs. The RDMA-related APIs use `PipeBarrier<PIPE_MTE3>` internally to block the MTE3 pipeline and ensure that RDMA tasks are delivered. For the dedicated RDMA-engine Put/Get APIs, both `src` and `dst` must point to the symmetric memory, and each complete transfer range must not exceed its own memory allocation. The general Put/Get APIs still retain the standard RMA operand semantics. However, after RDMA is enabled through `ACLSHMEM_DATA_OP_ROCE`, the runtime may automatically select RDMA based on the target PE. Therefore, the caller must ensure in advance that both ends point to the symmetric memory, without checking which engine is actually used for a single call.
4. Before using the high-level SDMA APIs, use the `aclshmemx_sdma_config` API to configure the UB Buffer, sync_id, and other information. Ensure that the reserved UB Buffer size is greater than or equal to 64 bytes. If not configured, the default UB Buffer at 191 KB and EVENT_ID0 are used as the internal synchronization EVENT_ID of the APIs.
5. Before using the high-level UDMA APIs, you can use the `aclshmemx_set_udma_config` API to configure the UB Buffer, sync_id, and other information. Ensure that the reserved UB Buffer size is greater than or equal to 128 bytes. If not configured, the default UB Buffer at 189 KB and EVENT_ID0 are used as the internal synchronization EVENT_ID of the APIs. The high-level UDMA APIs deliver WQEs through `PIPE_MTE3` staging by default. This UB Buffer is used to temporarily store a complete WQE.
6. Atlas A2 products 16-card model: The NPUs are divided into a front-eight-card group and a rear-eight-card group, that is, two 8P Fullmesh groups. NPUs within each 8P group are fully interconnected through HCCS buses, and the two 8P Fullmesh groups are interconnected through the PCIe-SW. Therefore, MTE APIs cannot be directly used to transfer data between NPUs across groups. Some example cases use MTE transfer APIs. Do not specify NPUs across groups for a single-server case, to prevent unknown errors (such as a stream synchronization failure).
7. Atlas A3 products functions such as D2H/D2rH: Ensure that the available space of the Host memory (DRAM) is greater than the `local_mem_size` allocated by each PE during initialization using `aclshmemx_init_attr_t`. The DRAM address range on the HCCS bus is fixed. In some environments, not all DRAM falls within the fixed HCCS bus address range. Only the intersection with the fixed HCCS bus addresses is available DRAM space. To check the available DRAM space, use `lsmem` to query the physical address range of the local host, and obtain the intersection with the following four address ranges (0x29580000000-0x34000000000, 0xa9580000000-0xb4000000000, 0x129580000000-0x134000000000, 0x1a9580000000-0x1b4000000000) to determine the actual available DRAM capacity. If there is no intersection, no available DRAM space exists or the available space is smaller than the configured `local_mem_size`. In this case, the function is not supported.

# SHMEM FAQs

## Memory Allocation

### Fabric VMM host memory allocation fails after device remapping

If `aclshmemx_malloc(..., HOST_SIDE)` returns a null pointer and the logs report `aclrtMemSetAccess failed`, check the following items.

1. Check that the application selects devices according to `ASCEND_RT_VISIBLE_DEVICES`. For example, with `ASCEND_RT_VISIBLE_DEVICES=2,3`, select user device IDs 0 and 1.
2. Verify that the driver supports this memory access operation and that the driver and CANN versions are compatible.
3. Check `accessId` in the logs. When the user and logical device IDs differ, SHMEM passes the logical device ID for Runtime versions before 9.2 and the user device ID for 9.2 and later.

Fabric VMM device remapping is supported only on official CANN releases. Beta versions are currently unsupported.

### aclshmem_malloc allocates asymmetric shared memory for multiple devices

#### Q: The operator precision is incorrect, no error log is generated, and the data accessed by the shared memory is abnormal

![Operator precision error](figures/common_issues/shmem_alloc_asymmetric_alloc_no_error.png)

Incorrect sample code:

The following uses `sdma` in the `examples` directory as an example to describe a simple scenario of asymmetric shared memory allocation:

```cpp
// Inappropriate calling of aclshmem_malloc
void *symmTest = nullptr;
symmTest = aclshmem_malloc(((rank_id + 1) * 1024 * 1024) * sizeof(__fp16));

void *symmPtr = aclshmem_malloc((204 * 1024 * 1024) * sizeof(__fp16));
uint8_t *gmSymmetric = (uint8_t *)symmPtr;

... ...

aclshmem_free(symmPtr);
if (symmTest != nullptr) {
    aclshmem_free(symmTest);
}
```

#### A: You can use the debug mode to check the symmetry of shared memory allocation.

To enable the `debug` mode, run the following commands in the root directory of the code repository:

- Atlas A2 products/Atlas A3 products platform: `bash scripts/build.sh -examples -debug`
- Ascend 950PR&950DT products platform: `bash scripts/build.sh -soc_type Ascend950 -examples -debug`

The error message below is displayed when the code is executed. The error is caused by the use of the `aclshmem_malloc` API to allocate asymmetric shared memory.

![Error log after the debug mode is enabled](figures/common_issues/shmem_alloc_asymmetric_alloc_log.png)

Diagram of the error cause analysis:

Rectification method: Ensure that each rank allocates the same size of shared memory.

![Asymmetric allocation of shared memory](figures/common_issues/shmem_alloc_asymmetric_alloc.png)

### aclshmemx_set_attr_uniqueid_args sets a different local_mem_size for each PE

#### Q: "local size diffs" is displayed

Incorrect code snippet:

```cpp
aclshmemx_init_attr_t attributes;
aclshmemx_uniqueid_t uid = ACLSHMEM_UNIQUEID_INITIALIZER;

int64_t local_mem_size = (1024 + pe * 2) * 1024 * 1024;
if (pe == 0) {
    status = aclshmemx_get_uniqueid(&uid);
}

MPI_Bcast(&uid, sizeof(aclshmemx_uniqueid_t), MPI_UINT8_T, 0, MPI_COMM_WORLD);
status = aclshmemx_set_attr_uniqueid_args(pe, pe_size, local_mem_size, &uid, &attributes);
status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attributes);
```

Error log:

![Image](figures/common_issues/local_mem_size_asymmetric_alloc.png)

Note:

1. The difference of `6 MB` between the actually allocated size and the `local_mem_size` value in the log is the space used by the shmem framework.
2. The `local_mem_size` value here is aligned to `2 MB`. If you attempt to allocate another size, such as `1025 * 1024 * 1024`, a different error message may be displayed:

    ![Image](figures/common_issues/local_mem_size_asymmetric_alloc_not_2mb.png)

#### A: Ensure that the `local_mem_size` allocated to each PE is the same during the initialization of `aclshmemx_init_attr_t`.

## IP/PORT Configuration

### The bound port is occupied

#### Q: The IP address/port to be used has been occupied. The error log is shown in the figure

1. Error log indicating that the port is occupied:

    ![Port being used](figures/common_issues/port_being_used.png)

2. Error log indicating that the IP address is unavailable (1):

    ![IP address unavailable 1](figures/common_issues/ip_unaccessible.png)

3. Error log indicating that the IP address is unavailable (2):

    ![IP address unavailable 2](figures/common_issues/ip_unaccessible2.png)

#### A: Check the availability of the IP address and port step by step

1. Check whether the IP address meets the expectation.
2. Check whether the port is occupied: `netstat -tuln | grep <port-number>`
3. Adjust the environment variable `SHMEM_UID_SESSION_ID` and the IP address and port number used by the actual executable file.

### Multiple initializations on the same port fail in default mode

#### Q: In default mode (`ACLSHMEMX_INIT_WITH_DEFAULT`), multiple initializations on the same port (for example, creating multiple instances in the same process, or repeatedly calling the initialization API without changing the port) report an error indicating that the port has been occupied

Error log features:

- `address in use for bind listen on ...` or `ACC_LINK_ADDRESS_IN_USE`
- `startup acc tcp server on port: ... already in use.`
- `bind failed` / `bind socket fail`

#### A: In default mode, each initialization binds an independent port. If the port has been occupied by the previous instance (not finalized), re-initialization fails due to the port conflict. Solutions

1. **Multi-instance scenario**: Set `SHMEM_INSTANCE_PORT_RANGE=start:end` and set the port in `ip_port` to `0` (for example, `tcp://127.0.0.1:0`). The framework automatically allocates `start_port + instance_id` as the actual port based on `instance_id`, ensuring that each instance uses a different port.
2. **Repeated initialization of a single instance**: Ensure that each initialization uses a different available port, or ensure that the previous initialization has completed `finalize` to release the port before the next initialization.

### Initialization fails when the IP address/port is not configured through environment variables and available network ports are automatically searched

#### Q: When neither `SHMEM_UID_SESSION_ID` nor `SHMEM_UID_SOCK_IFNAME` is configured, available network ports are automatically searched (both IPv4 and IPv6 are supported, excluding virtual interfaces such as lo/docker/veth/br-/virbr/tun/tap). The error log when the query fails is as follows

![session_id_sock_ifnam_not_set](figures/common_issues/session_id_sock_ifnam_not_set.png)

#### A: Manually configure available `SHMEM_UID_SESSION_ID` or `SHMEM_UID_SOCK_IFNAME`

Configuration examples:

- SHMEM_UID_SESSION_ID:

    `SHMEM_UID_SESSION_ID=127.0.0.1:1234`

    `SHMEM_UID_SESSION_ID=localhost:8888`
- SHMEM_UID_SOCK_IFNAME:

    `SHMEM_UID_SOCK_IFNAME=[6666:6666:6666:6666:6666:6666:6666:6666]:886`

    `SHMEM_UID_SOCK_IFNAME=enpxxxx:inet4` uses IPv4

    `SHMEM_UID_SOCK_IFNAME=enpxxxx:inet6` uses IPv6

    `SHMEM_UID_SOCK_IFNAME=eth0` automatically detects the available protocol (IPv4 preferred)

Note: If both are configured, only `SHMEM_UID_SESSION_ID` is read.

## RDMA

### Enabling the port bridge for communication on the same port

#### Q: Multiple NPUs on a single server share the same physical port of the 1825 NIC, and RDMA communication fails

#### A: In the multi-NPU scenario on a single server with the 1825 NIC, if multiple NPUs share the same physical port, the RDMA traffic between two NPUs is sent from that port and returns from the same port through the switch. The switch drops such **same-source same-destination packets** by default, causing communication failure. You need to enable the **port bridge** function on the corresponding switch interface

> For details: [Configuring the port bridge function](https://support.huawei.com/hedex/hdx.do?docid=EDOC1100558302&id=ZH-CN_TASK_0000001176744393)

**Procedure:**

1. Identify the switch ports connected to the NPUs. First, understand the physical cabling and clarify the mapping between NIC ports and NPU cards (that is, which NPUs share the same NIC port).

   **Common layout reference (8-card model):**

   | NPU card | NIC device |
   |--------|----------|
   | 0, 1   | hrn5_1   |
   | 2, 3   | hrn5_0   |
   | 4, 5   | hrn5_3   |
   | 6, 7   | hrn5_2   |

   For example, if NPUs 6 and 7 need to communicate with each other, they share the `hrn5_2` port. You need to enable the port bridge on the corresponding `hrn5_2` port of the switch.

   - Query network devices (the `net_dev` column) using `ibv_devinfo` or `hiroce5 gids`:

     ```bash
     ibv_devinfo
     # or
     hiroce5 gids
     ```

     ![net_dev_query](figures/common_issues/net_dev_query.png)

   - Query the MAC address of the corresponding interface using `ifconfig <net_dev>` or `ip link show <net_dev>`:

     ```bash
     ifconfig <net_dev>
     # or
     ip link show <net_dev>
     ```

     ![mac_address_query](figures/common_issues/mac_address_query.png)

   - Query the corresponding switch port number based on the MAC address:

     ```bash
     display mac-address | include <mac-address>
     ```

     ![port_number_query](figures/common_issues/port_number_query.png)

   > Note: In the preceding commands, `<net_dev>` must be replaced with the actual network device name queried in the previous step (such as `enp3s0`), and `<mac-address>` must be replaced with the actual MAC address queried in the previous step (in the format of `aabb-ccdd-eeff`).
   >
   > Note: To query the switch ports corresponding to NPUs 6 and 7 (sharing `hrn5_2`, port bridge required) or NPUs 5 and 6 (across `hrn5_3` and `hrn5_2`, port bridge not required), perform RDMA communication between the two NPU groups first (for example, run `rdma_demo`) so that the switch learns the corresponding MAC table entries. Otherwise, `display mac-address` may not return the corresponding records.

2. Log in to the switch and enter the system view: `system-view`
3. Enter the corresponding interface (100GE1/0/1 is used as an example; replace it with the actual one):

   ```bash
   interface 100GE1/0/1
   ```

4. Enable the port bridge:

   ```bash
   port bridge enable
   ```

5. Commit: `commit`
6. Verify: `display current-configuration | include port bridge`. The configuration succeeds if the output contains `port bridge enable`.
7. If multiple interfaces need to communicate on the same port, repeat steps 3 to 5 for each interface.

After the configuration is complete, run `rdma_demo` on the NPU cards using the same NIC port to verify whether the communication is normal.

### Communication packet loss

#### Q: After RDMA (RoCEv2) is enabled, packet loss occurs on the network

#### A: Check whether the TC and SL configurations on the switch and the device side are correct. Inconsistent configurations cause packet loss. For details about how to set the environment variables [HCCL_RDMA_TC](https://www.hiascend.com/document/detail/zh/canncommercial/900/maintenref/envvar/envref_07_0089.html) and [HCCL_RDMA_SL](https://www.hiascend.com/document/detail/zh/canncommercial/900/maintenref/envvar/envref_07_0090.html), see [Environment Variables](../user_guide/environment_variables.md)

### RDMA port management rules

On Atlas A2/A3, the IN_DIE RDMA transport supports one queue pair (QP) per peer. Configure the RDMA QP count as `1`.

The RDMA listener connects devices. Concurrent jobs also need separate host bootstrap ports, for example `tcp://127.0.0.1:8839` and `tcp://127.0.0.1:8849`.

| Platform and transport | Listener port selection and troubleshooting |
| --- | --- |
| Atlas A2/A3, HCOMM 9.3 or later | Use an HCOMM build that supports AIV Device RoCE and `HcommEndpointGetListenPort`. When `HCCL_NPU_SOCKET_PORT_RANGE` is unset or set to `auto`, the device allocates the port. If you specify a range, check for available ports on the same device IP. Search the SHMEM log for `actual rdma listen port` to find the selected port. |
| Atlas A2/A3, legacy HCCP | SHMEM starts at port 10002 by default and tries successive ports if listening fails. Search the log for `start to listen on port` to find the selected port. |
| Ascend 950PR/950DT, RDMA V2 | The system allocates listener ports automatically for concurrent processes or SHMEM instances. |

If host bootstrap fails to bind, check the initialization address and port availability. If device listening succeeds but RDMA connection setup fails, check RDMA NIC connectivity, the GID index, and the switch PFC/ECN settings.

### Connection setup failure check

#### Q: RDMA connection setup reports the error `HcommChannelCreate failed: 19` (HCCL_E_NETWORK)

#### A: This error is usually a timeout during the RDMA QP state transition (INIT→RTR) and is unrelated to port allocation. Check the following items in sequence

1. Check that the GID index is consistent on both ends: the `gid_idx` field in the log.
2. Check that the IP layer between RDMA NICs is reachable: `ping <peer RDMA IP>`.
3. Check the lossless network configurations of the switch, such as PFC/ECN.

### Inter-device synchronization hangs on the Device side

#### Q: When the RDMA inter-device synchronization APIs `aclshmemx_roce_sync_all, aclshmemx_roce_barrier_all, aclshmemx_roce_barrier, aclshmemx_roce_team_sync` are called in operator code, some PEs hang during execution

#### A: Ensure that the operator calling the preceding APIs runs only on AIVs

### Synchronization timeout report SHMEM_SYNC_TIMEOUT

#### Q: How do I interpret and handle `SHMEM_SYNC_TIMEOUT`?

#### A: Configure the threshold before initialization; checks are disabled by default

Set `attr.timeout_config.sync_timeout_us`, for example to `5000000` for 5 seconds,
on each PE and check the initialization result. The field is `uint32_t`; positive
values must fit in `[1, ACLSHMEM_SYNC_TIMEOUT_MAX_US]` (`UINT32_MAX` microseconds,
approximately 71 minutes 35 seconds). Zero is unspecified: it disables checks for
the first instance and inherits the frozen process value for subsequent instances.
A conflicting explicit threshold while an instance is alive returns
`ACLSHMEM_NOT_SUPPORTED`. Failed initialization does not publish a new value;
finalizing the last instance restores the disabled default. Rebuild the library
and device kernels together.

Software synchronization signal polling and local barriers support these checks,
including RoCE team-sync signal/CQ waits and the public interfaces' RoCE fallback.
Standalone quiet and ordinary point-to-point waits retain their existing behavior.
Software checks cannot interrupt blocked memory access, hardware event waits,
blocked RDMA submission or hardware `SyncAll` barriers.

Each core starts timing on entry to the internal synchronization operation; its
signal waits and internal software barriers share that start. The public entry's
software local barrier and the barrier after a RoCE fallback use separate timers.
RoCE team-sync starts timing on the core executing that operation. `elapsed_us`
therefore measures the reporting operation, not the total public API duration.
The threshold is not a shared budget for all operations or a strict upper bound
on exit or Host notification latency. Failed polls are checked in batches; the
internal interval is not printed.

| Fields | Meaning |
| --- | --- |
| instance, team, pe | Instance, team handle and reporting world PE within the instance; instance is 0 without multi-instance support. |
| core_type, core | 1=AIV, 2=AIC, 0=unknown; core is logical `GetBlockIdx()`, not a physical core ID. |
| generation, round, slot, peer | Team generation, internal round starting at 0, signal slot and remote world PE. |
| expected, observed | Expected/observed signal, or completion target/progress for a RoCE CQ wait. |
| elapsed_us, timeout_us | Reporting operation's elapsed time and configured threshold, in microseconds. |
| algorithm | Internal diagnostic identifier, including 0 for a standalone software local barrier and 5 for RoCE team-sync. |
| wait_core, local_round | Logical AIV and local round awaited by a software barrier; peer is then the local PE. |
| qp, qp_peer | RoCE QP index and associated world PE; this PE may differ from the incoming signal peer. |
| submitted, completed, cq_target | RoCE submission position, completion progress and current completion target; these are queue positions, not bytes. |

Logs print numeric phases rather than enum names:

| Value | Enum | Location |
| --- | --- | --- |
| 0 | LOCAL_ENTER | Entry local barrier. |
| 1 | LOCAL_PUBLISH | Local barrier after publishing the synchronization generation; this does not send a remote signal. |
| 2 | LOCAL_EXIT | Exit or internal-round local barrier. |
| 3 | SEND | Synchronization signal submission; this marker does not guarantee interruption of blocked hardware submission. |
| 4 | WAIT | Waiting for a peer's synchronization signal. |
| 5 | CQ_WAIT | RoCE completion queue wait; expected/observed are target/progress. |

First identify the instance, team, PE and logical core, then use algorithm/phase
to locate the operation. Use peer for remote signal waits and wait_core/local_round
for software local barriers. Check expected/observed against elapsed_us/timeout_us;
generation and round describe different synchronization levels. Unknown or
inapplicable fields are -1.

The following is an illustrative format example, not a fault-test record. It uses
an explicitly configured 60-second threshold:

```text
SHMEM_SYNC_TIMEOUT instance=0 team=0 pe=0 core_type=1 core=1 algorithm=3 phase=4 generation=1 round=0 slot=0 peer=1 wait_core=-1 local_round=-1 expected=1 observed=0 elapsed_us=60000508 timeout_us=60000000
```

PE0/AIV1 waited for PE1's signal 1 but observed 0. After printing, the device
executes `trap()` instead of returning success. Check stream/device synchronization
errors and terminate or recreate the communication context; do not reuse failed
state. Device log delivery, error codes and notification latency depend on the
runtime. Check participant arrival, team, generation and call order. Software
missing-core tests do not establish hardware barrier timeout coverage.

Disabled checks still require configuration reads and template dispatch at operation
entry; outer software barriers and the collective can do this separately. The
disabled signal loop adds no failure counter or timeout clock check. Enabled checks
also initialize contexts, update diagnostics and count failures, reading the clock
every 1024 unsuccessful polls. Functional UTs do not establish performance overhead;
no performance comparison for this revision is available. See the
[device API reference](../../sphinx/device_api.rst) for cost and validation boundaries.

## UDMA

### UDMA initialization takes too long or even times out during link setup

#### Q: When the number of QPs or NPUs is large, initialization takes much longer than expected and even fails. The log contains `Hcomm UDMA channel connect timeout` or `Wait hcomm UDMA channel ready timeout`

#### A: Check whether TLS is enabled on each participating NPU, and disable TLS with reference to [Configuring TLS Enable Status of an NPU Device](https://gitcode.com/cann/driver/blob/master/docs/en/Ascend_950_HCCN_Tool/Ascend_950_HCCN_Tool/configuring-tls-enable-status-of-an-npu-device.md) if the security requirements allow

UDMA initialization establishes a communication link for each QP of each peer PE. When TLS is enabled, link setup time increases significantly with the number of QPs and NPUs. Once the waiting time limit is exceeded, a link setup timeout is reported and initialization fails. After TLS is disabled, communication between devices is no longer encrypted, so perform this operation only in a trusted network environment.

## Debugging

### Build issues

#### Q: The compilation fails after the "-O0 -g" compilation option is added for debugging: "bisheng: error: xxxxx will be ignored. [-Werror -Woption-ignored]"

#### A: The -Werror option in the CMakeLists.txt file in the SHMEM root directory causes the compiler to treat warnings as errors. Comment out the -Werror option to resolve this issue.

### Operator issues

#### Q: After the operator is compiled using the "-O0 -g" compilation option, the following error is reported during running: "min stack size is xxx, larger than current process default size 32768. Please modify aclInit json, and reboot process."

#### A: Configure a larger stack space in the JSON file passed to the `aclInit()` API.

[Configuration Reference](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/devaids/optool/atlasopdev_16_0145.html)
