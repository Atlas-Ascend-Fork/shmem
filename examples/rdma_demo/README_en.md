# Sample Introduction

## Environment Requirements

- Before running this example, ensure that the RDMA environment is available (the RDMA NIC and driver have been correctly installed and configured).

### Ascend 950PR products CANN Version Requirement

RDMA examples on the Ascend 950PR products platform require the **CANN 9.1.0** package. Other versions are not currently supported by these examples. Download the corresponding package from the [CANN 9.1.0 resources](https://www.hiascend.com/developer/download/community/result?module=cann&cann=9.1.0).

### Checking the RDMA Environment

#### Atlas A2 products/Atlas A3 products Platforms

```bash
for i in {0..7}; do hccn_tool -i $i -ip -g; done
for i in {0..7}; do hccn_tool -i $i -net_health -g; done
```

Note: Change 7 based on the actual number of devices to be checked.

If the following command output is displayed, the environment is available:
![rdma_env](../../docs/figures/examples/rdma_demo/rdma_env.png)

#### Ascend 950PR products Platform

Use the `ibv_devinfo` command to check the RDMA device information.

XSCALE NIC:

```bash
ibv_devinfo | grep xscale
```

![nda_check](../../docs/figures/examples/rdma_demo/nda_check.png)

HNS 1825 NIC:

```bash
ibv_devinfo | grep hrn
```

![hns1825_check](../../docs/figures/examples/rdma_demo/hns1825_check.png)

> Note: When the HNS 1825 NIC communicates over the same port, if port bridge is not enabled on the switch, RDMA may fail to send and receive data. For the port bridge configuration, see [FAQs - Port Bridge Configuration](../../docs/en/troubleshooting/common_issues.md).

### IBV_EXTEND_DRIVERS Environment Variable

Before running on the Ascend 950PR products platform, set the `IBV_EXTEND_DRIVERS` environment variable to the plugin library of the corresponding NIC:

- **XSCALE NIC**:

  ```bash
  export IBV_EXTEND_DRIVERS=<path_to_libxscale_nda.so>
  ```

- **HNS 1825 NIC**:

  ```bash
  export IBV_EXTEND_DRIVERS=<path_to_libhrn5-rdmav34.so>
  ```

  > Note: `libxscale_nda.so` and `libhrn5-rdmav34.so` are user-mode RDMA Verbs provider libraries of the corresponding NICs. **They are provided by the NIC driver installation packages, not by the SHMEM project build.** `libxscale_nda.so` is installed with the XSCALE NIC driver, and `libhrn5-rdmav34.so` is installed with the HNS 1825 NIC driver. After the NIC driver is installed, run `find / -name "libhrn5-rdmav34.so"` or `find / -name "libxscale_nda.so"` to locate the library path, and set the path as the value of `IBV_EXTEND_DRIVERS`. `IBV_EXTEND_DRIVERS` is a libibverbs environment variable used to load Verbs provider plugin libraries outside the default search path.

## Instructions

### Build

Run the following commands in the `shmem/` directory to build the example (for the complete RDMA backend parameter description, see [Compilation and Build - RDMA Parameters](../../docs/en/installation/build.md#rdma-parameters)):

- Atlas A2 products/Atlas A3 products platforms:

```bash
bash scripts/build.sh -enable_rdma -examples
```

- Ascend 950PR products platform (XSCALE NIC):

```bash
bash scripts/build.sh -soc_type Ascend950 -enable_rdma -rdma_backend XSCALE -examples
```

- Ascend 950PR products platform (HNS 1825 NIC):

```bash
bash scripts/build.sh -soc_type Ascend950 -enable_rdma -rdma_backend HNS_1825 -examples
```

### Run

#### Method 1: Run `bash run.sh` in the `examples/rdma_demo` directory

- Run the example using the `run.sh` script.

    `run.sh` accepts PE and device placement options. The defaults are `-pes 2` and `-gnpus 2`. If `-gnpus` is omitted, it defaults to the value of `-pes`.

    Run directly on two local devices (msprof is disabled by default):

    ```bash
    bash run.sh
    ```

    In this four-device example, servers A and B each use local NPUs 0 and 1. Each PE contributes 1024 `int32_t` elements (4096 bytes) and receives 16384 bytes per AllGather. Assuming server A's IP is `192.168.1.10`, run on server A:

    ```bash
    bash run.sh -pes 4 -fpe 0 -gnpus 2 -fnpu 0 -ipport tcp://192.168.1.10:8899 -data_size 1024
    ```

    Run on server B:

    ```bash
    bash run.sh -pes 4 -fpe 2 -gnpus 2 -fnpu 0 -ipport tcp://192.168.1.10:8899 -data_size 1024
    ```

#### msprof Profiling

Pass `-tool msprof` to profile each PE. The default is `-tool none`, which runs without profiling. Results are written by run timestamp and PE to `examples/rdma_demo/output/<timestamp>/pe_<PE_ID>`. `-n N` sets the number of AllGather kernel launches and defaults to 1:

```bash
bash run.sh -tool msprof -n 100
```

For multi-server profiling, all servers must use the same `-pes`, `-ipport`, `-n`, and `-data_size` values. Set `-ipport` to the address of the server running PE 0.

Use Python 3 to extract the operation count, total time, and average time for all PEs in a capture:

```bash
python3 ../utils/extract_totaltime.py \
    output/<timestamp>
```

The result is saved as `totaltime.csv` in the capture directory, and the script prints the full output path when it finishes. Use `-o FILE` to choose another path. The output columns are `PE`, `Op Name`, `N` (call count), `Total Time`, and `Avg Time`; time units follow the msprof CSV. The script uses only the Python standard library, so no third-party packages need to be installed.

Per-PE rows also include `Min Time` and `Max Time` for individual kernel launches. An `ALL` row per operation reports `Mean PE Avg Time` (mean of PE averages), `Max PE Avg Time` (maximum PE average), and `Slowest PE`.

| Option | Default | Description |
| --- | --- | --- |
| `-pes` | `2` | Global PE count, at least 2 |
| `-fpe` | `0` | First PE started on this server |
| `-gnpus` | Same as `-pes` | Number of local PE/NPU processes |
| `-fnpu` | `0` | First logical NPU ID used on this server |
| `-ipport` | Random local port | SHMEM bootstrap address; for multi-server runs, points to the server running PE 0 |
| `-tool` | `none` | See the msprof Profiling section |
| `-n` | `1` | Number of AllGather kernel launches; must be a positive integer |
| `-data_size` | `16` | Number of `int32_t` elements each PE contributes per AllGather. Use the same positive integer on every PE. |

    > Note: On the Ascend 950PR products platform, the `IBV_EXTEND_DRIVERS` environment variable must be set. See [Environment Variable Description](#ibv_extend_drivers-environment-variable).

#### Method 2: Run commands manually in the `shmem/` directory

- Commands for single-server dual-device execution:

    ```bash
    export PROJECT_ROOT=<shmem-root-directory>
    export IBV_EXTEND_DRIVERS=<path_to_plugin.so>  # Required only on the Ascend 950PR products platform. Set this based on the NIC type. See the environment variable description.
    export LD_LIBRARY_PATH=${PROJECT_ROOT}/build/lib:$LD_LIBRARY_PATH
    ./build/bin/rdma_demo 2 0 tcp://127.0.0.1:8765 2 0 0 & # PE 0
    ./build/bin/rdma_demo 2 1 tcp://127.0.0.1:8765 2 0 0 & # PE 1
    ```

    > Note: \<shmem-root-directory\> indicates the root directory of the SHMEM project.
- Commands for cross-server dual-device execution:

    Assume that the IP address of server A is `ip1` and that of server B is `ip2`.
    Run the following commands on server A:

    ```bash
    export PROJECT_ROOT=<shmem-root-directory>
    export IBV_EXTEND_DRIVERS=<path_to_plugin.so>  # Required only on the Ascend 950PR products platform. Set this based on the NIC type. See the environment variable description.
    export LD_LIBRARY_PATH=${PROJECT_ROOT}/build/lib:$LD_LIBRARY_PATH
    ./build/bin/rdma_demo 2 0 tcp://ip1:8765 1 0 0 # PE 0
    ```

    At the same time, run the following commands on server B:

    ```bash
    export PROJECT_ROOT=<shmem-root-directory>
    export IBV_EXTEND_DRIVERS=<path_to_plugin.so>  # Required only on the Ascend 950PR products platform. Set this based on the NIC type. See the environment variable description.
    export LD_LIBRARY_PATH=${PROJECT_ROOT}/build/lib:$LD_LIBRARY_PATH
    ./build/bin/rdma_demo 2 1 tcp://ip1:8765 1 1 0 # PE 1
    ```

    > Note: \<shmem-root-directory\> indicates the root directory of the SHMEM project, and \<path_to_plugin.so\> indicates the plugin library path set based on the NIC type.
    >
    > To run a cross-server test in a container, specify the `--net=host` mode when starting the container.

#### Command Line Parameters

```bash
./rdma_demo <n_pes> <pe_id> <ipport> <g_npus> <f_pe> <f_npu> [-n N] [-data_size INT32_COUNT]
```

- n_pes: number of global PEs.
- pe_id: PE ID of the current process.
- ipport: IP address and port number required for SHMEM initialization, in the format `tcp://<IP_address>:<port_number>`. To perform a cross-server test, set the IP address to the IP address of the host where PE0 is located.
- g_npus: number of NPUs started on the current server.
- f_pe: ID of the first PE used on the current server.
- f_npu: ID of the first NPU used to run this sample on the current server.

Each PE's AllGather buffer requires `n_pes × data_size × sizeof(int32_t)` bytes and must fit in the demo's 1 GiB symmetric heap on that PE.
