# 样例介绍

## 环境要求

- 运行本示例需要机器具备RDMA环境（RDMA网卡及驱动已正确安装配置）。

### Ascend 950PR系列产品 CANN 版本要求

Ascend 950PR系列产品平台上的 RDMA 样例要求安装 **CANN 9.1.0** 的cann包，其他版本不在当前样例的支持范围内。请从 [CANN 9.1.0 资源](https://www.hiascend.com/developer/download/community/result?module=cann&cann=9.1.0)下载对应安装包。

### 检查RDMA环境

#### Atlas A2系列产品/Atlas A3系列产品平台

```bash
for i in {0..7}; do hccn_tool -i $i -ip -g; done
for i in {0..7}; do hccn_tool -i $i -net_health -g; done
```

注意：7需要根据实际要查看的卡数修改。

可用环境命令输出如下：
![rdma_env](../../docs/figures/examples/rdma_demo/rdma_env.png)

#### Ascend 950PR系列产品平台

使用`ibv_devinfo`命令检查RDMA设备信息。

云脉网卡：

```bash
ibv_devinfo | grep xscale
```

![nda_check](../../docs/figures/examples/rdma_demo/nda_check.png)

1825网卡：

```bash
ibv_devinfo | grep hrn
```

![hns1825_check](../../docs/figures/examples/rdma_demo/hns1825_check.png)

> 注：1825 网卡同端口通信时，若未开启交换机端口桥，RDMA 可能无法正常收发数据。端口桥配置详见[常见问题 - 端口桥配置](../../docs/zh/troubleshooting/common_issues.md#同端口通信需开启端口桥)。

### IBV_EXTEND_DRIVERS 环境变量

Ascend 950PR系列产品平台运行前需设置 `IBV_EXTEND_DRIVERS` 环境变量，指向对应网卡的插件库：

- **云脉网卡（XSCALE）**：

  ```bash
  export IBV_EXTEND_DRIVERS=<path_to_libxscale_nda.so>
  ```

- **1825 网卡（HNS_1825）**：

  ```bash
  export IBV_EXTEND_DRIVERS=<path_to_libhrn5-rdmav34.so>
  ```

  > 注：`libxscale_nda.so` 和 `libhrn5-rdmav34.so` 均为对应网卡的用户态 RDMA Verbs 提供者（provider）库，**由各自的网卡驱动安装包提供，并非 SHMEM 项目编译产物**。`libxscale_nda.so` 随云脉网卡驱动安装，`libhrn5-rdmav34.so` 随 1825 网卡驱动安装。安装网卡驱动后，可通过 `find / -name "libhrn5-rdmav34.so"` 或 `find / -name "libxscale_nda.so"` 查找库的实际路径，将该路径设置为 `IBV_EXTEND_DRIVERS` 的值。`IBV_EXTEND_DRIVERS` 是 libibverbs 的环境变量，用于加载不在默认搜索路径下的 Verbs provider 插件库。

## 使用方式

### 编译

在shmem/目录执行以下命令进行编译（RDMA 后端完整参数说明见 [编译与构建 - RDMA 参数使用说明](../../docs/zh/installation/build.md#rdma参数使用说明)）：

- Atlas A2系列产品/Atlas A3系列产品平台:

```bash
bash scripts/build.sh -enable_rdma -examples
```

- Ascend 950PR系列产品平台（云脉网卡 XSCALE）:

```bash
bash scripts/build.sh -soc_type Ascend950 -enable_rdma -rdma_backend XSCALE -examples
```

- Ascend 950PR系列产品平台（1825 网卡 HNS_1825）:

```bash
bash scripts/build.sh -soc_type Ascend950 -enable_rdma -rdma_backend HNS_1825 -examples
```

### 运行

#### 方式一：在`examples/rdma_demo`目录下执行`bash run.sh`

- 使用`run.sh`脚本执行

    `run.sh`可指定 PE 和设备分布。默认 `-pes 2`、`-gnpus 2`；如果不指定 `-gnpus`，其值与 `-pes` 相同。

    单机双卡直接运行（默认不启用 msprof）：

    ```bash
    bash run.sh
    ```

    跨机四卡示例：机器 A、B 各使用本机 NPU 0、1。每个 PE 提供 1024 个 `int32_t` 元素（4096 字节），完成一次 AllGather 后，每个 PE 收集到 16384 字节。假设机器 A 的 IP 为 `192.168.1.10`，在机器 A 执行：

    ```bash
    bash run.sh -pes 4 -fpe 0 -gnpus 2 -fnpu 0 -ipport tcp://192.168.1.10:8899 -data_size 1024
    ```

    在机器 B 执行：

    ```bash
    bash run.sh -pes 4 -fpe 2 -gnpus 2 -fnpu 0 -ipport tcp://192.168.1.10:8899 -data_size 1024
    ```

#### msprof 采集

使用 `-tool msprof` 为每个 PE 采集性能；默认 `-tool none`，直接运行且不采集。结果按运行时间和 PE 分别写入 `examples/rdma_demo/output/<时间戳>/pe_<PE号>`。`-n N` 指定 AllGather kernel 执行次数，默认 1：

```bash
bash run.sh -tool msprof -n 100
```

跨机采集时，各机器需使用相同的 `-pes`、`-ipport`、`-n` 和 `-data_size`，且 `-ipport` 指向 PE 0 所在机器。

使用 Python 3 提取本次采集所有 PE 的算子调用次数、总时间和平均时间：

```bash
python3 ../utils/extract_totaltime.py \
    output/<时间戳>
```

结果默认保存到采集目录下的 `totaltime.csv`，脚本结束时会打印生成文件的完整路径。可用 `-o FILE` 指定其他路径。输出列为 `PE`、`Op Name`、`N`（调用次数）、`Total Time` 和 `Avg Time`，时间单位沿用 msprof CSV。脚本只依赖 Python 标准库，无需安装第三方包。

每张卡的行还包含单次 kernel 的 `Min Time` 和 `Max Time`。每个算子增加一行 `PE=ALL` 汇总：`Mean PE Avg Time` 为各卡平均耗时的平均值，`Max PE Avg Time` 为各卡平均耗时的最大值，`Slowest PE` 为对应的慢卡编号。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-pes` | `2` | 全局 PE 数量，至少为 2 |
| `-fpe` | `0` | 当前机器启动的首个 PE |
| `-gnpus` | 与 `-pes` 相同 | 当前机器启动的 PE/NPU 进程数 |
| `-fnpu` | `0` | 当前机器使用的首个逻辑 NPU 编号 |
| `-ipport` | 随机本机端口 | SHMEM 初始化地址；跨机运行时指向 PE 0 所在机器 |
| `-tool` | `none` | 见 msprof 采集说明 |
| `-n` | `1` | AllGather kernel 执行次数，必须为正整数 |
| `-data_size` | `16` | 每个 PE 在一次 AllGather 中提供的 `int32_t` 元素数，必须为正整数，且所有 PE 的取值须相同 |

    > 注：Ascend 950PR系列产品平台需设置 `IBV_EXTEND_DRIVERS` 环境变量，参见[环境变量说明](#ibv_extend_drivers-环境变量)。

#### 方式二：在shmem/目录手动运行命令

- 单机2卡执行命令

    ```bash
    export PROJECT_ROOT=<shmem-root-directory>
    export IBV_EXTEND_DRIVERS=<path_to_plugin.so>  # 仅 Ascend 950PR系列产品平台需要根据网卡类型进行环境变量设置，详见环境变量说明
    export LD_LIBRARY_PATH=${PROJECT_ROOT}/build/lib:$LD_LIBRARY_PATH
    ./build/bin/rdma_demo 2 0 tcp://127.0.0.1:8765 2 0 0 & # PE 0
    ./build/bin/rdma_demo 2 1 tcp://127.0.0.1:8765 2 0 0 & # PE 1
    ```

    > 注：\<shmem-root-directory\>为SHMEM项目的根目录。
- 跨机2卡执行命令

    假设机器A的ip为ip1，机器B的ip为ip2。
    在机器A执行如下命令：

    ```bash
    export PROJECT_ROOT=<shmem-root-directory>
    export IBV_EXTEND_DRIVERS=<path_to_plugin.so>  # 仅 Ascend 950PR系列产品平台需要根据网卡类型进行环境变量设置，详见环境变量说明
    export LD_LIBRARY_PATH=${PROJECT_ROOT}/build/lib:$LD_LIBRARY_PATH
    ./build/bin/rdma_demo 2 0 tcp://ip1:8765 1 0 0 # PE 0
    ```

    同时，在机器B执行如下命令：

    ```bash
    export PROJECT_ROOT=<shmem-root-directory>
    export IBV_EXTEND_DRIVERS=<path_to_plugin.so>  # 仅 Ascend 950PR系列产品平台需要根据网卡类型进行环境变量设置，详见环境变量说明
    export LD_LIBRARY_PATH=${PROJECT_ROOT}/build/lib:$LD_LIBRARY_PATH
    ./build/bin/rdma_demo 2 1 tcp://ip1:8765 1 1 0 # PE 1
    ```

    > 注：\<shmem-root-directory\>为SHMEM项目的根目录，\<path_to_plugin.so\>为根据网卡类型设置的插件库路径。
    >
    > 如需在容器中运行跨机测试，启动容器时指定`--net=host`模式即可。

#### 命令行参数说明

```bash
./rdma_demo <n_pes> <pe_id> <ipport> <g_npus> <f_pe> <f_npu> [-n N] [-data_size INT32_COUNT]
```

- n_pes: 全局PE数量。
- pe_id: 当前进程的PE号。
- ipport: SHMEM初始化需要的IP及端口号，格式为`tcp://<IP>:<端口号>`。如果执行跨机测试，需要将IP设为PE0所在Host的IP。
- g_npus: 当前机器上启动的NPU卡的数量。
- f_pe: 当前机器上使用的第一个PE号。
- f_npu: 当前机器执行本样例使用的第一张NPU卡的卡号。

每个 PE 的 AllGather 缓冲区需要 `n_pes × data_size × sizeof(int32_t)` 字节，须能放入本示例每个 PE 的 1 GiB 对称堆中。
