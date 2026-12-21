# 样例说明

## 概述

本样例通过 `aclshmemx_get_host_heap_access(&access)` 查询当前实例返回的 HOST_SIDE 地址可由哪一侧访问，再按当前支持的两种组合选择搬运方式。

| 访问标志（省略 `ACLSHMEM_MEM_ACCESS_` 前缀） | 样例使用方式 |
|---|---|
| `HOST` 和 `DEVICE` | Fabric VMM 路径使用 aclrtMemcpy 和设备侧标量 p/g |
| 仅 `DEVICE` | PCIe 路径仅支持同一共享池内的显式 AIV MTE，不支持 CPU 直接解引用、aclrtMemcpy 或标量 p/g |

初始化后即可进行本地查询，无需先分配内存。`NONE` 表示未启用 HOST_SIDE。访问标志不保证分配成功或目标 PE 可达。

## 支持的产品型号

- Atlas A3系列产品
- Ascend 950PR&950DT系列产品

当前 PCIe 路径支持 Ascend 950PR。SHMEM 初始化选中 PCIe Host 堆后，样例使用显式 AIV MTE 验证单机 D2H/H2D。选中 Fabric VMM 时（包括 Atlas A3），沿用下文的标量 put/get 流程。

PCIe 共享池按每个 PE 的请求大小加上内部预留后，以 1 GiB 为单位向上取整，再乘以本机池内的 PE 数。本样例每个 PE 请求 1 GiB，加上预留后对齐为 2 GiB。请确保 `/dev/shm` 的可用空间足以容纳整个池，例如本机 8 个 PE 需要 16 GiB。

## 样例实现

每个 PE 初始化 [ACL](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/API/appdevgapi/aclcppdevg_03_0022.html) 和 [SHMEM](../../README.md)，申请 `HOST_SIDE` 内存，并根据地址访问属性选择搬运路径。目标 PE 为 `peer = (mype + 1) % npes`。校验完成后，各 PE 释放资源并退出。

### PCIe HostRegister 路径（AIV MTE）

#### 测试用例实现

（1）`run_mte_transfer` 在本地 HBM 中划分两个 32 字节的缓冲区，将本 PE 的测试数据拷入发送区，并将接收区清零。

（2）调用 `aclshmem_barrier_all()` 等待所有 PE 就绪，随后依次启动两次 `transfer`，分别执行 D2H 和 H2D。每次启动后，先调用 `aclrtSynchronizeStream()` 等待本地核函数完成，再调用 `aclshmem_barrier_all()` 进行全组同步。

（3）将接收区数据拷回 CPU，与发送时的 32 字节测试数据逐字节比较。

#### Kernel 实现

（1）第一次启动时，`put = true`。调用 `aclshmemx_mte_put_nbi` 将本地 HBM 发送区的数据写入目标 PE 的 Host 堆（D2H）。

（2）第二次启动时，`put = false`。调用 `aclshmemx_mte_get_nbi` 从同一远端地址读回数据，写入本地 HBM 接收区（H2D）。

（3）两次启动均使用核内 UB 作为中转缓冲区，并在返回前调用 `aclshmemx_mte_quiet()` 等待本次搬运完成。

### Fabric VMM 路径（标量 put/get）

#### 测试用例实现

（1）`run_scalar_transfer` 将本地 Host 堆中的 `input` 初始化为 0，将本地 HBM 中的 `output` 初始化为自己的 PE 编号。

（2）调用 `aclshmem_barrier_all()` 等待所有 PE 就绪，随后通过 `run_demo_scalar` 启动一次 `kernel_test`。调用 `aclrtSynchronizeStream()` 等待本地核函数完成，再调用 `aclshmem_barrier_all()` 进行全组同步。

（3）将本地 `output` 拷回 CPU，校验其值是否等于目标 PE 编号。以两个 PE 为例，PE 0 向 PE 1 写入 1 并读回 1，PE 1 向 PE 0 写入 0 并读回 0。

#### Kernel 实现

（1）调用 `aclshmem_int32_p(input, peer, peer)` 将目标 PE 编号写入该 PE 的 `input`。

（2）调用 `aclshmem_int32_g(input, peer)` 从同一远端 `input` 读回数据，将结果写入本地 `output`。

（3）核函数共执行 10 轮写入和读取。每次写入和读取后均调用 `aclshmem_quiet()` 等待本 PE 的操作完成，全组同步由 Host 侧的 `aclshmem_barrier_all()` 完成。

## 编译执行

环境配置请参考[快速上手](../../docs/zh/quick_start.md)。完成环境配置后，执行如下命令可进行功能验证。

```bash
# Atlas A3系列产品平台：执行编译
bash scripts/build.sh -examples -cann

# Ascend 950PR&950DT系列产品平台：执行编译
bash scripts/build.sh -soc_type Ascend950 -examples -cann

cd examples/rma_d2h_demo
# 运行用例
bash run.sh
```

每个 PE 校验通过后会打印 `[SUCCESS] run success in pe <my_pe>`。行尾的 `(MTE)` 表示使用 PCIe 路径，`(scalar)` 表示使用 Fabric VMM 路径。

## 约束限制

### PCIe HostRegister

**本样例的所有 PE 必须在同一个共享池内。** 每个 PE 向下一个 PE 的 Host 槽位写入数据，再读回本地 HBM 校验。最后一个 PE 的目标是 PE 0。即使在同一物理机上，分属不同池的 PE 也不能执行这组环形搬运。

- **运行环境**：使用 Ascend 950PR、CANN Toolkit 9.1 及以上、Linux 5.11 及以上。使用默认实例和 SHMEM 自管堆。所有 PE 的堆大小须相同，且设备须支持 PCIe 链路和 AIV 映射。
- **本地分组**：组内 PE 编号须连续，且从 `/proc/sys/kernel/random/boot_id` 读取相同的 36 字符宿主启动 ID。该 ID 仅用于初步分组。读取失败或长度异常会禁用实例的 PCIe 后端。不同 ID 可能使同机容器或虚拟机分池。
- **容器部署**：组首 PE 以 `0600` 创建 POSIX 共享对象。容器用户须映射到同一宿主 UID，并能通过 `/dev/shm` 读写同一对象。挂载命名空间可以不同。Docker 容器可共享 IPC 命名空间，Kubernetes 同一 Pod 内可将同一个内存型 `emptyDir`（`medium: Memory`）挂载到各容器的 `/dev/shm`。
- **数据访问**：所有 PE 按相同顺序分配和释放，分配大小与对齐参数保持一致。返回的设备别名仅供显式 AIV MTE 使用。样例通过本地 HBM 初始化和回读数据，在交接或释放前完成 MTE 操作并同步发起搬运的流。

排查时先查看 INFO 日志 `PCIe HOST_SIDE group`。本样例所有 PE 均应显示 `first_pe=0` 且 `local_pes=npes`。该日志仅表示选型成功。首次分配时还会核对共享对象的设备号、inode 和大小。若建池失败，请检查共享挂载、权限和容量。

### Ascend 950PR&950DT系列产品运行环境要求

若初始化阶段出现 `aclrtMemSetAccess failed`，请检查驱动、固件、CANN Toolkit 和 ops 包是否为相互兼容的配套版本。

### 查询 Atlas A3系列产品超节点可用内存大小

运行[check_support.py](./check_support.py)脚本扫描可用的物理内存：

```bash
python3 check_support.py
```

![内存查询结果示例](image.png)

样例当前默认配置 1GB Host 内存大小，查询的总的可用内存需要大于 1GB。

### Atlas A3系列产品超节点 Server ID 配置要求

本样例在 Atlas A3系列产品超节点环境下运行时，需要确保各服务器的 Server ID 配置正确。特别是在更换故障硬件后，可能出现 Server ID 未正确配置的情况，会导致样例运行失败。

#### 查询 Server ID 方法

使用 npu-smi 工具查询当前服务器的 Server ID 配置：

```bash
npu-smi info -t spod-info -i 0 -c 0
```

输出示例：

```bash
SDID : 16777216
Super Pod Size : 384
Super Pod ID : 0
Server Index : 4
```

其中 `Server Index` 即为当前服务器的 Server ID，需要确保一个计算节点内所有NPU保持一致。

#### 配置 Server ID 方法

如果发现 Server ID 配置不正确，可以通过以下方式修改：

1. **通过 Redfish 接口修改**
   - 参考文档：[Redfish 接口修改文档](https://support.huawei.com/enterprise/zh/doc/EDOC1100401665/1f8efb4e?idPath=23710424|251366513|22892968|252309113|261207247)
