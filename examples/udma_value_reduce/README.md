# 样例介绍

## 版本和平台支持说明

本样例仅支持 Ascend 950PR&950DT系列产品平台，依赖 CANN 9.1.0 及以上版本。

## 样例说明

本样例展示 UDMA 低阶接口中的立即数写、归约写和归约读操作：

- `aclshmemx_udma_put_value_nbi<T>`：将单个 `value` 内联在 WRITE WQE 中写入远端对称地址，调用方无需提供本地源缓冲区。
- `aclshmemx_udma_put_reduce_nbi<T, REDUCE_OP>`：将本地 `src` 向量按 `ADD` / `MAX` / `MIN` 归约写入远端对称地址。
- `aclshmemx_udma_get_reduce_nbi<T, REDUCE_OP>`：从远端对称地址读取 `src` 向量，按 `ADD` / `MAX` / `MIN` 与本地目的地址中的现有元素逐元素归约（`dst[i] = dst[i] OP src[i]`）。

每个 PE 向其他所有 PE 的对称内存写入 1 个 `uint64_t` 立即数，以及 16 个 `int32_t` 元素的 put_reduce ADD、MAX、MIN 归约结果；同时依次读取其他所有 PE 的 `src` 槽，将 16 个 `int32_t` 元素按 get_reduce ADD、MAX、MIN 归约到本地目的槽。MAX/MIN 的初始值按元素分别取源值减一、等于源值、源值加一，使单次比较的源端胜出、两值相等和目的端胜出三种分支都被覆盖；多 PE 时 Host 按实际读取顺序计算最终归约结果。kernel 完成后由 Host 逐元素校验结果。

## 使用方式

1. 在 shmem/ 目录编译：

    ```bash
    bash scripts/build.sh -examples -soc_type Ascend950
    ```

2. 在 shmem/ 目录运行：

    ```bash
    bash examples/udma_value_reduce/run.sh
    bash examples/udma_value_reduce/run.sh -pes 4 -fnpu 4 # 4 个 PE，从 NPU 4 开始
    # 多机场景：两台机器分别执行，使用相同的 -pes 和节点 0 可达的 -ipport（示例 IP 替换为实际 PE0 地址）
    bash examples/udma_value_reduce/run.sh -pes 8 -gnpus 4 -fpe 0 -fnpu 0 -ipport tcp://192.168.1.10:8899 # 节点 0
    bash examples/udma_value_reduce/run.sh -pes 8 -gnpus 4 -fpe 4 -fnpu 0 -ipport tcp://192.168.1.10:8899 # 节点 1
    ```

3. `run.sh` 命令行参数说明：

    ```bash
    bash examples/udma_value_reduce/run.sh [-pes N] [-gnpus N] [-fpe ID] [-fnpu ID] [-ipport ADDR]
    ```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `-pes <N>` | `2` | 全局 PE 数量，范围 2..16384 |
| `-gnpus <N>` | 与 `-pes` 相同 | 本机启动的 PE/NPU 数量，满足 `-fpe + -gnpus <= -pes` |
| `-fpe <ID>` | `0` | 本机使用的第一个全局 PE 号 |
| `-fnpu <ID>` | `0` | 本机使用的第一张 NPU 卡号 |
| `-ipport <ADDR>` | `tcp://127.0.0.1:8899` | SHMEM 初始化地址，格式为 `tcp://<IP>:<端口号>` 或 `<IP>:<端口号>`，端口范围 1025..65535 |

成功时每个 PE 输出 `check transport result success, pe=<id>` 和 `[SUCCESS] demo run success in pe <id>`。

缺少选项值、使用未知选项或参数非法时会输出错误并返回非零。

默认每个 PE 进程超时时间为 180 秒，可通过环境变量 `DEMO_TIMEOUT` 调整。

## 接口与约束

接口声明与支持类型见 [`include/device/gm2gm/engine/shmem_device_udma.h`](../../include/device/gm2gm/engine/shmem_device_udma.h)：

- `aclshmemx_udma_put_value_nbi<T>` 支持 `int8_t`、`uint8_t`、`int16_t`、`uint16_t`、`half`、`bfloat16_t`、`int32_t`、`uint32_t`、`float`、`int64_t`、`uint64_t`、`double`，且 `sizeof(T) <= 8` 字节。
- `aclshmemx_udma_put_reduce_nbi<T, REDUCE_OP>` 与 `aclshmemx_udma_get_reduce_nbi<T, REDUCE_OP>` 支持 `int8_t`、`int16_t`、`int32_t`、`uint32_t`、`half`、`float`、`bfloat16_t`，单次请求不超过 256 MB；`REDUCE_OP` 支持 ADD、MAX、MIN。`get_reduce` 的 `dst` 是归约的累加端，调用前必须写入有效初值，`src` 必须位于 SHMEM 对称内存。
- 三个接口均为非阻塞；读取目的端或复用源缓冲区前需调用 `aclshmemx_udma_quiet(pe)`。`pe` 必须是已建立 UDMA 连接的非自身远端 PE；UDMA 不支持同一 PE 上的 RMA/AMO 并发。
- 正常运行路径依赖调用方满足前置条件，release 构建不校验非法输入；debug 构建会对自发送终止 kernel。
