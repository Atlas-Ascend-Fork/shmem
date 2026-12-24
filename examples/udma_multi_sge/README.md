# 多 SGE RMA 样例

## 版本和平台支持

仅支持 Ascend 950PR&950DT系列产品，依赖 CANN 9.1.0 及以上版本。

## 样例说明

本样例演示 UDMA 低阶 RMA 接口的多 SGE（Scatter-Gather Entry）重载：

- `aclshmemx_udma_put_nbi`：本地多个离散段按 SGE 数组顺序拼接，写入远端连续地址。
- `aclshmemx_udma_get_nbi`：远端连续地址按 SGE 数组顺序拆分，写入本地多个离散段。
- `aclshmemx_udma_put_signal_nbi`：与 put 相同的 gather 写入，并在同一个 WQE 内更新远端信号字。

每个 PE 拥有 3 个非连续本地段（长度 `{32, 16, 24}` B，stride 64 B），向其他所有 PE 执行 put / get / put_signal。Host 逐字节校验数据、段间 guard 字节和信号值。

样例使用默认 `PIPE_MTE3` 提交路径，UB scratch 取 256 B。

## 使用方式

1. 在 shmem/ 目录编译：

    ```bash
    bash scripts/build.sh -clean -examples -soc_type Ascend950
    ```

2. 在 shmem/ 目录运行：

    ```bash
    bash examples/udma_multi_sge/run.sh # 默认 2 个 PE
    bash examples/udma_multi_sge/run.sh -pes 4 # 指定 4 个 PE
    # 多机场景：两台机器分别执行，使用相同的 -pes 和节点 0 可达的 -ipport（示例 IP 替换为实际 PE0 地址）
    bash examples/udma_multi_sge/run.sh -pes 8 -gnpus 4 -fpe 0 -fnpu 0 -ipport tcp://192.168.1.10:8899 # 节点 0
    bash examples/udma_multi_sge/run.sh -pes 8 -gnpus 4 -fpe 4 -fnpu 0 -ipport tcp://192.168.1.10:8899 # 节点 1
    ```

3. `run.sh` 命令行参数说明：

    ```bash
    bash examples/udma_multi_sge/run.sh [-pes N] [-gnpus N] [-fpe ID] [-fnpu ID] [-ipport ADDR]
    ```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `-pes <N>` | `2` | 全局 PE 数量，范围 2..16384 |
| `-gnpus <N>` | 与 `-pes` 相同 | 本机启动的 PE/NPU 数量，需满足 `-fpe + -gnpus <= -pes` |
| `-fpe <ID>` | `0` | 本机使用的第一个全局 PE 号 |
| `-fnpu <ID>` | `0` | 本机使用的第一张 NPU 卡号 |
| `-ipport <ADDR>` | `tcp://127.0.0.1:8899` | SHMEM 初始化地址，格式为 `tcp://<IP>:<端口号>` 或 `<IP>:<端口号>`，端口范围 1025..65535 |

成功时每个 PE 输出 `[INFO] check transport result success, pe=<id>` 和 `[INFO] [SUCCESS] demo run success in pe <id>`。

缺少选项值、使用未知选项或参数非法时会输出错误并返回非零。

默认每个 PE 进程超时时间为 180 秒，可通过环境变量 `DEMO_TIMEOUT` 调整。

## 接口与约束

接口声明与调用约束见 [`include/device/gm2gm/engine/shmem_device_udma.h`](../../include/device/gm2gm/engine/shmem_device_udma.h)：

- SGE 条目数：put 为 1..13、get 为 1..6、put_signal 为 1..11；每个条目 `len` 必须大于 0，总长度不超过 256 MB。
- `PIPE_MTE3` 需要 32 B 对齐且至少 256 B 的 UB scratch；`PIPE_S` 忽略该参数。
- `pe` 必须是已建立 UDMA 连接的非自身远端 PE；复用源/目的缓冲区前需调用 `aclshmemx_udma_quiet(pe)`。
- 正常运行路径依赖调用方满足前置条件，release 构建不校验非法输入，仅在启用设备调试检查时诊断。
