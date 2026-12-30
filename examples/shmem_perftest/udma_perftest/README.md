# udma_perftest

## 示例概述

`udma_perftest` 是用于**测试 shmem UDMA 低阶接口性能**的参数化测试示例，平行于同目录下的 `mte_perftest`（针对 MTE 引擎）。该示例通过内置性能采集机制获取性能数据，覆盖 `aclshmemx_udma_put_nbi` / `aclshmemx_udma_get_nbi` / `aclshmemx_udma_put_signal_nbi` / `aclshmemx_udma_put_value_nbi` / `aclshmemx_udma_put_reduce_nbi` / `aclshmemx_udma_get_reduce_nbi` 六个低阶接口，并支持不同数据量、batch 提交和 QP 配置。**该脚本测试结果仅做参考，性能以实际场景为准**。

## 测试目的

针对以下 UDMA 数据传输操作的性能：

1. **单向 Put** (`put`)：仅 `SHMEM_CYCLE_PROF_PE` 指定的 PE 调用 `aclshmemx_udma_put_nbi`，将数据传输到对端 PE。
2. **环形 Put** (`bi_put`)：每个 PE 向下一 PE 调用 put，并接收前一 PE 的数据；2 PE 时表现为互相传输。
3. **单向 Get** (`get`)：仅 prof PE 调用 `aclshmemx_udma_get_nbi`，从对端 PE 拉取数据。
4. **环形 Get** (`bi_get`)：每个 PE 从下一 PE 调用 get 读取数据；2 PE 时表现为互相拉取。
5. **Put + Signal** (`put_signal`)：仅 prof PE 调用 `aclshmemx_udma_put_signal_nbi`，传输数据后写一个远端信号；测试结束做信号值校验。
6. **立即数写** (`put_value`)：仅 prof PE 调用 `aclshmemx_udma_put_value_nbi<T>`，向对端 PE 的单个标量地址内联写一个值。
7. **规约写** (`put_reduce`)：仅 prof PE 调用 `aclshmemx_udma_put_reduce_nbi<T, ACLSHMEMX_REDUCE_MAX>`，把本地 `elements` 个元素按 MAX 归约到对端 PE。
8. **规约读** (`get_reduce`)：仅 prof PE 调用 `aclshmemx_udma_get_reduce_nbi<T, ACLSHMEMX_REDUCE_MAX>`，从对端 PE 读取 `elements` 个元素并按 MAX 归约到本地目的地址。

## 与 `mte_perftest` (MTE 版) 的差异

| 维度 | `mte_perftest` (MTE) | `udma_perftest` (UDMA) |
|------|----------------------|----------------------|
| 引擎 | 默认 MTE | 显式 `ACLSHMEM_DATA_OP_UDMA` |
| 多核并发 | 同 peer 多核 (默认 32 核切分数据) | `block_dim=qp_count`，每个 block 独占一个 QP 和一份独立数据 |
| `-b/--block-size`、`--block-range` | 控制核数 | `-b` 同时控制 QP 数；`--block-range` 当前不参与 UDMA 测试 |
| UB 缓冲 | MTE 必需，影响传输 | 本 perftest 显式测试 UDMA 低阶接口，`--ub-size` 仅用于低阶接口 UB 入参和 CSV；高阶 UDMA RMA 默认 MTE staging 需要至少 128 B UB |
| 测试模式 | put / bi_put / get / bi_get | put / bi_put / get / bi_get / **put_signal / put_value / put_reduce / get_reduce** |
| SOC 限制 | 通用 | **仅 Ascend 950PR&950DT系列产品**：非 950 上 device kernel 内置 abort |
| CSV 文件名 | `<test>_<dtype>_<pe>.csv` | `udma_<metric>_<test>_<dtype>[_qpN]_<pe>.csv` |

## 编译说明

UDMA 仅在 Ascend 950PR&950DT系列产品上可用，需使用已提供 HCOMM 资源接口的 CANN 9.1.0 及以上版本。安装要求和 CANN 资源入口参见 [UDMA 样例版本和平台支持说明](../../udma_demo/README.md#版本和平台支持说明)。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash scripts/build.sh -examples -soc_type Ascend950
```

## 使用方法

### 基本用法

```bash
cd examples/shmem_perftest/udma_perftest/
./run.sh [选项]
```

### 跨机运行

每台机器各执行一次 `run.sh`：`-fpe` 指定本机首个全局 PE，`-ipport` 统一指向 PE0 所在机器。以 2 机 × 8 卡 = 16 PE 为例（node0 IP 为 192.168.1.10）：

```bash
# node0：全局 PE 0~7
bash run.sh -t bi_put -pes 16 -gnpus 8 -fpe 0 -fnpu 0 -ipport tcp://192.168.1.10:8899
# node1：全局 PE 8~15
bash run.sh -t bi_put -pes 16 -gnpus 8 -fpe 8 -fnpu 0 -ipport tcp://192.168.1.10:8899
```

> 跨机建议使用 `bi_put`/`bi_get`（环形模式，每个 PE 都有数据收发）。

若初始化耗时过长或建链超时，处理方法参见[常见问题 - UDMA 初始化耗时过长甚至建链超时](../../../docs/zh/troubleshooting/common_issues.md#udma-初始化耗时过长甚至建链超时)。

### 命令行参数

| 参数 | 缩写 | 描述 | 默认值 |
|------|------|------|--------|
| `--test-type <type>` | `-t <type>` | 测试类型 (put / bi_put / get / bi_get / put_signal / put_value / put_reduce / get_reduce / all) | `put` |
| `--datatype <type>` | `-d <type>` | 数据类型 (float / int8 / int16 / int32 / int64 / uint8 / uint16 / uint32 / uint64 / char / all)；`put_reduce`/`get_reduce` 仅支持 float / int8 / int16 / int32 / uint32；`put_value` 不支持 char | `float` |
| `--block-size <size>` | `-b <size>` | UDMA 使用的 block 数，同时作为 QP 数（一个 block 对应一个 QP），范围 `[1, 56]`；`put_signal`/`put_value`/`put_reduce`/`get_reduce` 仅支持单 QP | 1 |
| `--block-range <min> <max>` | - | UDMA 兼容解析但不参与测试；使用 `-b` 指定 block/QP 数 | 1 1 |
| `--exponent <exponent>` | `-e <exponent>` | 单个 QP 的数据量幂数 (2^exponent 字节)；多 QP 时总数据量为该值乘 QP 数；`put_value` 固定为 `sizeof(T)`，忽略该参数 | - |
| `--exponent-range <min> <max>` | - | 单个 QP 的数据量幂数范围 | 3 17 |
| `--loop-count <count>` | - | 循环次数 | 1000 |
| `--ub-size <size>` | - | UB 工作区大小，单位为 KiB（`1 KiB = 1024 B`）。kernel 使用该值分配本地 UB 工作区；低阶 UDMA 接口接收的是该工作区地址而非本参数值。CSV 中按 KiB 记录。高阶 UDMA RMA 默认 MTE staging 的 UB 配置要求至少 128 B | 16 |
| `--metric <bw\|lat>` | - | 性能口径：`bw`=带宽，`lat`=接口延迟，一次遍历全部接口形态（详见下方说明） | bw |
| `--batch <n>` | - | `bw`：连续发起多少次操作后等待完成；`put_value`/`put_reduce`/`get_reduce` 在 bw 下按普通 NBI 分组；`lat`：聚合接口的窗口大小，`put_value`/`put_reduce`/`get_reduce` 忽略该参数（详见下方说明） | `0` |
| `-shared_jetty <0\|1>` | - | 是否启用 shared jetty：`0` 关闭（默认），`1` 开启。开启时通过初始化参数 `attr.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_ENABLED` 设置，必须在初始化前设置且所有 PE 必须一致。shared jetty 会使解析到同一 (本地 EID, qp slot) 的对端 PE 共享底层 jetty（一条 SQ/CQ 环和一个队列状态）；`quiet` 的等待范围扩大到该共享组（普通 `quiet` 只排空 QP0 所属组，逐 QP 排空用 `qp_quiet`）。开启时要求运行环境中的 libhcomm.so 提供 channel config 接口，否则初始化会失败并返回 `ACLSHMEM_NOT_SUPPORTED`；同时在共享组内修改队列状态的操作（put/get/atomic 提交、quiet、容量轮询）均需由调用方串行下发，多 QP 并发提交场景（`-b > 1`）与共享组内串行约束可能冲突，需结合实际拓扑确认 | 0 |
| `-pes <size>` | - | PE 数量，范围 2..16384 | 2 |
| `-ipport <ip:port>` | - | 通信地址 | tcp://127.0.0.1:8768 |
| `-gnpus <num>` | - | NPU 数量 | 2 |
| `-fnpu <id>` | - | 首个 NPU ID | 0 |
| `-fpe <id>` | - | 首个 PE ID | 0 |
| `-a/--analyse <mode>` | - | 分析模式 (none / plot / md)；plot/md 由 `perf_data_process.py` 出图/出报告，lat 模式输出四种接口形态的时延曲线与数据表 | none |

### DRAM / D2H 内存约束

本示例仅测试 HBM (DEVICE_SIDE) 内存路径，**不支持 D2H / `HOST_SIDE` (DRAM)**：UDMA 引擎当前未对 Host 侧 DRAM 提供 RMA 路径，相关测试不在本示例的覆盖范围。如需测 DRAM，请改用 [rma_d2h_demo](../../rma_d2h_demo/README.md)。

默认 1 GB 本地内存；当数据量较大时，程序会自动上调 `local_mem_size`（最多 40 GB）。

### Metric 口径说明

UDMA 是异步 NBI 接口，benchmark 把 `put_nbi/get_nbi` 提交与 `quiet` 等待分开计时。两种 metric 都是**单窗口覆盖 `loop_count` 次提交**（内置性能采集机制包含 `pipe_barrier` 开销；每次循环采集会将测量开销叠加到延时数字上，因此在循环外采集总耗时并除以 `loop_count`），区别只在 `quiet` 是否在窗口内：

- **`--metric bw`（默认）**：`prof_start → loop(*_nbi) → quiet → prof_end`，窗口包含 `quiet`。
  - `Bandwidth/GB/s` = `datasize × qp_count × loop_count / (window_us × 1000)`。`datasize` 是单个 QP 每轮传输的字节数，`window_us` 以微秒为单位，GB/s 使用十进制。
  - `CoreMaxTime/SingleCoreTime` 列填 `window_us / loop_count`。
  - 适用于 `put / bi_put / get / bi_get / put_signal / put_value / put_reduce / get_reduce`。
- **`--metric lat`**：测量接口下发时延（不含完成等待），支持 `-t put` / `put_value` / `put_reduce` / `get_reduce` 且单 QP；`-t put` 遍历四种接口形态，`put_value` / `put_reduce` / `get_reduce` 仅输出 `plain` 槽位，见下方"时延路径的接口遍历"。

CSV 文件名加 metric 前缀；多 QP 场景追加 QP 数后缀：`output/udma_<metric>_<test_type>_<dtype>[_qpN]_<pe>.csv`。

### 时延路径的接口遍历（`--metric lat`）

`--metric lat` 测量接口下发时延（不含完成等待），**支持 `-t put` / `put_value` / `put_reduce` / `get_reduce` 且单 QP**。`-t put` 一次测试自动遍历四种接口形态，无需通过 `--batch` 选择；`put_value` / `put_reduce` / `get_reduce` 仅存在普通非聚合接口，只执行 `plain` 槽位：

| 接口形态 | 说明 | CSV 列 |
|----------|------|--------|
| `plain` | 普通非聚合接口（`aclshmemx_udma_put_nbi / put_value / put_reduce / get_reduce`），逐次调用立即提交 | `PlainLat/us` |
| `qp` | QP 指定接口 `aclshmemx_udma_qp_put_nbi`（qp_idx=0），逐次调用立即提交 | `QpLat/us` |
| `defer` | 聚合 defer 接口，攒批不提交 | `DeferLat/us` |
| `submit` | 聚合 submit 接口，提交攒批 | `SubmitLat/us` |

计时口径（均为摊薄到单次调用的下发时延，quiet 不计时）：

- `plain` / `qp` / `submit`：连续调用 `loop_count` 次，整段计时后除以 `loop_count`。
- `defer`：窗口内 N 次 defer 整体计时后除以 N，末尾 1 次 submit 补齐提交（不计时）。
- 各形态独立 warmup；`submit` 的 warmup 逐次使用独立 submit state。
- `--batch N` 为聚合窗口大小（默认 100）；UB 不足时 `run.sh` 自动上调。

示例：`./run.sh -t put --metric lat` 一次测出四种接口时延；`./run.sh -t put --metric lat --batch 200` 将聚合窗口改为 200；`./run.sh -t put_value -d uint64 --metric lat`、`./run.sh -t put_reduce -d float --metric lat` 与 `./run.sh -t get_reduce -d float --metric lat` 分别测立即数写、规约写和规约读的接口下发时延。

### Batch 提交（仅 `--metric bw`）

`--metric bw` 路径默认是**全异步**：`loop_count` 次普通 `*_nbi` 提交完后，仅在窗口末尾 `quiet` 一次。`--batch <N>` 同时决定 BW 路径的批边界和提交方式：

- `--batch 0`（默认）：普通 NBI 全异步，仅末尾一次 `quiet`，反映稳态吞吐。
- `--batch 1`：每次普通 NBI 后立刻 `quiet`，等价于同步提交，能反映“提交+完成”的端到端开销。
- `--batch N`（`N > 1`）：每批前 N-1 个操作使用 `defer`，最后一个使用 `submit`，然后 `quiet`；当 `loop_count` 不能整除 N 时，余数批次按实际操作数提交。

性能采集窗口仍只取一次（同 `--metric bw` 原本的实现），即窗口内总时间除以 `loop_count` 给出“含 batched quiet 的平均单次耗时”。`--metric lat` 路径不按 BW 的 batch 语义分组，`--batch` 仅作为聚合窗口（见上方“时延路径的接口遍历”）。

适用范围：`put / bi_put / get / bi_get` 在 `--metric bw` 下的 `batch > 1` 使用聚合 action；`put_signal`、`put_value`、`put_reduce`、`get_reduce` 使用普通 NBI，在 `--metric bw` 下按 batch 分组后调用 `quiet`，在 `--metric lat` 下忽略 `--batch`。

### 使用示例

```bash
# 单向 PUT 带宽，float，幂数 8-20
./run.sh -t put -d float --exponent-range 8 20 --loop-count 1000

# 延迟测试，一次遍历普通/QP/聚合接口（窗口不满足的形态显示 -）
./run.sh -t put -d float --exponent-range 8 20 --loop-count 1000 --metric lat

# 延迟测试 + 聚合窗口 200
./run.sh -t put -d float -e 10 --loop-count 2000 --metric lat --batch 200

# 双向 GET 带宽，int32
./run.sh -t bi_get -d int32 --exponent-range 8 20 --loop-count 1000

# put_signal 带宽
./run.sh -t put_signal -d float -e 14 --loop-count 500

# 八种模式 × float 带宽
./run.sh -t all -d float --exponent-range 8 20 --loop-count 1000

# 单一模式 × 全部数据类型
./run.sh -t put -d all --exponent-range 8 20

# 同步提交 (batch=1)：每次 nbi 后 quiet
./run.sh -t put -d float --exponent-range 8 20 --loop-count 1000 --batch 1

# 半异步：每 16 次 nbi 后 quiet
./run.sh -t get -d float --exponent-range 8 20 --loop-count 1000 --batch 16

# 单 QP 聚合提交（batch=8）
./run.sh -t put -d float -e 14 --batch 8

# 4 QP 并发（核数与 QP 数相等）
./run.sh -t bi_put -d float -e 16 -b 4

# 4 QP + 聚合提交（每个 QP 的 batch=8）
./run.sh -t bi_get -d float -e 16 -b 4 --batch 8

# 启用 shared jetty
./run.sh -t put -d float -e 16 -shared_jetty 1
```

## put_signal 行为说明

`put_signal` 模式由 perftest 自动管理信号：

- 测试启动时分配一段对称信号缓冲 `aclshmem_malloc(n_pes * sizeof(uint64_t))`，初始化为 0。
- 每个数据点循环 `warmup + loop_count` 次，每次调用 `aclshmemx_udma_put_signal_nbi(..., signal_base + i, peer_pe)`，信号值线性递增以避开脏数据干扰。
- 数据点结束后，host 端读回对端信号槽，校验是否等于 `signal_base + (warmup + loop_count - 1)`。
- 校验失败会打印 ERROR 但不终止后续数据点。

## put_value 行为说明

- 每个 PE 分配 `sizeof(T)` 字节的对称目的缓冲区，初始化为 `static_cast<T>(pe + 100)`。
- 仅 `SHMEM_CYCLE_PROF_PE` 指定的 prof PE 向下一 PE 调用 `aclshmemx_udma_put_value_nbi<T>`：warmup 阶段写入 `static_cast<T>(prof_pe + 11)`，正式测量写入 `static_cast<T>(prof_pe + 10)`。
- 每个数据点先执行 warmup 次调用并调用 `aclshmemx_udma_quiet`，再执行 `loop_count` 次正式调用；`--metric lat` 只统计下发 cycles（quiet 在窗口外），`--metric bw` 按 `--batch` 分组并在采集窗口内包含每组 quiet（`--batch 0` 视为一组）；结束后调用 `aclshmemx_udma_quiet`。
- Host 读回目的缓冲区校验：目标 PE 为 `static_cast<T>(prof_pe + 10)`，其他 PE 为 `static_cast<T>(pe + 100)`。

## put_reduce 行为说明

- 按 `--exponent` 范围遍历数据点，每个数据点分配 `2^exponent` 字节的对称 src/dst 缓冲区；src 元素初始化为 `1`，dst 元素初始化为 `0`。`2^exponent > 256 MiB`（`exponent > 28`）时 Host 直接拒绝整个测试；`2^exponent < sizeof(T)`（元素数为 0）的数据点跳过。
- 仅 `SHMEM_CYCLE_PROF_PE` 指定的 prof PE 向下一 PE 调用 `aclshmemx_udma_put_reduce_nbi<T, ACLSHMEMX_REDUCE_MAX>`，元素个数为 `2^exponent / sizeof(T)`。warmup 使用本地初始化为 0 的目的缓冲区作为源（`MAX(0, 0) = 0`），正式测量使用 `src = 1`。
- 每个数据点先执行 warmup 次调用并调用 `aclshmemx_udma_quiet`，再执行 `loop_count` 次正式调用；`--metric lat` 只统计下发 cycles（quiet 在窗口外），`--metric bw` 按 `--batch` 分组并在采集窗口内包含每组 quiet（`--batch 0` 视为一组）；结束后调用 `aclshmemx_udma_quiet`。
- Host 读回目的缓冲区校验：目标 PE 全部为 `1`，其他 PE 全部为 `0`。

## get_reduce 行为说明

- 按 `--exponent` 范围遍历数据点，每个数据点分配 `2^exponent` 字节的对称 src/dst 缓冲区；src 元素初始化为 `1`，dst 元素初始化为 `0`。`2^exponent > 256 MiB`（`exponent > 28`）时 Host 直接拒绝整个测试；`2^exponent < sizeof(T)`（元素数为 0）的数据点跳过。
- 仅 `SHMEM_CYCLE_PROF_PE` 指定的 prof PE 调用 `aclshmemx_udma_get_reduce_nbi<T, ACLSHMEMX_REDUCE_MAX>`，从下一 PE 读取 `2^exponent / sizeof(T)` 个元素并按 MAX 归约到本地 dst。warmup 以对端的零 dst 缓冲区作为远端源（`MAX(0, 0) = 0`），正式测量使用远端 `src = 1`。
- 每个数据点先执行 warmup 次调用并调用 `aclshmemx_udma_quiet`，再执行 `loop_count` 次正式调用；`--metric lat` 只统计下发 cycles（quiet 在窗口外），`--metric bw` 按 `--batch` 分组并在采集窗口内包含每组 quiet（`--batch 0` 视为一组）；结束后调用 `aclshmemx_udma_quiet`。
- Host 读回本地目的缓冲区校验：prof PE 全部为 `1`，其他 PE 全部为 `0`。

## CSV 输出

CSV 列与 MTE 版保持一致，便于复用 `examples/utils/perf_data_process.py` 出图。两种指标共用前 4 列，后续列不同：

| 列 | 指标 | 说明 |
|----|------|------|
| `DataSize/B` | 通用 | 单个 QP 每次传输的数据量（字节）；多 QP 并行模式总数据量为 `DataSize × qp-count` |
| `Npus` | 通用 | NPU 数量 |
| `Blocks` | 通用 | 多 QP 并行模式为 `qp-count`，其他模式为 1；`lat` 恒为 1 |
| `UBsize/KiB` | 通用 | UB 大小（KiB） |
| `Bandwidth/GB/s` | `bw` | 带宽（GB/s，十进制），按所有 QP 总流量统计 |
| `CoreMaxTime/us` | `bw` | 单次 iteration 耗时（us） |
| `PlainLat/us` | `lat` | 普通非聚合接口的下发时延（us），窗口不满足时为 `-` |
| `QpLat/us` | `lat` | QP 指定接口的下发时延（us） |
| `DeferLat/us` | `lat` | 聚合 defer 接口摊薄到单次调用的下发时延（us） |
| `SubmitLat/us` | `lat` | 聚合 submit 接口摊薄到单次调用的下发时延（us） |

`put/bi_put/get/bi_get` 的 `Blocks` 列等于 `--block-size`；`put_signal` / `put_value` / `put_reduce` / `get_reduce` 保持单 block。**`DataSize/B` 表示单个 QP 每次传输的数据量，也就是 `-e` 指定的 `2^e` 字节（`put_value` 固定为 `sizeof(T)`）；多 QP 时总数据量为 `DataSize × Blocks`**。因此带宽统计会按所有 QP 的总流量计算，可直接与单 QP 结果对比；跨引擎按同一 `-e` 对比时，应结合 `Blocks` 判断总流量。文件名格式为 `output/udma_<metric>_<test_type>_<dtype>[_qpN]_<pe>.csv`，例如 `udma_bw_put_float_0.csv` 或 `udma_bw_put_float_qp4_0.csv`。

## 输出示例

```bash
[INFO] udma_perftest start, pe=0, t=put, d=float, exp=10-10, loop=100, ub=16KiB, metric=lat, batch=100, qp_count=1, shared_jetty=0
[INFO] pe: 0 size(per QP): 1024B, total: 1024B frame_id: 0
[LAT][plain] PE0: 0.85 us
[LAT][qp] PE0: 0.92 us
[LAT][defer] PE0: 0.31 us
[LAT][submit] PE0: 1.10 us
[INFO] [Verification] put: checking...
[INFO] [Verification] SUCCESS
[INFO] udma_perftest done in pe 0
```

## 已知约束

1. UDMA 头文件 `include/device/gm2gm/engine/shmem_device_udma.h` 注明：concurrent RMA/AMO operations to the same PE are not supported。单 QP 模式保持 `block_dim=1`；多 QP 模式由每个 block 独占一个显式 QP，避免多个 block 争用同一个 SQ。
2. UDMA 聚合 action 要求 `PIPE_MTE3`。当 `batch > 1` 时，每批 WQE 数必须小于 4096（UB 上限 256 KiB，每 WQE 占 64 B），UB scratch 至少需要 `64 * batch` 字节；多 QP 依赖的 QP 专有接口要求 `ACLSHMEM_RELAY_SUPPORT=OFF`，仅直连 UDMA build 支持。
3. UDMA 仅在 Ascend 950PR&950DT系列产品编译期使能；在其他 SOC 上 kernel 会报错退出。
4. **不支持 D2H / `HOST_SIDE` (DRAM)**：UDMA 引擎当前未对 Host 侧 DRAM 提供 RMA 路径，仅测 HBM。
5. 原子操作 (`aclshmemx_udma_atomic_add` 等) 不在本 perftest 范围。
6. 高阶 UDMA RMA 接口默认通过 `PIPE_MTE3` staging 下发 WQE，默认 UB 配置为 `offset = 189 * 1024`、`ub_size = 128` 字节、`sync_id = 0`。如果调用 `aclshmemx_set_udma_config` 修改配置，`ub_size` 必须不小于 128 字节。本 perftest 的低阶接口路径仍按显式入参使用本地 UB。
