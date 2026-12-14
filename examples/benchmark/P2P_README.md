# SHMEM P2P 原生测试使用指南

## 1. 功能介绍

P2P Suite 用于验证昇腾设备间 Put/Get 的数据正确性，并用设备周期测量通信时延和有效带宽。
交付内容包括 Host、正确性和测量 Device Kernel、P2P Adapter、构建入口、原生 worker 及双卡冒烟脚本。
上层 Benchmark Framework 独立交付，负责业务参数准入。本文的运行入口是原生冒烟脚本。

## 2. 支持场景

本节各表列出 Suite **源码能力**，实机验证须有对应组合的设备回执。普通路径为双 PE、连续 GM（HBM）传输，支持单向和双向。
单向由 PE0 发起，Put 写对端，Get 读对端。双向由两个 PE 分别发起。双卡冒烟仅运行平台表 **“冒烟操作”** 列中的基础路径。
两张组合表中，✓ 表示满足平台、资源及场景约束时支持，× 表示不支持，— 表示不适用。

| 后端 | Ascend910B | Ascend950 | 提交及资源限制 | 冒烟操作 |
|---|---|---|---|---|
| MTE | Put/Get | Put/Get | Plain，单核或多核，默认 API、逻辑 QP0 | Put |
| SDMA | Put/Get | Get | Plain，显式 QP，单核或多核 | 910B Put，950 Get |
| UDMA direct | — | Put/Get | 显式 QP，Plain 或 Aggregate。Plain 可用 MTE3 或 S pipe，Aggregate 用 MTE3 | Put |
| UDMA relay | — | Relay Put/Get | 独立构建，3 PE。PE0 单向发起，另两个 PE 分任中继和端点。单核 QP0、连续 GM、默认选择器，Plain 或 Aggregate | 不覆盖 |
| RDMA IN_DIE | Put/Get | — | 默认 API，单核单 QP，Plain 或 Aggregate | Put，限单核 |
| RDMA XSCALE | — | Put/Get | 显式 QP，支持多核、多 QP，Plain 或 Aggregate | Put |
| RDMA HNS_1825 | — | Put/Get | 显式 QP，支持多核、多 QP，仅 Plain | Put |

Aggregate 每批在一个 QP 上提交 `n` 次操作时，该 QP 的 UB 工作区须满足后端暂存下限，并至少容纳 `64 × n` B（UDMA）或 `64 + 128 × n` B（RDMA）。

### Core/QP 资源支持

| 通信场景 | 1 核 1 QP | N 核 N QP | N 核 M QP（M > N） |
|---|:---:|:---:|:---:|
| SDMA Plain | ✓ | ✓ | ✓ |
| UDMA direct Plain | ✓ | ✓ | ✓ |
| UDMA direct Aggregate | ✓ | ✓ | ✓ |
| UDMA Shared Jetty | ✓ | ✓ | × |
| UDMA PutSignal | ✓ | × | × |
| UDMA Relay Plain | ✓ | × | × |
| UDMA Relay Aggregate | ✓ | × | × |
| RDMA IN_DIE Plain | ✓ | × | × |
| RDMA IN_DIE Aggregate | ✓ | × | × |
| RDMA XSCALE Plain | ✓ | ✓ | ✓ |
| RDMA XSCALE Aggregate | ✓ | ✓ | ✓ |
| RDMA HNS_1825 Plain | ✓ | ✓ | ✓ |

- N 为每 PE 的 AIV 核数。M 为 SDMA 本地 QP 数（上限 72）或 UDMA/RDMA 每个 peer 的 QP 数（上限 56），还受设备资源限制。MTE 不使用物理 QP。
- N 核 N QP 指 `N > 1` 且每核一个 QP。`M > N ≥ 1` 包含 1 核多 QP，仅限普通双 PE、连续 GM RMA 的显式 QP API。
- 每核独占一个或多个 QP，不支持 `M < N`。自动均衡时各核分到连续编号的 QP，余数优先给前面的核。显式映射可将 8 个 QP 按 `[1, 5, 2]` 分给 3 个核，实际 QP ID 可不连续。每核的逻辑分片连续，调换 QP ID 不改变分片地址和长度。
- UDMA Shared Jetty 仅支持 `rank_qp` 恒等映射，QP ID 等于核号。

### 通信场景组合约束

| 通信场景 | 单向 | 双向 | 多核 | 核间 Gap | Aggregate |
|---|:---:|:---:|:---:|:---:|:---:|
| MTE 连续 GM Put/Get | ✓ | ✓ | ✓ | ✓ | × |
| MTE 跨步 GM Put/Get | ✓ | ✓ | × | × | × |
| MTE 连续 UB Put/Get | ✓ | ✓ | × | × | × |
| MTE 跨步 UB Put/Get | ✓ | ✓ | × | × | × |
| MTE L2 Put/Get | ✓ | × | × | × | × |
| SDMA 连续 GM Put/Get | ✓ | ✓ | ✓ | ✓ | × |
| UDMA direct RMA | ✓ | ✓ | ✓ | ✓ | ✓ |
| UDMA PutSignal | ✓ | × | × | × | × |
| UDMA Relay Put/Get | ✓ | × | × | × | ✓ |
| RDMA IN_DIE | ✓ | ✓ | × | — | ✓ |
| RDMA XSCALE | ✓ | ✓ | ✓ | ✓ | ✓ |
| RDMA HNS_1825 | ✓ | ✓ | ✓ | ✓ | × |

- 多核指每 PE 至少两个 AIV 核。核间 Gap 只改变普通连续 GM RMA 各核分片的物理间距，单次请求仍然连续。IN_DIE 固定单核，核间 Gap 不适用，数据末尾仍可保留填充。
- MTE 跨步和 UB 端点使用默认 API。UB Put 为 UB→GM，UB Get 为 GM→UB。L2 限连续 GM 和 `int8`，可切换 L2 开关。UDMA PutSignal 使用 direct 单向 Put、显式 QP0 和默认选择器。
- 普通路径支持 `float` 及 8/16/32/64 位有符号、无符号整数。冒烟使用**总 Size**，即每方向每轮的有效字节数。**每 QP Size** 乘以 QP 数即为方向总量。

`--ub-size` 指定每核 UB 工作区总容量，按 32 B 的倍数配置，上限为 188 KiB。普通暂存区的最小容量为 MTE 32 B、SDMA 64 B、UDMA/RDMA 128 B。

- MTE 的 UB 端点须容纳完整的本地跨度。连续传输将载荷字节数向上取整到 32 B 的倍数。跨步传输按同样规则补齐行字节数，所需容量为 `(行数 − 1) × 本地行距 + 补齐后的行字节数`。行距以字节计，多行时须按 32 B 对齐。跨步 GM→GM 的暂存区须容纳所有补齐后的行。
- 恒等 Core/QP 映射的 GM 路径使用完整的每核 UB 容量。非恒等映射的 Multi-QP 路径按本核管理的 QP 数等分 UB，并将每份容量按 64 B 向下对齐。`execution.qp_plan.workspace_bytes_per_qp_by_core` 仅用于 native worker 回执，按核号记录由执行参数推导出的每 QP 工作区容量。上层 Framework 负责每 QP 容量及 Aggregate 暂存区的准入校验。

## 3. 环境准备与编译

从 Linux 上的完整 SHMEM 源码树构建。准备 Bash、CMake 3.16 或更高版本和匹配目标 SoC 的 CANN，加载其环境后应有可执行的 `$ASCEND_HOME_PATH/bin/bisheng`。
Ascend950 的 SHMEM 主体库依赖 nlohmann/json v3.11.3。构建脚本优先复用已有头文件，缺失时用 Git 下载，离线构建须预置该版本。P2P worker 使用 Suite 自带的回执输出。
冒烟另需 Python 3 标准库及 iproute2 的 `ss`，用于选择本地端口、确认监听进程及核对回执。

| 构建参数 | 选择 |
|---|---|
| `--soc-type`、`--case`、`--engine` | 分别指定 `Ascend910B` 或 `Ascend950`、`p2p`，以及表中一个后端 `mte/sdma/udma/rdma` |
| `--rdma-backend` | Ascend950 RDMA 必选 `XSCALE` 或 `HNS_1825`。Ascend910B RDMA 自动选择 IN_DIE，省略此参数 |
| `--enable-relay` | 仅用于 Ascend950 UDMA。省略时构建 direct 版本 |
| `--build-dir`、`--target` | 默认在构建脚本旁的 `artifacts/build/p2p/` 下按后端及变体创建目录，目标默认为 `shmem_benchmark`。切换 SoC、后端或变体请用新目录 |

构建产物包括 `$BUILD/bin/shmem_benchmark`、`$BUILD/lib` 下的 Kernel、SHMEM 库和 bootstrap 插件。
运行 worker 的 `--native-features` 可查询 `case`、`backend`、`soc` 及适用的 RDMA 子后端或 Relay 标记。显式 QP worker 还报告映射协议 `p2p_execution_contract=qp-map-v3`。

## 4. 冒烟测试

以下命令从仓库根目录执行，在 Ascend950 上构建并运行 MTE。按安装位置调整 CANN 环境脚本路径。
用 `npu-smi info` 确认本机两张空闲、互通的设备，替换示例的 0 和 1。如果限制了可见设备，请传入当前进程的逻辑设备号。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
DEV0=0
DEV1=1
BUILD=$(mktemp -d)
bash examples/benchmark/build.sh --soc-type Ascend950 --case p2p --engine mte \
    --build-dir "$BUILD"
export LD_LIBRARY_PATH="$BUILD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
WORKER="$BUILD/bin/shmem_benchmark"
"$WORKER" --native-features
LOGS="$BUILD/smoke"
bash examples/benchmark/tests/suite/smoke_p2p_native.sh \
    "$WORKER" "$DEV0" "$DEV1" "$LOGS" --backend mte
```

四个位置参数依次为可执行 worker、PE0 设备号、PE1 设备号和**尚不存在**的日志目录。两个设备号必须为不同的非负整数。脚本负责创建日志目录，其父目录须已存在。

| 冒烟可选参数 | 默认值 | 单位及限制 |
|---|---|---|
| `--backend` | `mte` | `mte`、`sdma`、`udma` 或 `rdma`，必须与 worker 一致。UDMA 使用 direct |
| `--size` | 4096 | 每方向每轮的总字节数。使用正的 4 B 倍数，每核至少一个 `float` |
| `--cores` | 1 | 每个 PE 的 AIV 核数，正整数，受设备可用 AIV 和上表 QP 上限约束。IN_DIE 固定为 1 |
| `--core-offset-bytes` | 0 | 每核有效数据后预留的物理间隔（Gap），含末核，单位 B。取非负的 4 B 倍数，非零时元素数须能按核均分 |

核间 Gap 仅改变各核分片的物理间距，单次通信请求仍然连续。跨步通信则在一次请求内按行距访问数据。

脚本使用 2 个 PE、单向、连续 HBM→HBM、`float`、Plain，每核 UB 容量 4096 B。MTE 使用逻辑 QP0，IN_DIE 使用 QP0。对显式 QP worker，脚本传入恒等映射，每核一个 QP，核号等于 QP ID。UDMA 使用 MTE3、无排序、fence 0。
正确性阶段不预热，以 2 轮为一窗检查 epoch 0 和 1。通过后，冒烟脚本重新启动两个 PE，向 worker 传入 `--window-rounds 1`，预热 2 轮、正式测量 10 轮。每阶段超时 90 秒，对称缓冲区预算为 1 GiB。

**成功判据。** 脚本退出 0。两个阶段的两个 PE 均退出 0，每个 PE 有 2 条正确性回执和 1 条测量回执。接收端每条回执的校验字节数等于 Size，失败数为 0。
测量阶段 PE0 的周期和频率均为正，两者之比有限。其余 PE 和正确性阶段的 `timing` 为空，所有日志均无 `BENCH_FAILURE`。

`features.txt` 保存构建能力。每阶段生成 `<phase>.listener`，并为每个 PE 生成 `<phase>.rank<N>.cmd`、`<phase>.rank<N>.log`、`<phase>.rank<N>.rc`，分别保存命令、输出和退出码。
`<phase>` 为 `correctness` 或 `measurement`，`N` 为 0 或 1。失败时先看对应的 `.rc` 和 `.log`。

## 5. 正确性与性能统计

正确性阶段，普通 GM 路径在每个窗口内每轮使用独立的 Slot。UB 端点和 L2 使用固定端点，完整校验每窗限一轮。Host 读回并核对源、目的、空隙和 Guard。

普通数据图样为 `1 + (源 PE + 轮次 + 逻辑元素下标) % 127`，相隔 127 的轮次或元素可能同值。非恒等 QP 映射时另用 `QP ID + 1` 校验分片，数据回读无法独立证明底层使用了哪个物理队列。PutSignal 还检查信号值。

### 5.1 计时方式

每个通信发起核在预热和起跑同步后调用 `AscendC::GetSystemCycle()`，独立记录全部正式轮次的累计周期。计时包含通信提交、完成等待及必要的调度开销。参数初始化、UB 数据准备、周期发布与回收、UB 回存及 Host 校验均位于计时区间外。

每个方向的累计周期取该方向所有通信核的最大值，双向通信的整次测量周期取两个方向的最大值。

普通连续 GM 显式 QP 路径同时保留每个通信核的原始周期，用于逐核带宽计算。一个核管理多个 QP 时，该核记录的是全部所属 QP 的累计执行周期，不单独测量每个 QP 的耗时。

### 5.2 原生回执

`BENCH_RESULT` 给出 `phase`、`rank`、`epoch`、`validation` 和 `timing` 等原始信息。`BENCH_FAILURE` 给出失败阶段、rank 和错误细节。

显式 QP 执行计划通过 `execution.qp_plan` 回显每核分组边界 `core_qp_offsets` 和按逻辑分片顺序排列的实际 `qp_ids`。

测量阶段由 PE0 在 `timing.directions[].core_samples` 中报告各方向每个核的 `core_id` 和原始 `cycles`。恒等映射和交叉映射均保留逐核样本。默认 QP 路径仅报告方向汇总。

各方向的 `total_cycles` 始终为对应方向的最大核周期，不因 QP 映射方式改变。

### 5.3 性能指标计算

设正式测量轮数为 R，完成窗口为 W，计时频率为 F，每方向每轮有效载荷为 S 字节，第 i 个核每轮负责的有效载荷为 Sᵢ，其累计周期为 Dᵢ。

| 指标 | 计算方法 |
|---|---|
| 第 i 个核耗时 Tᵢ（秒） | Dᵢ / F |
| 方向耗时 T（秒） | max(Tᵢ) |
| 每轮平均时延（µs） | T × 10⁶ / R |
| 批均时延（µs） | T × 10⁶ / ceil(R/W)，包含尾批 |
| 方向带宽（GB/s） | S × R / T / 10⁹ |
| 方向带宽（GiB/s） | S × R / T / 2³⁰ |
| 第 i 个核带宽（GB/s） | Sᵢ × R / Tᵢ / 10⁹ |
| 方向各核带宽之和（GB/s） | Σ(Sᵢ × R / Tᵢ / 10⁹) |

各核有效载荷由其负责的逻辑数据分片决定。总 Size 模式下按完整元素分片，余数优先分配给前面的逻辑分片；每 QP Size 模式下，每个 QP 使用相同的配置数据量。改变物理 QP 编号不改变逻辑分片大小。

有效载荷不包含 Gap、Guard、预热及控制传输。

### 5.4 不同 Core/QP 场景的统计口径

| 资源组织方式 | 最大核耗时统计 | 各核带宽求和 |
|---|---|---|
| 1 核 1 QP | 支持 | — |
| N 核 N QP | 支持 | — |
| N 核 M QP（M>N） | 支持 | 支持 |
| MTE、默认 QP 路径 | 支持 | — |

N 核 N QP 包括恒等映射与交叉映射，均沿用原有方向带宽及每轮平均时延指标。

N 核 M QP（M>N）场景保留原有统计指标，同时支持根据各核实际有效载荷和独立耗时计算带宽之和。

双向通信分别计算两个方向的带宽，再按相同指标口径求和。若计算整次测量吞吐，则使用两个方向的总有效字节除以较长方向的耗时。

各核带宽之和与基于最大核耗时的方向带宽具有不同含义。当各核结束时间不同时，两者可能存在差异，不应混用。

原生 worker 负责输出计时周期、资源映射及有效载荷等原始信息，派生性能指标由上层 Framework 计算。

## 6. 当前限制

- 双卡冒烟固定使用第 4 节的基础路径。交叉映射、单核多 QP、双向、跨步、UB、L2、Aggregate、PutSignal 及三 PE Relay 属于 Suite 的扩展场景，其配置解析、自动调度和结果汇总由上层 Framework 负责。
- 源码支持的组合须有对应 SoC、后端和参数的设备回执，才能确认实机验证通过。
