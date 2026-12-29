# SHMEM P2P、Team 和 Atomic 性能测试

[环境准备与编译](#环境准备与编译) · [P2P 运行说明](P2P_RUN.md) · [P2P 原生测试](#p2p-原生测试) · [Team 原生测试](#team-原生测试) · [Atomic 原生测试](#atomic-原生测试)

[P2P 报告指标](#p2p-报告指标) · [Team 报告指标](#team-报告指标) · [Atomic 报告指标](#atomic-报告指标)

本文介绍如何用 Python 工具校验 AIV P2P、Team 和 Atomic 测试配置、选择处理单元（PE）并构建原生测试程序。
`config/examples/` 目录下有 5 份 P2P 示例和 6 份 Team 与 Atomic 示例。当前仅支持单机执行。

## 环境准备与编译

### 环境依赖

在 Linux 上准备完整的 SHMEM 源码、Bash、CMake 3.16 或更高版本，以及与目标 SoC 匹配的 CANN。
以下命令均在 `examples/benchmark` 目录执行。请按安装位置调整 CANN 环境脚本路径。
最后一条命令安装 Python 框架依赖，如果只需编译原生程序，可跳过这一步。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
test -x "$ASCEND_HOME_PATH/bin/bisheng"
npu-smi info
bash build.sh --help
python3 -m pip install -r requirements-benchmark.txt
```

- `launch.rank_map`、环境快照和 Plan 中的 `device_id` 都是进程内编号。设置 `ASCEND_RT_VISIBLE_DEVICES=4,7` 后，配置中的 0、1 对应逻辑编号 `logical_id` 4、7。快照和 Plan 还记录物理编号 `physical_id`，查不到时为 `null`。旧快照和旧 Plan 需要重新生成。
- 使用 RDMA 前检查网络连通性。
- 运行 Team 或 Atomic 前，检查 `bash build.sh --help` 中的 `--case` 选项。若仅列出 `p2p`，请使用包含相应 Suite、构建脚本和 CMake 目标的源码版本。
- Ascend950 构建依赖 nlohmann/json v3.11.3。构建脚本在仓库根目录下查找 `3rdparty/json/single_include/nlohmann/json.hpp`。依赖目录不存在时脚本会用 Git 下载，离线构建请提前准备。

### 编译参数

`python3 benchmark.py --config ...` 会按需构建或复用原生执行程序（worker）。如需单独编译，可使用 `bash build.sh`。单独编译不会生成执行计划。

| `build.sh` 参数 | 取值与用途 |
|---|---|
| `--soc-type` | `Ascend910B` 或 `Ascend950` |
| `--case` | `p2p`、`broadcast`、`incast`、`alltoall` 或 `atomic`。Team 使用具体用例名 |
| `--engine` | `mte`、`sdma`、`udma` 或 `rdma`，按各用例的支持场景选择 |
| `--rdma-backend` | Ascend950 RDMA 必选 `XSCALE` 或 `HNS_1825`，其中 Atomic 仅支持 `XSCALE`。Ascend910B RDMA 自动选择 IN_DIE，省略此参数 |
| `--enable-relay` | 仅用于 Ascend950 的 P2P UDMA Relay。默认构建直连版本 |
| `--build-dir` | 默认值为 `artifacts/build/<case>/<engine>-<variant>`。切换用例、SoC、引擎或构建变体时使用独立目录 |
| `--target` | 默认为 `shmem_benchmark`，同时构建依赖的 `shmem_benchmark_kernel` |
| `--enable-mssanitizer` | 为设备 Kernel 启用 msSanitizer 插桩 |

### 编译示例

以下命令分别构建 Ascend950 上的 P2P MTE、AllToAll UDMA 和 Atomic RDMA XSCALE。

```bash
BUILD=$(mktemp -d)
bash build.sh --soc-type Ascend950 --case p2p --engine mte --build-dir "$BUILD/p2p"
bash build.sh --soc-type Ascend950 --case alltoall --engine udma --build-dir "$BUILD/alltoall"
bash build.sh --soc-type Ascend950 --case atomic --engine rdma --rdma-backend XSCALE \
    --build-dir "$BUILD/atomic"
```

### 构建产物

每个构建目录下，`bin/shmem_benchmark` 是 worker，`lib/` 包含 Kernel、SHMEM 库和 bootstrap 插件。
用 `--native-features` 查询用例、引擎、SoC 及适用的 RDMA 后端或 Relay 标记。
以上面的 Atomic worker 为例，`--list-configs` 还会列出各测试组合的编译状态 `compiled` 和原因 `reason`。

```bash
export LD_LIBRARY_PATH="$BUILD/atomic/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
WORKER="$BUILD/atomic/bin/shmem_benchmark"
"$WORKER" --native-features
"$WORKER" --case atomic --list-configs
```

## 选择并校验 P2P 测试配置

以下以 MTE 配置 `config/examples/p2p_mte.json` 为例。该配置使用设备 0 和 1，默认关闭正确性校验。
采集环境信息前，请确认 `launch.rank_map` 中的设备编号与当前进程可见的设备编号一致。

```sh
out=$(mktemp -d)
cfg=config/examples/p2p_mte.json
python3 schema.py --config "$cfg" --output "$out/resolved.json"
```

`schema.py` 将校验并规范化后的配置保存到 `resolved.json`。
如果要为该 MTE 示例单独执行正确性校验，请先将原始配置中的整个 `validation` 对象替换为以下内容，再运行上述命令。

```json
{"mode": "full", "correctness_iterations": 2, "window_epochs": 2}
```

P2P 的 `mode` 为 `full` 时，需要设置 `window_epochs`。当 `mode` 为 `none` 时，请省略该字段。正确性校验失败后，依赖该校验的测量任务将不会执行。

如果旧配置的顶层含有 `required` 字段，请删除该字段，再从原始配置重新生成相关文件。

## 生成 P2P 执行计划并构建

先在目标主机上用 `source` 加载 CANN 安装目录下的 `set_env.sh`。
每次测试使用新的输出目录，以下命令沿用上一步的 `$out`。
如果已有目标主机的环境快照，可以跳过 `environment.py`，将 `--environment` 指向该快照进行离线规划。

```sh
python3 environment.py --device-ids 0 1 --output "$out/env.json"
python3 plan.py --resolved-config "$out/resolved.json" --environment "$out/env.json" \
  --plan-only --output "$out/frozen.json"
```

Plan 根据规范化后的配置和环境快照，确定实际传输的数据量、各核负责的 QP、预计所需的工作区大小以及核间填充字节数。
分片为空或过大、步长不合法、内存用量超出预算等情况都会导致规划失败。

对于普通连续 P2P 传输，Plan 会检查内存对齐后的峰值用量。
对于 L2、跨步传输（Strided）、Signal 和 Relay 等特殊场景，仍需由 Host 最终检查内存池（arena）的用量。

`--plan-only` 只生成记录任务信息的冻结计划 `frozen.json`。
此步骤成功后，实际内存分配仍可能失败，所需的原生执行程序（worker）也可能尚未就绪。

去掉 `--plan-only` 后，工具会按需构建或复用选定的 worker，并将可执行文件和库文件的哈希值写入 `ready.json`。

```sh
python3 plan.py --resolved-config "$out/resolved.json" --environment "$out/env.json" \
  --build-dir "$out/build" --output "$out/ready.json"
```

单独编译 worker 的命令见[编译示例](#编译示例)。

## 运行 Team 和 Atomic

以下命令从原始配置开始，依次规划、构建、校验和测量。每次运行使用新的输出目录。

```sh
python3 benchmark.py --list
out=$(mktemp -d)
python3 benchmark.py --config config/examples/incast_mte.json --output "$out/incast"
python3 benchmark.py --config config/examples/atomic_udma.json --output "$out/atomic"
python3 report.py --input "$out/incast" --input "$out/atomic" --output "$out/compare.html"
```

以上两个用例可在 Ascend950 上依次运行。每次运行都会在自己的目录下生成 `report.html`。
最后一条命令可在离线环境中汇总多次运行。配置沿用 `schema_version=p2p-v1`。
Team 和 Atomic 用 `validation.correctness_iterations` 指定独立校验次数，省略 `window_epochs`。

| 示例 | 运行方式 |
| --- | --- |
| `broadcast_mte.json` | 2 个 PE，PE0 用 PUT 向其他 PE 分发源数据 |
| `incast_mte.json` | 2 个 PE，PE1 用 GET 拉取每个发送方的数据 |
| `alltoall_mte.json` | 4 个 PE，每个 PE 按元素向其他 3 个 PE 分摊总量。4096 B 分成 1366、1365 和 1365 B |
| `atomic_mte.json`、`atomic_rdma.json` | 单槽 add 时延。RDMA 仅支持 XSCALE，可用 `--rdma-backend XSCALE` 指定 |
| `atomic_udma.json` | 一组 64 个 uint64 槽位的 fetch_add，测量操作率 |

支持的引擎、操作和资源配置见 [Team 原生测试](#team-原生测试) 和 [Atomic 原生测试](#atomic-原生测试)。

在 Ascend950 上运行 UDMA AllToAll 时，可为每个 PE 配置 4 个核、每个对端配置 4 个 QP。
以下命令从 `alltoall_mte.json` 生成新配置，保留原例的 4 个 PE 和 `peer_concurrency=2`。

```sh
out=$(mktemp -d)
python3 - <<'PY' > "$out/alltoall_udma.json"
import json

with open("config/examples/alltoall_mte.json") as f:
    cfg = json.load(f)
cfg.update(case_id="alltoall_udma", engine="udma", api_variant="qp")
cfg["resources"]["cores"] = 4
cfg["engine_config"] = {"qps_per_peer": 4, "qp_mapping": "rank_qp"}
print(json.dumps(cfg, indent=2))
PY
python3 benchmark.py --config "$out/alltoall_udma.json" --output "$out/alltoall"
```

本例中，每个 PE 的 3 个对端分为两组。第一组由 2 个核发起传输，第二组由 1 个核发起传输。4 个核都参与组末同步。

## P2P 报告指标

每个方向单独计时。令 `R = schedule.logical_rounds` 为正式轮数，`W = schedule.window_rounds` 为完成窗口的轮数。
`S` 是每方向每轮的有效字节数。`total` 模式直接使用配置值，`per_qp` 模式将每 QP 配置值乘以该方向的 QP 数。
有效字节数只计业务数据，排除 Gap、Guard、预热和控制传输。

核 `i` 每轮负责 `S_i` 字节，正式轮次的累计耗时为 `T_i = cycles_i / frequency_hz` 秒。
一个核管理多个 QP 时，`S_i` 是这些 QP 的载荷之和，`T_i` 覆盖该核的所有 QP。
总量按完整元素分片，余数优先分给前面的逻辑分片。调整物理 QP 编号不改变分片大小。
方向耗时 `T = max(T_i)`，可直接用该方向的 `total_cycles / frequency_hz` 计算。

| 报告指标 | 每个方向的计算方法 | 适用条件 |
| --- | --- | --- |
| 每轮时延（µs） | `T * 10^6 / R` | 所有配置 |
| 批均时延（µs） | `T * 10^6 / ceil(R / W)` | Aggregate，尾批计一次，结果见 `directions[].batch_latency_us` |
| 方向整体带宽（GB/s） | `S * R / T / 10^9` | MTE、默认 QP 或一核一 QP，含交叉映射 |
| 单核带宽（GB/s） | `S_i * R / T_i / 10^9` | QP 数大于核数，结果见 `directions[].cores[]` |
| 各核带宽之和（GB/s） | `sum(S_i * R / T_i) / 10^9` | QP 数大于核数，包括单核多 QP |

双向测试分别计算两个方向的带宽，再相加。QP 数大于核数时报告双向各核带宽之和。
其余配置报告双向整体带宽之和，并用较长方向的耗时计算双向总吞吐
`2 * S * R / max(T_dir0, T_dir1) / 10^9`（`T_dir0`、`T_dir1` 为两个方向的耗时，单位为秒）。
所有带宽和吞吐公式将 `10^9` 换成 `2^30` 即得到 GiB/s。报告按测试点对通过的测量取各指标的中位数。

例如，双向 MTE 每方向每轮传输 1,280 B，100 轮分别耗时 128 µs 和 256 µs。
两个方向的每轮时延分别为 1.28 µs 和 2.56 µs，整体带宽之和为 `1 + 0.5 = 1.5` GB/s，
双向总吞吐按 256 µs 计算，为 1 GB/s。

## Team 报告指标

每次测量执行 `R = measurement.iterations` 轮正式通信，不含预热。实际发起数据传输的核分别计时，取其中的最长耗时。
Broadcast 和 Incast 由 root 汇总上报，AllToAll 由 PE0 汇总上报。AllToAll 从第一组到最后一组的组末同步均计入耗时。

记计时区间为 `T = total_cycles / frequency_hz`（秒），所有 PE 每轮向远端交付的有效字节数之和为 `D`。
报告先计算每次测量的两个指标，再对同一测试点通过的测量分别取中位数。

| 指标 | 计算方法 |
| --- | --- |
| 平均每轮耗时（µs） | `T * 10^6 / R` |
| 有效带宽 | `D * R / T / 10^9`（GB/s）或 `D * R / T / 2^30`（GiB/s） |

设 `P` 为 PE 数，`S` 为配置的字节数。PUT 和 GET 使用相同的计数规则。

| 场景 | `S` 的含义 | 每轮有效远端字节数 `D` |
| --- | --- | --- |
| Broadcast | root 广播的一份数据 | `(P - 1) * S` |
| Incast | 每个非 root PE 贡献的数据 | `(P - 1) * S` |
| AllToAll · `per_message` | 每对不同 PE 间的单向消息大小 | `P * (P - 1) * S` |
| AllToAll · `per_rank_total` | 每个 PE 分给其余 PE 的总量 | `P * S` |

例如，4 个 PE 执行 AllToAll，`per_message` 为 64 B，每轮交付 `4 * 3 * 64 = 768` B。
若 100 轮共用 1 ms，平均每轮耗时为 10 µs，有效带宽为 0.0768 GB/s。

“测量明细”逐次列出有效远端载荷 `D * R`、源端载荷和逻辑消息数。Broadcast 的源端载荷为 `S * R`，
其余场景与有效远端载荷相同。逻辑消息数只统计正式轮次中的非空单向消息。
记录区间时长为 `max(1, round(T * 10^9))` ns。诊断吞吐（GB/s）用有效远端载荷除以这个整数纳秒值，
因此与按原始周期计算的有效带宽可能有微小差异。

## Atomic 报告指标

PE0 对 PE1 发起操作。每次测量有 `G = measurement.iterations` 组，每组对
`B = case_config.atomic_batch` 个槽位各执行一次操作。
PE0 记录全部正式组的累计周期，包括后端要求的组末 `quiet`，不含预热和独立正确性校验。
报告先将周期换算为整数纳秒，再计算每次测量的指标，同一测试点取通过测量的中位数。

| 指标 | 结果字段 | 计算方法 |
| --- | --- | --- |
| 记录区间时长（ns） | `elapsed_ns` | `N = max(1, round(total_cycles * 10^9 / frequency_hz))` |
| 原子操作数 | `atomic_operations` | `A = G * B` |
| 原语组平均完成耗时（µs/组） | `operation_completion_us` | `N / G / 1000` |
| 每次操作摊销耗时（µs/次） | `atomic_operation_amortized_us` | `N / A / 1000` |
| 原子操作率（Mops/s） | `atomic_mops` | `A * 1000 / N` |

`lat` 模式下 `B = 1`，组平均耗时等于单次操作耗时。`bw` 模式下 `G = 1`，报告整组操作率和摊销耗时。
例如，一组 64 次操作共耗时 8,000 ns，整组耗时为 8 µs，摊销耗时为 0.125 µs/次，操作率为 8 Mops/s。
摊销耗时由整组耗时计算，无法反映单次操作的时延分布。

## P2P 原生测试

P2P Suite 用于验证昇腾设备间 Put/Get 的数据正确性，并用设备周期测量通信时延和有效带宽。
交付内容包括 Host、正确性和测量 Device Kernel、P2P Adapter、构建入口、原生 worker 及双卡冒烟脚本。
框架负责校验配置和资源约束。下面的双卡冒烟脚本可直接验证原生 worker。

### 支持场景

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

#### Core/QP 资源支持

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

#### 通信场景组合约束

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

### 冒烟测试

除[公共环境依赖](#环境依赖)外，P2P 冒烟脚本还使用 Python 3 标准库和 iproute2 的 `ss` 选择本地端口、确认监听进程及核对回执。
显式 QP 的 P2P worker 在 `--native-features` 中还会报告映射协议 `p2p_execution_contract=qp-map-v3`。

以下命令从 `examples/benchmark` 目录执行，在 Ascend950 上构建并运行 MTE。按安装位置调整 CANN 环境脚本路径。
用 `npu-smi info` 确认本机两张空闲、互通的设备。下方 `DEV0` 和 `DEV1` 使用进程内编号。例如设置 `ASCEND_RT_VISIBLE_DEVICES=4,7` 后，仍填 0 和 1。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
DEV0=0
DEV1=1
BUILD=$(mktemp -d)
bash build.sh --soc-type Ascend950 --case p2p --engine mte \
    --build-dir "$BUILD"
export LD_LIBRARY_PATH="$BUILD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
WORKER="$BUILD/bin/shmem_benchmark"
"$WORKER" --native-features
LOGS="$BUILD/smoke"
bash tests/suite/smoke_p2p_native.sh \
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

### 正确性与原生计时

正确性阶段，普通 GM 路径在每个窗口内每轮使用独立的 Slot。UB 端点和 L2 使用固定端点，完整校验每窗限一轮。Host 读回并核对源、目的、空隙和 Guard。

普通数据图样为 `1 + (源 PE + 轮次 + 逻辑元素下标) % 127`，相隔 127 的轮次或元素可能同值。非恒等 QP 映射时另用 `QP ID + 1` 校验分片，数据回读无法独立证明底层使用了哪个物理队列。PutSignal 还检查信号值。

#### 计时方式

每个通信发起核在预热和起跑同步后调用 `AscendC::GetSystemCycle()`，独立记录全部正式轮次的累计周期。计时包含通信提交、完成等待及必要的调度开销。参数初始化、UB 数据准备、周期发布与回收、UB 回存及 Host 校验均位于计时区间外。

每个方向的累计周期取该方向所有通信核的最大值，双向通信的整次测量周期取两个方向的最大值。

普通连续 GM 显式 QP 路径同时保留每个通信核的原始周期，用于逐核带宽计算。一个核管理多个 QP 时，该核记录的是全部所属 QP 的累计执行周期，不单独测量每个 QP 的耗时。

#### 原生回执

`BENCH_RESULT` 给出 `phase`、`rank`、`epoch`、`validation` 和 `timing` 等原始信息。`BENCH_FAILURE` 给出失败阶段、rank 和错误细节。

显式 QP 执行计划通过 `execution.qp_plan` 回显每核分组边界 `core_qp_offsets` 和按逻辑分片顺序排列的实际 `qp_ids`。

测量阶段由 PE0 在 `timing.directions[].core_samples` 中报告各方向每个核的 `core_id` 和原始 `cycles`。恒等映射和交叉映射均保留逐核样本。默认 QP 路径仅报告方向汇总。

各方向的 `total_cycles` 始终为对应方向的最大核周期，不因 QP 映射方式改变。

### 当前限制

- 双卡冒烟固定使用平台表中列出的基础路径。交叉映射、单核多 QP、双向、跨步、UB、L2、Aggregate、PutSignal 及三 PE Relay 属于 Suite 的扩展场景，其配置解析、自动调度和结果汇总由上层 Framework 负责。
- 源码支持的组合须有对应 SoC、后端和参数的设备回执，才能确认实机验证通过。

## Team 原生测试

### Team 支持场景

设 `P = launch.world_size`。Team 使用单机上至少 2 个 PE，`case_config.participants_list` 必须按顺序列出整个 WORLD，即 `[0, 1, ..., P-1]`。
各场景均支持 PUT 和 GET，使用连续的 HBM 到 HBM 传输。

| 用例 | PUT 发起方与操作 | GET 发起方与操作 | `case_config.size_scope` |
|---|---|---|---|
| `broadcast` | root 将同一份数据写给每个非 root PE | 每个非 root PE 从 root 读取同一份数据 | `source_payload`，root 的一份源数据大小 |
| `incast` | 每个非 root PE 向 root 写一条消息 | root 从每个非 root PE 读取一条消息 | `per_message`，单条消息大小 |
| `alltoall` | 每个 PE 向其余各 PE 写入对应的消息 | 每个 PE 从其余各 PE 读取发给自己的消息 | 默认 `per_message`，也可用 `per_rank_total` |

- Broadcast 和 Incast 使用 `case_config.algorithm=flat_push`，`case_config.root` 必须是参与者。
- AllToAll 的 `per_message` 指每对不同 PE 间的单向消息大小。`per_rank_total` 指每个源 PE 的发送总量，按元素均分给其余 PE。跳过自身后，按目标 PE 编号从小到大依次多分一个元素，直至余数分完。PUT 和 GET 均跳过空消息。
- AllToAll 默认使用 `concurrent_direct`。`resources.peer_concurrency` 指每组最多处理的对端数，范围为 1 到 `P-1`，默认 `P-1`。`pairwise` 每组只处理一个对端。分组大小与核数分别设置。
- `case_config.dtype` 支持 `float` 和有符号或无符号的 8、16、32、64 位整数。`sizes_bytes` 中的每个值必须是元素字节数的整数倍。UDMA 单条消息最大为 256 MiB。

### Team 平台与资源

| 后端 | Ascend910B | Ascend950 | `api_variant` | 每个 PE 的 AIV 核数与 QP 配置 | 每核最小 UB |
|---|:---:|:---:|---|---|---:|
| MTE | ✓ | ✓ | `default` | 单核，无物理 QP | 32 B |
| SDMA | ✓ | × | `qp` | `cores = local_qps`，每个 PE 1 到 72 个本地 QP | 64 B |
| UDMA direct | × | ✓ | `qp` | `cores = qps_per_peer`，每个对端 1 到 56 个 QP | 128 B |
| RDMA IN_DIE | ✓ | × | `default` | 单核，每个对端仅使用 QP0 | 160 B |
| RDMA XSCALE | × | ✓ | `qp` | `cores = qps_per_peer`，每个对端 1 到 56 个 QP | 160 B |
| RDMA HNS_1825 | × | ✓ | `qp` | `cores = qps_per_peer`，每个对端 1 到 56 个 QP | 160 B |

- 显式 QP 路径要求 `resources.cores` 等于 `engine_config` 中配置的队列数，且不超过设备可用的 AIV 核数。每核使用对应编号的 QP。
- 多核时，`engine_config.qp_mapping` 在 RDMA 上使用 `chunk_mod_q`，在 UDMA 上可选 `rank_qp` 或 `chunk_mod_q`。
- 使用 `engine_config.mode=plain` 和 `resources.completion_every=1`。Team 不支持 Aggregate、Relay 或共享 Jetty。
- `resources.ub_bytes_per_owner` 对应原生参数 `--ub-size`，按 32 B 对齐，上限为 188 KiB，同时受 `resources.max_ub_bytes_per_owner`（默认 64 KiB）限制。RDMA 的 WORLD 同步要求 UB 大于 128 B，对齐后最小为 160 B。

### Team 正确性与计时

`validation.mode=full` 时，先执行 `validation.correctness_iterations` 次独立校验，每次只运行一轮，不预热。Host 核对各接收端的数据。
正式测量时，每个实际发起传输的核独立记录全部 `measurement.iterations` 轮的累计周期，取所有 PE 上这些核的最大值，预热不计时。

- Broadcast 和 Incast 由 root 上报 `root_team_window`，阶段边界同步在计时区间外。
- AllToAll 由 PE0 上报 `team_window`，每组结束时所有核都参与同步，最后一组的同步也计入耗时。

耗时和有效带宽的计算方法见 [Team 报告指标](#team-报告指标)。

## Atomic 原生测试

### Atomic 支持场景

当前 Atomic benchmark 仅支持 Ascend950，固定使用 2 个 PE（`participants_list=[0, 1]`），由 PE0 的一个 AIV 核对 PE1 发起操作。
使用 `api_variant=default`、`engine_config.mode=plain` 和 `resources.completion_every=1`。
MTE 无物理 QP，UDMA direct 和 RDMA XSCALE 各使用一个私有 QP。Atomic 不支持 SDMA、Relay、共享 Jetty、RDMA IN_DIE 或 HNS_1825。

通过 `case_config.atomic_operation` 选择原语。MTE 支持 8 种，UDMA direct 和 RDMA XSCALE 各支持 14 种。

| 原语 | MTE | UDMA direct | RDMA XSCALE | 返回旧值 |
|---|:---:|:---:|:---:|:---:|
| `fetch` | ✓ | ✓ | ✓ | ✓ |
| `set` | ✓ | ✓ | ✓ | × |
| `swap` | ✓ | ✓ | ✓ | ✓ |
| `compare_swap` | ✓ | ✓ | ✓ | ✓ |
| `inc` | ✓ | ✓ | ✓ | × |
| `add` | ✓ | ✓ | ✓ | × |
| `fetch_inc` | ✓ | ✓ | ✓ | ✓ |
| `fetch_add` | ✓ | ✓ | ✓ | ✓ |
| `and` | × | ✓ | ✓ | × |
| `or` | × | ✓ | ✓ | × |
| `xor` | × | ✓ | ✓ | × |
| `fetch_and` | × | ✓ | ✓ | ✓ |
| `fetch_or` | × | ✓ | ✓ | ✓ |
| `fetch_xor` | × | ✓ | ✓ | ✓ |

### Atomic 测量模式与数据类型

每组对 `case_config.atomic_batch` 个槽位各执行一次原子操作。`measurement.iterations` 指正式组数，`measurement.repetitions` 指重复测量次数。

| `measurement.atomic_mode` | 原生模式 | 约束 | MTE / UDMA 的 `dtype` | RDMA XSCALE 的 `dtype` |
|---|---|---|---|---|
| `lat`（默认） | `latency` | `atomic_batch=1` | `uint32`、`uint64` | `uint32`、`uint64`、`int32`、`int64` |
| `bw` | `batch` | `iterations=1` | `uint64` | `uint64` |

### Atomic 正确性与计时

Host 在每个阶段开始前重新初始化目标槽位。`validation.mode=full` 时，先执行 `validation.correctness_iterations` 次独立校验，每次执行完整的 `iterations` 组，不预热。

- PE1 核对所有目标槽位，`checked_batch_slots` 记录校验的槽位数。PE0 核对完成组数 `completed_groups` 和是否返回旧值 `has_old`。有返回值时，`last_old_bits` 记录最后一组最后一个槽位的旧值。
- 仅 PE0 对正式组计时，包含需要的组末 `quiet`。MTE 对所有支持的原语执行组末 `quiet`，UDMA 仅对 `inc` 和 `add` 执行，RDMA XSCALE 对不返回旧值的原语执行。

可按[构建产物](#构建产物)中的命令查询当前 worker 支持的组合。时延、操作率和摊销耗时的计算方法见 [Atomic 报告指标](#atomic-报告指标)。
