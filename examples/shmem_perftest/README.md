# 示例介绍

shmem_perftest是用于测试AscendC::DataCopy、shmem MTE/UDMA/RDMA引擎以及SIMT RMA接口性能的参数化测试示例集合，包含以下子示例：

- **ascendc_perftest**：测试AscendC::DataCopy性能（不支持 Ascend 950PR&950DT系列产品）
- **mte_perftest**：测试shmem MTE引擎性能
- **sdma_perftest**：测试shmem SDMA put/get性能（支持`put`、`bi_put`、`get`和`bi_get`；Ascend 950PR&950DT系列产品仅支持get）
- **udma_perftest**：测试shmem UDMA低阶接口性能（仅 Ascend 950PR&950DT系列产品）
- **rdma_perftest**：测试shmem RDMA低阶接口性能（需开启RDMA支持编译）
- **rdma_atomic_perftest**：测试单 QP RoCE atomic 的批量完成时间、操作速率与单次完成时延（固定 2 PE，当前启用云脉 XSCALE 用例）
- **simt_rma_perftest**：测试SIMT RMA gm2gm接口性能（仅 Ascend 950PR&950DT系列产品，需开启SIMT支持编译）
- **simt_rma_ub2gm_perftest**：测试SIMT RMA ub2gm接口性能（仅 Ascend 950PR&950DT系列产品，需开启SIMT支持编译）
- **simt_udma_perftest**：测试SIMT UDMA QP-specific接口性能（仅 Ascend 950PR&950DT系列产品，需开启SIMT支持编译）

该示例可以帮助用户对比多种数据传输方式的性能表现。**该脚本测试结果仅做参考，性能以实际场景为准**。

## Python依赖

如果需要生成性能图表和Markdown报告，需要安装以下Python依赖：

```bash
pip install pandas matplotlib seaborn numpy tabulate
```

## 使用说明

### 快速开始

在shmem根目录下编译并运行：

```bash
# 编译示例
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Atlas A2系列产品/Atlas A3系列产品平台
bash scripts/build.sh -examples
# Ascend 950PR&950DT系列产品平台
bash scripts/build.sh -soc_type Ascend950 -examples

# 如需运行 simt_rma_perftest / simt_rma_ub2gm_perftest，需启用SIMT支持并指定 Ascend 950PR&950DT系列产品
bash scripts/build.sh -examples -enable_simt -soc_type Ascend950

# 如需运行 rdma_perftest，需启用RDMA支持（RDMA参数详见docs/zh/installation/build.md）
# Atlas A2系列产品/Atlas A3系列产品平台
bash scripts/build.sh -examples -enable_rdma
# Ascend 950PR&950DT系列产品平台（需指定RDMA后端：XSCALE 或 HNS_1825）
bash scripts/build.sh -soc_type Ascend950 -examples -enable_rdma -rdma_backend HNS_1825

# MTE 的 H2H、D2H 和 H2D 测试需启用 -cann 编译
# Atlas A2系列产品/Atlas A3系列产品平台
bash scripts/build.sh -examples -cann
# Ascend 950PR&950DT系列产品平台
bash scripts/build.sh -soc_type Ascend950 -examples -cann

# 运行已编译示例（默认模式 all，仅生成CSV）
# 注：all 模式包含 ascendc/mte/udma/simt（simt 含 gm2gm 与 ub2gm 两个子示例），
#     不包含 rdma_perftest（需单独运行）
cd examples/shmem_perftest
bash run.sh -m all -t put -d float -fpe 0

# 运行已编译示例，并生成性能图表
bash run.sh -m all -t put -d float -fpe 0 -a plot

# 运行已编译示例，并生成性能图表和Markdown报告
bash run.sh -m all -t put -d float -fpe 0 -a md
```

### 外层run.sh参数说明

下表列出外层 `run.sh` 支持的参数及其默认值。**各子示例对同一参数的支持范围和默认值可能不同**（例如 `-t` 可选值、`-b` 是否生效、`--ub-size` 最小值等），具体以各子示例 README 为准：

| 参数 | 说明 | 外层默认值 |
|------|------|---------|
| `-t\|--test-type <type>` | 测试类型，可选值因引擎而异（见下方说明） | put |
| `-d\|--datatype <type>` | 数据类型 (float\|int8\|int16\|int32\|int64\|uint8\|uint16\|uint32\|uint64\|char\|all) | float |
| `-b\|--block-size <size>` | 设置核数（UDMA、RDMA 中核数等于 QP 数） | AscendC/MTE/SIMT 为 32；UDMA/RDMA 为 1 |
| `--block-range <min> <max>` | 设置核数范围（UDMA/RDMA 当前不做范围扫描） | 32-32 |
| `--block-list <b1,b2,...>` | 设置离散核数列表（对 ascendc/mte/simt_rma_perftest/simt_rma_ub2gm_perftest 生效），如 `2,4,6,8`；指定后优先于 `-b` 与 `--block-range` | - |
| `--qp <count>` | 设置 SDMA QP/AIV 数量，范围为 1 到设备可用 AIV 数，且不超过72 | 2 |
| `-e\|--exponent <exponent>` | 设置数据量的幂数 | - |
| `--exponent-range <min> <max>` | 设置数据量的幂数范围 | 3-20 |
| `--loop-count <count>` | 设置循环次数 | 1000 |
| `--ub-size <size>` | 设置UB size(KB)；rdma_perftest 至少需要 192B，具体以子示例 README 为准 | 16 |
| `--direction <d2d\|h2h\|d2h\|h2d>` | 设置 MTE 搬运方向，仅用于 `-m mte` 或 `-m all`，不影响其他测试 | d2d |
| `--batch <N>` | BW 路径批量控制；UDMA 中 N > 1 使用 defer/submit 聚合并在每批后 quiet；RDMA 的聚合规则和限制以子示例 README 为准 | 0 |
| `-pes <size>` | 设置PE大小 | 2 |
| `-ipport <ip:port>` | 设置IP端口 | tcp://127.0.0.1:8760 |
| `-gnpus <num>` | 设置NPU数量 | 2 |
| `-fnpu <id>` | 设置首个NPU ID | 0 |
| `-fpe <id>` | 设置首个PE ID | 0 |
| `-m\|--mode <ascendc\|mte\|sdma\|udma\|simt\|all>` | 设置运行模式 (sdma=只跑SDMA put/get)，其他模式含义见下文 | all |
| `-a\|--analyse <none\|plot\|md>` | 设置分析模式 (none=不生成, plot=只生成图, md=同时生成图和md) | none |
| `-h\|--help` | 打印参数说明并退出 | - |

> **`-t/--test-type` 各引擎可选值差异**：
>
> - **ascendc_perftest**：`put` / `get` / `ub2gm_local` / `ub2gm_remote` / `gm2ub_local` / `gm2ub_remote` / `all`
> - **mte_perftest / rdma_perftest**：`put` / `bi_put` / `get` / `bi_get` / `all`
> - **sdma_perftest**：`put` / `bi_put` / `get` / `bi_get`（Ascend 950PR&950DT系列产品仅支持get）
> - **udma_perftest**：`put` / `bi_put` / `get` / `bi_get` / `put_signal` / `put_value` / `put_reduce` / `get_reduce` / `all`
> - **simt_rma_perftest**：`put` / `get`（由编译期常量 `OP_TYPE` 决定，`-t` 仅做一致性校验）
> - **simt_rma_ub2gm_perftest**：`put` / `get`（同上，由编译期常量 `OP_TYPE` 决定；不支持 `none`）
>
> 若指定的 `-t` 不被某引擎支持，外层脚本会跳过该引擎并打印 WARN。各参数的详细说明、约束及子示例独有参数（如 udma 的 `--metric`、rdma 的 `--sync-id` / `-q` 等）请参考对应子示例 README。

### 运行模式

- **all（默认）**：按测试类型运行支持该类型的ascendc、mte、sdma、udma和simt性能用例；不支持该测试类型的引擎会跳过。
- **ascendc**：只运行ascendc_perftest（不支持 Ascend 950PR&950DT系列产品，该系列产品上运行会报错）。
- **mte**：只运行mte_perftest。
- **sdma**：只运行sdma_perftest。
- **udma**：只运行udma_perftest。
- **simt**：运行两个SIMT RMA子示例——simt_rma_perftest（gm2gm）与simt_rma_ub2gm_perftest（ub2gm）。该模式下二者缺少可执行文件会直接报错退出（`all` 模式下则打印WARN跳过）。

> 注：`rdma_atomic_perftest` 使用独立参数和运行脚本，不参与顶层 `run.sh` 的模式展开，详见 [rdma_atomic_perftest/README.md](./rdma_atomic_perftest/README.md)。
> 注：`rdma_perftest` 不包含在上述运行模式中，需单独进入 `rdma_perftest/` 目录运行，且编译时需启用 `-enable_rdma` 参数，详见 [rdma_perftest/README.md](./rdma_perftest/README.md)。
> 注：`simt_udma_perftest` 具有独立的 `--scope`（warp/block）执行域维度，默认 `all` 会依次展开 8 种执行域 × 操作组合，参数模型与顶层 `run.sh` 的 `-t`/`-d`/`-b` 展开方式不同，不参与顶层模式展开，需单独进入 `simt_udma_perftest/` 目录运行，详见 [simt_udma_perftest/README.md](./simt_udma_perftest/README.md)。

### SIMT RMA测试约束

`simt_rma_perftest` 固定使用两卡进行性能测试，`-pes` 和 `-gnpus` 必须为 2。该子示例的 `OP_TYPE` 和 `DATA_SIZE` 由 `simt_rma_perftest/main.cpp` 中的编译期常量决定；外层 `-t` / `-d` 只有在用户显式传入时才会转发给SIMT子脚本进行一致性校验，不会改变实际测试的操作类型或数据位宽。

因此，`-t all` 或 `-d all` 不会展开运行SIMT矩阵，顶层脚本会跳过 `simt_rma_perftest` 并打印提示。如需测试其他SIMT RMA操作或数据位宽，请修改 `simt_rma_perftest/main.cpp` 中的编译期常量后重新编译。

`simt_rma_ub2gm_perftest` 同属 SIMT RMA、同为固定两卡模型，随 `simt`/`all` 模式一起运行，上述编译期常量的约束同样适用（其常量位于 `simt_rma_ub2gm_perftest/main.cpp`）。它与 gm2gm 版有两点差异，外层脚本会自动处理，无需手工调整参数：

| 差异 | 外层脚本的处理 |
| --- | --- |
| 单次传输量受 UB 容量限制，指数上界为 16（gm2gm 为 20） | 超出部分会收缩到16，并打印 WARN 说明收缩后的范围；若 `--exponent-range` 的 min 本身已大于 16，则跳过该子示例 |
| 位宽固定 32 bit，UB 大小由编译期常量决定，其 `run.sh` 无 `-d` / `--ub-size` 参数 | 这两个参数不转发给它；若显式传入的 `-d` 不对应 32 bit（即非 `float`/`int32`/`uint32`），则跳过该子示例并打印 WARN |

### MTE 搬运方向

D2D（默认）在两端 NPU 的 HBM 之间搬运数据，H2H 在两端的 Host DRAM 之间搬运数据。D2H 从 HBM 搬运到 Host DRAM，H2D 反向搬运。使用 `-cann` 编译后，在 `examples/shmem_perftest/` 下执行以下命令。设备和内存要求见 [MTE 测试说明](mte_perftest/README.md)。
以下命令可单独执行。启动脚本会在每次运行前清理输出目录，请先保存需要保留的结果。

```bash
bash run.sh -m mte -t put -d float --direction d2d
bash run.sh -m mte -t put -d float --direction h2h
bash run.sh -m mte -t put -d float --direction d2h
bash run.sh -m mte -t get -d float --direction h2d
```

### H2H 测试约束

**Atlas A2 系列产品和 PCIe 环境不支持 `--direction h2h`。** Atlas A2 系列产品请使用默认的 `--direction d2d`。

`--direction h2h` 仅作用于 mte_perftest，会使用 `aclshmemx_malloc(..., HOST_SIDE)` 分配Host侧DRAM内存。该功能依赖CANN模式，编译时必须使用：

```bash
# Atlas A3系列产品平台（Atlas A2系列产品不支持 H2H 测试）
bash scripts/build.sh -examples -cann
# Ascend 950PR&950DT系列产品平台
bash scripts/build.sh -soc_type Ascend950 -examples -cann
```

H2H 测试需要运行环境支持Host侧DRAM内存访问，相关硬件和可用内存约束可参考 [rma_d2h_demo](../rma_d2h_demo/README.md) 的“约束限制”章节。mte_perftest默认配置1GB本地内存；当测试参数需要更大本地内存时，程序会按数据量自动上调，运行前需确保可用DRAM空间大于实际本地内存配置。

## 输出结果

运行完成后，结果会统一放在 `examples/shmem_perftest/output/` 目录下：

```text
examples/shmem_perftest/output/
├── ascendc_perftest/    # ascendc_perftest测试结果
│   ├── 0_put_float.csv
│   └── picture/          # （使用--plot时生成）性能图表
│       └── 0_put_float/
│           ├── 0_put_float_UBsize_compare.png
│           ├── 0_put_float_Core_compare.png
│           ├── 0_put_float_bandwidth_max_heatmap.png
│           └── 0_put_float_bandwidth_mean_heatmap.png
├── mte_perftest/         # mte_perftest测试结果
│   ├── d2d_put_float_0.csv
│   └── picture/          # （使用--plot时生成）性能图表
│       └── d2d_put_float_0/
│           ├── d2d_put_float_0_UBsize_compare.png
│           ├── d2d_put_float_0_Core_compare.png
│           ├── d2d_put_float_0_bandwidth_max_heatmap.png
│           └── d2d_put_float_0_bandwidth_mean_heatmap.png
├── sdma_perftest/        # sdma_perftest测试结果
│   └── sdma_get_float_0.csv
├── udma_perftest/        # udma_perftest测试结果
│   └── udma_bw_put_float[_qpN]_0.csv
├── rdma_perftest/        # rdma_perftest测试结果（单独运行rdma_perftest后拷贝至此）
│   └── rdma_put_float_0.csv
├── simt_rma_perftest/    # simt_rma_perftest测试结果
│   └── 32_32-32_put_simt_3-20_l1000_t1024.csv
├── simt_rma_ub2gm_perftest/  # simt_rma_ub2gm_perftest测试结果
│   └── ub2gm_32_32-32_get_simt_3-16_l1000_t1024_ub16384.csv
└── performance_report.md  # （使用--markdown时生成）性能测试报告
```

## 单独测试子示例

如果需要单独测试某个子示例，请进入对应子目录查看详细README：

- **ascendc_perftest**：请参考 [ascendc_perftest/README.md](./ascendc_perftest/README.md)
- **mte_perftest**：请参考 [mte_perftest/README.md](./mte_perftest/README.md)
- **sdma_perftest**：请参考 [sdma_perftest/README.md](./sdma_perftest/README.md)
- **udma_perftest**：请参考 [udma_perftest/README.md](./udma_perftest/README.md)
- **rdma_perftest**：请参考 [rdma_perftest/README.md](./rdma_perftest/README.md)
- **rdma_atomic_perftest**：请参考 [rdma_atomic_perftest/README.md](./rdma_atomic_perftest/README.md)
- **simt_rma_perftest**：请参考 [simt_rma_perftest/README.md](./simt_rma_perftest/README.md)
- **simt_rma_ub2gm_perftest**：请参考 [simt_rma_ub2gm_perftest/README.md](./simt_rma_ub2gm_perftest/README.md)
- **simt_udma_perftest**：请参考 [simt_udma_perftest/README.md](./simt_udma_perftest/README.md)
