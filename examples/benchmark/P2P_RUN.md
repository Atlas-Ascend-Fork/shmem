# 运行 AIV P2P 性能测试

请先按照 `examples/benchmark/README.md` 中的“生成执行计划并构建”一节完成准备工作。
在同一个终端的 `examples/benchmark` 目录下继续执行以下命令，沿用之前设置的 `$out` 和 `$cfg`。

运行 `python3 benchmark.py --list` 可查看可用的示例配置。
使用已有计划时，需提供状态为 `ready` 的 Plan 及通过校验的构建产物。
即使只用 `--dry-run` 预览启动命令，也需要这些文件。

第一条命令在终端打印各 PE 的启动命令，并将状态为 `prepared` 的启动记录写入 `preview.json`。
第二条命令执行测试。

```sh
python3 launch.py --plan "$out/ready.json" --dry-run --output "$out/preview.json"
python3 benchmark.py --plan "$out/ready.json" --output "$out/run"
```

也可以从原始配置和环境快照出发，使用一条命令完成规划、构建和测试。

```sh
python3 benchmark.py --config "$cfg" --environment "$out/env.json" --output "$out/another-run"
```

## 查看测试结果

直接打开 `$out/run/report.html` 即可查看报告。也可以从结果归档重新生成报告。
如果需要用 `results.py` 重新采集结果，请保留 `launch.json` 以及各 PE 的日志，并保持它们的相对路径不变。

```sh
python3 report.py --input "$out/run/results/results.jsonl" --output "$out/summary.html"
python3 results.py --plan "$out/run/plan.json" --launch "$out/run/launch.json" \
  --format csv --output "$out/csv"
python3 report.py --input "$out/csv/results.csv" --output "$out/from-csv.html"
```

默认归档格式为 JSONL。使用 `results.py` 的 `--format json` 或 `--format csv` 选项，
也能生成包含完整回放信息的结果归档。HTML 页面下载的 CSV 只包含选定视图的数据，不能用作结果归档。

如需单独保存汇总结果，可将输出文件的扩展名设为 `.md`，或使用以下命令生成 JSON 文件。

```sh
python3 report.py --input "$out/run" --output "$out/summary.json"
```

各类文件通过 `format` 字段标识类型，取值为 `resolved`、`plan`、`launch`、`run` 或 `results`。
工具仅接受符合当前格式约定的文件。如果格式不兼容，请从原始配置重新规划、构建并执行测试。

JSON 汇总文件包含两个字段。

- `summaries` 只统计状态为 `pass` 的有效测量。
- `coverage` 按测试点记录计划、通过、失败、执行中（`running`）和未执行的测量次数，单独统计正确性校验失败次数。无法确定的次数保留为 `null`。

读取进度快照时，执行中的任务不要求最终回执，也不计入失败次数。正在进行正确性校验的测试点显示为 `running`，其尚未启动的测量仍计为未执行。已通过的测量保留指标。

多个 PE 报错时，报告按 rank 顺序列出错误。仅凭各 PE 独立记录的日志无法判断哪个 PE 最先失败。

即使某个测试点通过，生成报告或写入最终运行记录时仍可能失败。
以运行目录为输入时，报告会从 `manifest.json` 读取运行状态 `run_state`、失败阶段 `failed_stage` 和错误信息 `run_error`。
如果只提供独立的结果归档，这三个字段均为 `null`。

首次生成 HTML 时，运行状态仍为 `rendering`（正在生成报告）。
生成 HTML 后，程序才会将完成状态写入 `manifest.json`。要在报告中查看最终状态，请以运行目录为输入重新导出报告。

### 结果采集的退出码

单独运行 `results.py` 时，程序先写入归档，再根据计划中的测量任务和正确性校验任务返回退出码。
即使退出码非零，只要成功写入了部分结果，仍可回放归档、排查失败原因，并用有效测量绘图。

| 退出码 | 含义 |
| --- | --- |
| 0 | 计划中的所有测量和正确性校验均已通过。 |
| 2 | 输入校验、结果采集或归档写入失败。 |
| 3 | 计划尚未完成（`prepared` 或 `running`），且未记录到失败。 |
| 4 | 记录到运行时错误、正确性校验失败或执行中断。 |
| 5 | 记录到超时。若同时发生其他执行错误，优先返回此退出码。 |

如果 `benchmark.py` 本身被中断，退出码为 130。

每次运行应单独归档。结果采集中断后，请使用新的输出目录重新采集。损坏的归档不能作为空运行回放。

### 原生程序与框架的校验

原生执行程序（worker）为每个 PE 输出 `BENCH_RESULT` v1 记录。
原生 P2P 声明支持 `qp-map-v3`，框架要求 `qp-map-v3+host-workspace-v1`。
工作区大小由 Host 计算并上报，供框架核对。回放结果时，Plan 和启动命令也必须与归档中的记录匹配。

## 理解性能指标

在报告中选择条件组，即可查看该组实际测量的通信方向。
每个方向的每轮时延等于该方向最长核耗时除以正式测量轮数，预热轮次不计入统计。
各核独立计时，无法据此确定整个任务从开始到结束的实际时长。

显式 QP 映射下，每次测量的各核耗时记录在 `directions[].cores[].duration_us` 中。
报告按方向和核编号分别统计，汇总结果保存在 `core_duration_us` 中。

| QP 数与核数的关系 | 每个方向的带宽 | 双向测试额外提供的指标 |
| --- | --- | --- |
| QP 数大于核数 | 各核带宽之和。先用每个核的有效载荷除以该核耗时，再求和。 | 双向各核带宽之和 |
| QP 数不大于核数 | 方向整体带宽。用该方向的总有效载荷除以该方向最长核耗时。 | 双向整体带宽之和、双向总吞吐 |

双向带宽之和按表中同一口径分别计算两个方向的带宽，再相加。
双向总吞吐则用两个方向的总有效载荷除以两个方向中较长的耗时。

结果归档为每项带宽指标（含各核带宽）同时保存 GB/s（`*_gbps`，每秒 10^9 字节）
和 GiB/s（`*_gibps`，每秒 2^30 字节）两组数值。
在 HTML 报告的下拉列表中，每个指标只出现一次。切换单位后，图表、测量明细和统计 CSV 都使用归档中对应单位的数值。
