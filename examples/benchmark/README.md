# SHMEM P2P 性能测试

本文介绍如何用 Python 工具校验 AIV P2P 测试配置、选择处理单元（PE）并构建原生测试程序。
请在 `examples/benchmark` 目录下执行以下命令。

构建需要已安装 CANN 的 Linux 主机。SHMEM 源码中需包含 P2P Suite、构建脚本 `build.sh`
以及 `shmem_benchmark` 和 `shmem_benchmark_kernel` 两个构建目标。

`config/examples/` 目录下有 5 份示例配置，覆盖 MTE、SDMA、UDMA（含多 QP）和 RDMA。
当前仅支持单机执行。普通传输使用 2 个 PE，UDMA Relay 在 Ascend950 上使用 3 个 PE。

不同平台和通信引擎的支持范围有所不同。即使成功生成计划，也要在目标硬件上验证 RDMA 和 Ascend910B
相关场景。使用 RDMA 时还需确认网络连通性。

## 选择并校验测试配置

以下以 MTE 配置 `config/examples/p2p_mte.json` 为例。该配置使用设备 0 和 1，默认关闭正确性校验。
采集环境信息前，请确认 `launch.rank_map` 中的设备编号与当前进程可见的设备编号一致。

```sh
python3 -m pip install -r requirements-benchmark.txt
out=$(mktemp -d)
cfg=config/examples/p2p_mte.json
python3 schema.py --config "$cfg" --output "$out/resolved.json"
```

`schema.py` 将校验并规范化后的配置保存到 `resolved.json`。
如果要为该 MTE 示例单独执行正确性校验，请先将原始配置中的整个 `validation` 对象替换为以下内容，再运行上述命令。

```json
{"mode": "full", "correctness_iterations": 2, "window_epochs": 2}
```

当 `mode` 为 `full` 时，需要设置 `window_epochs`。当 `mode` 为 `none` 时，请省略该字段。正确性校验失败后，依赖该校验的测量任务将不会执行。

如果旧配置的顶层含有 `required` 字段，请删除该字段，再从原始配置重新生成相关文件。

## 生成执行计划并构建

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

如需单独构建以排查问题，可运行 `bash build.sh --soc-type Ascend950 --case p2p --engine mte --build-dir "$out/manual"`。
单独运行构建脚本不会生成可执行的 Plan。使用 Ascend950 的 RDMA 引擎时，需要指定与设备匹配的后端，例如 `--rdma-backend XSCALE`。
运行 `bash build.sh --help` 可查看全部构建选项。
