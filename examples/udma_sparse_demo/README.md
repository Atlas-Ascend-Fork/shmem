# Direct UDMA 稀疏 QP 用户示例

通过公开 SHMEM Host/Device API 演示稀疏配置与 PUT、GET、PUT_SIGNAL 数据传输。一张卡对应一个 PE。

## 版本和平台支持说明

- 本示例仅支持 Ascend 950PR&950DT系列产品，所选设备之间须两两具备直连 UDMA 路径。
- 本示例要求 CANN 9.1.0 及以上版本。CANN 9.1.0 已提供 UDMA 所需的 `HcommEndpointCreate`、`HcommMemReg`、`HcommChannelCreate` 和 `HcommChannelGetStatus` 等 HCOMM 资源接口。请安装与设备型号和 CANN 版本匹配的 toolkit 包和 ops 包，下载链接见 [CANN 9.1.0 资源](https://www.hiascend.com/developer/download/community/result?module=cann&cann=9.1.0)。
- 本示例的逻辑 QP 数只能为 4 或 8，因此 HCOMM 的 `HcommChannelDesc` 必须支持 `channelName` 字段。即使使用 `-plan qp0` 仅启用 QP0，此要求仍然适用。
- 编译前执行 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`（自定义安装路径时使用对应的 `set_env.sh`），并使用 `-soc_type Ascend950` 编译直连版本。初始化时会加载并检查所需的 HCOMM 符号。如果缺少 HCOMM 运行时库或所需符号，初始化会失败。

## 术语表

| 术语 | 含义 |
| --- | --- |
| PE（Processing Element，处理单元） | 每张卡对应一个 PE。与本地 PE 通信的其他 PE 称为对端 PE，日志中的 `peer` 表示其全局编号。 |
| QP（Queue Pair，队列对） | 用于与对端 PE 通信的一对发送队列和接收队列。 |
| `Q`、`q` | `Q` 表示逻辑 QP 总数（`qp_num`），包括未启用的位置。`q` 表示逻辑 QP 编号，范围为 0 到 `Q - 1`。例如 QP2 表示 `q = 2`。 |
| 位图 | 每行对应一个 PE。在对端 PE 对应的行中，从最低位开始按 0 编号，第 `q` 位为 1 表示启用编号为 `q` 的 QP。 |
| 洞位 | 对端 PE 对应行中未启用的逻辑 QP 位置。例如 `Q = 4` 时，位图 `0b0101` 启用 QP0 和 QP2，编号 1 和 3 是洞位。 |

## 配置和验证范围

样例在初始化时为每个对端 PE 配置 QP 位图，只在已建立的 QP 上通信。逻辑 QP 数 `qp_num`（下文记为 `Q`）默认为 4，可用 `-qp_count 8` 改为 8。

每个 PE 的显式位图按全局 PE 编号排列，每行表示与该 PE 建立哪些逻辑 QP。本地 PE 对应的行全置零，每个对端 PE 对应的行至少启用 QP0。PE A 为 PE B 选择的逻辑 QP，必须与 PE B 为 PE A 选择的完全一致。

每次运行验证：

1. 查询生效的 `qp_num`，确认它等于 `-qp_count`。
2. 逐个查询每个对端 PE 的所有逻辑 QP。已选 QP 应查询成功，显式选层时还会比对实际层和请求层。洞位及 `q == Q` 应返回 `ACLSHMEM_INVALID_VALUE`，输出保持不变。
3. 每个 PE 对所有其他 PE 执行 PUT、GET、PUT_SIGNAL，并调用对应 QP 的 quiet。
4. 校验所有对端 PE 的数据，payload 区分发送 PE、接收 PE、逻辑 QP 编号和迭代轮次。
5. 校验本地 PE 对应的数据区和未选 QP 数据区保持 `0xA5`。已选 QP 的信号值包含发送 PE、逻辑 QP 编号和迭代轮次，本地 PE 和洞位的信号仍为零。
6. 默认重复 2 轮，覆盖相同 channel/队列上的重复操作；可用 `-iterations` 调整。

## 样例实现

### Host 实现

[main.cpp](main.cpp) 在初始化 ACL 和选择设备后，为每个对端 PE 生成逻辑 QP 位图。以双 PE、Q=4 为例，PE 0 提供 `{0, 0b0101}`，PE 1 提供 `{0b0101, 0}`。Host 设置 `aclshmem_udma_qp_config_t` 的行数、行宽和位图指针，再通过 `attr.runtime_config.udma_qp_config` 传给 `aclshmemx_init_attr`。配置块和数组在同步初始化返回前保持有效。

初始化成功后，`aclshmemx_get_qp_num` 查询到的有效 Q 仍为 4。`aclshmemx_get_qp_net_layer` 可查询对端 PE 的 QP0、QP2 的实际网络层，查询 QP1、QP3 会返回错误。Host 启动 kernel 时传入对端 PE 的位图。

### Kernel 实现

[udma_sparse_demo_kernel.cpp](udma_sparse_demo_kernel.cpp) 为每个逻辑 QP 启动一个 block。block 根据位图判断是否提交操作，并按原始 QP 编号计算数据偏移。选中的 block 调用对应的 `aclshmemx_udma_qp_put_nbi`、`aclshmemx_udma_qp_get_nbi` 或 `aclshmemx_udma_qp_put_signal_nbi`，再用 `aclshmemx_udma_qp_quiet` 等待对端 PE 的同一 QP 完成。Host 同步 stream 后校验数据和信号。

## 数据布局与同步

每个 PE 的数据缓冲区布局为 `[PE 数][Q][4096 字节]`，信号区为 `[PE 数][Q]`。PUT/PUT_SIGNAL 的接收行按发送 PE 编号区分，GET 的本地结果行按被读取的对端 PE 区分，多个发送方不会覆盖同一数据区。

kernel 启动 Q 个 AIV block。编号为 `q` 的 block 始终使用相同编号的逻辑 QP；未选中 block 直接返回，不提交操作，也不调用 quiet。即使 QP1 未启用，QP2 仍使用下标为 2 的数据分片。洞位未变化验证的是本示例工作负载遵守了选中 QP 约束，不代表 Device 会自动检查任意非法 QP 编号。

样例为每个逻辑 QP 预留分片，方便检查洞位对应的目标分片仍保持初值。业务可以把全部待传数据分配给已建立的 QP。例如启用 QP0 和 QP2 时，可以把连续数据切成两段，分别用 QP0 和 QP2 传输。数据偏移由业务决定，提交时仍使用原始逻辑 QP 编号。

不同对端 PE 的 kernel 按顺序启动，每次 quiet 并同步完成后才处理下一个对端 PE。各阶段设置 barrier，避免接收数据、结果校验和下一阶段的缓冲区重置发生竞争。

## 编译和执行

环境配置请参考[快速上手](../../docs/zh/quick_start.md)。

`run.sh` 需要 GNU `timeout`。环境变量 `DEMO_TIMEOUT` 设置整次运行的时间上限，单位为秒，须为正整数，默认 180。超时后先向进程组发送 `TERM`，10 秒后仍未退出则发送 `KILL`。

本示例仅在 `SOC_TYPE=Ascend950` 且 `ACLSHMEM_RELAY_SUPPORT=OFF` 时构建。

加载 CANN 的 `set_env.sh` 后，在仓库根目录构建直连版。单机运行时，脚本自动选择 loopback bootstrap 端口。

也可用 `bash scripts/build.sh -examples -soc_type Ascend950 -multi_link` 构建。两种构建均可使用下面的稀疏运行命令，按相同位图选择逻辑 QP。

```bash
bash scripts/build.sh -examples -soc_type Ascend950

# 双卡，Q=4，默认稀疏配置，重复 2 轮。
bash examples/udma_sparse_demo/run.sh -device_ids 0,1

# 三卡，使用非连续逻辑设备号。
bash examples/udma_sparse_demo/run.sh -device_ids 1,3,6

# 八卡，Q=8：访问所有对端 PE，覆盖不同位图、高编号 QP 和洞位。
bash examples/udma_sparse_demo/run.sh -pes 8 -qp_count 8

# Q=8，但每个对端 PE 仅使用 QP0。
bash examples/udma_sparse_demo/run.sh -device_ids 0,1 -qp_count 8 -plan qp0

# 默认全选与显式全选混用。
bash examples/udma_sparse_demo/run.sh -device_ids 0,1 -plan mixed

# 显式稠密对照。
bash examples/udma_sparse_demo/run.sh -device_ids 0,1 -plan full

```

可选参数：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `-device_ids` | 从 `0` 开始的连续逻辑设备 ID | 本机逻辑设备 ID，允许非连续编号，列表顺序对应本节点的 PE 顺序 |
| `-pes` | 显式指定的本机设备数，否则为 `2` | 全局 PE 总数。省略 `-device_ids` 时也决定本机使用的设备数 |
| `-fpe` | `0` | 本节点起始全局 PE 编号。多机的编号范围须覆盖所有全局 PE，且互不重叠。 |
| `-qp_count` | `4` | 本示例的逻辑 QP 数，仅接受 `4` 或 `8`。脚本和 C++ 入口均校验此范围。 |
| `-plan` | `sparse` | sparse / qp0 / dense / full / mixed |
| `-config` | `instance-instance` | process-process / process-instance / instance-process / instance-instance |
| `-layers` | `DEFAULT` | DEFAULT / MESH / CLOS / BOTH，输入不区分大小写 |
| `-iterations` | `2` | 1～100 轮，每轮执行三种传输 |
| `-ipport` | 单机自动选择本机端口 | 引导地址，格式为 `tcp://IPv4:PORT`。多机须共用一个所有 PE 均可访问的地址。 |

### 位图、配置来源和选层

`-plan` 决定每个对端 PE 启用哪些 QP，显式方案通过实例位图传入。`-config` 决定配置来源，前半段对应 `qp_num`，后半段对应 `qp_net_layer`。`process` 表示进程预设，`instance` 表示实例初始化属性。`-layers` 指定要请求的网络层。

#### QP 位图（`-plan`）

`-plan` 默认为 `sparse`。对每个对端 PE，按 `(self + peer) % 3` 选择逻辑 QP 编号。余数为 `0` 时选 `{0}`，为 `1` 时选 `{0, Q/2}`，为 `2` 时选 `{0, 1, Q-1}`。`self` 和 `peer` 分别是本地和对端 PE 的全局 PE 编号。以双卡、`qp_num=4` 为例，PE0 和 PE1 之间的余数为 1，两端都使用位图 `0x5`，只启用 QP0 和 QP2。

其他模式包括 `qp0`（只启用 QP0）、`full`（显式全选）、`dense`（省略位图，默认全选）和 `mixed`（混用默认全选和显式全选）。

#### 配置来源（`-config`）

| `-config` | `qp_num` 来源 | `qp_net_layer` 来源 |
| --- | --- | --- |
| `process-process` | 继承进程预设 Q | 进程 setter |
| `process-instance` | 继承进程预设 Q | 实例层数组 |
| `instance-process` | 实例指定 Q，覆盖进程预设 Q+1 | 进程 setter，继承实例有效范围内的条目 |
| `instance-instance` | 实例指定 Q | 实例层数组 |

#### 网络层选择（`-layers`）

`-layers MESH` 和 `-layers CLOS` 分别请求 MESH 和 CLOS。`BOTH` 为偶数 QP 请求 MESH、奇数 QP 请求 CLOS。用 `MESH` 或 `BOTH` 验证显式选层时，请选择同域且具备所请求路由的设备。需要在一次运行中验证两层时，使用 `full` 或 `dense`。稀疏计划只检查已建立 QP 的实际层。

跨域对端 PE 会忽略显式选层请求并使用 CLOS。样例严格比对已建立 QP 的请求层和实际层，因此对跨域 QP 请求 MESH 时会报层校验失败。跨域运行请使用 `-layers DEFAULT`，样例会打印实际层。

#### 组合示例

例如，`bash examples/udma_sparse_demo/run.sh -config process-instance -plan sparse -qp_count 8 -layers MESH` 从进程预设继承 Q=8，通过实例属性传入 MESH 选层策略和稀疏位图。使用 `-layers DEFAULT` 时走默认路由。

## 预期输出

检查每个 PE 的 QP 查询结果，以及每轮 PUT、GET、PUT_SIGNAL 和信号值校验是否通过。本节点所有 PE 完成操作并成功释放资源后，启动脚本应打印最终的 PASS 信息并以状态码 0 退出。例如，本节点有两个 PE 时，成功输出如下。

```text
[PASS] sparse UDMA demo: all 2 local PEs passed all checks
```

输出中的 `2` 表示本节点的 PE 数量。多机运行时，请逐台检查启动脚本的输出和退出状态码。

如果找不到可执行文件，启动脚本会以非零状态码退出，并输出以下提示。

```text
Build first: bash scripts/build.sh -examples -soc_type Ascend950
```

下表以设备 0 上的 PE 0 为例，每行表示一种独立的失败场景。`<status>` 表示接口返回的非零整数错误码。

| 失败阶段 | 输出示例 |
| --- | --- |
| SHMEM 初始化 | `[FAIL] pe=0 device=0: aclshmemx_init_attr failed, status: <status>` |
| 显式选层校验 | `[FAIL] pe=0 device=0: explicit layer mismatch on peer=1, q=0` |
| PUT_SIGNAL 信号校验 | `[FAIL] pe=0 device=0: signal mismatch: peer=1, q=0` |

如遇其他错误，请结合终端输出的错误信息和运行日志，判断失败发生在哪个阶段并排查原因。

## 常见问题（FAQ）

| 现象 | 排查方法 |
| --- | --- |
| 提示 `Build first` | 先加载 CANN 的 `set_env.sh`，再从仓库根目录执行上面的构建命令，确认已关闭中继模式。 |
| 提示 `explicit layer mismatch` | 根据日志中的 `peer` 和 `q` 找到对端 PE 和逻辑 QP 编号，检查直连路径是否支持请求的网络层。跨域运行时使用 `-layers DEFAULT`。 |
| 初始化超时 | 确认所有 PE 均已启动，检查引导端口是否被占用。多机运行时，各节点须通过 `-ipport tcp://IPv4:PORT` 指定同一个所有 PE 均可访问的地址。 |
