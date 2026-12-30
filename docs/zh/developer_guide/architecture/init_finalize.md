# SHMEM 初始化与终止流程

> 本文说明 SHMEM 初始化与终止的流程、参数与源码实现。除下文列出的对外接口外，其余函数为内部实现，用户不应直接调用。

**阅读建议**：快速了解读第一、二章；实现细节读第三、四章并对照 `src/host/init/shmem_init.cpp`；Default/UID **Config Store 控制面**（TCP 建链、KV 协议、socket 绑定）详见 [config_store_bootstrap.md](config_store_bootstrap.md)；查函数落点见第五章；排障见第六章。

---

## 一、概述

### 1.1 流程概要

各 PE 对称调用 `aclshmemx_init_attr` 完成初始化，对称调用 `aclshmem_finalize` / `aclshmemx_finalize` 完成终止。须满足：① 每个 PE 均参与 init/finalize；② 除 `my_pe` 外 init 参数一致；③ 各 rank 的 `aclshmem_malloc` / `aclshmem_free` 同序同大小。

初始化依次完成：

1. **Bootstrap（控制面，CPU）**：建立 rank 间连接（Config Store/TCP 或 MPI），通过内部 `barrier` / `allgather` 交换建堆元数据并同步进度。
2. **HYBM 建堆（数据面，NPU）**：`reserve_heap` 预留 GVA，`setup_heap` 分配内存、交换 slice/entity 并 `mmap`。此后同序同大小 `malloc` 时堆内偏移一致，可进行 `aclshmem_putmem` / `aclshmem_getmem` 等 RMA。
3. **子模块就绪**：堆分配器、team、signal、平台同步等完成，应用可调用 SHMEM API。

终止按相反顺序释放：子模块 → remove/release 对称堆 → `finalize_device_state` → `release_aclshmem_entity` → ACL stream → **`aclshmemi_control_barrier_all`（控制面集合同步）** → Bootstrap → `init_manager`。

Bootstrap 内部 `barrier` 用于 init/finalize 控制流程，不同于运行期 `aclshmem_barrier`（team 级业务同步）。多 instance 时 `init_manager`、HYBM 全局初始化、Config Store 由引用计数共享，最后一个 instance finalize 后释放。

### 1.2 核心概念

| 概念 | 说明 |
|------|------|
| **PE / rank** | 参与 SHMEM 的进程；`my_pe` 为本 PE 编号（从 0 起），`n_pes` 为 PE 总数。 |
| **对称堆** | 各 PE 各有一块等长堆；同序同大小的 `malloc` 得到相同堆内偏移。 |
| **Bootstrap** | init 阶段主机侧通信层，用于建链、交换元数据、保证 `malloc` 顺序一致。 |
| **HYBM** | 底层混合内存库；**entity** 为内存域句柄，**slice** 为物理内存，**GVA** 为预留虚拟地址。 |
| **instance** | 同一进程内多套 SHMEM 上下文（`instance_id`，默认 0）。 |
| **host / device state** | host 维护 `g_state`；算子读同步到 NPU 元数据区的 device 副本。 |

### 1.3 典型用法

**UID 模式**（无 MPI、不写 `ip_port`）：

```bash
rank 0: aclshmemx_get_uniqueid(&uid)          // 约定 rank 0 生成，见 examples/init
rank 0: 广播 uid                              // 库不负责广播
各 rank: aclshmemx_set_attr_uniqueid_args(my_pe, n_pes, heap_size, &uid, &attr)
各 rank: aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr)
各 rank: aclshmem_finalize()
```

**MPI 模式**：`aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_MPI, &attr)`；`comm_args` 为 `MPI_Comm*`（`nullptr` 即 `MPI_COMM_WORLD`）。`attr` 中的 `my_pe` / `n_pes` 须与 `MPI_Comm_rank` / `MPI_Comm_size` 一致（二者分别写入 `g_state` 与 Bootstrap 句柄，不一致会导致后续行为异常）。

**Default 模式**（已知 rank 0 地址）：

```bash
各 rank: attr.ip_port = "tcp://rank0_host:port", 并填 my_pe / n_pes / local_mem_size
各 rank: aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr)
各 rank: aclshmem_finalize()
```

完整样例见 `examples/init`。多 instance 见 [multi_instance.md](../../user_guide/multi_instance.md)。

同步阈值通过 `timeout_config.sync_timeout_us` 配置，类型为 `uint32_t`，单位为微秒。0 表示未指定：首次关闭超时检测，后续实例继承进程冻结值。生效值经每实例 extra context 中的内部设备配置区传递，公开设备状态结构不增加字段；设备按当前实例读取。最后一个实例释放后恢复关闭状态。

### 1.4 初始化状态

| `aclshmemx_init_status()` | 含义 |
|---------------------------|------|
| `ACLSHMEM_STATUS_NOT_INITIALIZED` | `is_aclshmem_created == false` |
| `ACLSHMEM_STATUS_SHM_CREATED` | 实例尚不可用。初始化或清理尚未完成，heap 可能未完整创建。 |
| `ACLSHMEM_STATUS_IS_INITIALIZED` | 可调用 `aclshmem_malloc`、RMA、team 等 |

同一 `instance_id` 不可重复 init：`setup_heap` 置 `is_aclshmem_created = true` 后不得再次调用 `aclshmemx_init_attr`。

### 1.5 终止约束

正常退出时，所有 PE 等待该实例的 device kernel 和 stream 完成，再对称调用 finalize。退出后的实例需要重新初始化才能使用。

当本次初始化返回失败时，先选回目标实例并调用 `aclshmemx_init_status()`。若返回 `ACLSHMEM_STATUS_SHM_CREATED`，在本地调用 `aclshmem_finalize()` 完成回滚，再重新初始化。若目标实例已不存在或状态是 `ACLSHMEM_STATUS_NOT_INITIALIZED`，可直接重试初始化。若状态仍是 `ACLSHMEM_STATUS_IS_INITIALIZED`，说明目标实例仍在使用，例如本次调用是被拒绝的重复初始化。

部分 PE 失联时，存活 PE 可以对使用非 MPI bootstrap 的目标实例调用 `aclshmemx_abort()`。调用方先停止相关设备工作，确保所有在途操作及其他 PE 均不再访问该实例的 heap，并保持该实例所在设备的 context 为当前 context。将选择实例和 abort 作为一组操作，与使用或切换当前实例的其他 Host 操作串行化。

```c
int abort_instance(uint64_t instance_id)
{
    int status = aclshmemx_instance_ctx_set(instance_id);
    return status == ACLSHMEM_SUCCESS ? aclshmemx_abort() : status;
}
```

Abort 强制销毁实例的默认 stream，执行本地清理后返回调用者。进程及其他实例可继续使用。总耗时取决于本地资源清理。可重试的失败阶段见 `aclshmemx_abort()` 的 API 注释。

#### 动态元数据清理与重试

调用 `aclshmem_finalize` 或 `aclshmemx_finalize` 前，先按各通信操作的完成要求结束所有使用该实例的任务，并确保当前设备及 ACL Context 与初始化时一致（作为调用前置条件）。动态模式的最后一个实例在释放元数据前会同步当前设备，因此可能等待该设备上的其他任务。

如果当前设备不正确，或设备同步、清除设备侧元数据地址、释放元数据内存失败，反初始化会返回错误，元数据分配可能仍被保留。恢复到初始化所用的设备及 ACL Context 后，按实例状态区分后续操作：

- **集体 finalize 失败且实例仍保留**（`aclshmemx_init_status()` 为 `ACLSHMEM_STATUS_SHM_CREATED`）：不能直接对同一 `instance_id` 重新调用 init；所有 PE 必须先对该实例重试 finalize，直到返回成功后再重新 init。
- **abort 清理失败且实例仍保留**：切回原实例并重试 `aclshmemx_abort()`。
- **初始化失败且本地回滚未完成**：对原实例调用本地 finalize 以重试回滚。
- **已无存活实例、仅残留待清理元数据**：再次调用 finalize 或开始下一次 init 时，SHMEM 会先重试待清理的元数据。即使 `aclshmemx_init_status()` 表明实例已退出初始化状态，也应以清理调用的返回值判断结果。

---

## 二、对外接口速览

### 初始化

| 接口 | 说明 |
|------|------|
| `aclshmemx_get_uniqueid` | 约定 rank 0 调用；生成 UID（含 `addr`、`magic`）。 |
| `aclshmemx_set_attr_uniqueid_args` | `(my_pe, n_pes, local_mem_size, uid, attr)`。 |
| `aclshmemx_init_attr` | 主入口，所有 PE 对称调用。 |
| `aclshmemx_init_status` | 查询初始化阶段。 |
| `aclshmemx_instance_ctx_get` / `set` | 多 instance 获取/切换上下文。 |
| `aclshmem_info_get_version` / `get_name` | 库版本与名称。 |

### 终止

| 接口 | 说明 |
|------|------|
| `aclshmem_finalize` | 正常退出时集体释放当前活动实例，也用于完成待处理的本地初始化回滚。 |
| `aclshmemx_finalize` | 选择 `instance_id` 并执行相同的清理。 |
| `aclshmemx_abort` | 仅清理当前活动的本地实例，无需其他 PE 参与。 |
| `aclshmemx_resume` | 各 PE 集体恢复所选实例的数据通道。 |

### 算子内辅助

| 接口 | 说明 |
|------|------|
| `util_get_ffts_config` / `util_set_ffts_config` | Atlas A2系列产品/Atlas A3系列产品算子内 FFTS 基址；Ascend 950PR&950DT系列产品可不调用（§3.3.7.4）。 |

### 初始化前可选配置

| 接口 | 说明 |
|------|------|
| `aclshmemx_set_config_store_tls_key` / `aclshmemx_set_conf_store_tls` | Config Store TLS 配置。 |

---

## 三、初始化详解

### 3.1 总览

入口为 `aclshmemx_init_attr`（`shmem_init.cpp`，互斥锁保护）。下图与下表对应 §3.3 各步；细节见 §3.2（参数）与 §3.3（分步）。

![image](figures/initialization/init_attr_detailed_flow.png)

| 步骤 | 源码调用 | 文件 |
|------|----------|------|
| 1 多实例 | `aclshmemi_instance_ctx_create` → `aclshmemx_instance_ctx_set_impl` | `shmem_init.cpp` |
| 2 校验 | `aclshmemx_init_status`（须 `NOT_INITIALIZED`）→ `set_log_level` → `check_attr` → `decode_runtime_config` + `apply_runtime_config` | `shmem_init.cpp` |
| 3 Bootstrap | `aclshmemi_bootstrap_init` | `shmemi_bootstrap.cpp` |
| 4 State | `aclshmemi_state_init_attr` | `shmem_init.cpp` |
| 5 Backend | `new aclshmemi_init_backend()`（`g_init_manager_count++`） | `shmem_init.cpp` |
| 6 堆 | `bind_aclshmem_entity` → `init_device_state` → `reserve_heap` → `setup_heap` | `shmem_init_backend.cpp` |
| 7 子模块 | `memory_manager_initialize` →（可选 `reserve_heap(HOST)`）→ `aclshmemi_signal_init` → `aclshmemi_team_init` → `aclshmemi_sync_init` | `shmem_init.cpp` 等 |
| 8 收尾 | `is_aclshmem_initialized = true` → `prof_util_init` → `update_device_state` → `aclshmemi_control_barrier_all` | `shmem_init.cpp` |

`setup_heap` 末尾 `is_aclshmem_created = true`；步骤 8 开头 `is_aclshmem_initialized = true`。`instance_id != 0` 首次创建失败时，scope guard 调用 `aclshmemi_instance_ctx_destroy(id)`；进入 init 时状态须为 `ACLSHMEM_STATUS_NOT_INITIALIZED`。

### 3.2 参数与 Bootstrap

各 PE 在 `aclshmemx_init_attr_t` 中填写 `my_pe`、`n_pes`、`local_mem_size`，并选择 Bootstrap 模式。库实际映射 `local_mem_size + ACLSHMEM_EXTRA_SIZE`（`g_state.heap_size`）。

**Bootstrap 模式**

| 模式 | 需准备 |
|------|--------|
| `ACLSHMEMX_INIT_WITH_DEFAULT` | 合法 `ip_port`，或 fallback 到 UID |
| `ACLSHMEMX_INIT_WITH_UNIQUEID` | rank 0 生成 UID 并广播 |
| `ACLSHMEMX_INIT_WITH_MPI` | 组内通信域的 `MPI_Comm*`（`MPI_COMM_WORLD`、`MPI_COMM_SELF` 或应用创建的子组）；`nullptr` 表示 `MPI_COMM_WORLD`。自定义通信域要求应用先初始化 MPI。域内全体成员须参与，`attr.my_pe`/`n_pes` 须与该通信域的 rank/size 一致。bootstrap 插件在集合操作前拒绝组间通信域 |

Default/UID 走 `aclshmem_bootstrap_config_store.so`；MPI 走 `aclshmem_bootstrap_mpi.so`。

![image](figures/initialization/bootstrap_modes_comparison.png)

*图：`aclshmemi_bootstrap_init` 按 `bootstrap_flags` 三分支选择插件；Default 先校验 `ip_port`，无效时 fallback 到 UID。*

Default / UID 选定 `aclshmem_bootstrap_config_store.so` 后，各 PE 的 CPU 进程以 PE 0 为中心建立星型连接。PE 0 运行 `AccStoreServer` 维护全局键值表，各 PE（含 PE 0）经同一 `ConnectToPeerServer` 建 client；`SmemNetGroupEngine` 在键值表上实现 init 阶段的 `barrier` / `allgather`。该控制面建链与后续 NPU 对称堆（HYBM `exchange_slice`）相互独立。

> **深入阅读**：[config_store_bootstrap.md](config_store_bootstrap.md) 基于源码详解 Config Store 分层、**监听/连接的 IP:port**、Acclink 握手、KV 消息帧格式与 barrier/allgather 键协议（仅 CPU 控制面，不涉及 NPU）。

![image](figures/initialization/connection_between_ranks.png)

*图：Default/UID 模式下以 PE 0 为中心的星型拓扑；**含 PE 0 client** 在内的各 PE 均经 `ConnectToPeerServer` 连向 PE 0 listener。*

UID 的 `addr` 来自 `SHMEM_UID_SESSION_ID` 或 `SHMEM_UID_SOCK_IFNAME`；`magic` 为随机通信域标识符。全体 rank 的 UID 须字节级一致。

**超时参数**

| 参数 | 含义 | 单位 / 说明 |
|------|------|-------------|
| `shm_init_timeout` | Default / UID 模式下各 PE 连接 rank 0 时的建链重试设置 | 整数秒，默认 120 秒，有效范围为 1 至 2147483 秒（含两端） |
| `control_operation_timeout` | Default / UID 模式下，barrier 和 allgather 每次从 Config Store 读取键值时的等待时限 | 整数秒，默认 120 秒，有效范围为 1 至 2147483 秒（含两端） |
| Acclink 收包 | `ACC_LINK_RECV_TIMEOUT` | 秒（1800，常量） |

TCP 连接和随后的握手没有共用的截止时间，实际建链耗时可能超过 `shm_init_timeout` 配置的秒数。

Config Store 的每次读取单独计时，整个集合操作可能耗时超过 `control_operation_timeout`。MPI 模式直接调用 MPI 的 barrier 和 allgather，这两项操作的等待时间由 MPI 控制。

**`aclshmemx_init_attr_t` 关键字段**

| 字段 | 说明 |
|------|------|
| `my_pe` / `n_pes` | 本 PE 编号与 PE 总数，`0 <= my_pe < n_pes` |
| `local_mem_size` | 每 PE 用户堆大小 |
| `ip_port` | Default：`tcp://host:port` 或 `tcp6://[host]:port`，端口 > 1024 |
| `comm_args` | Default/UID：`aclshmemx_uniqueid_t*`；MPI：`MPI_Comm*` |
| `instance_id` | 多 instance 标识，默认 0 |
| `option_attr.version` | 属性布局判别（头文件默认成员初始化写入 `0x00030200`，格式 3 / 512 字节；勿整体覆盖 `option_attr`，见 §3.3.2） |
| `option_attr.data_op_engine_type` | 传输通路位或（见下表） |
| `option_attr.shm_init_timeout` | TCP 建链重试设置，取值见上方超时参数表 |
| `option_attr.control_operation_timeout` | Config Store 单次读取的等待时限，取值见上方超时参数表 |
| `option_attr.sockFd` | rank 0 预绑定 socket |
| `runtime_config.udma_shared_jetty` | UDMA shared jetty 三态开关（`ACLSHMEM_CONFIG_DEFAULT/DISABLED/ENABLED`），进程级配置，见 §3.3.2 |
| `runtime_config.sdma_qp_num / udma_qp_num / rdma_qp_num` | 本次初始化请求的 QP 数，0 继承进程预设值 |
| `runtime_config.reserved` | 8 个预留槽，必须全零 |
| `timeout_config.struct_size` | 独立超时配置大小，当前为 64；值初始化自动填写 |
| `timeout_config.sync_timeout_us` | 同步阈值，微秒；0 未指定，首次关闭，后续继承冻结值 |
| `timeout_config.reserved` | 14 个预留槽，必须全零 |
| `reserved` | 33 个 `uint64_t` 通用预留槽（264 字节），必须全零；在支持的 64 位平台上，总大小 512 字节、对齐 8 字节 |

**传输通路标志**

| 标志 | 通路 |
|------|------|
| `ACLSHMEM_DATA_OP_MTE` | MTE |
| `ACLSHMEM_DATA_OP_SDMA` | SDMA |
| `ACLSHMEM_DATA_OP_ROCE` | RDMA |
| `ACLSHMEM_DATA_OP_UDMA` | UDMA |

`setup_heap` 后 `reach_info_init` 写入 `topo_list`，供 RMA 选路。

**Config Store 结构**（Default/UID，概要）

`aclshmemi_bootstrap_init` → `dlopen` → `plugin_init` → `init_config_store` → `init_group_engine`，填充 `g_boot_handle.barrier` / `allgather`。socket 绑定、连接目标、消息校验等细节见 [config_store_bootstrap.md](config_store_bootstrap.md)。

| 层次 | 职责 |
|------|------|
| `TcpConfigStore` | 各 rank client，`Get`/`Set`/`Add`/`Append` |
| `AccStoreServer`（rank 0） | 全局键值表 |
| `Acclink` | TCP 建链、握手（`AccConnReq` 含 `rankId`，magic/version 校验）、可选 TLS |
| `SmemNetGroupEngine` | 键值上实现 `GroupBarrier` / `GroupAllGather` |

rank 0 `CreateStore(..., isServer=true)` 监听。各 PE client 的 `shm_init_timeout` 默认均为 120 秒。多 instance 共享 `g_store_ref` 引用计数。Bootstrap `barrier` 用于 `exchange_slice` 同步与 `aclshmem_malloc` 同序约束。

**运行时产物**：`libshmem.so`、`libshmem_utils.so`、`aclshmem_bootstrap_config_store.so`、`aclshmem_bootstrap_mpi.so`。

### 3.3 分步说明

以下按 §3.1 调用序展开。

#### 3.3.1 多实例上下文

同一进程可通过 `instance_id` 维护多套 SHMEM 上下文。多 instance 共享 `init_manager` 与 HYBM 全局初始化，各有独立堆与 Bootstrap 句柄。

- `aclshmemi_instance_ctx_create`（仅 `instance_id != 0`）
- MPI bootstrap 跳过 TCP 选端口，包括 `comm_args == nullptr` 的情况。DEFAULT/UID bootstrap 在 `instance_id != 0` 且（`ip_port` 非空 **或** `comm_args == nullptr`）时调用 `aclshmemi_instance_port_selection`：URL 模板端口须为 **0**，按 `SHMEM_INSTANCE_PORT_RANGE` 填入 `start_port + instance_id`；纯 UID（`ip_port` 为空且 `comm_args` 有效）跳过
- `aclshmemx_instance_ctx_set_impl` 切换 `g_state`、`g_boot_handle` 等

详见 [multi_instance.md](../../user_guide/multi_instance.md)。

#### 3.3.2 配置校验

- `aclshmemx_init_status()` 须为 `ACLSHMEM_STATUS_NOT_INITIALIZED`（`is_aclshmem_created == false`），禁止重复 init
- `aclshmemx_set_log_level(ERROR_LEVEL)`；`SHMEM_LOG_LEVEL` 可覆盖
- `check_attr` 校验 PE 范围、`local_mem_size` 和 `data_op_engine_type` 位掩码。
- 所有模式均要求 `shm_init_timeout` 和 `control_operation_timeout` 非零。UID 和 Default（含 UID 回退）还要求两者均不超过 2147483 秒。违反上述条件时，初始化在进入 Bootstrap 前返回 `ACLSHMEM_INVALID_VALUE`。
- `decode_runtime_config`：按 `option_attr.version` 判别属性布局——历史值 {0, 0x00010018, 0x00010078, 0x000100B8, 0x00010200} 按 120 字节旧前缀解释（runtime_config 视为全 DEFAULT），`0x000200B8` 读旧 184 字节布局，读取 runtime_config 中的 shared jetty、QP 数及可选的稀疏 QP 配置，并要求 8 个保留字全零；`0x00030200` 读当前 512 字节布局（包含 64 字节 `timeout_config`），校验三态枚举、`struct_size`、两组配置 reserved 及尾部 33 个通用预留槽全零，已有字段偏移不变。旧布局不读取新尾部，其余布局拒绝（`INVALID_PARAM`）。预留槽可维持将来布局大小，旧库仍会拒绝其不认识的非零配置，不保证新应用对旧库的前向兼容
- `apply_runtime_config`：三态合并进 `g_udma_qp_config.sharedJettyEnabled`（冻结期显式冲突返回 `NOT_SUPPORTED`，DEFAULT 采纳冻结值）；生效开启时按需加载 libhcomm 并校验 channel config API，缺失则 `NOT_SUPPORTED`

#### 3.3.3 Bootstrap 加载

- `aclshmemi_bootstrap_init`：`dlopen` → `plugin_init` → `is_bootstrapped = true`
- 模式分支见 §3.2

#### 3.3.4 State 初始化

- `aclshmemi_state_init_attr`：`g_state.mype` / `npes` / `heap_size`；`aclrtCreateStream` → `default_stream`

#### 3.3.5 Backend

- `g_init_manager_count++`；`init_manager == nullptr` 时 `new aclshmemi_init_backend()`，否则复用已有实例
- `-mssanitizer` 构建且以 `mssanitizer --` 运行时，可向检测工具注册元数据区与堆 GVA

#### 3.3.6 Entity 与对称堆

调用链：`bind_aclshmem_entity` → `init_device_state` → `reserve_heap` → `setup_heap`。

![image](figures/initialization/memory_heap_initialization.png)

##### 3.3.6.1 `bind_aclshmem_entity`

在 `entity_map_` 登记 `entity_member`，绑定 init 参数、`g_state`、Bootstrap 句柄、device state 镜像。

##### 3.3.6.2 `init_device_state`

- `hybm_init_count == 0` 时 `hybm_init`，映射元数据区（约 32MB，非用户堆）
- `hybm_init_count++`；最后一个 finalize 时 `hybm_uninit`
- `aclshmemi_control_barrier_all()`

##### 3.3.6.3 `reserve_heap`

1. `create_entity` → `hybm_create_entity`（`HYBM_ROLE_PEER`）
2. `hybm_reserve_mem_space` → `hbm_gva`
3. （可选）MSTX 注册 GVA

##### 3.3.6.4 `setup_heap`

1. `hybm_alloc_local_memory` → slice
2. `exchange_slice`：`hybm_export` → `allgather` → `hybm_import` → `barrier`
3. `exchange_entity`：流程同 `exchange_slice`；`hybm_export` 返回 `descLen == 0` 时跳过 allgather/import
4. `hybm_mmap`
5. 分配 `p2p_*` / `rdma_*` / `sdma_*` 堆基址数组（UDMA 复用 P2P）
6. `reach_info_init` → `topo_list`
7. `heap_base = hbm_gva + ALIGN_UP(heap_size, ACLSHMEM_HEAP_ALIGNMENT_SIZE) * my_pe`
8. `is_aclshmem_created = true`

##### 3.3.6.5 host/device state 同步

算子读 device 元数据区副本。`update_device_state()` 拷贝 `g_state` → `entity_device_state`，保留 heap 基址指针，再 `hybm_set_extra_context`。

![image](figures/initialization/host_device_state_sync.png)

#### 3.3.7 子模块

##### 3.3.7.1 共享内存管理器

在 `heap_base` 上 first-fit 管理对称堆；每次 `aclshmem_malloc` / `aclshmem_free` 后 `aclshmemi_control_barrier_all`。

- `memory_manager_initialize(heap_base, heap_size)`；DEBUG 模式检 `is_alloc_size_symmetric`
- d2h：init 时 `reserve_heap(HOST_SIDE)`；首次 host malloc 时 lazy `setup`

![image](figures/initialization/memory_manager_initialization.png)

*图：对称堆上的 first-fit 分配器；`aclshmem_malloc` 按 First Fit 切分空闲块，`aclshmem_free` 归还并合并相邻空闲块。*

各 rank 还须保持**相同顺序、相同大小**的 `malloc`/`free`，才能保证堆内偏移对称。下图对比合法与非法的分配模式：

![image](figures/initialization/malloc.png)

*图：对称堆内偏移对齐示意（正确 vs 错误），非 malloc 调用序列图。*

##### 3.3.7.2 Signal

- `aclshmemi_signal_init`：`aclshmem_malloc(512)` → `signal_addr`；清零 `ACLSHMEM_SIGNAL_SIZE`（8 字节）

##### 3.3.7.3 Team

- `aclshmemi_team_init`：`ACLSHMEM_TEAM_WORLD`；`team_pool`；`sync_pool` / `sync_counter`；`core_sync_*`

![image](figures/initialization/team_management_initialization.png)

*图：卡间/核间 Sync Counter 与 Sync Pool 状态结构；`team_pool` 等见上文列表。*

详见 [teams.md](../../user_guide/teams.md)。

##### 3.3.7.4 同步（FFTS）

| 平台 | 行为 |
|------|------|
| Atlas A2系列产品/Atlas A3系列产品 | init 时 `rtGetC2cCtrlAddr`；算子入口 `util_set_ffts_config(util_get_ffts_config())` |
| Ascend 950PR&950DT系列产品 | 不定义 `FFTS_CONFIG`；由 team 同步池完成 barrier |

![image](figures/initialization/sync_management_initialization.png)

##### 3.3.7.5 收尾

`is_aclshmem_initialized = true` → `prof_util_init` → `update_device_state` → `aclshmemi_control_barrier_all` → 释放 scope guard

---

## 四、终止（Finalize）详解

### 4.1 总览

`aclshmem_finalize` / `aclshmemx_finalize` 按与 init 相反的顺序释放资源。多 instance 时 `init_manager`、`hybm_init`、`g_store_ref` 由引用计数管理。

| 接口 | 行为 |
|------|------|
| `aclshmem_finalize()` | finalize 当前活动 instance |
| `aclshmemx_finalize(id)` | 目标非当前活动时先 `aclshmemx_instance_ctx_set_impl(id)` |

![image](figures/initialization/shmem_finalize_flow.png)

*图：`aclshmemi_finalize_impl` 顺序；在 `aclshmemi_bootstrap_finalize` 前经 `aclshmemi_control_barrier_all` 做 Config Store 控制面同步。*

### 4.2 执行顺序

经 `aclshmemi_finalize_impl`（mutex 保护）：

1. （必要时）`aclshmemx_instance_ctx_set_impl`
2. `aclshmemi_team_finalize` → `aclshmemi_signal_finalize` → `memory_manager_destroy`
3. `remove_heap` → `release_heap` → `finalize_device_state` →（可选 host）→ `release_aclshmem_entity`
4. `aclrtSynchronizeStream` → `aclrtDestroyStream`
5. **`aclshmemi_control_barrier_all`** — 经 Config Store `GroupBarrier` 同步，**全体 PE 均进入 finalize 并到达此点后**，才允许拆 Bootstrap（见 [config_store_bootstrap.md §11](config_store_bootstrap.md#十一finalize)）
6. `aclshmemi_bootstrap_finalize`（`g_store_ref--`，归零时 `DestroyStore`）
7. `g_init_manager_count--`，归零 `delete init_manager`
8. `is_aclshmem_initialized = false`；`aclshmemi_instance_ctx_destroy`（`instance_id == 0` 为 no-op）

`init_manager == nullptr` 时直接清标志并销毁 instance ctx。MPI 模式仅 SHMEM 内部调用了 `MPI_Init` 时 finalize 才 `MPI_Finalize`。

### 4.3 多 instance

- 各 instance 独立 finalize；全局资源由最后一个 instance 释放
- 非 0 instance 的 team 能力受限（如无 split）
- 推荐使用 `aclshmemx_finalize(instance_id)`

---

## 五、函数与文件索引

### 5.1 对外 API

| API | 文件 |
|-----|------|
| `aclshmemx_init_attr` / `aclshmem_finalize` / `aclshmemx_finalize` | `src/host/init/shmem_init.cpp` |
| `aclshmemx_get_uniqueid` / `set_attr_uniqueid_args` / `init_status` / `instance_ctx_*` | `src/host/init/shmem_init.cpp` |
| `aclshmem_malloc` / `aclshmem_free` | `src/host/mem/shmem_mm.cpp` |

### 5.2 初始化关键内部函数

| 函数 | 文件 |
|------|------|
| `check_attr` / `aclshmemi_state_init_attr` | `shmem_init.cpp` |
| `aclshmemi_bootstrap_init` | `shmemi_bootstrap.cpp` |
| `bind_aclshmem_entity` / `init_device_state` / `reserve_heap` / `setup_heap` | `shmem_init_backend.cpp` |
| `exchange_slice` / `exchange_entity` / `update_device_state` | `shmem_init_backend.cpp` |
| `memory_manager_initialize` | `shmem_mm.cpp` |
| `aclshmemi_signal_init` / `aclshmemi_team_init` / `aclshmemi_sync_init` | `shmem_init.cpp` 等 |
| `aclshmemi_control_barrier_all` | `shmem_init_backend.cpp` |

### 5.3 Finalize 关键内部函数

| 函数 | 文件 |
|------|------|
| `aclshmemi_finalize_impl` | `shmem_init.cpp` |
| `aclshmemi_control_barrier_all`（finalize 中，Bootstrap 前） | `shmem_init.cpp` / `shmem_init_backend.cpp` |
| `aclshmemi_team_finalize` / `aclshmemi_signal_finalize` | `shmem_team.cpp` / `shmem_init.cpp` |
| `memory_manager_destroy` | `shmem_mm.cpp` |
| `remove_heap` / `release_heap` / `finalize_device_state` / `release_aclshmem_entity` | `shmem_init_backend.cpp` |
| `aclshmemi_bootstrap_finalize` | `shmemi_bootstrap.cpp` |

### 5.4 模块级文件

| 模块 | 文件 |
|------|------|
| Bootstrap 插件 | `src/host/bootstrap/shmemi_bootstrap_config_store.cpp`、`shmemi_bootstrap_mpi.cpp` |
| Config Store / Acclink | 见 [config_store_bootstrap.md §十三](config_store_bootstrap.md) |
| HYBM meta | `src/host/entity/mem_entity_def.h` |

---

## 六、常见问题

| 现象 | 处理 |
|------|------|
| init 卡在连 rank 0 | 确认 rank 0 已监听，并检查各 PE 到 `ip_port` 或 UID `addr` 的连通性。若 rank 0 启动较晚，可在 §3.2 的有效范围内增大 `shm_init_timeout`（默认 120 秒）。详见 [Config Store 超时说明](config_store_bootstrap.md#101-超时汇总)。 |
| barrier/allgather 超时 | 确认所有 rank 均已进入同一轮集合操作。使用 Default / UID 模式时，若各 rank 到达时间相差较大，可在 §3.2 所列范围内增大 `control_operation_timeout`（默认 120 秒）。详见 [Config Store 集合操作 §九](config_store_bootstrap.md#九smemnetgroupenginebarrier-与-allgather)。 |
| UID 握手失败 | 确认 UID 字节级一致、`magic` 已广播 |
| finalize barrier 超时 / 卡住 | 确认全体 PE 均已调用 `aclshmem_finalize`。Default / UID 模式的 finalize barrier 沿用初始化时设置的 `control_operation_timeout`。详见 [Config Store 的 finalize 流程](config_store_bootstrap.md#十一finalize)。 |
| 不可重复 init | 先 finalize 再 init |
| RMA 地址异常 | 各 rank `malloc`/`free` 同序同大小（见 `malloc.png`） |
| 仅 rank 0 调 init | 每个 PE 均须 `aclshmemx_init_attr` |
| 多 instance 端口冲突 | `SHMEM_INSTANCE_PORT_RANGE`，模板端口写 **0** |
| Atlas A2系列产品/Atlas A3系列产品 barrier 异常 | 算子入口 `util_set_ffts_config(util_get_ffts_config())` |

## 七、数据通道恢复

`aclshmemx_resume(ACLSHMEMX_RESUME_RECONNECT)` 在保留进程、WORLD、Bootstrap 和对称堆地址的前提下重建支持的数据通道。调用前，上层必须停止 WORLD 的新提交，确认旧计算、DMA、网络重试和远端写入不再访问实例，并保证保留的内存映射有效。各 PE 应以相同顺序选中相同实例并调用；进程内多线程必须将实例选择与恢复及其他当前实例操作一起串行化。

成功后，对称分配及原有 team 可继续使用。业务负责恢复应用数据并决定需要重放的操作。全部 PE 和相关实例、通信库均恢复成功后，上层才能恢复提交。失败后保持停发，各 PE 对受影响的已初始化实例执行 finalize。当前 `KEEP_LINK` 为保留值并返回 `ACLSHMEM_NOT_SUPPORTED`；启用 SDMA 的实例不支持 RECONNECT，包括混合配置及 Ascend 950 仅使用 SDMA 进行 CMO 的情况。ROCE 仅支持实例 0；多 PE 的 UDMA/ROCE 需要库管理的 HBM 堆，且不能使用用户提供的设备堆或已分配的 host 堆。具体引擎还受平台和构建配置限制。

可用引擎取决于平台和构建配置。A2 使用 Ascend910B 后端；A3 在配置为 Ascend910B 时使用相同后端。Ascend 950 构建可启用 UDMA 和 RDMA 后端。各产品及后端配置仍须分别进行真机验证，使用相同构建后端不代表 A3 已验证。RDMA + UDMA 混合配置沿用现有建连逻辑，单 PE 在某个后端建连失败时仍存在集合调用错序风险。
