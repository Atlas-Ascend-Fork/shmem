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

```bash
# 在 shmem/ 目录构建
bash scripts/build.sh -clean -examples -soc_type Ascend950

# 默认 2 PE
bash examples/udma_multi_sge/run.sh

# 指定 PE 数（不超过本机可用 NPU 数）
bash examples/udma_multi_sge/run.sh -pes 4 -gnpus 4
```

成功时每个 PE 输出 `[INFO] check transport result success, pe=<id>` 和 `[INFO] [SUCCESS] demo run success in pe <id>`。

命令行参数：

```text
udma_multi_sge <n_pes> <pe_id> <ipport> <g_npus> <f_pe> <f_npu>
```

缺少选项值时会打印用法并返回非零。

## 接口摘要

```cpp
// put：本地多段 -> 远端连续
template <typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ...>
ACLSHMEM_DEVICE void aclshmemx_udma_put_nbi(
    __gm__ T* dst, __gm__ const aclshmemx_sge_t* src_sges, __ubuf__ uint8_t* wqe_buf,
    uint32_t sge_count, int pe, uint32_t sync_id = 0);

// get：远端连续 -> 本地多段
ACLSHMEM_DEVICE void aclshmemx_udma_get_nbi(
    __gm__ const aclshmemx_sge_t* dst_sges, __gm__ T* src, __ubuf__ uint8_t* wqe_buf,
    uint32_t sge_count, int pe, uint32_t sync_id = 0);

// put + 远端 signal
ACLSHMEM_DEVICE void aclshmemx_udma_put_signal_nbi(
    __gm__ T* dst, __gm__ const aclshmemx_sge_t* src_sges, uint32_t sge_count,
    __gm__ uint64_t* sig_addr, uint64_t signal, int pe, __ubuf__ uint8_t* buf, uint32_t sync_id = 0);
```

SGE 类型：

```cpp
struct aclshmemx_sge_t {
    uint64_t addr;      // 本地段 GM 地址
    uint32_t len;       // 段长度（字节）
    uint32_t reserved;  // 必须为 0
};
```

约束：

- `sge_count` 为条目数：put 为 1..13、get 为 1..6、put_signal 为 1..11；每个条目的 `len` 必须大于 0，零长度 SGE 不支持；所有段长度之和不超过 `256 * 1024 * 1024` 字节。
- SGE 数组必须位于 Global Memory，并在调用期间保持稳定；调用返回后描述符可复用。
- `PIPE_MTE3` 的 UB scratch 需 32 B 对齐且至少 256 B，调用返回后可复用；`PIPE_S` 忽略该参数。
- 发起方（put 的数据源、get 的目的端）在读取数据或复用缓冲前调用 `aclshmemx_udma_quiet(pe)`；接收方按 signal 协议消费数据。
- `pe` 必须是已建立 UDMA 连接的有效远端 PE，且不能是当前 PE。
- 正常运行时路径依赖上述前置条件，不承诺拒绝非法输入；仅在启用设备调试检查时诊断并终止。
