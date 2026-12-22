# Multi-SGE RMA Sample

## Version and Platform Support

Ascend 950PR&950DT products only; CANN 9.1.0 or later.

## Overview

This sample demonstrates the multi-SGE (Scatter-Gather Entry) overloads of the low-level UDMA RMA APIs:

- `aclshmemx_udma_put_nbi`: gathers local segments in SGE array order into one contiguous remote region.
- `aclshmemx_udma_get_nbi`: scatters one contiguous remote region into local segments in SGE array order.
- `aclshmemx_udma_put_signal_nbi`: performs the same gather write and updates a remote signal word in one WQE.

Each PE owns three non-contiguous local segments (lengths `{32, 16, 24}` B, stride 64 B) and runs put / get / put_signal against every other PE. The host validates data bytes, gap guards and the signal value.

The sample uses the default `PIPE_MTE3` path with 256 B of UB scratch.

## Usage

```bash
# Build in the shmem/ directory
bash scripts/build.sh -clean -examples -soc_type Ascend950

# Default: 2 PEs
bash examples/udma_multi_sge/run.sh

# Set the PE count (must not exceed the usable NPU count)
bash examples/udma_multi_sge/run.sh -pes 4 -gnpus 4
```

Each PE prints `[INFO] check transport result success, pe=<id>` and `[INFO] [SUCCESS] demo run success in pe <id>` on success.

Command line:

```text
udma_multi_sge <n_pes> <pe_id> <ipport> <g_npus> <f_pe> <f_npu>
```

A missing option value prints usage and exits non-zero.

## API Summary

```cpp
// put: local segments -> contiguous remote region
template <typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ...>
ACLSHMEM_DEVICE void aclshmemx_udma_put_nbi(
    __gm__ T* dst, __gm__ const aclshmemx_sge_t* src_sges, __ubuf__ uint8_t* wqe_buf,
    uint32_t sge_count, int pe, uint32_t sync_id = 0);

// get: contiguous remote region -> local segments
ACLSHMEM_DEVICE void aclshmemx_udma_get_nbi(
    __gm__ const aclshmemx_sge_t* dst_sges, __gm__ T* src, __ubuf__ uint8_t* wqe_buf,
    uint32_t sge_count, int pe, uint32_t sync_id = 0);

// put + remote signal
ACLSHMEM_DEVICE void aclshmemx_udma_put_signal_nbi(
    __gm__ T* dst, __gm__ const aclshmemx_sge_t* src_sges, uint32_t sge_count,
    __gm__ uint64_t* sig_addr, uint64_t signal, int pe, __ubuf__ uint8_t* buf, uint32_t sync_id = 0);
```

SGE type:

```cpp
struct aclshmemx_sge_t {
    uint64_t addr;      // Local GM segment address
    uint32_t len;       // Segment length in bytes
    uint32_t reserved;  // Must be zero
};
```

Constraints:

- `sge_count` is the number of entries: 1..13 for put, 1..6 for get, and 1..11 for put_signal. Every entry must have `len > 0`; zero-length SGEs are not supported. The sum of all lengths must not exceed `256 * 1024 * 1024` bytes.
- The SGE array must reside in Global Memory and stay stable for the duration of the call; descriptors can be reused after it returns.
- `PIPE_MTE3` scratch must be 32 B aligned and at least 256 B; it can be reused after the call returns. `PIPE_S` ignores it.
- The initiator (put source or get destination side) calls `aclshmemx_udma_quiet(pe)` before reading data or reusing buffers; the receiver consumes data through the signal protocol.
- `pe` must be a valid remote PE with an established UDMA connection and must differ from the calling PE.
- The normal runtime path relies on these preconditions and does not guarantee rejection of invalid input; invalid input is diagnosed only when device debug checks are enabled.
