/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"

#include "gm2gm/engine/shmemi_device_udma.h"
#include "shmem.h"
#include "unittest/recovery_kernel.h"
#include "unittest/udma_mem_kernel.h"
constexpr uint64_t MESSAGE_SIZE = 64;
// Non-default event ID used by the PIPE_MTE3 multi-SGE calls to cover sync_id plumbing.
constexpr uint32_t UDMA_SGE_TEST_SYNC_ID = 3;
constexpr uint32_t UDMA_ACTION_BATCH_COUNT = 2;
constexpr uint32_t UDMA_ACTION_UB_SIZE = MESSAGE_SIZE * UDMA_ACTION_BATCH_COUNT;

ACLSHMEM_DEVICE GM_ADDR get_udma_action_slot(GM_ADDR gva, int64_t rank, uint32_t batch_idx)
{
    return gva + (rank * UDMA_ACTION_BATCH_COUNT + batch_idx) * MESSAGE_SIZE;
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAGetTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UB_ALIGN_SIZE * 2);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UB_ALIGN_SIZE * 2, 0);

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    GM_ADDR dest_addr;

    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        dest_addr = gva + peer * MESSAGE_SIZE;
        aclshmemx_udma_get_nbi<uint8_t, PIPE_S>(
            dest_addr, dest_addr, (__ubuf__ uint8_t*)ubLocal.GetPhyAddr(), MESSAGE_SIZE, peer);
        aclshmemx_udma_quiet(peer);
    }
}

void test_udma_get(uint32_t block_dim, void* stream, uint8_t* gva) { UDMAGetTest<<<block_dim, nullptr, stream>>>(gva); }

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAGetActionPointerTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_ACTION_UB_SIZE);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UDMA_ACTION_UB_SIZE, 0);
    __ubuf__ uint8_t* ub_ptr = (__ubuf__ uint8_t*)ubLocal.GetPhyAddr();

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        aclshmemx_submit_state_t state{};
        aclshmemx_defer_t defer_action(state);
        aclshmemx_submit_t submit_action(state);
        for (uint32_t i = 0; i < UDMA_ACTION_BATCH_COUNT; ++i) {
            GM_ADDR dest_addr = get_udma_action_slot(gva, peer, i);
            if (i + 1 == UDMA_ACTION_BATCH_COUNT) {
                aclshmemx_udma_get_nbi<uint8_t, PIPE_MTE3>(
                    dest_addr, dest_addr, ub_ptr, MESSAGE_SIZE, peer, 0, submit_action);
            } else {
                aclshmemx_udma_get_nbi<uint8_t, PIPE_MTE3>(
                    dest_addr, dest_addr, ub_ptr, MESSAGE_SIZE, peer, 0, defer_action);
            }
        }
        aclshmemx_udma_quiet(peer);
    }
}

void test_udma_get_action_pointer(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAGetActionPointerTest<<<block_dim, nullptr, stream>>>(gva);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAGetActionTensorTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_ACTION_UB_SIZE);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UDMA_ACTION_UB_SIZE, 0);

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        aclshmemx_submit_state_t state{};
        aclshmemx_defer_t defer_action(state);
        aclshmemx_submit_t submit_action(state);
        for (uint32_t i = 0; i < UDMA_ACTION_BATCH_COUNT; ++i) {
            GM_ADDR dest_addr = get_udma_action_slot(gva, peer, i);
            AscendC::GlobalTensor<uint8_t> dst_tensor;
            AscendC::GlobalTensor<uint8_t> src_tensor;
            dst_tensor.SetGlobalBuffer((__gm__ uint8_t*)dest_addr, MESSAGE_SIZE);
            src_tensor.SetGlobalBuffer((__gm__ uint8_t*)dest_addr, MESSAGE_SIZE);
            if (i + 1 == UDMA_ACTION_BATCH_COUNT) {
                aclshmemx_udma_get_nbi<uint8_t, PIPE_MTE3>(
                    dst_tensor, src_tensor, ubLocal, MESSAGE_SIZE, peer, 0, submit_action);
            } else {
                aclshmemx_udma_get_nbi<uint8_t, PIPE_MTE3>(
                    dst_tensor, src_tensor, ubLocal, MESSAGE_SIZE, peer, 0, defer_action);
            }
        }
        aclshmemx_udma_quiet(peer);
    }
}

void test_udma_get_action_tensor(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAGetActionTensorTest<<<block_dim, nullptr, stream>>>(gva);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAPutTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UB_ALIGN_SIZE * 2);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UB_ALIGN_SIZE * 2, 0);

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    GM_ADDR src_addr;

    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        src_addr = gva + rank * MESSAGE_SIZE;
        aclshmemx_udma_put_nbi<uint8_t, PIPE_S>(
            src_addr, src_addr, (__ubuf__ uint8_t*)ubLocal.GetPhyAddr(), MESSAGE_SIZE, peer);
        aclshmemx_udma_quiet(peer);
    }
}

void test_udma_put(uint32_t block_dim, void* stream, uint8_t* gva) { UDMAPutTest<<<block_dim, nullptr, stream>>>(gva); }

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAOpConfigPutGetTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_ACTION_UB_SIZE);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UDMA_ACTION_UB_SIZE, 0);
    __ubuf__ uint8_t* ub_ptr = (__ubuf__ uint8_t*)ubLocal.GetPhyAddr();

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        GM_ADDR src_addr = gva + rank * MESSAGE_SIZE;
        aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
            src_addr, src_addr, ub_ptr, MESSAGE_SIZE, peer, 0);
        aclshmemx_udma_quiet(peer);

        GM_ADDR dest_addr = gva + peer * MESSAGE_SIZE;
        aclshmemx_udma_get_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
            dest_addr, dest_addr, ub_ptr, MESSAGE_SIZE, peer, 0);
        aclshmemx_udma_quiet(peer);
    }
}

void test_udma_op_config_put_get(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAOpConfigPutGetTest<<<block_dim, nullptr, stream>>>(gva);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAHighLevelLocalRmaTest(
    GM_ADDR symmetric, uint64_t config)
{
    util_set_ffts_config(config);
    int32_t my_pe = aclshmem_my_pe();
    __gm__ aclshmem_device_host_state_t* device_state = aclshmemi_get_state();
    uint8_t original_transport = device_state->topo_list[my_pe];

    // Force the UDMA topology bit to verify that the high-level self-copy guard still selects MTE.
    device_state->topo_list[my_pe] = original_transport | ACLSHMEM_TRANSPORT_UDMA;
    dcci_cacheline(reinterpret_cast<__gm__ uint8_t*>(&device_state->topo_list[my_pe]));

    GM_ADDR blocking_put_src = symmetric;
    GM_ADDR blocking_put_dst = symmetric + MESSAGE_SIZE;
    GM_ADDR blocking_get_src = symmetric + MESSAGE_SIZE * 2;
    GM_ADDR blocking_get_dst = symmetric + MESSAGE_SIZE * 3;
    GM_ADDR nbi_put_src = symmetric + MESSAGE_SIZE * 4;
    GM_ADDR nbi_put_dst = symmetric + MESSAGE_SIZE * 5;
    GM_ADDR nbi_get_src = symmetric + MESSAGE_SIZE * 6;
    GM_ADDR nbi_get_dst = symmetric + MESSAGE_SIZE * 7;

    aclshmem_putmem(blocking_put_dst, blocking_put_src, MESSAGE_SIZE, my_pe);
    aclshmem_getmem(blocking_get_dst, blocking_get_src, MESSAGE_SIZE, my_pe);
    aclshmem_putmem_nbi(nbi_put_dst, nbi_put_src, MESSAGE_SIZE, my_pe);
    aclshmemx_mte_quiet();
    aclshmem_getmem_nbi(nbi_get_dst, nbi_get_src, MESSAGE_SIZE, my_pe);
    aclshmemx_mte_quiet();

    device_state->topo_list[my_pe] = original_transport;
    dcci_cacheline(reinterpret_cast<__gm__ uint8_t*>(&device_state->topo_list[my_pe]));
}

void test_udma_highlevel_local_rma(uint32_t block_dim, void* stream, uint8_t* symmetric, uint64_t config)
{
    UDMAHighLevelLocalRmaTest<<<block_dim, nullptr, stream>>>(symmetric, config);
}

ACLSHMEM_DEVICE bool check_highlevel_get_result(__gm__ uint8_t* dst, uint32_t peer, uint32_t offset, uint32_t length)
{
    for (uint32_t i = 0; i < length; ++i) {
        const uint8_t expected =
            static_cast<uint8_t>((peer * 17 + UDMA_HIGHLEVEL_SEMANTICS_PREFIX_BYTES + offset + i + 3) & 0xFF);
        if (dst[i] != expected) {
            return false;
        }
    }
    return true;
}

extern "C" ACLSHMEM_GLOBAL_VECTOR void udma_highlevel_get_semantics_test(
    GM_ADDR symmetric, GM_ADDR status, uint64_t config)
{
    util_set_ffts_config(config);
    const uint32_t my_pe = static_cast<uint32_t>(aclshmem_my_pe());
    const uint32_t n_pes = static_cast<uint32_t>(aclshmem_n_pes());
    if (n_pes < 2) {
        return;
    }
    const uint32_t peer = (my_pe + 1) % n_pes;
    const uint32_t region_bytes = UDMA_HIGHLEVEL_GET_SEMANTICS_REGION_BYTES;
    __gm__ uint8_t* source_bank = reinterpret_cast<__gm__ uint8_t*>(symmetric);
    __gm__ uint8_t* destination_bank = source_bank + static_cast<size_t>(n_pes) * region_bytes;
    __gm__ uint8_t* source =
        source_bank + static_cast<size_t>(peer) * region_bytes + UDMA_HIGHLEVEL_SEMANTICS_PREFIX_BYTES;
    __gm__ uint8_t* destination =
        destination_bank + static_cast<size_t>(my_pe) * region_bytes + UDMA_HIGHLEVEL_SEMANTICS_PREFIX_BYTES;
    uint32_t errors = 0;

    aclshmem_getmem(destination, source, UDMA_HIGHLEVEL_GET_SEMANTICS_BYTES, static_cast<int32_t>(peer));
    if (!check_highlevel_get_result(destination, peer, 0, UDMA_HIGHLEVEL_GET_SEMANTICS_BYTES)) {
        errors |= 1U;
    }

    aclshmem_getmem_nbi(
        destination + UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, source + UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES,
        UDMA_HIGHLEVEL_GET_SEMANTICS_BYTES, static_cast<int32_t>(peer));
    aclshmem_quiet();
    if (!check_highlevel_get_result(
            destination + UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, peer, UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES,
            UDMA_HIGHLEVEL_GET_SEMANTICS_BYTES)) {
        errors |= 2U;
    }

    aclshmem_get32(
        destination + 2 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, source + 2 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES,
        UDMA_HIGHLEVEL_GET_SEMANTICS_SIZE_NELEMS, static_cast<int32_t>(peer));
    if (!check_highlevel_get_result(
            destination + 2 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, peer, 2 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES,
            UDMA_HIGHLEVEL_GET_SEMANTICS_SIZE_NELEMS * sizeof(uint32_t))) {
        errors |= 4U;
    }

    aclshmem_get32_nbi(
        destination + 3 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, source + 3 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES,
        UDMA_HIGHLEVEL_GET_SEMANTICS_SIZE_NELEMS, static_cast<int32_t>(peer));
    aclshmem_quiet();
    if (!check_highlevel_get_result(
            destination + 3 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, peer, 3 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES,
            UDMA_HIGHLEVEL_GET_SEMANTICS_SIZE_NELEMS * sizeof(uint32_t))) {
        errors |= 8U;
    }

    aclshmem_uint32_get(
        reinterpret_cast<__gm__ uint32_t*>(destination + 4 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES),
        reinterpret_cast<__gm__ uint32_t*>(source + 4 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES),
        UDMA_HIGHLEVEL_SEMANTICS_TYPED_NELEMS, static_cast<int32_t>(peer));
    if (!check_highlevel_get_result(
            destination + 4 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, peer, 4 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES,
            UDMA_HIGHLEVEL_SEMANTICS_TYPED_NELEMS * sizeof(uint32_t))) {
        errors |= 16U;
    }

    aclshmem_uint32_get_nbi(
        reinterpret_cast<__gm__ uint32_t*>(destination + 5 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES),
        reinterpret_cast<__gm__ uint32_t*>(source + 5 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES),
        UDMA_HIGHLEVEL_SEMANTICS_TYPED_NELEMS, static_cast<int32_t>(peer));
    aclshmem_quiet();
    if (!check_highlevel_get_result(
            destination + 5 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, peer, 5 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES,
            UDMA_HIGHLEVEL_SEMANTICS_TYPED_NELEMS * sizeof(uint32_t))) {
        errors |= 32U;
    }

    __gm__ uint32_t* status_ptr = reinterpret_cast<__gm__ uint32_t*>(status);
    status_ptr[my_pe] = errors;
    dcci_cacheline(reinterpret_cast<__gm__ uint8_t*>(&status_ptr[my_pe]));
}

void test_udma_highlevel_get_semantics(
    uint32_t block_dim, void* stream, uint8_t* symmetric, uint8_t* status, uint64_t config)
{
    udma_highlevel_get_semantics_test<<<block_dim, nullptr, stream>>>(symmetric, status, config);
}

ACLSHMEM_DEVICE void reuse_highlevel_put_source(__gm__ uint8_t* source, uint32_t length)
{
    for (uint32_t i = 0; i < length; ++i) {
        source[i] = static_cast<uint8_t>(source[i] ^ 0xFF);
    }
    // Publish scalar stores so a transfer that reads the source too late observes the new values.
    dcci_cachelines(source, length);
}

extern "C" ACLSHMEM_GLOBAL_VECTOR void udma_highlevel_put_semantics_test(GM_ADDR symmetric, uint64_t config)
{
    util_set_ffts_config(config);
    const uint32_t my_pe = static_cast<uint32_t>(aclshmem_my_pe());
    const uint32_t n_pes = static_cast<uint32_t>(aclshmem_n_pes());
    if (n_pes < 2) {
        return;
    }
    const uint32_t peer = (my_pe + 1) % n_pes;
    const uint32_t region_bytes = UDMA_HIGHLEVEL_PUT_SEMANTICS_REGION_BYTES;
    __gm__ uint8_t* source_bank = reinterpret_cast<__gm__ uint8_t*>(symmetric);
    __gm__ uint8_t* destination_bank = source_bank + static_cast<size_t>(n_pes) * region_bytes;
    __gm__ uint8_t* source =
        source_bank + static_cast<size_t>(my_pe) * region_bytes + UDMA_HIGHLEVEL_SEMANTICS_PREFIX_BYTES;
    __gm__ uint8_t* destination =
        destination_bank + static_cast<size_t>(my_pe) * region_bytes + UDMA_HIGHLEVEL_SEMANTICS_PREFIX_BYTES;

    aclshmem_putmem(destination, source, UDMA_HIGHLEVEL_PUT_SEMANTICS_BYTES, static_cast<int32_t>(peer));
    // Blocking return must allow source reuse before any subsequent quiet.
    reuse_highlevel_put_source(source, UDMA_HIGHLEVEL_PUT_SEMANTICS_BYTES);
    aclshmem_putmem_nbi(
        destination + UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, source + UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES,
        UDMA_HIGHLEVEL_PUT_SEMANTICS_BYTES, static_cast<int32_t>(peer));
    aclshmem_quiet();
    reuse_highlevel_put_source(source + UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, UDMA_HIGHLEVEL_PUT_SEMANTICS_BYTES);

    aclshmem_put32(
        destination + 2 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, source + 2 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES,
        UDMA_HIGHLEVEL_PUT_SEMANTICS_SIZE_NELEMS, static_cast<int32_t>(peer));
    reuse_highlevel_put_source(
        source + 2 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, UDMA_HIGHLEVEL_PUT_SEMANTICS_SIZE_NELEMS * sizeof(uint32_t));
    aclshmem_put32_nbi(
        destination + 3 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, source + 3 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES,
        UDMA_HIGHLEVEL_PUT_SEMANTICS_SIZE_NELEMS, static_cast<int32_t>(peer));
    aclshmem_quiet();
    reuse_highlevel_put_source(
        source + 3 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, UDMA_HIGHLEVEL_PUT_SEMANTICS_SIZE_NELEMS * sizeof(uint32_t));
    aclshmem_uint32_put(
        reinterpret_cast<__gm__ uint32_t*>(destination + 4 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES),
        reinterpret_cast<__gm__ uint32_t*>(source + 4 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES),
        UDMA_HIGHLEVEL_SEMANTICS_TYPED_NELEMS, static_cast<int32_t>(peer));
    reuse_highlevel_put_source(
        source + 4 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, UDMA_HIGHLEVEL_SEMANTICS_TYPED_NELEMS * sizeof(uint32_t));
    aclshmem_uint32_put_nbi(
        reinterpret_cast<__gm__ uint32_t*>(destination + 5 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES),
        reinterpret_cast<__gm__ uint32_t*>(source + 5 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES),
        UDMA_HIGHLEVEL_SEMANTICS_TYPED_NELEMS, static_cast<int32_t>(peer));
    aclshmem_quiet();
    reuse_highlevel_put_source(
        source + 5 * UDMA_HIGHLEVEL_SEMANTICS_SLOT_BYTES, UDMA_HIGHLEVEL_SEMANTICS_TYPED_NELEMS * sizeof(uint32_t));
    // The host waits for all senders before checking inbound data.
}

void test_udma_highlevel_put_semantics(uint32_t block_dim, void* stream, uint8_t* symmetric, uint64_t config)
{
    udma_highlevel_put_semantics_test<<<block_dim, nullptr, stream>>>(symmetric, config);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAPutActionPointerTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_ACTION_UB_SIZE);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UDMA_ACTION_UB_SIZE, 0);
    __ubuf__ uint8_t* ub_ptr = (__ubuf__ uint8_t*)ubLocal.GetPhyAddr();

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        aclshmemx_submit_state_t state{};
        aclshmemx_defer_t defer_action(state);
        aclshmemx_submit_t submit_action(state);
        for (uint32_t i = 0; i < UDMA_ACTION_BATCH_COUNT; ++i) {
            GM_ADDR src_addr = get_udma_action_slot(gva, rank, i);
            if (i + 1 == UDMA_ACTION_BATCH_COUNT) {
                aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3>(
                    src_addr, src_addr, ub_ptr, MESSAGE_SIZE, peer, 0, submit_action);
            } else {
                aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3>(
                    src_addr, src_addr, ub_ptr, MESSAGE_SIZE, peer, 0, defer_action);
            }
        }
        aclshmemx_udma_quiet(peer);
    }
}

#if defined(ACLSHMEM_RELAY_SUPPORT)
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void ReconnectRelayPut(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buffer;
    pipe.InitBuffer(buffer, UDMA_ACTION_UB_SIZE);
    auto local = buffer.Get<uint8_t>();
    const int rank = aclshmem_my_pe();
    const int size = aclshmem_n_pes();
    for (int peer = 0; peer < size; ++peer) {
        if (peer == rank) {
            continue;
        }
        int relay = 0;
        while (relay == peer || relay == rank) {
            ++relay;
        }
        for (uint32_t batch = 0; batch < UDMA_ACTION_BATCH_COUNT; ++batch) {
            GM_ADDR slot = get_udma_action_slot(gva, rank, batch);
            aclshmemx_udma_relay_put_nbi<uint8_t>(
                slot, slot, (__ubuf__ uint8_t*)local.GetPhyAddr(), MESSAGE_SIZE, peer, relay);
        }
        aclshmemx_udma_quiet(peer);
    }
}

void test_udma_reconnect_relay(uint32_t blocks, void* stream, uint8_t* gva)
{
    ReconnectRelayPut<<<blocks, nullptr, stream>>>(gva);
}
#endif

void test_udma_put_action_pointer(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAPutActionPointerTest<<<block_dim, nullptr, stream>>>(gva);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAPutActionTensorTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_ACTION_UB_SIZE);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UDMA_ACTION_UB_SIZE, 0);

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        aclshmemx_submit_state_t state{};
        aclshmemx_defer_t defer_action(state);
        aclshmemx_submit_t submit_action(state);
        for (uint32_t i = 0; i < UDMA_ACTION_BATCH_COUNT; ++i) {
            GM_ADDR src_addr = get_udma_action_slot(gva, rank, i);
            AscendC::GlobalTensor<uint8_t> dst_tensor;
            AscendC::GlobalTensor<uint8_t> src_tensor;
            dst_tensor.SetGlobalBuffer((__gm__ uint8_t*)src_addr, MESSAGE_SIZE);
            src_tensor.SetGlobalBuffer((__gm__ uint8_t*)src_addr, MESSAGE_SIZE);
            if (i + 1 == UDMA_ACTION_BATCH_COUNT) {
                aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3>(
                    dst_tensor, src_tensor, ubLocal, MESSAGE_SIZE, peer, 0, submit_action);
            } else {
                aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3>(
                    dst_tensor, src_tensor, ubLocal, MESSAGE_SIZE, peer, 0, defer_action);
            }
        }
        aclshmemx_udma_quiet(peer);
    }
}

void test_udma_put_action_tensor(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAPutActionTensorTest<<<block_dim, nullptr, stream>>>(gva);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAOpConfigActionPointerTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_ACTION_UB_SIZE);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UDMA_ACTION_UB_SIZE, 0);
    __ubuf__ uint8_t* ub_ptr = (__ubuf__ uint8_t*)ubLocal.GetPhyAddr();

    int64_t rank = aclshmem_my_pe();
    int64_t rank_size = aclshmem_n_pes();
    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        aclshmemx_submit_state_t put_state{};
        aclshmemx_defer_t put_defer(put_state);
        aclshmemx_submit_t put_submit(put_state);
        for (uint32_t i = 0; i < UDMA_ACTION_BATCH_COUNT; ++i) {
            GM_ADDR src_addr = get_udma_action_slot(gva, rank, i);
            if (i + 1 == UDMA_ACTION_BATCH_COUNT) {
                aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                    src_addr, src_addr, ub_ptr, MESSAGE_SIZE, peer, 0, put_submit);
            } else {
                aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>(
                    src_addr, src_addr, ub_ptr, MESSAGE_SIZE, peer, 0, put_defer);
            }
        }
        aclshmemx_udma_quiet(peer);

        aclshmemx_submit_state_t get_state{};
        aclshmemx_defer_t get_defer(get_state);
        aclshmemx_submit_t get_submit(get_state);
        for (uint32_t i = 0; i < UDMA_ACTION_BATCH_COUNT; ++i) {
            GM_ADDR dest_addr = get_udma_action_slot(gva, peer, i);
            if (i + 1 == UDMA_ACTION_BATCH_COUNT) {
                aclshmemx_udma_get_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                    dest_addr, dest_addr, ub_ptr, MESSAGE_SIZE, peer, 0, get_submit);
            } else {
                aclshmemx_udma_get_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>(
                    dest_addr, dest_addr, ub_ptr, MESSAGE_SIZE, peer, 0, get_defer);
            }
        }
        aclshmemx_udma_quiet(peer);
    }
}

void test_udma_op_config_action_pointer(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAOpConfigActionPointerTest<<<block_dim, nullptr, stream>>>(gva);
}

#ifdef ACLSHMEM_RELAY_SUPPORT
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMARelayActionCompileTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_ACTION_UB_SIZE);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UDMA_ACTION_UB_SIZE, 0);
    __ubuf__ uint8_t* ub_ptr = (__ubuf__ uint8_t*)ubLocal.GetPhyAddr();

    int my_pe = static_cast<int>(aclshmem_my_pe());
    int npes = static_cast<int>(aclshmem_n_pes());
    if (npes < 3) {
        return;
    }
    int pe = (my_pe + 1) % npes;
    int relay_pe = (my_pe + 2) % npes;
    GM_ADDR addr = get_udma_action_slot(gva, my_pe, 0);
    AscendC::GlobalTensor<uint8_t> dst_tensor;
    AscendC::GlobalTensor<uint8_t> src_tensor;
    dst_tensor.SetGlobalBuffer((__gm__ uint8_t*)addr, MESSAGE_SIZE);
    src_tensor.SetGlobalBuffer((__gm__ uint8_t*)addr, MESSAGE_SIZE);

    aclshmemx_submit_state_t put_ptr_state{};
    aclshmemx_defer_t put_ptr_defer(put_ptr_state);
    aclshmemx_submit_t put_ptr_submit(put_ptr_state);
    aclshmemx_udma_relay_put_nbi<uint8_t, PIPE_MTE3>(addr, addr, ub_ptr, MESSAGE_SIZE, pe, relay_pe, 0, put_ptr_defer);
    aclshmemx_udma_relay_put_nbi<uint8_t, PIPE_MTE3>(addr, addr, ub_ptr, MESSAGE_SIZE, pe, relay_pe, 0, put_ptr_submit);

    aclshmemx_submit_state_t put_tensor_state{};
    aclshmemx_defer_t put_tensor_defer(put_tensor_state);
    aclshmemx_submit_t put_tensor_submit(put_tensor_state);
    aclshmemx_udma_relay_put_nbi<uint8_t, PIPE_MTE3>(
        dst_tensor, src_tensor, ubLocal, MESSAGE_SIZE, pe, relay_pe, 0, put_tensor_defer);
    aclshmemx_udma_relay_put_nbi<uint8_t, PIPE_MTE3>(
        dst_tensor, src_tensor, ubLocal, MESSAGE_SIZE, pe, relay_pe, 0, put_tensor_submit);

    aclshmemx_submit_state_t get_ptr_state{};
    aclshmemx_defer_t get_ptr_defer(get_ptr_state);
    aclshmemx_submit_t get_ptr_submit(get_ptr_state);
    aclshmemx_udma_relay_get_nbi<uint8_t, PIPE_MTE3>(addr, addr, ub_ptr, MESSAGE_SIZE, pe, relay_pe, 0, get_ptr_defer);
    aclshmemx_udma_relay_get_nbi<uint8_t, PIPE_MTE3>(addr, addr, ub_ptr, MESSAGE_SIZE, pe, relay_pe, 0, get_ptr_submit);

    aclshmemx_submit_state_t get_tensor_state{};
    aclshmemx_defer_t get_tensor_defer(get_tensor_state);
    aclshmemx_submit_t get_tensor_submit(get_tensor_state);
    aclshmemx_udma_relay_get_nbi<uint8_t, PIPE_MTE3>(
        dst_tensor, src_tensor, ubLocal, MESSAGE_SIZE, pe, relay_pe, 0, get_tensor_defer);
    aclshmemx_udma_relay_get_nbi<uint8_t, PIPE_MTE3>(
        dst_tensor, src_tensor, ubLocal, MESSAGE_SIZE, pe, relay_pe, 0, get_tensor_submit);
}
#endif

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAPutSignalTest(GM_ADDR gva, GM_ADDR sig_addr)
{
    int64_t my_pe = aclshmem_my_pe();
    int64_t npes = aclshmem_n_pes();
    GM_ADDR src_addr;

    for (int64_t peer = 0; peer < npes; peer++) {
        if (peer == my_pe) {
            continue;
        }
        src_addr = gva + my_pe * MESSAGE_SIZE;
        uint64_t signal = 1000;
        auto dst_sig_addr = sig_addr + sizeof(uint64_t) * my_pe;
        aclshmemx_udma_put_signal_nbi(src_addr, src_addr, MESSAGE_SIZE, (__gm__ uint64_t*)dst_sig_addr, signal, peer);
        aclshmemx_udma_quiet(peer);
#ifndef ACLSHMEM_RELAY_SUPPORT
        aclshmemx_udma_qp_put_signal_nbi(
            src_addr, src_addr, MESSAGE_SIZE, (__gm__ uint64_t*)dst_sig_addr, signal, peer, 0);
        aclshmemx_udma_qp_quiet(peer, 0);
#endif
    }
}

void test_udma_put_signal(uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr)
{
    UDMAPutSignalTest<<<block_dim, nullptr, stream>>>(gva, sig_addr);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAPutSgeTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_SGE_STAGING_UB_BYTES);
    __ubuf__ uint8_t* wqe_buf = reinterpret_cast<__ubuf__ uint8_t*>(buf.Get<uint8_t>().GetPhyAddr());

    const uint32_t npes = static_cast<uint32_t>(aclshmem_n_pes());
    const uint32_t my_pe = static_cast<uint32_t>(aclshmem_my_pe());
    __gm__ aclshmemx_sge_t* src_sges = reinterpret_cast<__gm__ aclshmemx_sge_t*>(gva + udma_sge_desc_src_offset());
    __gm__ uint8_t* remote_put = gva + udma_sge_remote_put_offset(npes);

    for (uint32_t peer = 0; peer < npes; ++peer) {
        if (peer == my_pe) {
            continue;
        }
        for (uint32_t pipe_idx = 0; pipe_idx < UDMA_SGE_PIPE_COUNT; ++pipe_idx) {
            __gm__ uint8_t* dst = remote_put + (my_pe * UDMA_SGE_PIPE_COUNT + pipe_idx) * UDMA_SGE_TOTAL_BYTES;
            if (pipe_idx == 0U) {
                aclshmemx_udma_put_nbi<uint8_t, PIPE_S>(
                    dst, src_sges, nullptr, UDMA_SGE_SEGMENT_COUNT, static_cast<int32_t>(peer));
            } else {
                // PIPE_S uses the default config; PIPE_MTE3 uses SO so both configs reach the WQE encoder.
                aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                    dst, src_sges, wqe_buf, UDMA_SGE_SEGMENT_COUNT, static_cast<int32_t>(peer), UDMA_SGE_TEST_SYNC_ID);
            }
            aclshmemx_udma_quiet(static_cast<int32_t>(peer));
        }
    }
}

void test_udma_put_sge(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAPutSgeTest<<<block_dim, nullptr, stream>>>(gva);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAGetSgeTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_SGE_STAGING_UB_BYTES);
    __ubuf__ uint8_t* wqe_buf = reinterpret_cast<__ubuf__ uint8_t*>(buf.Get<uint8_t>().GetPhyAddr());

    const uint32_t npes = static_cast<uint32_t>(aclshmem_n_pes());
    const uint32_t my_pe = static_cast<uint32_t>(aclshmem_my_pe());
    __gm__ aclshmemx_sge_t* desc_get = reinterpret_cast<__gm__ aclshmemx_sge_t*>(gva + udma_sge_desc_get_offset(npes));
    __gm__ uint8_t* remote_get = gva + udma_sge_remote_get_offset(npes);

    for (uint32_t peer = 0; peer < npes; ++peer) {
        if (peer == my_pe) {
            continue;
        }
        for (uint32_t pipe_idx = 0; pipe_idx < UDMA_SGE_PIPE_COUNT; ++pipe_idx) {
            __gm__ aclshmemx_sge_t* dst_sges =
                desc_get + (peer * UDMA_SGE_PIPE_COUNT + pipe_idx) * UDMA_SGE_SEGMENT_COUNT;
            __gm__ uint8_t* src = remote_get + peer * UDMA_SGE_TOTAL_BYTES;
            if (pipe_idx == 0U) {
                aclshmemx_udma_get_nbi<uint8_t, PIPE_S>(
                    dst_sges, src, nullptr, UDMA_SGE_SEGMENT_COUNT, static_cast<int32_t>(peer));
            } else {
                aclshmemx_udma_get_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                    dst_sges, src, wqe_buf, UDMA_SGE_SEGMENT_COUNT, static_cast<int32_t>(peer), UDMA_SGE_TEST_SYNC_ID);
            }
            aclshmemx_udma_quiet(static_cast<int32_t>(peer));
        }
    }
}

void test_udma_get_sge(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAGetSgeTest<<<block_dim, nullptr, stream>>>(gva);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAPutSignalSgeTest(GM_ADDR gva, GM_ADDR sig_addr)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_SGE_STAGING_UB_BYTES);
    __ubuf__ uint8_t* wqe_buf = reinterpret_cast<__ubuf__ uint8_t*>(buf.Get<uint8_t>().GetPhyAddr());

    const uint32_t npes = static_cast<uint32_t>(aclshmem_n_pes());
    const uint32_t my_pe = static_cast<uint32_t>(aclshmem_my_pe());
    __gm__ aclshmemx_sge_t* src_sges = reinterpret_cast<__gm__ aclshmemx_sge_t*>(gva + udma_sge_desc_src_offset());
    __gm__ uint8_t* signal_dst = gva + udma_sge_signal_dst_offset(npes);

    for (uint32_t peer = 0; peer < npes; ++peer) {
        if (peer == my_pe) {
            continue;
        }
        for (uint32_t pipe_idx = 0; pipe_idx < UDMA_SGE_PIPE_COUNT; ++pipe_idx) {
            __gm__ uint8_t* dst = signal_dst + (my_pe * UDMA_SGE_PIPE_COUNT + pipe_idx) * UDMA_SGE_TOTAL_BYTES;
            __gm__ uint64_t* signal_addr =
                reinterpret_cast<__gm__ uint64_t*>(sig_addr) + my_pe * UDMA_SGE_PIPE_COUNT + pipe_idx;
            const uint64_t signal_value = UDMA_SGE_SIGNAL_VALUE + pipe_idx;
            if (pipe_idx == 0U) {
                aclshmemx_udma_put_signal_nbi<uint8_t, PIPE_S>(
                    dst, src_sges, UDMA_SGE_SEGMENT_COUNT, signal_addr, signal_value, static_cast<int32_t>(peer),
                    nullptr, 0);
            } else {
                aclshmemx_udma_put_signal_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                    dst, src_sges, UDMA_SGE_SEGMENT_COUNT, signal_addr, signal_value, static_cast<int32_t>(peer),
                    wqe_buf, UDMA_SGE_TEST_SYNC_ID);
            }
            aclshmemx_udma_quiet(static_cast<int32_t>(peer));
        }
    }
}

void test_udma_put_signal_sge(uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr)
{
    UDMAPutSignalSgeTest<<<block_dim, nullptr, stream>>>(gva, sig_addr);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMASgeHighCountTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_SGE_STAGING_UB_BYTES);
    __ubuf__ uint8_t* wqe_buf = reinterpret_cast<__ubuf__ uint8_t*>(buf.Get<uint8_t>().GetPhyAddr());

    const uint32_t my_pe = static_cast<uint32_t>(aclshmem_my_pe());
    const uint32_t npes = static_cast<uint32_t>(aclshmem_n_pes());
    __gm__ aclshmemx_sge_t* src_descs = reinterpret_cast<__gm__ aclshmemx_sge_t*>(gva + udma_sge_hc_desc_offset());
    __gm__ aclshmemx_sge_t* get_descs =
        reinterpret_cast<__gm__ aclshmemx_sge_t*>(gva + udma_sge_hc_desc_get_offset(npes));
    __gm__ uint8_t* remote_put = gva + udma_sge_hc_remote_put_offset();
    __gm__ uint8_t* remote_get = gva + udma_sge_hc_remote_get_offset(npes);
    __gm__ uint8_t* signal_dst = gva + udma_sge_hc_signal_dst_offset(npes);
    __gm__ uint64_t* signal_words = reinterpret_cast<__gm__ uint64_t*>(gva + udma_sge_hc_signal_word_offset(npes));

    for (uint32_t case_idx = 0; case_idx < UDMA_SGE_HC_COUNT_CASES; ++case_idx) {
        const uint32_t sge_count = UDMA_SGE_HC_COUNTS[case_idx];
        const uint32_t get_count = UDMA_SGE_HC_GET_COUNTS[case_idx];
        const uint32_t signal_count = (sge_count > 11U) ? 11U : sge_count;
        for (uint32_t pipe_idx = 0; pipe_idx < UDMA_SGE_HC_PIPE_COUNT; ++pipe_idx) {
            const uint64_t slot =
                (static_cast<uint64_t>(my_pe) * UDMA_SGE_HC_COUNT_CASES + case_idx) * UDMA_SGE_HC_PIPE_COUNT + pipe_idx;
            __gm__ uint8_t* put_dst = remote_put + slot * UDMA_SGE_HC_TOTAL_BYTES;
            __gm__ uint8_t* signal_slot = signal_dst + slot * UDMA_SGE_HC_TOTAL_BYTES;
            __gm__ uint64_t* signal_addr = signal_words + slot;
            const uint64_t signal_value = UDMA_SGE_HC_SIGNAL_BASE + case_idx * UDMA_SGE_HC_PIPE_COUNT + pipe_idx;
            for (uint32_t peer = 0; peer < npes; ++peer) {
                if (peer == my_pe) {
                    continue;
                }
                const uint64_t peer_slot =
                    (static_cast<uint64_t>(peer) * UDMA_SGE_HC_COUNT_CASES + case_idx) * UDMA_SGE_HC_PIPE_COUNT +
                    pipe_idx;
                __gm__ aclshmemx_sge_t* get_slot = get_descs + peer_slot * UDMA_SGE_HC_SEGMENT_COUNT;
                __gm__ uint8_t* get_src = remote_get + static_cast<uint64_t>(peer) * UDMA_SGE_HC_TOTAL_BYTES;

                if (pipe_idx == 0U) {
                    aclshmemx_udma_put_nbi<uint8_t, PIPE_S>(
                        put_dst, src_descs, nullptr, sge_count, static_cast<int32_t>(peer));
                } else {
                    aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                        put_dst, src_descs, wqe_buf, sge_count, static_cast<int32_t>(peer), UDMA_SGE_TEST_SYNC_ID);
                }
                aclshmemx_udma_quiet(static_cast<int32_t>(peer));

                if (pipe_idx == 0U) {
                    aclshmemx_udma_get_nbi<uint8_t, PIPE_S>(
                        get_slot, get_src, nullptr, get_count, static_cast<int32_t>(peer));
                } else {
                    aclshmemx_udma_get_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                        get_slot, get_src, wqe_buf, get_count, static_cast<int32_t>(peer), UDMA_SGE_TEST_SYNC_ID);
                }
                aclshmemx_udma_quiet(static_cast<int32_t>(peer));

                if (pipe_idx == 0U) {
                    aclshmemx_udma_put_signal_nbi<uint8_t, PIPE_S>(
                        signal_slot, src_descs, signal_count, signal_addr, signal_value, static_cast<int32_t>(peer),
                        nullptr, 0U);
                } else {
                    aclshmemx_udma_put_signal_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                        signal_slot, src_descs, signal_count, signal_addr, signal_value, static_cast<int32_t>(peer),
                        wqe_buf, UDMA_SGE_TEST_SYNC_ID);
                }
                aclshmemx_udma_quiet(static_cast<int32_t>(peer));
            }
        }
    }
}

void test_udma_sge_high_count(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMASgeHighCountTest<<<block_dim, nullptr, stream>>>(gva);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMASgeStressTest(GM_ADDR gva)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_SGE_STAGING_UB_BYTES);
    __ubuf__ uint8_t* wqe_buf = reinterpret_cast<__ubuf__ uint8_t*>(buf.Get<uint8_t>().GetPhyAddr());

    const uint32_t my_pe = static_cast<uint32_t>(aclshmem_my_pe());
    const uint32_t npes = static_cast<uint32_t>(aclshmem_n_pes());
    if (npes < 2U) {
        return;
    }
    __gm__ aclshmemx_sge_t* descs = reinterpret_cast<__gm__ aclshmemx_sge_t*>(gva + udma_sge_hc_desc_offset());
    __gm__ uint8_t* dst = gva + udma_sge_hc_stress_dst_offset(npes) + my_pe * UDMA_SGE_HC_TOTAL_BYTES;
    __gm__ uint8_t* wrap_dst = gva + udma_sge_hc_remote_put_offset() + my_pe * UDMA_SGE_HC_TOTAL_BYTES;
    const uint32_t wqe_bb_cnt =
        aclshmemi_udma_get_sge_wqe_bb_cnt(UDMA_SGE_HC_SEGMENT_COUNT, sizeof(aclshmemi_sqe_ctx_t));
    const uint32_t wrap_start = shm::UDMA_SQ_BASKBLK_CNT / wqe_bb_cnt;

    // All-to-all stress: update every peer's source=my_pe slot. Writes after one SQ ring wrap use a
    // second per-source result slot so the host can tell whether the final iterations actually landed.
    for (uint32_t peer = 0; peer < npes; ++peer) {
        if (peer == my_pe) {
            continue;
        }
        for (uint32_t i = 0; i < UDMA_SGE_STRESS_ITERATIONS; ++i) {
            __gm__ uint8_t* target = (i < wrap_start) ? dst : wrap_dst;
            aclshmemx_udma_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                target, descs, wqe_buf, UDMA_SGE_HC_SEGMENT_COUNT, static_cast<int32_t>(peer), UDMA_SGE_TEST_SYNC_ID);
        }
        aclshmemx_udma_quiet(static_cast<int32_t>(peer));
    }
}

void test_udma_put_sge_stress(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMASgeStressTest<<<block_dim, nullptr, stream>>>(gva);
}

constexpr uint32_t UDMA_WRAP_TEST_WQE_SIZE = 64;
constexpr uint32_t UDMA_WRAP_TEST_HEADER_BYTES = 1024;
constexpr uint32_t UDMA_WRAP_TEST_RING_GUARD_BYTES = 256;
constexpr uint32_t UDMA_WRAP_TEST_QP_OFFSET = 256;
constexpr uint32_t UDMA_WRAP_TEST_REMOTE_MEM_OFFSET = 512;
constexpr uint32_t UDMA_WRAP_TEST_EID_OFFSET = 768;
// aclshmemi_udma_queue_state_t backing the test wq_ctx (state_addr points here). Layout constants
// below must not overlap the header region (0..UDMA_WRAP_TEST_HEADER_BYTES).
constexpr uint32_t UDMA_WRAP_TEST_STATE_OFFSET = 896;
constexpr uint32_t UDMA_WRAP_TEST_NOTIFY_HEAD_QWORD = sizeof(aclshmemi_sqe_ctx_t) / sizeof(uint64_t);
constexpr uint64_t UDMA_WRAP_TEST_GUARD_VALUE = 0xC0FFEE1234567890ULL;
constexpr uint32_t UDMA_WRAP_TEST_TPN = 0x3456U;
constexpr uint64_t UDMA_WRAP_TEST_PIPE_S_SIGNAL = 0x1122334455667788ULL;
constexpr uint64_t UDMA_WRAP_TEST_PIPE_MTE3_SIGNAL = 0x8877665544332211ULL;
constexpr uint64_t UDMA_WRAP_TEST_FAA_VALUE = 0x0102030405060708ULL;
constexpr uint64_t UDMA_WRAP_TEST_CAS_SWAP = 0x1112131415161718ULL;
constexpr uint64_t UDMA_WRAP_TEST_CAS_COND = 0x2122232425262728ULL;

constexpr uint32_t UDMA_WRAP_TEST_MULTI_SGE_NUM = 4;
constexpr uint32_t UDMA_WRAP_TEST_MULTI_SGE_STRIDE = 32;
// Maximum SGE count used by the multi-SGE layout tests.
constexpr uint32_t UDMA_WRAP_TEST_MAX_SGE_NUM = 13U;
constexpr uint64_t UDMA_WRAP_TEST_MULTI_SGE_SIGNAL = 0x5566778899AABBCCULL;

enum class UdmaWrapTestResult : uint32_t {
    PIPE_S_LAYOUT_OK = 0,
    PIPE_MTE3_LAYOUT_OK = 1,
    PIPE_S_GUARD_VALUE = 2,
    PIPE_MTE3_GUARD_VALUE = 3,
    FAA_LAYOUT_OK = 4,
    CAS_LAYOUT_OK = 5,
    FAA_GUARD_VALUE = 6,
    CAS_GUARD_VALUE = 7,
    MULTI_SGE_LAYOUT_OK = 8,
    MULTI_SGE_GUARD_VALUE = 9,
    MAX_SGE_LAYOUT_OK = 10,
    MAX_SGE_GUARD_VALUE = 11,
    EXTENDED_SGE_PIPE_S_WRITE_SWEEP_OK = 12,
    EXTENDED_SGE_PIPE_S_READ_SWEEP_OK = 13,
    EXTENDED_SGE_PIPE_S_NOTIFY_SWEEP_OK = 14,
    EXTENDED_SGE_PIPE_MTE3_WRITE_SWEEP_OK = 15,
    EXTENDED_SGE_PIPE_MTE3_READ_SWEEP_OK = 16,
    EXTENDED_SGE_PIPE_MTE3_NOTIFY_SWEEP_OK = 17,
    EXTENDED_SGE_MID_RING_WRITE_PIPE_S_OK = 18,
    EXTENDED_SGE_MID_RING_WRITE_PIPE_MTE3_OK = 19,
    EXTENDED_SGE_MID_RING_NOTIFY_PIPE_S_OK = 20,
    EXTENDED_SGE_MID_RING_NOTIFY_PIPE_MTE3_OK = 21,
    EXTENDED_SGE_RING_END_WRITE_PIPE_S_OK = 22,
    EXTENDED_SGE_RING_END_WRITE_PIPE_MTE3_OK = 23,
    EXTENDED_SGE_RING_END_NOTIFY_PIPE_MTE3_OK = 24,
    EXTENDED_SGE_GUARD_VALUE = 25,
    COUNT = 26,
};

__aicore__ inline uint64_t udma_wrap_test_ring_bytes()
{
    return static_cast<uint64_t>(shm::UDMA_SQ_BASKBLK_CNT) * UDMA_WRAP_TEST_WQE_SIZE;
}

__aicore__ inline __gm__ uint64_t* udma_wrap_test_result(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ uint64_t*>(workspace);
}

__aicore__ inline __gm__ aclshmemi_udma_wq_ctx_t* udma_wrap_test_qp(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ aclshmemi_udma_wq_ctx_t*>(workspace + UDMA_WRAP_TEST_QP_OFFSET);
}

__aicore__ inline __gm__ aclshmemi_udma_queue_state_t* udma_wrap_test_state(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ aclshmemi_udma_queue_state_t*>(workspace + UDMA_WRAP_TEST_STATE_OFFSET);
}

__aicore__ inline __gm__ aclshmemi_ubmem_info_t* udma_wrap_test_remote_mem(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ aclshmemi_ubmem_info_t*>(workspace + UDMA_WRAP_TEST_REMOTE_MEM_OFFSET);
}

__aicore__ inline __gm__ uint64_t* udma_wrap_test_eid(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ uint64_t*>(workspace + UDMA_WRAP_TEST_EID_OFFSET);
}

__aicore__ inline __gm__ uint8_t* udma_wrap_test_pipe_s_ring(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ uint8_t*>(workspace + UDMA_WRAP_TEST_HEADER_BYTES);
}

__aicore__ inline __gm__ uint8_t* udma_wrap_test_pipe_mte3_ring(GM_ADDR workspace)
{
    return udma_wrap_test_pipe_s_ring(workspace) + udma_wrap_test_ring_bytes() + UDMA_WRAP_TEST_RING_GUARD_BYTES;
}

__aicore__ inline __gm__ uint8_t* udma_wrap_test_local_addr(GM_ADDR workspace)
{
    return udma_wrap_test_pipe_mte3_ring(workspace) + udma_wrap_test_ring_bytes() + UDMA_WRAP_TEST_RING_GUARD_BYTES;
}

__aicore__ inline __gm__ aclshmemx_sge_t* udma_wrap_test_multi_sge_desc(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ aclshmemx_sge_t*>(udma_wrap_test_local_addr(workspace) + 3 * MESSAGE_SIZE);
}

__aicore__ inline void udma_wrap_test_clear_wqebbs(__gm__ uint8_t* ring)
{
    __gm__ uint64_t* tail =
        reinterpret_cast<__gm__ uint64_t*>(ring + (shm::UDMA_SQ_BASKBLK_CNT - 1) * UDMA_WRAP_TEST_WQE_SIZE);
    __gm__ uint64_t* head = reinterpret_cast<__gm__ uint64_t*>(ring);
    for (uint32_t i = 0; i < UDMA_WRAP_TEST_WQE_SIZE / sizeof(uint64_t); ++i) {
        tail[i] = 0;
        head[i] = 0;
    }

    __gm__ uint64_t* guard = reinterpret_cast<__gm__ uint64_t*>(ring + udma_wrap_test_ring_bytes());
    for (uint32_t i = 0; i < UDMA_WRAP_TEST_RING_GUARD_BYTES / sizeof(uint64_t); ++i) {
        guard[i] = UDMA_WRAP_TEST_GUARD_VALUE;
    }
}

__aicore__ inline void udma_wrap_test_prepare_fixture(GM_ADDR workspace, __gm__ uint8_t* ring)
{
    __gm__ uint64_t* eid = udma_wrap_test_eid(workspace);
    eid[0] = 0x0123456789ABCDEFULL;
    eid[1] = 0xFEDCBA9876543210ULL;

    __gm__ aclshmemi_ubmem_info_t* remote_mem = udma_wrap_test_remote_mem(workspace);
    remote_mem->token_value_valid = true;
    remote_mem->rmt_jetty_type = ACLSHMEM_UDMA_REMOTE_JETTY_TYPE;
    remote_mem->target_hint = 0x12;
    remote_mem->tpn = UDMA_WRAP_TEST_TPN;
    remote_mem->tid = 0x789A;
    remote_mem->rmt_token_value = 0xBCDEF;
    remote_mem->len = 0;
    remote_mem->addr = 0;
    remote_mem->eid_addr = reinterpret_cast<uint64_t>(eid);

    __gm__ aclshmemi_udma_wq_ctx_t* qp_ctx = udma_wrap_test_qp(workspace);
    qp_ctx->wqn = 0;
    qp_ctx->buf_addr = reinterpret_cast<uint64_t>(ring);
    qp_ctx->wqe_size = UDMA_WRAP_TEST_WQE_SIZE;
    qp_ctx->depth = shm::UDMA_SQ_BASKBLK_CNT;
    // head / tail / cqe_cnt live in the shared queue state the data plane reads via state_addr.
    __gm__ aclshmemi_udma_queue_state_t* state = udma_wrap_test_state(workspace);
    qp_ctx->state_addr = reinterpret_cast<uint64_t>(state);
    state->sq_head = shm::UDMA_SQ_BASKBLK_CNT - 1;
    state->sq_tail = shm::UDMA_SQ_BASKBLK_CNT - 1;
    state->cqe_cnt = 0;
    qp_ctx->db_mode = aclshmemi_udma_db_mode_t::SW_DB;
    qp_ctx->db_addr = 0;
    qp_ctx->sl = 0;
    qp_ctx->amo_addr = reinterpret_cast<uint64_t>(udma_wrap_test_local_addr(workspace) + 2 * MESSAGE_SIZE);
    udma_wrap_test_clear_wqebbs(ring);
}

__aicore__ inline void udma_wrap_test_flush_cleared_wqebbs(__gm__ uint8_t* ring)
{
    // The MTE3 case overwrites WQEBBs cleared by scalar stores, then verifies them with scalar loads.
    dcci_cachelines(ring + (shm::UDMA_SQ_BASKBLK_CNT - 1) * UDMA_WRAP_TEST_WQE_SIZE, UDMA_WRAP_TEST_WQE_SIZE);
    dcci_cachelines(ring, UDMA_WRAP_TEST_WQE_SIZE);
}

__aicore__ inline bool udma_wrap_test_verify_layout(__gm__ uint8_t* ring, uint64_t expected_signal, uint64_t local_addr)
{
    __gm__ uint64_t* first_wqebb =
        reinterpret_cast<__gm__ uint64_t*>(ring + (shm::UDMA_SQ_BASKBLK_CNT - 1) * UDMA_WRAP_TEST_WQE_SIZE);
    __gm__ uint64_t* second_wqebb = reinterpret_cast<__gm__ uint64_t*>(ring);
    __gm__ aclshmemi_sqe_ctx_t* sqe = reinterpret_cast<__gm__ aclshmemi_sqe_ctx_t*>(first_wqebb);
    __gm__ aclshmemi_sge_ctx_t* sge = reinterpret_cast<__gm__ aclshmemi_sge_ctx_t*>(ring + 2 * sizeof(uint64_t));
    __gm__ uint64_t* guard = reinterpret_cast<__gm__ uint64_t*>(ring + udma_wrap_test_ring_bytes());

    bool sqe_ok = sqe->sge_num == 1U && sqe->tp_id == UDMA_WRAP_TEST_TPN;
    bool notify_head_ok =
        first_wqebb[UDMA_WRAP_TEST_NOTIFY_HEAD_QWORD] != 0 && first_wqebb[UDMA_WRAP_TEST_NOTIFY_HEAD_QWORD + 1] != 0;
    bool notify_tail_ok = second_wqebb[0] == expected_signal && second_wqebb[1] == 0;
    bool sge_ok = sge->len == MESSAGE_SIZE && sge->va == local_addr;
    bool guard_ok = true;
    for (uint32_t i = 0; i < UDMA_WRAP_TEST_RING_GUARD_BYTES / sizeof(uint64_t); ++i) {
        guard_ok = guard_ok && guard[i] == UDMA_WRAP_TEST_GUARD_VALUE;
    }
    return sqe_ok && notify_head_ok && notify_tail_ok && sge_ok && guard_ok;
}

__aicore__ inline bool udma_wrap_test_verify_faa_layout(__gm__ uint8_t* ring, uint64_t amo_addr)
{
    __gm__ uint8_t* first_wqebb = ring + (shm::UDMA_SQ_BASKBLK_CNT - 1) * UDMA_WRAP_TEST_WQE_SIZE;
    __gm__ aclshmemi_sge_ctx_t* sge =
        reinterpret_cast<__gm__ aclshmemi_sge_ctx_t*>(first_wqebb + sizeof(aclshmemi_sqe_ctx_t));
    __gm__ uint64_t* second_wqebb = reinterpret_cast<__gm__ uint64_t*>(ring);
    __gm__ uint64_t* guard = reinterpret_cast<__gm__ uint64_t*>(ring + udma_wrap_test_ring_bytes());

    bool sge_ok = sge->len == sizeof(uint64_t) && sge->va == amo_addr;
    bool payload_ok = second_wqebb[0] == UDMA_WRAP_TEST_FAA_VALUE && second_wqebb[1] == 0;
    bool guard_ok = true;
    for (uint32_t i = 0; i < UDMA_WRAP_TEST_RING_GUARD_BYTES / sizeof(uint64_t); ++i) {
        guard_ok = guard_ok && guard[i] == UDMA_WRAP_TEST_GUARD_VALUE;
    }
    return sge_ok && payload_ok && guard_ok;
}

__aicore__ inline bool udma_wrap_test_verify_cas_layout(__gm__ uint8_t* ring, uint64_t amo_addr)
{
    __gm__ uint8_t* first_wqebb = ring + (shm::UDMA_SQ_BASKBLK_CNT - 1) * UDMA_WRAP_TEST_WQE_SIZE;
    __gm__ aclshmemi_sge_ctx_t* sge =
        reinterpret_cast<__gm__ aclshmemi_sge_ctx_t*>(first_wqebb + sizeof(aclshmemi_sqe_ctx_t));
    __gm__ uint64_t* second_wqebb = reinterpret_cast<__gm__ uint64_t*>(ring);
    __gm__ uint64_t* guard = reinterpret_cast<__gm__ uint64_t*>(ring + udma_wrap_test_ring_bytes());

    bool sge_ok = sge->len == sizeof(uint64_t) && sge->va == amo_addr;
    bool payload_ok = second_wqebb[0] == UDMA_WRAP_TEST_CAS_SWAP && second_wqebb[1] == UDMA_WRAP_TEST_CAS_COND;
    bool guard_ok = true;
    for (uint32_t i = 0; i < UDMA_WRAP_TEST_RING_GUARD_BYTES / sizeof(uint64_t); ++i) {
        guard_ok = guard_ok && guard[i] == UDMA_WRAP_TEST_GUARD_VALUE;
    }
    return sge_ok && payload_ok && guard_ok;
}

__aicore__ inline void udma_wrap_test_fill_sge_descs_from_lengths(
    GM_ADDR workspace, uint32_t sge_count, const uint32_t* lengths)
{
    __gm__ aclshmemx_sge_t* descs = udma_wrap_test_multi_sge_desc(workspace);
    __gm__ uint8_t* local_addr = udma_wrap_test_local_addr(workspace);
    for (uint32_t i = 0; i < sge_count; ++i) {
        descs[i].addr = reinterpret_cast<uint64_t>(local_addr + i * UDMA_WRAP_TEST_MULTI_SGE_STRIDE);
        descs[i].len = lengths[i];
        descs[i].reserved = 0;
    }
}

__aicore__ inline void udma_wrap_test_fill_sge_descs(GM_ADDR workspace, uint32_t sge_count, uint32_t* lengths)
{
    for (uint32_t i = 0; i < sge_count; ++i) {
        lengths[i] = 8U + 8U * (i % 3U);
    }
    udma_wrap_test_fill_sge_descs_from_lengths(workspace, sge_count, lengths);
}

template <aclshmemi_udma_opcode_t OP_CODE>
__aicore__ inline bool udma_wrap_test_verify_sge_layout(
    GM_ADDR workspace, __gm__ uint8_t* ring, uint32_t head, uint32_t sge_count, const uint32_t* lengths,
    uint64_t expected_signal)
{
    __gm__ aclshmemi_udma_wq_ctx_t* qp_ctx = udma_wrap_test_qp(workspace);
    __gm__ aclshmemi_sqe_ctx_t* sqe =
        reinterpret_cast<__gm__ aclshmemi_sqe_ctx_t*>(ring + head * UDMA_WRAP_TEST_WQE_SIZE);
    __gm__ aclshmemx_sge_t* descs = udma_wrap_test_multi_sge_desc(workspace);

    bool sqe_ok =
        sqe->sge_num == sge_count && sqe->opcode == static_cast<uint32_t>(OP_CODE) && sqe->tp_id == UDMA_WRAP_TEST_TPN;
    bool notify_ok = true;
    if constexpr (OP_CODE == aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY) {
        // The notify context sits immediately after the SQE and crosses the ring end on wrap.
        __gm__ uint64_t* notify0 = reinterpret_cast<__gm__ uint64_t*>(
            aclshmemi_udma_get_sq_wqe_offset_addr(qp_ctx, head, UDMA_WRAP_TEST_WQE_SIZE, sizeof(aclshmemi_sqe_ctx_t)));
        __gm__ uint64_t* notify1 = reinterpret_cast<__gm__ uint64_t*>(aclshmemi_udma_get_sq_wqe_offset_addr(
            qp_ctx, head, UDMA_WRAP_TEST_WQE_SIZE, sizeof(aclshmemi_sqe_ctx_t) + sizeof(uint64_t)));
        __gm__ uint64_t* notify2 = reinterpret_cast<__gm__ uint64_t*>(aclshmemi_udma_get_sq_wqe_offset_addr(
            qp_ctx, head, UDMA_WRAP_TEST_WQE_SIZE, sizeof(aclshmemi_sqe_ctx_t) + 2 * sizeof(uint64_t)));
        __gm__ uint64_t* notify3 = reinterpret_cast<__gm__ uint64_t*>(aclshmemi_udma_get_sq_wqe_offset_addr(
            qp_ctx, head, UDMA_WRAP_TEST_WQE_SIZE, sizeof(aclshmemi_sqe_ctx_t) + 3 * sizeof(uint64_t)));
        notify_ok = *notify0 != 0U && *notify1 != 0U && *notify2 == expected_signal && *notify3 == 0U;
    }

    bool sges_ok = true;
    for (uint32_t i = 0; i < sge_count; ++i) {
        constexpr uint32_t SGE_OFF =
            sizeof(aclshmemi_sqe_ctx_t) +
            ((OP_CODE == aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY) ? sizeof(aclshmemi_notify_ctx_t) : 0U);
        uint32_t offset = SGE_OFF + i * static_cast<uint32_t>(sizeof(aclshmemi_sge_ctx_t));
        __gm__ aclshmemi_sge_ctx_t* sge = reinterpret_cast<__gm__ aclshmemi_sge_ctx_t*>(
            aclshmemi_udma_get_sq_wqe_offset_addr(qp_ctx, head, UDMA_WRAP_TEST_WQE_SIZE, offset));
        sges_ok = sges_ok && sge->len == lengths[i] && sge->va == descs[i].addr;
    }

    bool guard_ok = true;
    __gm__ uint64_t* guard = reinterpret_cast<__gm__ uint64_t*>(ring + udma_wrap_test_ring_bytes());
    for (uint32_t i = 0; i < UDMA_WRAP_TEST_RING_GUARD_BYTES / sizeof(uint64_t); ++i) {
        guard_ok = guard_ok && guard[i] == UDMA_WRAP_TEST_GUARD_VALUE;
    }
    return sqe_ok && notify_ok && sges_ok && guard_ok;
}

__aicore__ inline uint64_t udma_wrap_test_ring_guard(GM_ADDR workspace, bool use_mte3)
{
    __gm__ uint8_t* ring = use_mte3 ? udma_wrap_test_pipe_mte3_ring(workspace) : udma_wrap_test_pipe_s_ring(workspace);
    return *reinterpret_cast<__gm__ uint64_t*>(ring + udma_wrap_test_ring_bytes());
}

template <aclshmemi_udma_opcode_t OP_CODE>
__aicore__ inline bool udma_wrap_test_run_sge_case_with_lengths(
    GM_ADDR workspace, uint32_t sge_count, const uint32_t* lengths, bool use_mte3, uint64_t signal,
    __ubuf__ uint8_t* ub_scratch, uint32_t head)
{
    udma_wrap_test_fill_sge_descs_from_lengths(workspace, sge_count, lengths);
    __gm__ aclshmemx_sge_t* descs = udma_wrap_test_multi_sge_desc(workspace);
    __gm__ uint8_t* local_addr = udma_wrap_test_local_addr(workspace);
    __gm__ uint8_t* ring = use_mte3 ? udma_wrap_test_pipe_mte3_ring(workspace) : udma_wrap_test_pipe_s_ring(workspace);
    udma_wrap_test_prepare_fixture(workspace, ring);

    aclshmemi_udma_addr_ctx_t addr_ctx{
        reinterpret_cast<uint64_t>(aclshmemi_get_state()->heap_base), udma_wrap_test_remote_mem(workspace)->addr};
    aclshmemi_udma_params_t<uint8_t, OP_CODE> params{};
    if constexpr (OP_CODE == aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY) {
        params.sig_addr = reinterpret_cast<__gm__ uint64_t*>(local_addr + MESSAGE_SIZE);
        params.signal = signal;
    }
    constexpr uint32_t SGE_OFF =
        sizeof(aclshmemi_sqe_ctx_t) +
        ((OP_CODE == aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY) ? sizeof(aclshmemi_notify_ctx_t) : 0U);
    uint32_t wqe_bb_cnt = aclshmemi_udma_get_sge_wqe_bb_cnt(sge_count, SGE_OFF);

    if (use_mte3) {
        aclshmemi_udma_flush_sq_wqebbs(udma_wrap_test_qp(workspace), head, UDMA_WRAP_TEST_WQE_SIZE, wqe_bb_cnt);
        aclshmemi_udma_stage_sge_wqe<uint8_t, OP_CODE>(
            ub_scratch, local_addr, udma_wrap_test_remote_mem(workspace), descs, sge_count, params, addr_ctx);
        aclshmemi_udma_submit_wqe_from_ub_to_sq(
            udma_wrap_test_qp(workspace), udma_wrap_test_state(workspace), head, head + wqe_bb_cnt, 0U, ub_scratch,
            UDMA_WRAP_TEST_WQE_SIZE, 0U, wqe_bb_cnt);
    } else {
        const aclshmemi_udma_sge_fill_ctx_t fill_ctx{
            udma_wrap_test_qp(workspace),
            udma_wrap_test_remote_mem(workspace),
            local_addr,
            head,
            UDMA_WRAP_TEST_WQE_SIZE,
            wqe_bb_cnt};
        aclshmemi_udma_fill_sge_post_send_wqe<uint8_t, OP_CODE>(fill_ctx, descs, sge_count, params, addr_ctx);
    }

    // Exercise the debug dump (including wrap) and assert every SGE address stays inside the SQ ring.
    ACLSHMEM_DEBUG_FUNC(aclshmemi_dump_sq_wqe_sge, udma_wrap_test_qp(workspace), head, UDMA_WRAP_TEST_WQE_SIZE);
    bool dump_guard_ok = true;
    const uint64_t ring_begin = reinterpret_cast<uint64_t>(ring);
    const uint64_t ring_end = ring_begin + udma_wrap_test_ring_bytes();
    for (uint32_t i = 0; i < sge_count; ++i) {
        uint64_t sge_addr = reinterpret_cast<uint64_t>(aclshmemi_udma_get_sq_wqe_offset_addr(
            udma_wrap_test_qp(workspace), head, UDMA_WRAP_TEST_WQE_SIZE,
            SGE_OFF + i * static_cast<uint32_t>(sizeof(aclshmemi_sge_ctx_t))));
        dump_guard_ok = dump_guard_ok && sge_addr >= ring_begin && sge_addr + sizeof(aclshmemi_sge_ctx_t) <= ring_end;
    }
    return dump_guard_ok &&
           udma_wrap_test_verify_sge_layout<OP_CODE>(workspace, ring, head, sge_count, lengths, signal);
}

template <aclshmemi_udma_opcode_t OP_CODE>
__aicore__ inline bool udma_wrap_test_run_sge_case(
    GM_ADDR workspace, uint32_t sge_count, bool use_mte3, uint64_t signal, __ubuf__ uint8_t* ub_scratch, uint32_t head)
{
    uint32_t lengths[UDMA_WRAP_TEST_MAX_SGE_NUM];
    udma_wrap_test_fill_sge_descs(workspace, sge_count, lengths);
    return udma_wrap_test_run_sge_case_with_lengths<OP_CODE>(
        workspace, sge_count, lengths, use_mte3, signal, ub_scratch, head);
}

template <aclshmemi_udma_opcode_t OP_CODE>
__aicore__ inline bool udma_wrap_test_run_sge_sweep(
    GM_ADDR workspace, bool use_mte3, __ubuf__ uint8_t* ub_scratch, const uint32_t* counts, uint32_t count_num,
    uint64_t signal, uint32_t head)
{
    bool ok = true;
    for (uint32_t i = 0; i < count_num; ++i) {
        bool case_ok = udma_wrap_test_run_sge_case<OP_CODE>(workspace, counts[i], use_mte3, signal, ub_scratch, head);
        if (!case_ok) {
            AscendC::printf(
                "multi-SGE layout check failed: opcode=%u sge_count=%u mte3=%u\n", static_cast<uint32_t>(OP_CODE),
                counts[i], static_cast<uint32_t>(use_mte3));
        }
        ok = ok && case_ok;
    }
    return ok;
}

__aicore__ inline void udma_wrap_test_run_multi_sge(
    GM_ADDR workspace, __gm__ uint64_t* result, __ubuf__ uint8_t* ub_scratch)
{
    result[static_cast<uint32_t>(UdmaWrapTestResult::MULTI_SGE_LAYOUT_OK)] =
        udma_wrap_test_run_sge_case<aclshmemi_udma_opcode_t::UDMA_OP_WRITE>(
            workspace, UDMA_WRAP_TEST_MULTI_SGE_NUM, false, 0U, nullptr, shm::UDMA_SQ_BASKBLK_CNT - 1U) ?
            1U :
            0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::MULTI_SGE_GUARD_VALUE)] =
        udma_wrap_test_ring_guard(workspace, false);
    result[static_cast<uint32_t>(UdmaWrapTestResult::MAX_SGE_LAYOUT_OK)] =
        udma_wrap_test_run_sge_case<aclshmemi_udma_opcode_t::UDMA_OP_WRITE>(
            workspace, UDMA_WRAP_TEST_MAX_SGE_NUM, false, 0U, nullptr, shm::UDMA_SQ_BASKBLK_CNT - 1U) ?
            1U :
            0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::MAX_SGE_GUARD_VALUE)] =
        udma_wrap_test_ring_guard(workspace, false);

    // Sweep every WQEBB boundary (1/2/3/4) on both submission paths and for all three opcodes.
    const uint32_t pipe_s_write_counts[] = {1U, 2U, 5U, 6U, 9U, 10U};
    const uint32_t pipe_s_read_counts[] = {6U};
    const uint32_t pipe_s_notify_counts[] = {1U, 4U, 11U};
    const uint32_t mte3_write_counts[] = {1U, 6U, 13U};
    const uint32_t mte3_read_counts[] = {6U};
    const uint32_t mte3_notify_counts[] = {1U, 4U, 11U};
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_PIPE_S_WRITE_SWEEP_OK)] =
        udma_wrap_test_run_sge_sweep<aclshmemi_udma_opcode_t::UDMA_OP_WRITE>(
            workspace, false, nullptr, pipe_s_write_counts, 6U, 0U, shm::UDMA_SQ_BASKBLK_CNT - 1U) ?
            1U :
            0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_PIPE_S_READ_SWEEP_OK)] =
        udma_wrap_test_run_sge_sweep<aclshmemi_udma_opcode_t::UDMA_OP_READ>(
            workspace, false, nullptr, pipe_s_read_counts, 1U, 0U, shm::UDMA_SQ_BASKBLK_CNT - 1U) ?
            1U :
            0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_PIPE_S_NOTIFY_SWEEP_OK)] =
        udma_wrap_test_run_sge_sweep<aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY>(
            workspace, false, nullptr, pipe_s_notify_counts, 3U, UDMA_WRAP_TEST_MULTI_SGE_SIGNAL,
            shm::UDMA_SQ_BASKBLK_CNT - 1U) ?
            1U :
            0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_PIPE_MTE3_WRITE_SWEEP_OK)] =
        udma_wrap_test_run_sge_sweep<aclshmemi_udma_opcode_t::UDMA_OP_WRITE>(
            workspace, true, ub_scratch, mte3_write_counts, 3U, 0U, shm::UDMA_SQ_BASKBLK_CNT - 1U) ?
            1U :
            0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_PIPE_MTE3_READ_SWEEP_OK)] =
        udma_wrap_test_run_sge_sweep<aclshmemi_udma_opcode_t::UDMA_OP_READ>(
            workspace, true, ub_scratch, mte3_read_counts, 1U, 0U, shm::UDMA_SQ_BASKBLK_CNT - 1U) ?
            1U :
            0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_PIPE_MTE3_NOTIFY_SWEEP_OK)] =
        udma_wrap_test_run_sge_sweep<aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY>(
            workspace, true, ub_scratch, mte3_notify_counts, 3U, UDMA_WRAP_TEST_MULTI_SGE_SIGNAL,
            shm::UDMA_SQ_BASKBLK_CNT - 1U) ?
            1U :
            0U;

    // Non-wrapped WQE in the middle of the ring (the common runtime case).
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_MID_RING_WRITE_PIPE_S_OK)] =
        udma_wrap_test_run_sge_case<aclshmemi_udma_opcode_t::UDMA_OP_WRITE>(
            workspace, UDMA_WRAP_TEST_MAX_SGE_NUM, false, 0U, nullptr, 100U) ?
            1U :
            0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_MID_RING_WRITE_PIPE_MTE3_OK)] =
        udma_wrap_test_run_sge_case<aclshmemi_udma_opcode_t::UDMA_OP_WRITE>(
            workspace, UDMA_WRAP_TEST_MAX_SGE_NUM, true, 0U, ub_scratch, 100U) ?
            1U :
            0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_MID_RING_NOTIFY_PIPE_S_OK)] =
        udma_wrap_test_run_sge_case<aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY>(
            workspace, UDMA_WRAP_TEST_MAX_SGE_NUM - 2U, false, UDMA_WRAP_TEST_MULTI_SGE_SIGNAL, nullptr, 100U) ?
            1U :
            0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_MID_RING_NOTIFY_PIPE_MTE3_OK)] =
        udma_wrap_test_run_sge_case<aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY>(
            workspace, UDMA_WRAP_TEST_MAX_SGE_NUM - 2U, true, UDMA_WRAP_TEST_MULTI_SGE_SIGNAL, ub_scratch, 100U) ?
            1U :
            0U;

    // Partial first segments: the ring-end split must handle first = 2/3, not just first = 1.
    const uint32_t span_heads[] = {shm::UDMA_SQ_BASKBLK_CNT - 2U, shm::UDMA_SQ_BASKBLK_CNT - 3U};
    bool ring_end_write_pipe_s_ok = true;
    bool ring_end_write_pipe_mte3_ok = true;
    for (uint32_t i = 0; i < 2U; ++i) {
        ring_end_write_pipe_s_ok = udma_wrap_test_run_sge_case<aclshmemi_udma_opcode_t::UDMA_OP_WRITE>(
                                       workspace, UDMA_WRAP_TEST_MAX_SGE_NUM, false, 0U, nullptr, span_heads[i]) &&
                                   ring_end_write_pipe_s_ok;
        ring_end_write_pipe_mte3_ok = udma_wrap_test_run_sge_case<aclshmemi_udma_opcode_t::UDMA_OP_WRITE>(
                                          workspace, UDMA_WRAP_TEST_MAX_SGE_NUM, true, 0U, ub_scratch, span_heads[i]) &&
                                      ring_end_write_pipe_mte3_ok;
    }
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_RING_END_WRITE_PIPE_S_OK)] =
        ring_end_write_pipe_s_ok ? 1U : 0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_RING_END_WRITE_PIPE_MTE3_OK)] =
        ring_end_write_pipe_mte3_ok ? 1U : 0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_RING_END_NOTIFY_PIPE_MTE3_OK)] =
        udma_wrap_test_run_sge_case<aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY>(
            workspace, UDMA_WRAP_TEST_MAX_SGE_NUM - 2U, true, UDMA_WRAP_TEST_MULTI_SGE_SIGNAL, ub_scratch,
            shm::UDMA_SQ_BASKBLK_CNT - 2U) ?
            1U :
            0U;
    result[static_cast<uint32_t>(UdmaWrapTestResult::EXTENDED_SGE_GUARD_VALUE)] =
        udma_wrap_test_ring_guard(workspace, true);
}

__aicore__ inline void udma_wrap_test_run_pipe_s(
    GM_ADDR workspace, __gm__ uint8_t* local_addr, __gm__ uint64_t* signal_addr, __gm__ uint64_t* result)
{
    __gm__ uint8_t* pipe_s_ring = udma_wrap_test_pipe_s_ring(workspace);
    aclshmemi_udma_params_t<uint8_t, aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY> pipe_s_params{
        .sig_addr = signal_addr, .signal = UDMA_WRAP_TEST_PIPE_S_SIGNAL};
    aclshmemi_udma_addr_ctx_t addr_ctx{
        reinterpret_cast<uint64_t>(aclshmemi_get_state()->heap_base), udma_wrap_test_remote_mem(workspace)->addr};
    udma_wrap_test_prepare_fixture(workspace, pipe_s_ring);
    aclshmemi_udma_fill_post_send_wqe<uint8_t, aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY>(
        udma_wrap_test_qp(workspace), udma_wrap_test_remote_mem(workspace), local_addr, local_addr,
        shm::UDMA_SQ_BASKBLK_CNT - 1, UDMA_WRAP_TEST_WQE_SIZE, MESSAGE_SIZE, pipe_s_params, addr_ctx);
    result[static_cast<uint32_t>(UdmaWrapTestResult::PIPE_S_LAYOUT_OK)] =
        udma_wrap_test_verify_layout(pipe_s_ring, UDMA_WRAP_TEST_PIPE_S_SIGNAL, reinterpret_cast<uint64_t>(local_addr));
    result[static_cast<uint32_t>(UdmaWrapTestResult::PIPE_S_GUARD_VALUE)] =
        *reinterpret_cast<__gm__ uint64_t*>(pipe_s_ring + udma_wrap_test_ring_bytes());
}

__aicore__ inline void udma_wrap_test_run_faa(GM_ADDR workspace, __gm__ uint8_t* local_addr, __gm__ uint64_t* result)
{
    __gm__ uint8_t* pipe_s_ring = udma_wrap_test_pipe_s_ring(workspace);
    aclshmemi_udma_params_t<uint64_t, aclshmemi_udma_opcode_t::UDMA_OPCODE_FAA> faa_params{
        .value = UDMA_WRAP_TEST_FAA_VALUE};
    aclshmemi_udma_addr_ctx_t addr_ctx{
        reinterpret_cast<uint64_t>(aclshmemi_get_state()->heap_base), udma_wrap_test_remote_mem(workspace)->addr};
    udma_wrap_test_prepare_fixture(workspace, pipe_s_ring);
    aclshmemi_udma_fill_post_send_wqe<uint64_t, aclshmemi_udma_opcode_t::UDMA_OPCODE_FAA>(
        udma_wrap_test_qp(workspace), udma_wrap_test_remote_mem(workspace), local_addr, local_addr,
        shm::UDMA_SQ_BASKBLK_CNT - 1, UDMA_WRAP_TEST_WQE_SIZE, sizeof(uint64_t), faa_params, addr_ctx);
    result[static_cast<uint32_t>(UdmaWrapTestResult::FAA_LAYOUT_OK)] =
        udma_wrap_test_verify_faa_layout(pipe_s_ring, udma_wrap_test_qp(workspace)->amo_addr);
    result[static_cast<uint32_t>(UdmaWrapTestResult::FAA_GUARD_VALUE)] =
        *reinterpret_cast<__gm__ uint64_t*>(pipe_s_ring + udma_wrap_test_ring_bytes());
}

__aicore__ inline void udma_wrap_test_run_cas(GM_ADDR workspace, __gm__ uint8_t* local_addr, __gm__ uint64_t* result)
{
    __gm__ uint8_t* pipe_s_ring = udma_wrap_test_pipe_s_ring(workspace);
    aclshmemi_udma_params_t<uint64_t, aclshmemi_udma_opcode_t::UDMA_OP_CAS> cas_params{
        .value = UDMA_WRAP_TEST_CAS_SWAP, .cond = UDMA_WRAP_TEST_CAS_COND};
    aclshmemi_udma_addr_ctx_t addr_ctx{
        reinterpret_cast<uint64_t>(aclshmemi_get_state()->heap_base), udma_wrap_test_remote_mem(workspace)->addr};
    udma_wrap_test_prepare_fixture(workspace, pipe_s_ring);
    aclshmemi_udma_fill_post_send_wqe<uint64_t, aclshmemi_udma_opcode_t::UDMA_OP_CAS>(
        udma_wrap_test_qp(workspace), udma_wrap_test_remote_mem(workspace), local_addr, local_addr,
        shm::UDMA_SQ_BASKBLK_CNT - 1, UDMA_WRAP_TEST_WQE_SIZE, sizeof(uint64_t), cas_params, addr_ctx);
    result[static_cast<uint32_t>(UdmaWrapTestResult::CAS_LAYOUT_OK)] =
        udma_wrap_test_verify_cas_layout(pipe_s_ring, udma_wrap_test_qp(workspace)->amo_addr);
    result[static_cast<uint32_t>(UdmaWrapTestResult::CAS_GUARD_VALUE)] =
        *reinterpret_cast<__gm__ uint64_t*>(pipe_s_ring + udma_wrap_test_ring_bytes());
}

__aicore__ inline void udma_wrap_test_run_pipe_mte3(
    GM_ADDR workspace, __gm__ uint8_t* local_addr, __gm__ uint64_t* signal_addr, __ubuf__ uint8_t* wqe_scratch,
    __gm__ uint64_t* result)
{
    __gm__ uint8_t* pipe_mte3_ring = udma_wrap_test_pipe_mte3_ring(workspace);
    aclshmemi_udma_params_t<uint8_t, aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY> pipe_mte3_params{
        .sig_addr = signal_addr, .signal = UDMA_WRAP_TEST_PIPE_MTE3_SIGNAL};
    aclshmemi_udma_addr_ctx_t addr_ctx{
        reinterpret_cast<uint64_t>(aclshmemi_get_state()->heap_base), udma_wrap_test_remote_mem(workspace)->addr};
    udma_wrap_test_prepare_fixture(workspace, pipe_mte3_ring);
    udma_wrap_test_flush_cleared_wqebbs(pipe_mte3_ring);
    __ubuf__ aclshmemi_sqe_ctx_t* sqe_ub = reinterpret_cast<__ubuf__ aclshmemi_sqe_ctx_t*>(wqe_scratch);
    aclshmemi_udma_fill_sqe_ctx<
        uint8_t, aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY, __ubuf__ aclshmemi_sqe_ctx_t*>(
        sqe_ub, local_addr, udma_wrap_test_remote_mem(workspace), shm::UDMA_SQ_BASKBLK_CNT - 1, pipe_mte3_params,
        addr_ctx);
    __ubuf__ aclshmemi_sge_ctx_t* sge_ub = reinterpret_cast<__ubuf__ aclshmemi_sge_ctx_t*>(
        wqe_scratch + sizeof(aclshmemi_sqe_ctx_t) + sizeof(aclshmemi_notify_ctx_t));
    aclshmemi_fill_sge_header_ctx(sge_ub, MESSAGE_SIZE, reinterpret_cast<uint64_t>(local_addr));
    constexpr uint32_t WQE_BB_CNT = get_wqe_bb_cnt<aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_NOTIFY>();
    aclshmemi_udma_submit_wqe_from_ub_to_sq<WQE_BB_CNT>(
        udma_wrap_test_qp(workspace), udma_wrap_test_state(workspace), shm::UDMA_SQ_BASKBLK_CNT - 1,
        shm::UDMA_SQ_BASKBLK_CNT - 1 + WQE_BB_CNT, 0U, wqe_scratch, UDMA_WRAP_TEST_WQE_SIZE, 0U);
    result[static_cast<uint32_t>(UdmaWrapTestResult::PIPE_MTE3_LAYOUT_OK)] = udma_wrap_test_verify_layout(
        pipe_mte3_ring, UDMA_WRAP_TEST_PIPE_MTE3_SIGNAL, reinterpret_cast<uint64_t>(local_addr));
    result[static_cast<uint32_t>(UdmaWrapTestResult::PIPE_MTE3_GUARD_VALUE)] =
        *reinterpret_cast<__gm__ uint64_t*>(pipe_mte3_ring + udma_wrap_test_ring_bytes());
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAPutSignalSqWrapTest(GM_ADDR workspace)
{
    __gm__ uint64_t* result = udma_wrap_test_result(workspace);
    for (uint32_t i = 0; i < static_cast<uint32_t>(UdmaWrapTestResult::COUNT); ++i) {
        result[i] = 0;
    }

    __gm__ uint8_t* local_addr = udma_wrap_test_local_addr(workspace);
    __gm__ uint64_t* signal_addr = reinterpret_cast<__gm__ uint64_t*>(local_addr + MESSAGE_SIZE);
    udma_wrap_test_run_pipe_s(workspace, local_addr, signal_addr, result);
    udma_wrap_test_run_faa(workspace, local_addr, result);
    udma_wrap_test_run_cas(workspace, local_addr, result);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UDMA_SGE_STAGING_UB_BYTES);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UDMA_SGE_STAGING_UB_BYTES, 0);
    __ubuf__ uint8_t* wqe_scratch = reinterpret_cast<__ubuf__ uint8_t*>(ubLocal.GetPhyAddr());
    __ubuf__ uint64_t* scratch64 = reinterpret_cast<__ubuf__ uint64_t*>(wqe_scratch);
    for (uint32_t i = 0; i < UDMA_SGE_STAGING_UB_BYTES / sizeof(uint64_t); ++i) {
        scratch64[i] = 0;
    }

    udma_wrap_test_run_multi_sge(workspace, result, wqe_scratch);
    udma_wrap_test_run_pipe_mte3(workspace, local_addr, signal_addr, wqe_scratch, result);
}

void test_udma_put_signal_sq_wrap(uint32_t block_dim, void* stream, uint8_t* workspace)
{
    UDMAPutSignalSqWrapTest<<<block_dim, nullptr, stream>>>(workspace);
}

#ifndef ACLSHMEM_RELAY_SUPPORT
enum class UdmaQpTestOperation : int32_t {
    PUT = 0,
    GET = 1,
    PUT_SIGNAL = 2,
};

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAQpDataPathTest(
    GM_ADDR symmetric, GM_ADDR local_buffer, GM_ADDR signal_words, uint32_t slice_size, int32_t peer, int32_t operation,
    uint64_t qp_mask)
{
    const uint32_t qp_idx = AscendC::GetBlockIdx();
    if ((qp_mask & (uint64_t{1} << qp_idx)) == 0) {
        return;
    }
    const uint64_t slice_offset = static_cast<uint64_t>(qp_idx) * slice_size;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> scratch;
    pipe.InitBuffer(scratch, ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE);
    __ubuf__ uint8_t* wqe_scratch = reinterpret_cast<__ubuf__ uint8_t*>(scratch.Get<uint8_t>().GetPhyAddr());

    if (operation == static_cast<int32_t>(UdmaQpTestOperation::PUT)) {
        aclshmemx_udma_qp_put_nbi<uint8_t>(
            symmetric + slice_offset, local_buffer + slice_offset, wqe_scratch, slice_size, peer, qp_idx);
    } else if (operation == static_cast<int32_t>(UdmaQpTestOperation::GET)) {
        aclshmemx_udma_qp_get_nbi<uint8_t>(
            local_buffer + slice_offset, symmetric + slice_offset, wqe_scratch, slice_size, peer, qp_idx);
    } else {
        const uint64_t signal = (static_cast<uint64_t>(aclshmem_my_pe() + 1) << 32) | (qp_idx + 1);
        aclshmemx_udma_qp_put_signal_nbi<uint8_t>(
            symmetric + slice_offset, local_buffer + slice_offset, slice_size,
            reinterpret_cast<__gm__ uint64_t*>(signal_words) + qp_idx, signal, peer, qp_idx, wqe_scratch);
    }
    aclshmemx_udma_qp_quiet(peer, qp_idx);
}

void test_udma_qp_data_path(
    uint32_t block_dim, void* stream, uint8_t* symmetric, uint8_t* local_buffer, uint64_t* signal_words,
    uint32_t slice_size, int32_t peer, int32_t operation, uint64_t qp_mask)
{
    UDMAQpDataPathTest<<<block_dim, nullptr, stream>>>(
        symmetric, local_buffer, reinterpret_cast<uint8_t*>(signal_words), slice_size, peer, operation, qp_mask);
}
#endif
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAHighLevelPutSignalTest(
    GM_ADDR gva, GM_ADDR sig_addr)
{
    int64_t my_pe = aclshmem_my_pe();
    int64_t npes = aclshmem_n_pes();
    auto src_addr = reinterpret_cast<__gm__ uint8_t*>(gva + my_pe * MESSAGE_SIZE);
    auto signal_addr = reinterpret_cast<__gm__ int32_t*>(sig_addr + my_pe * sizeof(int32_t));

    if ASCEND_IS_AIV {
        if (AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        for (int64_t peer = 0; peer < npes; peer++) {
            if (peer == my_pe) {
                continue;
            }
            aclshmem_uint8_put_signal_nbi(
                src_addr, src_addr, MESSAGE_SIZE, signal_addr, 1000, ACLSHMEM_SIGNAL_SET, peer);
        }
    }
}

void test_udma_highlevel_put_signal(uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr)
{
    UDMAHighLevelPutSignalTest<<<block_dim, nullptr, stream>>>(gva, sig_addr);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAHighLevelPutSignalSyncTest(
    GM_ADDR gva, GM_ADDR sig_addr)
{
    int64_t my_pe = aclshmem_my_pe();
    int64_t npes = aclshmem_n_pes();
    auto src_addr = reinterpret_cast<__gm__ uint8_t*>(gva + my_pe * MESSAGE_SIZE);
    auto signal_addr = reinterpret_cast<__gm__ int32_t*>(sig_addr + my_pe * sizeof(int32_t));

    if ASCEND_IS_AIV {
        if (AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        for (int64_t peer = 0; peer < npes; peer++) {
            if (peer == my_pe) {
                continue;
            }
            aclshmem_uint8_put_signal(src_addr, src_addr, MESSAGE_SIZE, signal_addr, 2000, ACLSHMEM_SIGNAL_SET, peer);
        }
    }
}

void test_udma_highlevel_put_signal_sync(uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr)
{
    UDMAHighLevelPutSignalSyncTest<<<block_dim, nullptr, stream>>>(gva, sig_addr);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAHighLevelPutSizeSignalTest(
    GM_ADDR gva, GM_ADDR sig_addr)
{
    int64_t my_pe = aclshmem_my_pe();
    int64_t npes = aclshmem_n_pes();
    auto src_addr = reinterpret_cast<__gm__ void*>(gva + my_pe * MESSAGE_SIZE);
    auto signal_addr = reinterpret_cast<__gm__ int32_t*>(sig_addr + my_pe * sizeof(int32_t));

    if ASCEND_IS_AIV {
        if (AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        for (int64_t peer = 0; peer < npes; peer++) {
            if (peer == my_pe) {
                continue;
            }
            aclshmem_put64_signal_nbi(
                src_addr, src_addr, MESSAGE_SIZE / sizeof(uint64_t), signal_addr, 3000, ACLSHMEM_SIGNAL_SET, peer);
        }
    }
}

void test_udma_highlevel_put_size_signal(uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr)
{
    UDMAHighLevelPutSizeSignalTest<<<block_dim, nullptr, stream>>>(gva, sig_addr);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAHighLevelPutSizeSignalSyncTest(
    GM_ADDR gva, GM_ADDR sig_addr)
{
    int64_t my_pe = aclshmem_my_pe();
    int64_t npes = aclshmem_n_pes();
    auto src_addr = reinterpret_cast<__gm__ void*>(gva + my_pe * MESSAGE_SIZE);
    auto signal_addr = reinterpret_cast<__gm__ int32_t*>(sig_addr + my_pe * sizeof(int32_t));

    if ASCEND_IS_AIV {
        if (AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        for (int64_t peer = 0; peer < npes; peer++) {
            if (peer == my_pe) {
                continue;
            }
            aclshmem_put64_signal(
                src_addr, src_addr, MESSAGE_SIZE / sizeof(uint64_t), signal_addr, 4000, ACLSHMEM_SIGNAL_SET, peer);
        }
    }
}

void test_udma_highlevel_put_size_signal_sync(uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr)
{
    UDMAHighLevelPutSizeSignalSyncTest<<<block_dim, nullptr, stream>>>(gva, sig_addr);
}

extern "C" ACLSHMEM_GLOBAL_VECTOR void UDMAHighLevelPutSignalOverloadsTest(GM_ADDR gva, GM_ADDR sig_addr, bool use_add)
{
    if ASCEND_IS_AIV {
        if (AscendC::GetBlockIdx() != 0 || AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        const int64_t rank = aclshmem_my_pe();
        const int64_t npes = aclshmem_n_pes();
        const uint64_t bank_bytes = npes * UDMA_SIGNAL_SLOT_COUNT * UDMA_SIGNAL_SLOT_BYTES;
        for (int peer = 0; peer < npes; ++peer) {
            if (peer == rank) {
                continue;
            }
            auto* src = reinterpret_cast<__gm__ uint8_t*>(gva + rank * UDMA_SIGNAL_SLOT_COUNT * UDMA_SIGNAL_SLOT_BYTES);
            auto* dst = reinterpret_cast<__gm__ uint8_t*>(
                gva + bank_bytes + rank * UDMA_SIGNAL_SLOT_COUNT * UDMA_SIGNAL_SLOT_BYTES);
            auto* signals = reinterpret_cast<__gm__ int32_t*>(sig_addr) + rank * UDMA_SIGNAL_SLOT_COUNT;
            AscendC::GlobalTensor<uint8_t> src_tensor;
            AscendC::GlobalTensor<uint8_t> dst_tensor;
            AscendC::GlobalTensor<uint32_t> src_size32_tensor;
            AscendC::GlobalTensor<uint32_t> dst_size32_tensor;
#define UDMA_SIGNAL_ARGS(SLOT)                                                                      \
    (dst + (SLOT) * UDMA_SIGNAL_SLOT_BYTES + UDMA_SIGNAL_PREFIX_BYTES),                             \
        (src + (SLOT) * UDMA_SIGNAL_SLOT_BYTES + UDMA_SIGNAL_PREFIX_BYTES), UDMA_SIGNAL_COPY_BYTES, \
        (signals + (SLOT)), 100 + (SLOT), (use_add ? ACLSHMEM_SIGNAL_ADD : ACLSHMEM_SIGNAL_SET), peer
#define UDMA_SIGNAL_TENSOR_ARGS(SLOT)                                                 \
    dst_tensor, src_tensor, UDMA_SIGNAL_COPY_BYTES, (signals + (SLOT)), 100 + (SLOT), \
        (use_add ? ACLSHMEM_SIGNAL_ADD : ACLSHMEM_SIGNAL_SET), peer
#define UDMA_SIGNAL_SIZE32_ARGS(SLOT)                                                                                  \
    (dst + (SLOT) * UDMA_SIGNAL_SLOT_BYTES + UDMA_SIGNAL_PREFIX_BYTES),                                                \
        (src + (SLOT) * UDMA_SIGNAL_SLOT_BYTES + UDMA_SIGNAL_PREFIX_BYTES), UDMA_SIGNAL_COPY_BYTES / sizeof(uint32_t), \
        (signals + (SLOT)), 100 + (SLOT), (use_add ? ACLSHMEM_SIGNAL_ADD : ACLSHMEM_SIGNAL_SET), peer
#define UDMA_SIGNAL_SIZE32_TENSOR_ARGS(SLOT)                                                                           \
    dst_size32_tensor, src_size32_tensor, UDMA_SIGNAL_COPY_BYTES / sizeof(uint32_t), (signals + (SLOT)), 100 + (SLOT), \
        (use_add ? ACLSHMEM_SIGNAL_ADD : ACLSHMEM_SIGNAL_SET), peer
#define UDMA_SET_TENSORS(SLOT)                                                                         \
    do {                                                                                               \
        src_tensor.SetGlobalBuffer(                                                                    \
            src + (SLOT) * UDMA_SIGNAL_SLOT_BYTES + UDMA_SIGNAL_PREFIX_BYTES, UDMA_SIGNAL_SLOT_BYTES); \
        dst_tensor.SetGlobalBuffer(                                                                    \
            dst + (SLOT) * UDMA_SIGNAL_SLOT_BYTES + UDMA_SIGNAL_PREFIX_BYTES, UDMA_SIGNAL_SLOT_BYTES); \
    } while (0)
#define UDMA_SET_SIZE32_TENSORS(SLOT)                                                                             \
    do {                                                                                                          \
        src_size32_tensor.SetGlobalBuffer(                                                                        \
            reinterpret_cast<__gm__ uint32_t*>(src + (SLOT) * UDMA_SIGNAL_SLOT_BYTES + UDMA_SIGNAL_PREFIX_BYTES), \
            UDMA_SIGNAL_SLOT_BYTES / sizeof(uint32_t));                                                           \
        dst_size32_tensor.SetGlobalBuffer(                                                                        \
            reinterpret_cast<__gm__ uint32_t*>(dst + (SLOT) * UDMA_SIGNAL_SLOT_BYTES + UDMA_SIGNAL_PREFIX_BYTES), \
            UDMA_SIGNAL_SLOT_BYTES / sizeof(uint32_t));                                                           \
    } while (0)
            aclshmem_putmem_signal(UDMA_SIGNAL_ARGS(0));
            UDMA_SET_TENSORS(2);
            aclshmem_putmem_signal(UDMA_SIGNAL_TENSOR_ARGS(2));
            aclshmem_put32_signal(UDMA_SIGNAL_SIZE32_ARGS(4));
            UDMA_SET_SIZE32_TENSORS(6);
            aclshmem_put32_signal(UDMA_SIGNAL_SIZE32_TENSOR_ARGS(6));
            aclshmem_uint8_put_signal(UDMA_SIGNAL_ARGS(8));
            UDMA_SET_TENSORS(10);
            aclshmem_uint8_put_signal(UDMA_SIGNAL_TENSOR_ARGS(10));
            // Keep NBI calls last so a later synchronous call cannot hide an
            // early-signal ordering failure from the receiver.
            aclshmem_putmem_signal_nbi(UDMA_SIGNAL_ARGS(1));
            UDMA_SET_TENSORS(3);
            aclshmem_putmem_signal_nbi(UDMA_SIGNAL_TENSOR_ARGS(3));
            aclshmem_put32_signal_nbi(UDMA_SIGNAL_SIZE32_ARGS(5));
            UDMA_SET_SIZE32_TENSORS(7);
            aclshmem_put32_signal_nbi(UDMA_SIGNAL_SIZE32_TENSOR_ARGS(7));
            aclshmem_uint8_put_signal_nbi(UDMA_SIGNAL_ARGS(9));
            UDMA_SET_TENSORS(11);
            aclshmem_uint8_put_signal_nbi(UDMA_SIGNAL_TENSOR_ARGS(11));
#undef UDMA_SET_TENSORS
#undef UDMA_SET_SIZE32_TENSORS
#undef UDMA_SIGNAL_SIZE32_TENSOR_ARGS
#undef UDMA_SIGNAL_SIZE32_ARGS
#undef UDMA_SIGNAL_TENSOR_ARGS
#undef UDMA_SIGNAL_ARGS
        }
        // Observe the contiguous put-with-signal contract on the receiving PE before draining the
        // sender's outstanding NBI operations. Seeing the signal must imply
        // that the corresponding contiguous payload is already visible.
        auto* all_signals = reinterpret_cast<__gm__ int32_t*>(sig_addr);
        auto* errors = all_signals + npes * UDMA_SIGNAL_SLOT_COUNT;
        int32_t error = 0;
        for (int sender = 0; sender < npes; ++sender) {
            if (sender == rank) {
                continue;
            }
            // Check NBI slots first so synchronous cases do not delay the
            // observation window for an early-signal failure.
            for (uint32_t phase = 0; phase < 2; ++phase) {
                const bool check_nbi = phase == 0;
                for (uint32_t slot = 0; slot < UDMA_SIGNAL_SLOT_COUNT; ++slot) {
                    if (UDMA_SIGNAL_ACCEPTANCE_SLOT_IS_NBI(slot) != check_nbi) {
                        continue;
                    }
                    auto* received_signal = all_signals + sender * UDMA_SIGNAL_SLOT_COUNT + slot;
                    const int32_t expected_signal = 100 + slot + (use_add ? UDMA_SIGNAL_INITIAL : 0);
                    aclshmem_signal_wait_until(received_signal, ACLSHMEM_CMP_EQ, expected_signal);
                    auto* received = reinterpret_cast<__gm__ uint8_t*>(
                        gva + bank_bytes + (sender * UDMA_SIGNAL_SLOT_COUNT + slot) * UDMA_SIGNAL_SLOT_BYTES +
                        UDMA_SIGNAL_PREFIX_BYTES);
                    dcci_cachelines(received, 8);
                    for (uint32_t byte = 0; byte < 8; ++byte) {
                        const uint8_t expected = static_cast<uint8_t>(
                            (sender * 31 + slot * 13 + (UDMA_SIGNAL_PREFIX_BYTES + byte) * 7) % 127);
                        if (received[byte] != expected) {
                            error |= 1U << slot;
                        }
                    }
                }
            }
        }
        errors[rank] = error;
        for (int peer = 0; peer < npes; ++peer) {
            if (peer != rank) {
                aclshmemx_udma_quiet(peer);
            }
        }
    }
}

void test_udma_highlevel_put_signal_overloads(
    uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr, bool use_add)
{
    UDMAHighLevelPutSignalOverloadsTest<<<block_dim, nullptr, stream>>>(gva, sig_addr, use_add);
}

extern "C" ACLSHMEM_GLOBAL_VECTOR void UDMAHighLevelPutSignalNonContiguousTensorTest(GM_ADDR gva, GM_ADDR sig_addr)
{
    if ASCEND_IS_AIV {
        if (AscendC::GetBlockIdx() != 0 || AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        const int64_t rank = aclshmem_my_pe();
        const int64_t npes = aclshmem_n_pes();
        const uint64_t bank_bytes = npes * UDMA_SIGNAL_NONCONTIG_SLOT_COUNT * UDMA_SIGNAL_NONCONTIG_SLOT_BYTES;
        auto* src = reinterpret_cast<__gm__ uint8_t*>(
            gva + rank * UDMA_SIGNAL_NONCONTIG_SLOT_COUNT * UDMA_SIGNAL_NONCONTIG_SLOT_BYTES);
        auto* dst = reinterpret_cast<__gm__ uint8_t*>(
            gva + bank_bytes + rank * UDMA_SIGNAL_NONCONTIG_SLOT_COUNT * UDMA_SIGNAL_NONCONTIG_SLOT_BYTES);
        auto* signals = reinterpret_cast<__gm__ int32_t*>(sig_addr) + rank * UDMA_SIGNAL_NONCONTIG_SLOT_COUNT;
        AscendC::GlobalTensor<uint8_t> src_tensor;
        AscendC::GlobalTensor<uint8_t> dst_tensor;
        const non_contiguous_copy_param copy_params{
            UDMA_SIGNAL_NONCONTIG_REPEAT, UDMA_SIGNAL_NONCONTIG_LENGTH, UDMA_SIGNAL_NONCONTIG_LD,
            UDMA_SIGNAL_NONCONTIG_LD};
        for (int peer = 0; peer < npes; ++peer) {
            if (peer == rank) {
                continue;
            }
            for (uint32_t slot = 0; slot < UDMA_SIGNAL_NONCONTIG_SLOT_COUNT; ++slot) {
                auto* src_slot = src + slot * UDMA_SIGNAL_NONCONTIG_SLOT_BYTES + UDMA_SIGNAL_NONCONTIG_PREFIX_BYTES;
                auto* dst_slot = dst + slot * UDMA_SIGNAL_NONCONTIG_SLOT_BYTES + UDMA_SIGNAL_NONCONTIG_PREFIX_BYTES;
                src_tensor.SetGlobalBuffer(src_slot, UDMA_SIGNAL_NONCONTIG_SLOT_BYTES);
                dst_tensor.SetGlobalBuffer(dst_slot, UDMA_SIGNAL_NONCONTIG_SLOT_BYTES);
                const int32_t signal = 100 + static_cast<int32_t>(slot);
                const int sig_op = (slot == 1 || slot == 3) ? ACLSHMEM_SIGNAL_ADD : ACLSHMEM_SIGNAL_SET;
                if (slot == 0 || slot == 1) {
                    aclshmem_uint8_put_signal(
                        dst_tensor, src_tensor, copy_params, signals + slot, signal, sig_op, peer);
                } else {
                    aclshmem_uint8_put_signal_nbi(
                        dst_tensor, src_tensor, copy_params, signals + slot, signal, sig_op, peer);
                }
            }
            aclshmem_quiet();
        }
    }
}

void test_udma_highlevel_put_signal_noncontiguous_tensor(
    uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr)
{
    UDMAHighLevelPutSignalNonContiguousTensorTest<<<block_dim, nullptr, stream>>>(gva, sig_addr);
}

extern "C" ACLSHMEM_GLOBAL_VECTOR void UDMAHighLevelPutSignalSplitTest(
    GM_ADDR gva, GM_ADDR sig_addr, uint64_t elem_size, int32_t signal, uint32_t family, bool nbi, bool use_tensor)
{
    int64_t my_pe = aclshmem_my_pe();
    int64_t npes = aclshmem_n_pes();
    auto src_addr = reinterpret_cast<__gm__ void*>(gva + my_pe * elem_size);
    auto typed_src_addr = reinterpret_cast<__gm__ uint8_t*>(src_addr);
    auto signal_addr = reinterpret_cast<__gm__ int32_t*>(sig_addr + my_pe * sizeof(int32_t));
    AscendC::GlobalTensor<uint8_t> tensor;
    tensor.SetGlobalBuffer(typed_src_addr, elem_size);

    if ASCEND_IS_AIV {
        if (AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        for (int64_t peer = 0; peer < npes; peer++) {
            if (peer == my_pe) {
                continue;
            }
            if (family == UDMA_SIGNAL_SPLIT_PUTMEM) {
                if (use_tensor && nbi) {
                    aclshmem_putmem_signal_nbi(
                        tensor, tensor, elem_size, signal_addr, signal, ACLSHMEM_SIGNAL_SET, peer);
                } else if (use_tensor) {
                    aclshmem_putmem_signal(tensor, tensor, elem_size, signal_addr, signal, ACLSHMEM_SIGNAL_SET, peer);
                } else if (nbi) {
                    aclshmem_putmem_signal_nbi(
                        src_addr, src_addr, elem_size, signal_addr, signal, ACLSHMEM_SIGNAL_SET, peer);
                } else {
                    aclshmem_putmem_signal(
                        src_addr, src_addr, elem_size, signal_addr, signal, ACLSHMEM_SIGNAL_SET, peer);
                }
            } else if (family == UDMA_SIGNAL_SPLIT_SIZE) {
                if (use_tensor && nbi) {
                    aclshmem_put8_signal_nbi(tensor, tensor, elem_size, signal_addr, signal, ACLSHMEM_SIGNAL_SET, peer);
                } else if (use_tensor) {
                    aclshmem_put8_signal(tensor, tensor, elem_size, signal_addr, signal, ACLSHMEM_SIGNAL_SET, peer);
                } else if (nbi) {
                    aclshmem_put8_signal_nbi(
                        src_addr, src_addr, elem_size, signal_addr, signal, ACLSHMEM_SIGNAL_SET, peer);
                } else {
                    aclshmem_put8_signal(src_addr, src_addr, elem_size, signal_addr, signal, ACLSHMEM_SIGNAL_SET, peer);
                }
            } else {
                if (use_tensor && nbi) {
                    aclshmem_uint8_put_signal_nbi(
                        tensor, tensor, elem_size, signal_addr, signal, ACLSHMEM_SIGNAL_SET, peer);
                } else if (use_tensor) {
                    aclshmem_uint8_put_signal(
                        tensor, tensor, elem_size, signal_addr, signal, ACLSHMEM_SIGNAL_SET, peer);
                } else if (nbi) {
                    aclshmem_uint8_put_signal_nbi(
                        typed_src_addr, typed_src_addr, elem_size, signal_addr, signal, ACLSHMEM_SIGNAL_SET, peer);
                } else {
                    aclshmem_uint8_put_signal(
                        typed_src_addr, typed_src_addr, elem_size, signal_addr, signal, ACLSHMEM_SIGNAL_SET, peer);
                }
            }
            if (nbi) {
                aclshmemx_udma_quiet(peer);
            }
        }
    }
}

void test_udma_highlevel_put_signal_split(
    uint32_t block_dim, void* stream, uint8_t* gva, uint8_t* sig_addr, uint64_t elem_size, int32_t signal,
    uint32_t family, bool nbi, bool use_tensor)
{
    UDMAHighLevelPutSignalSplitTest<<<block_dim, nullptr, stream>>>(
        gva, sig_addr, elem_size, signal, family, nbi, use_tensor);
}

// Layout per rank: [src][sum dst][max dst][min dst] slots, followed by one put-value slot per rank.
// The sample (examples/udma_value_reduce) uses a compact per-PE layout covering put_value,
// put_reduce, and get_reduce; keep both layouts in sync when the slot semantics change.
constexpr uint32_t UDMA_REDUCE_REGIONS_PER_RANK = 4;
constexpr uint32_t UDMA_REDUCE_ELEMS = MESSAGE_SIZE / sizeof(int32_t);
constexpr uint64_t UDMA_PUT_VALUE_MAGIC = 0x5A5A000000000000ULL;

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAPutValueReduceTest(GM_ADDR gva)
{
    const int64_t rank = aclshmem_my_pe();
    const int64_t rank_size = aclshmem_n_pes();
    const uint64_t value_base = static_cast<uint64_t>(rank_size) * UDMA_REDUCE_REGIONS_PER_RANK * MESSAGE_SIZE;
    const uint64_t value = UDMA_PUT_VALUE_MAGIC | static_cast<uint64_t>(rank);
    __gm__ int32_t* src = reinterpret_cast<__gm__ int32_t*>(
        gva + static_cast<uint64_t>(rank) * UDMA_REDUCE_REGIONS_PER_RANK * MESSAGE_SIZE);
    __gm__ int32_t* sum_dst = src + MESSAGE_SIZE / sizeof(int32_t);
    __gm__ int32_t* max_dst = src + 2 * MESSAGE_SIZE / sizeof(int32_t);
    __gm__ int32_t* min_dst = src + 3 * MESSAGE_SIZE / sizeof(int32_t);

    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        GM_ADDR value_dst = gva + value_base + static_cast<uint64_t>(rank) * MESSAGE_SIZE;
        aclshmemx_udma_put_value_nbi<uint64_t>(
            reinterpret_cast<__gm__ uint64_t*>(value_dst), value, static_cast<int32_t>(peer));
        aclshmemx_udma_quiet(static_cast<int32_t>(peer));

        aclshmemx_udma_put_reduce_nbi<int32_t, ACLSHMEMX_REDUCE_ADD>(
            sum_dst, src, UDMA_REDUCE_ELEMS, static_cast<int32_t>(peer));
        aclshmemx_udma_quiet(static_cast<int32_t>(peer));
        aclshmemx_udma_put_reduce_nbi<int32_t, ACLSHMEMX_REDUCE_MAX>(
            max_dst, src, UDMA_REDUCE_ELEMS, static_cast<int32_t>(peer));
        aclshmemx_udma_quiet(static_cast<int32_t>(peer));
        aclshmemx_udma_put_reduce_nbi<int32_t, ACLSHMEMX_REDUCE_MIN>(
            min_dst, src, UDMA_REDUCE_ELEMS, static_cast<int32_t>(peer));
        aclshmemx_udma_quiet(static_cast<int32_t>(peer));
    }
}

void test_udma_put_value_reduce(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAPutValueReduceTest<<<block_dim, nullptr, stream>>>(gva);
}

// Type-encoding coverage: each reduce dtype (except int32, covered above) gets a 64-byte
// src/dst slot pair, followed by one inline-value slot.
constexpr uint32_t UDMA_TYPE_SLOT_BYTES = 64;
constexpr uint32_t UDMA_TYPE_REDUCE_TYPES = 6;
constexpr uint32_t UDMA_TYPE_VALUE_SLOT = UDMA_TYPE_REDUCE_TYPES * 2;
constexpr uint32_t UDMA_TYPE_SLOTS_PER_RANK = UDMA_TYPE_VALUE_SLOT + 1;

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAPutValueTypeCoverageTest(GM_ADDR gva)
{
    const int64_t rank = aclshmem_my_pe();
    const int64_t rank_size = aclshmem_n_pes();
    __gm__ uint8_t* base = gva + static_cast<uint64_t>(rank) * UDMA_TYPE_SLOTS_PER_RANK * UDMA_TYPE_SLOT_BYTES;
    __gm__ int8_t* int8_src = reinterpret_cast<__gm__ int8_t*>(base);
    __gm__ int8_t* int8_dst = reinterpret_cast<__gm__ int8_t*>(base + UDMA_TYPE_SLOT_BYTES);
    __gm__ int16_t* int16_src = reinterpret_cast<__gm__ int16_t*>(base + 2 * UDMA_TYPE_SLOT_BYTES);
    __gm__ int16_t* int16_dst = reinterpret_cast<__gm__ int16_t*>(base + 3 * UDMA_TYPE_SLOT_BYTES);
    __gm__ uint32_t* uint32_src = reinterpret_cast<__gm__ uint32_t*>(base + 4 * UDMA_TYPE_SLOT_BYTES);
    __gm__ uint32_t* uint32_dst = reinterpret_cast<__gm__ uint32_t*>(base + 5 * UDMA_TYPE_SLOT_BYTES);
    __gm__ half* half_src = reinterpret_cast<__gm__ half*>(base + 6 * UDMA_TYPE_SLOT_BYTES);
    __gm__ half* half_dst = reinterpret_cast<__gm__ half*>(base + 7 * UDMA_TYPE_SLOT_BYTES);
    __gm__ float* float_src = reinterpret_cast<__gm__ float*>(base + 8 * UDMA_TYPE_SLOT_BYTES);
    __gm__ float* float_dst = reinterpret_cast<__gm__ float*>(base + 9 * UDMA_TYPE_SLOT_BYTES);
    __gm__ bfloat16_t* bf16_src = reinterpret_cast<__gm__ bfloat16_t*>(base + 10 * UDMA_TYPE_SLOT_BYTES);
    __gm__ bfloat16_t* bf16_dst = reinterpret_cast<__gm__ bfloat16_t*>(base + 11 * UDMA_TYPE_SLOT_BYTES);
    __gm__ half* value_dst = reinterpret_cast<__gm__ half*>(base + UDMA_TYPE_VALUE_SLOT * UDMA_TYPE_SLOT_BYTES);
    const half inline_value = static_cast<half>(1.0f);

    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        const int32_t target = static_cast<int32_t>(peer);
        aclshmemx_udma_put_reduce_nbi<int8_t, ACLSHMEMX_REDUCE_ADD>(
            int8_dst, int8_src, UDMA_TYPE_SLOT_BYTES / sizeof(int8_t), target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_put_reduce_nbi<int16_t, ACLSHMEMX_REDUCE_ADD>(
            int16_dst, int16_src, UDMA_TYPE_SLOT_BYTES / sizeof(int16_t), target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_put_reduce_nbi<uint32_t, ACLSHMEMX_REDUCE_ADD>(
            uint32_dst, uint32_src, UDMA_TYPE_SLOT_BYTES / sizeof(uint32_t), target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_put_reduce_nbi<half, ACLSHMEMX_REDUCE_ADD>(
            half_dst, half_src, UDMA_TYPE_SLOT_BYTES / sizeof(half), target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_put_reduce_nbi<float, ACLSHMEMX_REDUCE_ADD>(
            float_dst, float_src, UDMA_TYPE_SLOT_BYTES / sizeof(float), target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_put_reduce_nbi<bfloat16_t, ACLSHMEMX_REDUCE_ADD>(
            bf16_dst, bf16_src, UDMA_TYPE_SLOT_BYTES / sizeof(bfloat16_t), target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_put_value_nbi<half>(value_dst, inline_value, target);
        aclshmemx_udma_quiet(target);
    }
}

void test_udma_put_value_type_coverage(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAPutValueTypeCoverageTest<<<block_dim, nullptr, stream>>>(gva);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAGetReduceTest(GM_ADDR gva)
{
    const int64_t rank = aclshmem_my_pe();
    const int64_t rank_size = aclshmem_n_pes();
    const uint32_t n_ranks = static_cast<uint32_t>(rank_size);
    const uint32_t my_pe = static_cast<uint32_t>(rank);

    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        const uint32_t peer_pe = static_cast<uint32_t>(peer);
        const int32_t target = static_cast<int32_t>(peer);
        // The remote source address uses the peer's own region offset, so on the target PE it
        // resolves to that PE's src slot; the destination is the local slot for this peer.
        __gm__ int32_t* src = reinterpret_cast<__gm__ int32_t*>(gva + udma_get_reduce_src_offset(peer_pe, n_ranks));
        __gm__ int32_t* sum_dst = reinterpret_cast<__gm__ int32_t*>(
            gva + udma_get_reduce_dst_offset(my_pe, peer_pe, UDMA_GET_REDUCE_OP_ADD, n_ranks));
        __gm__ int32_t* max_dst = reinterpret_cast<__gm__ int32_t*>(
            gva + udma_get_reduce_dst_offset(my_pe, peer_pe, UDMA_GET_REDUCE_OP_MAX, n_ranks));
        __gm__ int32_t* min_dst = reinterpret_cast<__gm__ int32_t*>(
            gva + udma_get_reduce_dst_offset(my_pe, peer_pe, UDMA_GET_REDUCE_OP_MIN, n_ranks));

        aclshmemx_udma_get_reduce_nbi<int32_t, ACLSHMEMX_REDUCE_ADD>(sum_dst, src, UDMA_GET_REDUCE_ELEMS, target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_get_reduce_nbi<int32_t, ACLSHMEMX_REDUCE_MAX>(max_dst, src, UDMA_GET_REDUCE_ELEMS, target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_get_reduce_nbi<int32_t, ACLSHMEMX_REDUCE_MIN>(min_dst, src, UDMA_GET_REDUCE_ELEMS, target);
        aclshmemx_udma_quiet(target);
    }
}

void test_udma_get_reduce(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAGetReduceTest<<<block_dim, nullptr, stream>>>(gva);
}

// Type-encoding coverage: int32 is covered above; each remaining reduce dtype gets a 64-byte
// src slot per PE and one 64-byte destination slot per peer and dtype.
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAGetReduceTypeCoverageTest(GM_ADDR gva)
{
    const int64_t rank = aclshmem_my_pe();
    const int64_t rank_size = aclshmem_n_pes();
    const uint32_t n_ranks = static_cast<uint32_t>(rank_size);
    const uint32_t my_pe = static_cast<uint32_t>(rank);
    constexpr uint32_t SLOT_BYTES = UDMA_GET_REDUCE_SLOT_BYTES;

    for (int64_t peer = 0; peer < rank_size; peer++) {
        if (peer == rank) {
            continue;
        }
        const uint32_t peer_pe = static_cast<uint32_t>(peer);
        const int32_t target = static_cast<int32_t>(peer);
        __gm__ int8_t* int8_src =
            reinterpret_cast<__gm__ int8_t*>(gva + udma_get_reduce_type_src_offset(peer_pe, 0, n_ranks));
        __gm__ int8_t* int8_dst =
            reinterpret_cast<__gm__ int8_t*>(gva + udma_get_reduce_type_dst_offset(my_pe, peer_pe, 0, n_ranks));
        __gm__ int16_t* int16_src =
            reinterpret_cast<__gm__ int16_t*>(gva + udma_get_reduce_type_src_offset(peer_pe, 1, n_ranks));
        __gm__ int16_t* int16_dst =
            reinterpret_cast<__gm__ int16_t*>(gva + udma_get_reduce_type_dst_offset(my_pe, peer_pe, 1, n_ranks));
        __gm__ uint32_t* uint32_src =
            reinterpret_cast<__gm__ uint32_t*>(gva + udma_get_reduce_type_src_offset(peer_pe, 2, n_ranks));
        __gm__ uint32_t* uint32_dst =
            reinterpret_cast<__gm__ uint32_t*>(gva + udma_get_reduce_type_dst_offset(my_pe, peer_pe, 2, n_ranks));
        __gm__ half* half_src =
            reinterpret_cast<__gm__ half*>(gva + udma_get_reduce_type_src_offset(peer_pe, 3, n_ranks));
        __gm__ half* half_dst =
            reinterpret_cast<__gm__ half*>(gva + udma_get_reduce_type_dst_offset(my_pe, peer_pe, 3, n_ranks));
        __gm__ float* float_src =
            reinterpret_cast<__gm__ float*>(gva + udma_get_reduce_type_src_offset(peer_pe, 4, n_ranks));
        __gm__ float* float_dst =
            reinterpret_cast<__gm__ float*>(gva + udma_get_reduce_type_dst_offset(my_pe, peer_pe, 4, n_ranks));
        __gm__ bfloat16_t* bf16_src =
            reinterpret_cast<__gm__ bfloat16_t*>(gva + udma_get_reduce_type_src_offset(peer_pe, 5, n_ranks));
        __gm__ bfloat16_t* bf16_dst =
            reinterpret_cast<__gm__ bfloat16_t*>(gva + udma_get_reduce_type_dst_offset(my_pe, peer_pe, 5, n_ranks));

        aclshmemx_udma_get_reduce_nbi<int8_t, ACLSHMEMX_REDUCE_ADD>(
            int8_dst, int8_src, SLOT_BYTES / sizeof(int8_t), target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_get_reduce_nbi<int16_t, ACLSHMEMX_REDUCE_ADD>(
            int16_dst, int16_src, SLOT_BYTES / sizeof(int16_t), target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_get_reduce_nbi<uint32_t, ACLSHMEMX_REDUCE_ADD>(
            uint32_dst, uint32_src, SLOT_BYTES / sizeof(uint32_t), target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_get_reduce_nbi<half, ACLSHMEMX_REDUCE_ADD>(
            half_dst, half_src, SLOT_BYTES / sizeof(half), target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_get_reduce_nbi<float, ACLSHMEMX_REDUCE_ADD>(
            float_dst, float_src, SLOT_BYTES / sizeof(float), target);
        aclshmemx_udma_quiet(target);
        aclshmemx_udma_get_reduce_nbi<bfloat16_t, ACLSHMEMX_REDUCE_ADD>(
            bf16_dst, bf16_src, SLOT_BYTES / sizeof(bfloat16_t), target);
        aclshmemx_udma_quiet(target);
    }
}

void test_udma_get_reduce_type_coverage(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAGetReduceTypeCoverageTest<<<block_dim, nullptr, stream>>>(gva);
}

// Boundary-value coverage: each PE reads the next PE's src slot and checks ADD/MAX/MIN against
// int32_t minimum and maximum values, as well as source/destination win and equal branches.
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void UDMAGetReduceBoundaryTest(GM_ADDR gva)
{
    const int64_t rank = aclshmem_my_pe();
    const int64_t rank_size = aclshmem_n_pes();
    const int64_t peer = (rank + 1) % rank_size;
    const uint32_t my_pe = static_cast<uint32_t>(rank);
    const uint32_t peer_pe = static_cast<uint32_t>(peer);
    const int32_t target = static_cast<int32_t>(peer);

    __gm__ int32_t* src = reinterpret_cast<__gm__ int32_t*>(gva + udma_get_reduce_boundary_src_offset(peer_pe));
    __gm__ int32_t* sum_dst =
        reinterpret_cast<__gm__ int32_t*>(gva + udma_get_reduce_boundary_dst_offset(my_pe, UDMA_GET_REDUCE_OP_ADD));
    __gm__ int32_t* max_dst =
        reinterpret_cast<__gm__ int32_t*>(gva + udma_get_reduce_boundary_dst_offset(my_pe, UDMA_GET_REDUCE_OP_MAX));
    __gm__ int32_t* min_dst =
        reinterpret_cast<__gm__ int32_t*>(gva + udma_get_reduce_boundary_dst_offset(my_pe, UDMA_GET_REDUCE_OP_MIN));

    aclshmemx_udma_get_reduce_nbi<int32_t, ACLSHMEMX_REDUCE_ADD>(sum_dst, src, UDMA_GET_REDUCE_BOUNDARY_ELEMS, target);
    aclshmemx_udma_quiet(target);
    aclshmemx_udma_get_reduce_nbi<int32_t, ACLSHMEMX_REDUCE_MAX>(max_dst, src, UDMA_GET_REDUCE_BOUNDARY_ELEMS, target);
    aclshmemx_udma_quiet(target);
    aclshmemx_udma_get_reduce_nbi<int32_t, ACLSHMEMX_REDUCE_MIN>(min_dst, src, UDMA_GET_REDUCE_BOUNDARY_ELEMS, target);
    aclshmemx_udma_quiet(target);
}

void test_udma_get_reduce_boundary(uint32_t block_dim, void* stream, uint8_t* gva)
{
    UDMAGetReduceBoundaryTest<<<block_dim, nullptr, stream>>>(gva);
}
