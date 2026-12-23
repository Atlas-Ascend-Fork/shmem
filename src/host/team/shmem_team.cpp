/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <bitset>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <iostream>
#include <cmath>
#include <mutex>

#include "acl/acl.h"
#include "shmemi_host_common.h"
std::bitset<ACLSHMEM_MAX_TEAMS> g_team_mask;
aclshmemx_team_t* g_aclshmem_team_pool = nullptr;
std::recursive_mutex g_team_mutex;

#ifdef ACLSHMEM_UNIT_TEST
bool g_fail_next_device_team_update = false;
std::bitset<ACLSHMEM_MAX_TEAMS> g_saved_team_mask;

void aclshmemi_team_fail_next_device_update_for_test()
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    g_fail_next_device_team_update = true;
}

void aclshmemi_team_fill_mask_for_test(int32_t free_team)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    g_saved_team_mask = g_team_mask;
    g_team_mask.set();
    g_team_mask.reset(free_team);
}

void aclshmemi_team_restore_mask_for_test()
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    g_team_mask = g_saved_team_mask;
}
#endif
namespace {
uint8_t* g_team_exchange_buffer = nullptr;
size_t g_team_exchange_buffer_bytes = 0;
uint64_t g_team_rounds[ACLSHMEM_MAX_TEAMS] = {};
size_t g_core_sync_pool_size = 0;

constexpr uint32_t core_sync_stride_for_aiv_count(uint32_t aiv_count)
{
    uint32_t stride = 0;
    uint64_t covered_aivs = 1;
    while (covered_aivs < aiv_count) {
        covered_aivs <<= 1;
        ++stride;
    }
    return stride > 0 ? stride : 1;
}

} // namespace

#define ACLSHMEM_TEAM_CHECK_SINGLE_INSTANCE(func_name)                                                                 \
    do {                                                                                                               \
        if (g_instance_ctx->id != 0) {                                                                                 \
            SHM_LOG_ERROR(                                                                                             \
                (func_name) << " is not supported in multi-instance mode (instance_id=" << g_instance_ctx->id << "). " \
                            << "Only Instance 0 supports team operations. Please Create new instance instead.");       \
            return ACLSHMEM_NOT_SUPPORTED;                                                                             \
        }                                                                                                              \
    } while (0)

inline std::string team_config2string(aclshmemx_team_t* config)
{
    std::ostringstream oss;
    oss << "[team:" << config->team_idx;
    oss << ",npes:" << config->size;
    oss << ",mype:" << config->mype;
    oss << ",start:" << config->start;
    oss << ",stride:" << config->stride;
    oss << "]";
    return oss.str();
}

inline bool is_valid_team(aclshmem_team_t& team)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    bool is_allocated =
        team == ACLSHMEM_TEAM_WORLD || (team >= 0 && team < ACLSHMEM_MAX_TEAMS && g_team_mask.test(team));
    return (
        g_state.is_aclshmem_initialized && g_aclshmem_team_pool != nullptr && team >= 0 && team < ACLSHMEM_MAX_TEAMS &&
        is_allocated && g_state.team_pools[team] != nullptr);
}

// 每个父 team 保留独立的计数和通知槽，连续创建不同父 team 的子队列时沿用各自轮次。
static uint8_t* team_exchange_slot(aclshmem_team_t team)
{
    return g_team_exchange_buffer + team * team_exchange_stride(g_state.npes);
}

static void merge_team_data(TeamMask& ids, const TeamMask& peer_ids)
{
    // 只有每个子成员都空闲的 ID 才能被选中。
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] &= peer_ids[i];
    }
}

static void merge_team_data(int32_t& status, int32_t peer_status)
{
    // 任一父成员创建失败，整个子 team 创建失败。
    if (status == ACLSHMEM_SUCCESS) {
        status = peer_status;
    }
}

// 复用收发缓冲交换位图或状态，父成员全部读完后才能覆盖本轮数据。
template <typename T>
static int32_t exchange_team_data(aclshmem_team_t team, const T& send, T& result)
{
    const auto& parent = g_aclshmem_team_pool[team];
    const auto stream = g_state_host.default_stream;
    const int batch = std::min<uint32_t>(parent.size, TEAM_RECV_BATCH);
    // 复用固定容量的 Host 收集区，避免创建途中分配失败；访问由现有 team 锁保护。
    static std::array<T, TEAM_RECV_BATCH> peer_data;
    const auto timeout =
        std::chrono::seconds(g_boot_handle.timeControlOut ? g_boot_handle.timeControlOut : DEFAULT_TIMEOUT);
    auto* slot = team_exchange_slot(team);
    auto* counter = reinterpret_cast<uint64_t*>(slot);
    auto* device_send = g_team_exchange_buffer + ACLSHMEM_MAX_TEAMS * team_exchange_stride(g_state.npes);
    auto* device_recv = device_send + sizeof(TeamMask);
    // Host 按调用推进轮次，拷贝失败也不回退，后续交换不能冒充本轮通知。
    const uint64_t round_id = ++g_team_rounds[team];
    ACLSHMEM_CHECK_RET(aclrtMemcpy(device_send, sizeof(T), &send, sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE));
    // 第一阶段等全员发布，第二阶段等全员读完，同一信号槽的前驱始终固定。
    for (int phase = 0; phase < 2; ++phase) {
        const uint64_t count = round_id * 2 + phase;
        ACLSHMEM_CHECK_RET(aclrtMemcpy(counter, sizeof(count), &count, sizeof(count), ACL_MEMCPY_HOST_TO_DEVICE));
        int round = 0;
        for (int step = 1; step < parent.size; step <<= 1) {
            const int peer = parent.pe_mapping[(parent.mype + step) % parent.size];
            auto* signal = reinterpret_cast<uint64_t*>(slot + (++round) * ACLSHMEM_SYNCBIT_SIZE);
            (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            aclshmemx_putmem_on_stream(signal, counter, sizeof(count), peer, stream);
            const auto launch_ret = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            const auto sync_ret = aclrtSynchronizeStream(stream);
            ACLSHMEM_CHECK_RET(launch_ret);
            ACLSHMEM_CHECK_RET(sync_ret);
            // 只读本轮已发布的数据；读完后的确认允许前驱先进入下一轮。
            const auto deadline = std::chrono::steady_clock::now() + timeout;
            uint64_t observed = 0;
            while (observed < count) {
                ACLSHMEM_CHECK_RET(
                    aclrtMemcpy(&observed, sizeof(observed), signal, sizeof(observed), ACL_MEMCPY_DEVICE_TO_HOST));
                if (phase == 0 && observed / 2 > round_id) {
                    SHM_LOG_ERROR("parent team exchange was interrupted, team=" << team << ", round=" << round_id);
                    return ACLSHMEM_INNER_ERROR;
                }
                if (observed < count) {
                    if (std::chrono::steady_clock::now() >= deadline) {
                        SHM_LOG_ERROR("parent team notification timeout, team=" << team << ", round=" << round_id);
                        return ACLSHMEM_TIMEOUT_ERROR;
                    }
                    std::this_thread::yield();
                }
            }
        }
        if (phase != 0) {
            continue;
        }
        // 按父 rank 分批收集，每批统一同步并回读，最后一批只处理剩余成员。
        for (int first = 0; first < parent.size; first += batch) {
            const int n = std::min(batch, parent.size - first);
            aclError launch_ret = ACL_SUCCESS;
            for (int i = 0; i < n; ++i) {
                const int pe = first + i;
                if (pe != parent.mype) {
                    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
                    aclshmemx_getmem_on_stream(
                        device_recv + i * sizeof(T), device_send, sizeof(T), parent.pe_mapping[pe], stream);
                    launch_ret = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
                    // 提交失败即停止本批收集，不能把接收区旧数据当成本轮位图或状态。
                    if (launch_ret != ACL_SUCCESS) {
                        break;
                    }
                }
            }
            // 先等待本批已经提交的任务结束，再返回提交错误，避免后续交换复用仍在写入的缓冲。
            const auto sync_ret = aclrtSynchronizeStream(stream);
            ACLSHMEM_CHECK_RET(launch_ret);
            ACLSHMEM_CHECK_RET(sync_ret);
            ACLSHMEM_CHECK_RET(
                aclrtMemcpy(peer_data.data(), n * sizeof(T), device_recv, n * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST));
            // 自身数据直接取本地值，按父 rank 顺序合并所有批次的结果。
            for (int i = 0; i < n; ++i) {
                const T& value = first + i == parent.mype ? send : peer_data[i];
                if (first + i == 0) {
                    result = value;
                } else {
                    merge_team_data(result, value);
                }
            }
        }
    }
    return ACLSHMEM_SUCCESS;
}

// 交换新成员的空闲位图，按 64 位块求交后选择最低空闲 ID；此处不占用槽位。
static int32_t select_common_team_idx(aclshmem_team_t parent_team, bool is_member)
{
    TeamMask free_ids;
    free_ids.fill(UINT64_MAX);
    // 非子成员提供全一位图，选号只受子成员的空闲槽位约束。
    if (is_member) {
        for (int32_t i = 0; i < ACLSHMEM_MAX_TEAMS; ++i) {
            if (g_team_mask.test(i)) {
                free_ids[i / 64] &= ~(1ULL << (i % 64));
            }
        }
    }
    TeamMask common_ids;
    if (exchange_team_data(parent_team, free_ids, common_ids) != ACLSHMEM_SUCCESS) {
        return ACLSHMEM_TEAM_INVALID;
    }
    common_ids[0] &= ~1ULL;
    // 跳过整块已占用的 ID。
    for (size_t i = 0; i < common_ids.size(); ++i) {
        if (common_ids[i] != 0) {
            return static_cast<int32_t>(i * 64 + __builtin_ctzll(common_ids[i]));
        }
    }
    return ACLSHMEM_TEAM_INVALID;
}

// 子 team 创建完成后由父成员汇合。读票失败也投失败票，最终决定在所有成员读完前保持不变。
static int32_t subteam_creation_rendezvous(aclshmem_team_t parent_team, int32_t status, bool& rendezvous_done)
{
    rendezvous_done = false;
    int32_t vote = ACLSHMEM_SUCCESS;
    int32_t ret = exchange_team_data(parent_team, status, vote);
    if (ret != ACLSHMEM_SUCCESS) {
        vote = ACLSHMEM_INNER_ERROR;
    }
    int32_t decision = ACLSHMEM_SUCCESS;
    ACLSHMEM_CHECK_RET(exchange_team_data(parent_team, vote, decision));
    rendezvous_done = true;
    return decision;
}

// ID 复用时同时清零信号和计数；随后必须完成成员就绪确认才能启动新 team 的 barrier。
static int32_t reset_team_sync_state(aclshmem_team_t team)
{
    void* pool = reinterpret_cast<void*>(g_state.sync_pool + static_cast<uint64_t>(team) * SYNC_ARRAY_SIZE);
    void* counter = reinterpret_cast<void*>(g_state.sync_counter + static_cast<uint64_t>(team) * SYNC_COUNTER_SIZE);
    ACLSHMEM_CHECK_RET(aclrtMemset(
        team_exchange_slot(team), team_exchange_stride(g_state.npes), 0, team_exchange_stride(g_state.npes)));
    ACLSHMEM_CHECK_RET(aclrtMemset(pool, SYNC_ARRAY_SIZE, 0, SYNC_ARRAY_SIZE));
    ACLSHMEM_CHECK_RET(aclrtMemset(counter, SYNC_COUNTER_SIZE, 0, SYNC_COUNTER_SIZE));
    g_team_rounds[team] = 0;
    return ACLSHMEM_SUCCESS;
}

inline void release_team_idx(aclshmem_team_t team)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    if (team > ACLSHMEM_TEAM_WORLD && team < ACLSHMEM_MAX_TEAMS) {
        g_team_mask.reset(team);
        if (g_aclshmem_team_pool != nullptr) {
            g_aclshmem_team_pool[team] = {};
        }
    }
}

inline int32_t device_team_update(int team_idx, aclshmemx_team_t* host_team_ptr)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
#ifdef ACLSHMEM_UNIT_TEST
    if (g_fail_next_device_team_update) {
        g_fail_next_device_team_update = false;
        return ACLSHMEM_INNER_ERROR;
    }
#endif
    // device_ptr Malloc
    void* team_ptr = nullptr;
    ACLSHMEM_CHECK_RET(aclrtMalloc(&team_ptr, sizeof(aclshmemx_team_t), ACL_MEM_MALLOC_NORMAL_ONLY));
    auto ret = aclrtMemcpy(
        (aclshmemx_team_t*)team_ptr, sizeof(aclshmemx_team_t), host_team_ptr, sizeof(aclshmemx_team_t),
        ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != 0) {
        SHM_LOG_ERROR("memcpy device team info failed, ret: " << ret);
        if (team_idx == ACLSHMEM_TEAM_WORLD) {
            g_state.team_pools[team_idx] = static_cast<aclshmemx_team_t*>(team_ptr);
            return ret;
        }
        ACLSHMEM_CHECK_RET(aclrtFree(team_ptr));
        return ACLSHMEM_INNER_ERROR;
    }
    g_state.team_pools[team_idx] = (aclshmemx_team_t*)team_ptr;
    return ACLSHMEM_SUCCESS;
}

inline void rollback_team_creation(aclshmem_team_t team)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    auto* device_team = g_state.team_pools[team];
    // 设备表撤销成功前保留对象及槽位，避免已发布的设备引用指向释放后的内存。
    if (device_team != nullptr) {
        g_state.team_pools[team] = nullptr;
        int32_t status = update_device_state();
        // 撤销失败时恢复本地引用并保留槽位，后续显式清理仍能找到这个对象。
        if (status != ACLSHMEM_SUCCESS) {
            g_state.team_pools[team] = device_team;
            SHM_LOG_ERROR("revoke device team failed, team=" << team << ", ret=" << status);
            return;
        }
        status = aclrtFree(device_team);
        if (status != ACL_SUCCESS) {
            g_state.team_pools[team] = device_team;
            SHM_LOG_ERROR("free revoked device team failed, team=" << team << ", ret=" << status);
            return;
        }
    }
    release_team_idx(team);
}

int32_t aclshmemi_team_init_sync_pool()
{
    g_state.sync_pool = (uint64_t)aclshmem_malloc(SYNC_POOL_SIZE);
    if (g_state.sync_pool == 0) {
        SHM_LOG_ERROR("malloc sync pool failed.");
        return ACLSHMEM_INNER_ERROR;
    }
    auto ret = aclrtMemset((void*)g_state.sync_pool, SYNC_POOL_SIZE, 0, SYNC_POOL_SIZE);
    if (ret != 0) {
        SHM_LOG_ERROR("memset sync pool failed. ret=" << ret);
        return ACLSHMEM_INNER_ERROR;
    }
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmemi_team_init_sync_counter()
{
    g_state.sync_counter = (uint64_t)aclshmem_malloc(SYNC_COUNTERS_SIZE);
    if (g_state.sync_counter == 0) {
        SHM_LOG_ERROR("malloc sync counter failed.");
        return ACLSHMEM_INNER_ERROR;
    }
    auto ret = aclrtMemset((void*)g_state.sync_counter, SYNC_COUNTERS_SIZE, 0, SYNC_COUNTERS_SIZE);
    if (ret != 0) {
        SHM_LOG_ERROR("memset sync counter failed.");
        return ACLSHMEM_INNER_ERROR;
    }
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmemi_team_init_core_sync_pool(uint32_t aiv_count)
{
    if (aiv_count == 0) {
        SHM_LOG_ERROR("invalid internal core sync config, aiv_count=" << aiv_count << ", expected aiv_count > 0");
        return ACLSHMEM_INNER_ERROR;
    }
    const uint32_t core_sync_stride = core_sync_stride_for_aiv_count(aiv_count);
    size_t core_sync_pool_size = static_cast<size_t>(aiv_count) * core_sync_stride * ACLSHMEM_SYNCBIT_SIZE;
    auto ret = aclrtMalloc((void**)&(g_state.core_sync_pool), core_sync_pool_size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != 0 || g_state.core_sync_pool == 0) {
        SHM_LOG_ERROR("malloc core sync pool failed.");
        return ACLSHMEM_INNER_ERROR;
    }
    ret = aclrtMemset((void*)g_state.core_sync_pool, core_sync_pool_size, 0, core_sync_pool_size);
    if (ret != 0) {
        SHM_LOG_ERROR("memset core sync pool failed.");
        return ACLSHMEM_INNER_ERROR;
    }
    g_core_sync_pool_size = core_sync_pool_size;
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmemi_team_init_core_sync_counter()
{
    auto ret =
        aclrtMalloc((void**)&(g_state.core_sync_counter), ACLSHMEM_CORE_SYNC_COUNTER_SIZE, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != 0 || g_state.core_sync_counter == 0) {
        SHM_LOG_ERROR("malloc core sync counter failed, ret=" << ret);
        return ACLSHMEM_INNER_ERROR;
    }
    ret = aclrtMemset(
        (void*)g_state.core_sync_counter, ACLSHMEM_CORE_SYNC_COUNTER_SIZE, 0, ACLSHMEM_CORE_SYNC_COUNTER_SIZE);
    if (ret != 0) {
        SHM_LOG_ERROR("memset core sync counter failed, ret=" << ret);
        return ACLSHMEM_INNER_ERROR;
    }
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmemi_team_init(int32_t rank, int32_t size, uint32_t aiv_count)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    /* Initialize ACLSHMEM_TEAM_WORLD */
    if (g_instance_ctx->id == 0) {
        g_team_mask.reset();
        std::fill_n(g_team_rounds, ACLSHMEM_MAX_TEAMS, 0);
    }
    int team_size = g_instance_ctx->id == 0 ? ACLSHMEM_MAX_TEAMS : 1;
    g_aclshmem_team_pool = (aclshmemx_team_t*)calloc(team_size, sizeof(aclshmemx_team_t));
    if (g_aclshmem_team_pool == nullptr) {
        SHM_LOG_ERROR("malloc host shmem team pool failed.");
        return ACLSHMEM_INNER_ERROR;
    }
    for (int i = 0; i < team_size; i++) {
        g_aclshmem_team_pool[i] = aclshmemx_team_t{-1, -1, -1, -1, -1, {0, 0, 0, {'0'}}, {-1}};
    }

    aclshmemx_team_t& aclshmem_team_world = g_aclshmem_team_pool[ACLSHMEM_TEAM_WORLD];
    aclshmem_team_world.team_idx = ACLSHMEM_TEAM_WORLD;
    aclshmem_team_world.start = 0;
    aclshmem_team_world.stride = 1;
    aclshmem_team_world.size = size;
    aclshmem_team_world.mype = rank;
    aclshmemi_team_populate_pe_mappings_from_constant_stride(&aclshmem_team_world);
    int ret = device_team_update(ACLSHMEM_TEAM_WORLD, &aclshmem_team_world);
    if (ret != 0) {
        return ret;
    }

    /* Initialize TEAM SYNC */
    ret = aclshmemi_team_init_sync_pool();
    if (ret != 0) {
        return ret;
    }

    ret = aclshmemi_team_init_sync_counter();
    if (ret != 0) {
        return ret;
    }

    ret = aclshmemi_team_init_core_sync_pool(aiv_count);
    if (ret != 0) {
        return ret;
    }

    ret = aclshmemi_team_init_core_sync_counter();
    if (ret != ACLSHMEM_SUCCESS) {
        return ret;
    }
    // team 创建仅支持实例 0，初始化时预留一份对称发送区和接收区，避免创建时再做全局分配。
    if (g_instance_ctx->id == 0) {
        const auto batch = std::min<uint32_t>(size, TEAM_RECV_BATCH);
        size_t bytes = ACLSHMEM_MAX_TEAMS * team_exchange_stride(size) + (1ULL + batch) * sizeof(TeamMask);
        g_team_exchange_buffer = static_cast<uint8_t*>(aclshmem_malloc(bytes));
        g_team_exchange_buffer_bytes = g_team_exchange_buffer != nullptr ? bytes : 0;
        int32_t local_status = g_team_exchange_buffer == nullptr ? ACLSHMEM_INNER_ERROR :
                                                                   aclrtMemset(g_team_exchange_buffer, bytes, 0, bytes);
        // 初始化时汇总准备结果，失败后由实例回收各自已经取得的资源。
        std::array<int32_t, ACLSHMEM_MAX_PES> peer_status;
        ret = g_boot_handle.allgather(&local_status, peer_status.data(), sizeof(local_status), &g_boot_handle);
        for (int i = 0; ret == ACLSHMEM_SUCCESS && i < size; ++i) {
            ret = peer_status[i];
        }
        if (ret != ACLSHMEM_SUCCESS) {
            return ACLSHMEM_INNER_ERROR;
        }
    }
    return ACLSHMEM_SUCCESS;
}

void aclshmemi_team_switch_context(aclshmemi_team_context& current, const aclshmemi_team_context& next)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    current.pool = g_aclshmem_team_pool;
    current.exchange_buffer = g_team_exchange_buffer;
    current.exchange_buffer_bytes = g_team_exchange_buffer_bytes;
    current.core_sync_pool_size = g_core_sync_pool_size;
    current.mask = g_team_mask;
    g_aclshmem_team_pool = next.pool;
    g_team_exchange_buffer = next.exchange_buffer;
    g_team_exchange_buffer_bytes = next.exchange_buffer_bytes;
    g_core_sync_pool_size = next.core_sync_pool_size;
    g_team_mask = next.mask;
}

int32_t aclshmemi_team_finalize(bool collective)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    /* Destroy all undestroyed teams */
    int team_size = g_instance_ctx->id == 0 ? ACLSHMEM_MAX_TEAMS : 1;
    for (int32_t i = 0; i < team_size; i++) {
        aclshmem_team_t team = i;
        if (!collective && g_state.team_pools[team] != nullptr) {
            // Local teardown starts after access has stopped. The instance's device state is discarded with the heap.
            ACLSHMEM_CHECK_RET(aclrtFree(g_state.team_pools[team]));
            g_state.team_pools[team] = nullptr;
        } else if (collective && is_valid_team(team)) {
            aclshmem_team_destroy(team);
        }
    }

    // 仅实例 0 持有创建协商暂存区，其生命周期与 team 模块一致。
    if (g_instance_ctx->id == 0 && g_team_exchange_buffer != nullptr) {
        if (collective) {
            aclshmem_free(g_team_exchange_buffer);
        }
        g_team_exchange_buffer = nullptr;
        g_team_exchange_buffer_bytes = 0;
    }
    if (g_state.sync_counter != 0) {
        if (collective) {
            aclshmem_free(reinterpret_cast<void*>(g_state.sync_counter));
        }
        g_state.sync_counter = 0;
    }
    if (g_state.sync_pool != 0) {
        if (collective) {
            aclshmem_free(reinterpret_cast<void*>(g_state.sync_pool));
        }
        g_state.sync_pool = 0;
    }
    if (g_state.core_sync_counter != 0) {
        ACLSHMEM_CHECK_RET(aclrtFree(reinterpret_cast<void*>(g_state.core_sync_counter)));
        g_state.core_sync_counter = 0;
    }
    if (g_state.core_sync_pool != 0) {
        ACLSHMEM_CHECK_RET(aclrtFree(reinterpret_cast<void*>(g_state.core_sync_pool)));
        g_state.core_sync_pool = 0;
    }
    if (g_aclshmem_team_pool != nullptr) {
        free(g_aclshmem_team_pool);
        g_aclshmem_team_pool = nullptr;
    }
    if (g_instance_ctx->id == 0) {
        g_team_mask.reset();
    }
    g_core_sync_pool_size = 0;
    return 0;
}

int32_t aclshmemi_team_reset_for_resume(uint64_t instance_id)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    if (g_state.sync_pool == 0 || g_state.sync_counter == 0 || g_state.core_sync_pool == 0 ||
        g_state.core_sync_counter == 0) {
        SHM_LOG_ERROR("[RESUME][TEAM] instance=" << instance_id << " sync buffers are not initialized.");
        return ACLSHMEM_INNER_ERROR;
    }
    // Zero BOTH even and odd generation banks of sync_pool, plus all team sync counters.
    if (aclrtMemset(reinterpret_cast<void*>(g_state.sync_pool), SYNC_POOL_SIZE, 0, SYNC_POOL_SIZE) != ACL_SUCCESS) {
        SHM_LOG_ERROR("[RESUME][TEAM] instance=" << instance_id << " failed to reset sync_pool.");
        return ACLSHMEM_INNER_ERROR;
    }
    if (aclrtMemset(reinterpret_cast<void*>(g_state.sync_counter), SYNC_COUNTERS_SIZE, 0, SYNC_COUNTERS_SIZE) !=
        ACL_SUCCESS) {
        SHM_LOG_ERROR("[RESUME][TEAM] instance=" << instance_id << " failed to reset sync_counter.");
        return ACLSHMEM_INNER_ERROR;
    }

    const size_t core_sync_pool_size = g_core_sync_pool_size;
    if (core_sync_pool_size == 0) {
        SHM_LOG_ERROR("[RESUME][TEAM] instance=" << instance_id << " invalid core_sync_pool_size=0.");
        return ACLSHMEM_INNER_ERROR;
    }
    if (aclrtMemset(reinterpret_cast<void*>(g_state.core_sync_pool), core_sync_pool_size, 0, core_sync_pool_size) !=
        ACL_SUCCESS) {
        SHM_LOG_ERROR("[RESUME][TEAM] instance=" << instance_id << " failed to reset core_sync_pool.");
        return ACLSHMEM_INNER_ERROR;
    }
    if (aclrtMemset(
            reinterpret_cast<void*>(g_state.core_sync_counter), ACLSHMEM_CORE_SYNC_COUNTER_SIZE, 0,
            ACLSHMEM_CORE_SYNC_COUNTER_SIZE) != ACL_SUCCESS) {
        SHM_LOG_ERROR("[RESUME][TEAM] instance=" << instance_id << " failed to reset core_sync_counter.");
        return ACLSHMEM_INNER_ERROR;
    }

    if (instance_id == 0) {
        std::fill_n(g_team_rounds, ACLSHMEM_MAX_TEAMS, 0ULL);
        if (g_team_exchange_buffer != nullptr && g_team_exchange_buffer_bytes > 0) {
            if (aclrtMemset(g_team_exchange_buffer, g_team_exchange_buffer_bytes, 0, g_team_exchange_buffer_bytes) !=
                ACL_SUCCESS) {
                SHM_LOG_ERROR("[RESUME][TEAM] instance=" << instance_id << " failed to reset team_exchange_buffer.");
                return ACLSHMEM_INNER_ERROR;
            }
        }
    }
    return ACLSHMEM_SUCCESS;
}
void aclshmemi_team_populate_from_world_pe_mapping(aclshmemx_team_t* team)
{
    for (int i = 0; i < team->size; i++) {
        int global_pe_index = team->pe_mapping[i];
        team->pe_mapping[global_pe_index + ACLSHMEM_MAX_PES] = i;
    }
}

void aclshmemi_team_populate_pe_mappings_from_constant_stride(aclshmemx_team_t* team)
{
    for (int i = 0; i < team->size; i++) {
        int global_pe_index = team->start + i * team->stride;
        team->pe_mapping[i] = global_pe_index;
    }
    aclshmemi_team_populate_from_world_pe_mapping(team);
}

int32_t aclshmemi_team_pe_mapping(aclshmem_team_t team, int pe)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    if (!is_valid_team(team)) {
        SHM_LOG_ERROR("input team is invalid!, team: " << team);
        return ACLSHMEM_INVALID_PARAM;
    }
    return g_aclshmem_team_pool[team].pe_mapping[pe];
}

int32_t aclshmem_team_split_strided_precheck(
    aclshmem_team_t parent_team, int32_t pe_start, int32_t pe_stride, int32_t pe_size, aclshmem_team_t* new_team)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    if (new_team == nullptr) {
        SHM_LOG_ERROR("output team is null.");
        return ACLSHMEM_INVALID_PARAM;
    }

    *new_team = ACLSHMEM_TEAM_INVALID;
    if (!is_valid_team(parent_team)) {
        SHM_LOG_ERROR("input parent team is invalid!, team: " << parent_team);
        return ACLSHMEM_INVALID_PARAM;
    }

    aclshmemx_team_t* src_team = &g_aclshmem_team_pool[parent_team];

    if (pe_start >= ACLSHMEM_MAX_PES || pe_stride >= ACLSHMEM_MAX_PES || pe_size > ACLSHMEM_MAX_PES) {
        SHM_LOG_ERROR(
            "create team failed, input invalid, pe_start:"
            << pe_start << " pe_size:" << pe_size << " pe_stride:" << pe_stride
            << " required: pe_start/pe_stride must be < " << ACLSHMEM_MAX_PES
            << ", pe_size must be <= " << ACLSHMEM_MAX_PES << ", parent:" << team_config2string(src_team));
        return ACLSHMEM_INVALID_PARAM;
    }
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmem_team_split_strided(
    aclshmem_team_t parent_team, int32_t pe_start, int32_t pe_stride, int32_t pe_size, aclshmem_team_t* new_team)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    // Not Single Instance Mode
    ACLSHMEM_TEAM_CHECK_SINGLE_INSTANCE(__func__);

    auto ret = aclshmem_team_split_strided_precheck(parent_team, pe_start, pe_stride, pe_size, new_team);
    if (ret != ACLSHMEM_SUCCESS) {
        return ret;
    }

    aclshmemx_team_t* src_team = &g_aclshmem_team_pool[parent_team];
    if (pe_start < 0 || pe_start >= src_team->size || pe_size <= 0 || pe_size > src_team->size || pe_stride < 1) {
        SHM_LOG_ERROR(
            "create team failed, input invalid, pe_start:"
            << pe_start << " pe_size:" << pe_size << " pe_stride:" << pe_stride
            << " required: 0 <= pe_start < parent size, "
            << "0 < pe_size <= parent size, pe_stride >= 1, parent:" << team_config2string(src_team));
        return ACLSHMEM_INVALID_PARAM;
    }

    // 在父 team 内验证整个子序列，避免 WORLD 中合法、却不属于父 team 的尾成员。
    const int64_t last_rank = pe_start + static_cast<int64_t>(pe_size - 1) * pe_stride;
    if (last_rank >= src_team->size) {
        return ACLSHMEM_INVALID_PARAM;
    }

    // 嵌套 team 的成员判断使用 WORLD rank，与下面的全局映射保持一致。
    int32_t global_pe = aclshmem_my_pe();
    int32_t global_pe_start = src_team->pe_mapping[pe_start];
    // 单成员 team 只需要一个位置，规范化步长可避免重复嵌套时累乘溢出。
    int32_t global_pe_stride = pe_size == 1 ? 1 : src_team->stride * pe_stride;
    int32_t global_pe_end = global_pe_start + global_pe_stride * (pe_size - 1);

    if (global_pe_start >= aclshmem_n_pes() || global_pe_end >= aclshmem_n_pes()) {
        SHM_LOG_ERROR(
            "create team failed, larger than world size, pe_start:"
            << pe_start << " pe_size:" << pe_size << " pe_stride:" << pe_stride << " world_size:" << aclshmem_n_pes()
            << " parent:" << team_config2string(src_team));
        return ACLSHMEM_INVALID_PARAM;
    }

    aclshmemx_team_t my_team{};
    my_team.mype = (global_pe - global_pe_start) / global_pe_stride;
    bool is_member =
        global_pe >= global_pe_start && (global_pe - global_pe_start) % global_pe_stride == 0 && my_team.mype < pe_size;
    int32_t common_idx = select_common_team_idx(parent_team, is_member);
    const bool reserved = is_member && common_idx != ACLSHMEM_TEAM_INVALID;
    ret = common_idx == ACLSHMEM_TEAM_INVALID ? ACLSHMEM_INNER_ERROR : ACLSHMEM_SUCCESS;
    // 仅子成员占用共同 ID，非成员也参加创建结果汇合。
    if (reserved) {
        g_team_mask.set(common_idx);
        my_team.start = global_pe_start;
        my_team.stride = global_pe_stride;
        my_team.size = pe_size;
        my_team.team_idx = common_idx;
        // 非成员的 WORLD rank 无法翻译为子 team rank，保留 -1。
        for (int i = 0; i < ACLSHMEM_MAX_PES; i++) {
            my_team.pe_mapping[i + ACLSHMEM_MAX_PES] = -1;
        }
        // 填充新 team 与 WORLD 的双向 rank 映射。
        for (int i = 0; i < pe_size; i++) {
            int pe = global_pe_start + i * global_pe_stride;
            my_team.pe_mapping[i] = pe;
            my_team.pe_mapping[pe + ACLSHMEM_MAX_PES] = i;
        }
        g_aclshmem_team_pool[common_idx] = my_team;
        ret = reset_team_sync_state(common_idx);
        // 本地创建失败也参加完成确认，让所有成员统一回滚。
        if (ret == ACLSHMEM_SUCCESS) {
            ret = device_team_update(common_idx, &g_aclshmem_team_pool[common_idx]);
        }
        if (ret == ACLSHMEM_SUCCESS) {
            ret = update_device_state();
        }
    }
    bool rendezvous_done = false;
    if (subteam_creation_rendezvous(parent_team, ret, rendezvous_done) != ACLSHMEM_SUCCESS) {
        // 未读到最终决定时只报错，保留可能已被其他 PE 使用的对象及槽位。
        if (reserved && rendezvous_done) {
            rollback_team_creation(common_idx);
        }
        return ACLSHMEM_INNER_ERROR;
    }
    // 父成员确认创建成功后，子成员才向调用方返回有效句柄。
    if (reserved) {
        *new_team = common_idx;
    }
    return ACLSHMEM_SUCCESS;
}

int aclshmemi_team_split_2d_precheck(
    aclshmem_team_t p_team, int x_range, aclshmem_team_t* x_team, aclshmem_team_t* y_team)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    if (x_team == nullptr || y_team == nullptr) {
        SHM_LOG_ERROR("output team is null.");
        return ACLSHMEM_INVALID_PARAM;
    }

    if (x_range <= 0) {
        SHM_LOG_ERROR("input x range must be larger than 0, x_range: " << x_range << ".");
        return ACLSHMEM_INVALID_PARAM;
    }

    *x_team = ACLSHMEM_TEAM_INVALID;
    *y_team = ACLSHMEM_TEAM_INVALID;
    if (!is_valid_team(p_team)) {
        SHM_LOG_ERROR("input parent team is invalid!, team: " << p_team);
        return ACLSHMEM_INVALID_PARAM;
    }

    return ACLSHMEM_SUCCESS;
}

int aclshmemi_team_split_2d_x(
    aclshmem_team_t& parent_team, int32_t& x_team_counts, int32_t& src_size, int& x_range, aclshmem_team_t*& x_team)
{
    int start = 0;
    int32_t first_error = ACLSHMEM_SUCCESS;
    aclshmemx_team_t* src_team = &g_aclshmem_team_pool[parent_team];

    for (int i = 0; i < x_team_counts; ++i) {
        aclshmem_team_t my_xteam = ACLSHMEM_TEAM_INVALID;
        int x_stride = 1;
        int x_size = ((i == x_team_counts - 1) && (src_size % x_range != 0)) ? src_size % x_range : x_range;
        int ret = aclshmem_team_split_strided(parent_team, start, x_stride, x_size, &my_xteam);
        if (ret != ACLSHMEM_SUCCESS) {
            SHM_LOG_WARN("create x-axis team " << (i + 1) << " of " << x_team_counts << " failed");
            if (first_error == ACLSHMEM_SUCCESS) {
                first_error = ret;
            }
        }
        start += x_range;

        if (my_xteam != ACLSHMEM_TEAM_INVALID) {
            if (*x_team == ACLSHMEM_TEAM_INVALID) {
                *x_team = my_xteam;
                SHM_LOG_INFO("Current pe is " << src_team->mype << " , split x-axis succeeded for x- " << i);
            } else {
                return ACLSHMEM_INNER_ERROR;
            }
        }
    }
    return first_error;
}

int aclshmemi_team_split_2d_y(
    aclshmem_team_t& parent_team, int32_t& y_team_counts, int32_t& src_size, int& x_range, aclshmem_team_t*& y_team)
{
    int start = 0;
    int32_t first_error = ACLSHMEM_SUCCESS;
    aclshmemx_team_t* src_team = &g_aclshmem_team_pool[parent_team];

    for (int i = 0; i < y_team_counts; ++i) {
        aclshmem_team_t my_yteam = ACLSHMEM_TEAM_INVALID;
        int y_stride = x_range;
        int remainder = src_size % x_range;
        int y_range = src_size / x_range;
        int y_size = (remainder && i < remainder) ? y_range + 1 : y_range;

        int ret = aclshmem_team_split_strided(parent_team, start, y_stride, y_size, &my_yteam);
        if (ret != ACLSHMEM_SUCCESS) {
            SHM_LOG_WARN("create y-axis team " << (i + 1) << " of " << y_team_counts << " failed");
            if (first_error == ACLSHMEM_SUCCESS) {
                first_error = ret;
            }
        }

        start += 1;
        if (my_yteam != ACLSHMEM_TEAM_INVALID) {
            if (*y_team == ACLSHMEM_TEAM_INVALID) {
                *y_team = my_yteam;
                SHM_LOG_INFO("Current pe is " << src_team->mype << " , split y-axis succeeded for y- " << i);
            } else {
                return ACLSHMEM_INNER_ERROR;
            }
        }
    }
    return first_error;
}

int aclshmem_team_split_2d(aclshmem_team_t parent_team, int x_range, aclshmem_team_t* x_team, aclshmem_team_t* y_team)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    // Not Single Instance Mode
    ACLSHMEM_TEAM_CHECK_SINGLE_INSTANCE(__func__);

    auto ret = aclshmemi_team_split_2d_precheck(parent_team, x_range, x_team, y_team);
    if (ret != ACLSHMEM_SUCCESS) {
        return ret;
    }

    aclshmemx_team_t* src_team = &g_aclshmem_team_pool[parent_team];
    int32_t src_size = src_team->size;
    if (x_range > src_size) {
        x_range = src_size;
    }
    int32_t x_team_counts = static_cast<int32_t>(std::ceil(src_size / static_cast<double>(x_range)));
    int32_t y_team_counts = x_range;

    int32_t local_ret = aclshmemi_team_split_2d_x(parent_team, x_team_counts, src_size, x_range, x_team);
    // 局部交换出错也完成相同数量的切分调用，保持后续父 team 轮次一致。
    int32_t y_ret = aclshmemi_team_split_2d_y(parent_team, y_team_counts, src_size, x_range, y_team);

    // 父成员确认二维操作的整体结果后，才能发布或销毁各轴 team。
    ret = local_ret == ACLSHMEM_SUCCESS ? y_ret : local_ret;
    bool rendezvous_done = false;
    ret = subteam_creation_rendezvous(parent_team, ret, rendezvous_done);
    if (ret != ACLSHMEM_SUCCESS) {
        // 未读到最终决定时保留对象，避免销毁其他 PE 可能已成功取得的轴 team。
        if (rendezvous_done) {
            if (*x_team != ACLSHMEM_TEAM_INVALID) {
                aclshmem_team_destroy(*x_team);
            }
            if (*y_team != ACLSHMEM_TEAM_INVALID) {
                aclshmem_team_destroy(*y_team);
            }
        }
        *x_team = ACLSHMEM_TEAM_INVALID;
        *y_team = ACLSHMEM_TEAM_INVALID;
        return ACLSHMEM_INNER_ERROR;
    }
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmem_team_translate_pe(aclshmem_team_t src_team, int32_t src_pe, aclshmem_team_t dest_team)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    // Not Single Instance Mode
    ACLSHMEM_TEAM_CHECK_SINGLE_INSTANCE(__func__);

    if (!is_valid_team(src_team) || !is_valid_team(dest_team)) {
        return -1;
    }

    if (src_pe < 0 || src_pe >= g_aclshmem_team_pool[src_team].size) {
        return -1;
    }
    int global_pe = g_aclshmem_team_pool[src_team].pe_mapping[src_pe];
    return g_aclshmem_team_pool[dest_team].pe_mapping[global_pe + ACLSHMEM_MAX_PES];
}

void aclshmem_team_destroy(aclshmem_team_t team)
{
    if (team < 0 || team >= ACLSHMEM_MAX_TEAMS) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    if (!is_valid_team(team)) {
        SHM_LOG_WARN("input team is invalid!, team: " << team);
        return;
    }

    // WORLD 在实例退出时按原有顺序清理，子 team 仍须先撤销设备引用再释放槽位。
    if (team == ACLSHMEM_TEAM_WORLD) {
        if (aclrtFree(g_state.team_pools[team]) != ACL_SUCCESS) {
            SHM_LOG_ERROR("aclrtFree failed for WORLD team");
        }
        g_state.team_pools[team] = nullptr;
        if (update_device_state() != ACLSHMEM_SUCCESS) {
            SHM_LOG_WARN("update state failed when destroying team!");
        }
        return;
    }
    rollback_team_creation(team);
}

int32_t aclshmem_my_pe(void) { return g_state.mype; }

int32_t aclshmem_n_pes(void) { return g_state.npes; }

int32_t aclshmem_team_my_pe(aclshmem_team_t team)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    // Not Single Instance Mode
    ACLSHMEM_TEAM_CHECK_SINGLE_INSTANCE(__func__);

    if (is_valid_team(team)) {
        return g_aclshmem_team_pool[team].mype;
    } else {
        return -1;
    }
}

int32_t aclshmem_team_n_pes(aclshmem_team_t team)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    // Not Single Instance Mode
    ACLSHMEM_TEAM_CHECK_SINGLE_INSTANCE(__func__);

    if (is_valid_team(team)) {
        return g_aclshmem_team_pool[team].size;
    } else {
        return -1;
    }
}

int aclshmem_team_get_config(aclshmem_team_t team, aclshmem_team_config_t* config)
{
    std::lock_guard<std::recursive_mutex> lock(g_team_mutex);
    // Not Single Instance Mode
    ACLSHMEM_TEAM_CHECK_SINGLE_INSTANCE(__func__);

    ACLSHMEM_CHECK_RET(config == nullptr);
    if (is_valid_team(team)) {
        *config = g_aclshmem_team_pool[team].config;
        return 0;
    } else {
        return ACLSHMEM_INVALID_PARAM;
    }
}
