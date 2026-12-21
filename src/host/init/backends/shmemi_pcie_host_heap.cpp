/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "shmemi_pcie_host_heap.h"
#include "shmemi_init_backend.h"
#include "host/shmem_host_def.h"
#include "utils/shmemi_logger.h"

// Linux and CANN Toolkit dependencies for the PCIe host heap implementation.
#ifdef ACLSHMEMI_PCIE_HOST_HEAP_ENABLED
#include "acl/acl.h"
#include "init/shmemi_init.h"
#include "init/shmemi_user_buffer_heap.h"
#include "securec.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>

namespace {

constexpr int64_t LINK_QUERY_FAILED = -1;
constexpr int64_t UNKNOWN_LINK = -2;
// Documented return values of aclrtGetDeviceInfo with ACL_DEV_ATTR_HD_CONNECT_TYPE.
constexpr int64_t PCIE_LINK = 0;
// The PCIe pool uses ordinary POSIX shared pages. aclrtHostRegister requires
// page-locked host memory on Linux 5.10 or earlier, so this path requires 5.11 or later.
// https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1804.html
constexpr unsigned PCIE_HOST_HEAP_KERNEL_BASELINE_MAJOR = 5;
constexpr unsigned PCIE_HOST_HEAP_KERNEL_BASELINE_MINOR = 10;
constexpr int64_t HCCS_LINK = 1;
constexpr int64_t UB_LINK = 2;

struct host_capability {
    int64_t link = LINK_QUERY_FAILED;
    uint64_t size = 0;
    bool supported = false;
    char boot_id[37]{};
};

bool read_boot_id(host_capability& local, int pe, int device_id)
{
    constexpr const char* path = "/proc/sys/kernel/random/boot_id";
    std::ifstream file(path);
    if (!file.is_open()) {
        const int error = errno;
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE disabled: cannot open " << path << " on PE " << pe << ", device " << device_id
                                                    << ", errno: " << error);
        return false;
    }
    std::string id;
    if (!std::getline(file, id)) {
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE disabled: " << path << (file.bad() ? " read error" : " is empty") << " on PE " << pe
                                        << ", device " << device_id);
        return false;
    }
    constexpr auto expected_length = sizeof(local.boot_id) - 1;
    if (id.size() != expected_length) {
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE disabled: invalid " << path << " length on PE " << pe << ", device " << device_id
                                                << ", expected " << expected_length << ", got " << id.size());
        return false;
    }
    const auto status = memcpy_s(local.boot_id, sizeof(local.boot_id), id.c_str(), id.size() + 1);
    if (status != EOK) {
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE disabled: boot ID copy failed on PE " << pe << ", device " << device_id
                                                                  << ", ret: " << status);
        return false;
    }
    return true;
}

bool new_enough_kernel()
{
    utsname info{};
    unsigned major = 0;
    unsigned minor = 0;
    if (uname(&info) != 0 || sscanf_s(info.release, "%u.%u", &major, &minor) != 2) {
        SHM_LOG_WARN("PCIe HOST_SIDE heap requires kernel 5.11 or later. Could not read the running kernel version.");
        return false;
    }
    const bool is_supported =
        major > PCIE_HOST_HEAP_KERNEL_BASELINE_MAJOR ||
        (major == PCIE_HOST_HEAP_KERNEL_BASELINE_MAJOR && minor > PCIE_HOST_HEAP_KERNEL_BASELINE_MINOR);
    if (!is_supported) {
        SHM_LOG_WARN("PCIe HOST_SIDE heap requires kernel 5.11 or later. Running kernel: " << info.release);
    }
    return is_supported;
}

host_capability probe_host_capability(const entity_member& elem, int device_id)
{
    const auto& state = *elem.entity_host_state;
    host_capability local{};
    local.size = state.heap_size;
    const auto link_status = aclrtGetDeviceInfo(device_id, ACL_DEV_ATTR_HD_CONNECT_TYPE, &local.link);
    if (link_status != ACL_SUCCESS) {
        SHM_LOG_WARN(
            "HOST_SIDE link query failed for PE " << state.mype << ", device " << device_id
                                                  << ", ret: " << link_status);
        local.link = LINK_QUERY_FAILED;
    } else if (local.link == LINK_QUERY_FAILED) {
        // Only a failed API call may trigger the legacy VMM fallback.
        local.link = UNKNOWN_LINK;
    }
    if (local.link != PCIE_LINK) {
        return local;
    }
    if (elem.user_buffer_heap_input != nullptr) {
        SHM_LOG_WARN("PCIe HOST_SIDE disabled on PE " << state.mype << ": user-provided heap buffers are unsupported");
    } else if (g_instance_ctx->id != 0) {
        SHM_LOG_WARN(
            "PCIe HOST_SIDE disabled on PE "
            << state.mype << ": only instance 0 is supported, current instance=" << g_instance_ctx->id);
    } else if (new_enough_kernel()) {
        aclrtHostMemMapCapability aiv_map{};
        const auto status = aclrtHostMemMapCapabilities(device_id, ACL_RT_HAC_TYPE_AIV, &aiv_map);
        if (status != ACL_SUCCESS) {
            SHM_LOG_WARN(
                "PCIe HOST_SIDE AIV capability query failed for PE " << state.mype << ", device " << device_id
                                                                     << ", ret: " << status);
        } else if (aiv_map != ACL_RT_HOST_MEM_MAP_SUPPORTED) {
            SHM_LOG_WARN(
                "PCIe HOST_SIDE AIV mapping unsupported for PE " << state.mype << ", device " << device_id
                                                                 << ", capability=" << static_cast<int>(aiv_map));
        } else {
            local.supported = read_boot_id(local, state.mype, device_id);
        }
    }
    return local;
}

bool fill_random_bytes(void* buffer, size_t length, int pe)
{
    auto* data = static_cast<unsigned char*>(buffer);
    size_t filled = 0;
    while (filled < length) {
        const auto count = getrandom(data + filled, length - filled, 0);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            const int error = count < 0 ? errno : 0;
            SHM_LOG_ERROR(
                "PCIe HOST_SIDE getrandom failed for PE " << pe << ", bytes=" << filled << "/" << length
                                                          << ", errno: " << error);
            return false;
        }
        filled += static_cast<size_t>(count);
    }
    return true;
}
} // namespace

struct pcie_host_heap_t::shared_file {
    struct object_metadata {
        char name[96]{};
        uint64_t device = 0;
        uint64_t inode = 0;
        uint64_t bytes = 0;
    };

    object_metadata local{};
    object_metadata expected{};
    int fd = -1;
    const char* owned_name = nullptr;

    ~shared_file()
    {
        if (fd >= 0) {
            close(fd);
        }
        if (owned_name != nullptr) {
            shm_unlink(owned_name);
        }
    }
};

bool pcie_host_heap_t::create_shared_object(int pe, shared_file& file)
{
    auto& local = file.local;
    unsigned long long token[2]{};
    if (!fill_random_bytes(token, sizeof(token), pe)) {
        return false;
    }
    const int name_len = snprintf_s(
        local.name, sizeof(local.name), sizeof(local.name) - 1, "/aclshmem-pcie-%016llx%016llx", token[0], token[1]);
    if (name_len < 0) {
        SHM_LOG_ERROR("PCIe HOST_SIDE shared object name formatting failed for PE " << pe);
        return false;
    }
    file.fd = shm_open(local.name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (file.fd < 0) {
        const int error = errno;
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE shm_open create failed for PE " << pe << ", name=" << local.name << ", errno: " << error);
        return false;
    }
    file.owned_name = local.name;
    if (ftruncate(file.fd, static_cast<off_t>(bytes)) != 0) {
        const int error = errno;
        SHM_LOG_ERROR("PCIe HOST_SIDE ftruncate failed for PE " << pe << ", bytes=" << bytes << ", errno: " << error);
        return false;
    }
    struct stat info {};
    if (fstat(file.fd, &info) != 0) {
        const int error = errno;
        SHM_LOG_ERROR("PCIe HOST_SIDE fstat after create failed for PE " << pe << ", errno: " << error);
        return false;
    }
    local.device = info.st_dev;
    local.inode = info.st_ino;
    local.bytes = info.st_size;
    return true;
}

bool pcie_host_heap_t::open_and_verify_shared_object(int pe, shared_file& file)
{
    const auto& expected = file.expected;
    struct stat info {};
    if (pe != first_pe) {
        file.fd = shm_open(expected.name, O_RDWR, 0);
    }
    if (file.fd < 0) {
        const int error = errno;
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE shm_open failed for PE " << pe << ", name=" << expected.name << ", errno: " << error);
        return false;
    }
    if (fstat(file.fd, &info) != 0) {
        const int error = errno;
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE fstat during object verification failed for PE " << pe << ", name=" << expected.name
                                                                             << ", errno: " << error);
        return false;
    }
    const bool ready = expected.bytes == bytes && static_cast<uint64_t>(info.st_size) == expected.bytes &&
                       static_cast<uint64_t>(info.st_dev) == expected.device &&
                       static_cast<uint64_t>(info.st_ino) == expected.inode;
    if (!ready) {
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE shared object verification failed for PE "
            << pe << ", name=" << expected.name << ", local pool bytes=" << bytes
            << ", expected dev/inode/bytes=" << expected.device << "/" << expected.inode << "/" << expected.bytes
            << ", actual dev/inode/bytes=" << info.st_dev << "/" << info.st_ino << "/" << info.st_size);
    }
    return ready;
}

int pcie_host_heap_t::open_shared_object(
    const aclshmem_device_host_state_t& host, aclshmemi_bootstrap_handle_t* boot, shared_file& file)
{
    auto& local = file.local;
    std::vector<shared_file::object_metadata> objects;
    try {
        objects.resize(host.npes);
    } catch (const std::bad_alloc&) {
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE shared object receive buffer allocation failed for PE " << host.mype
                                                                                    << ", npes=" << host.npes);
    }
    bool ready = !objects.empty();
    if (ready && host.mype == first_pe) {
        ready = create_shared_object(host.mype, file);
    }
    auto ret = aclshmemi_collective_status_gate(ready ? ACLSHMEM_SUCCESS : ACLSHMEM_SMEM_ERROR, host.npes, boot);
    if (ret != ACLSHMEM_SUCCESS) {
        return ret;
    }
    ret = boot->allgather(&local, objects.data(), sizeof(local), boot);
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("PCIe HOST_SIDE shared object allgather failed for PE " << host.mype << ", ret: " << ret);
        return ret;
    }
    file.expected = objects[first_pe];
    ready = open_and_verify_shared_object(host.mype, file);
    return aclshmemi_collective_status_gate(ready ? ACLSHMEM_SUCCESS : ACLSHMEM_SMEM_ERROR, host.npes, boot);
}

int pcie_host_heap_t::map_shared_object(
    const aclshmem_device_host_state_t& host, aclshmemi_bootstrap_handle_t* boot, shared_file& file)
{
    auto* mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, file.fd, 0);
    cpu = mapping == MAP_FAILED ? nullptr : mapping;
    if (mapping == MAP_FAILED) {
        const int error = errno;
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE mmap failed for PE " << host.mype << ", name=" << file.expected.name << ", bytes=" << bytes
                                                 << ", errno: " << error);
    }
    auto ret =
        aclshmemi_collective_status_gate(cpu != nullptr ? ACLSHMEM_SUCCESS : ACLSHMEM_SMEM_ERROR, host.npes, boot);
    if (ret != ACLSHMEM_SUCCESS) {
        return ret;
    }
    if (file.owned_name != nullptr) {
        if (shm_unlink(file.owned_name) == 0) {
            file.owned_name = nullptr;
        } else {
            const int error = errno;
            SHM_LOG_ERROR(
                "PCIe HOST_SIDE shm_unlink failed for PE " << host.mype << ", name=" << file.owned_name
                                                           << ", errno: " << error);
        }
    }
    ret = aclshmemi_collective_status_gate(
        file.owned_name == nullptr ? ACLSHMEM_SUCCESS : ACLSHMEM_SMEM_ERROR, host.npes, boot);
    if (ret != ACLSHMEM_SUCCESS) {
        return ret;
    }
    const auto local_offset = (host.mype - first_pe) * stride;
    // First write faults in this PE's slot under its current NUMA policy.
    // A fault such as SIGBUS is handled by the job launcher.
    std::memset(static_cast<char*>(cpu) + local_offset, 0, stride);
    ret = aclshmemi_collective_status_gate(ACLSHMEM_SUCCESS, host.npes, boot);
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("PCIe HOST_SIDE first-touch status exchange failed for PE " << host.mype << ", ret: " << ret);
    }
    return ret;
}

bool pcie_host_heap_t::register_pool(const aclshmem_device_host_state_t& host)
{
    const auto register_status = aclrtHostRegister(cpu, bytes, ACL_HOST_REGISTER_MAPPED, &alias);
    is_registered = register_status == ACL_SUCCESS;
    if (!is_registered) {
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE aclrtHostRegister failed for PE " << host.mype << ", bytes=" << bytes
                                                              << ", ret: " << register_status);
        return false;
    }
    const auto alias_base = reinterpret_cast<uintptr_t>(alias);
    const auto hbm_base = reinterpret_cast<uintptr_t>(host.p2p_device_heap_base[0]);
    bool ready = alias_base != 0 && alias_base % ALIAS_ALIGNMENT == 0 &&
                 bytes <= std::numeric_limits<uintptr_t>::max() - alias_base;
    if (!ready) {
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE device alias invalid for PE " << host.mype << ", pool bytes=" << bytes
                                                          << ", required alignment=" << ALIAS_ALIGNMENT);
    }
    if (ready && reinterpret_cast<uintptr_t>(host.heap_base) != hbm_base + host.mype * stride) {
        SHM_LOG_ERROR("PCIe HOST_SIDE local HBM layout mismatch for PE " << host.mype << ", stride=" << stride);
        ready = false;
    }
    for (int pe = 0; ready && pe < host.npes; ++pe) {
        ready = reinterpret_cast<uintptr_t>(host.p2p_device_heap_base[pe]) == hbm_base + pe * stride;
        if (!ready) {
            SHM_LOG_ERROR(
                "PCIe HOST_SIDE HBM peer layout mismatch for PE " << host.mype << ", target PE=" << pe
                                                                  << ", stride=" << stride);
        }
    }
    return ready;
}

bool pcie_host_heap_t::allocate_peer_table(
    const aclshmem_device_host_state_t& host, const char* table_name, peer_table& table)
{
    const auto table_bytes = host.npes * sizeof(void*);
    const auto host_status = aclrtMallocHost(reinterpret_cast<void**>(&table.host), table_bytes);
    if (host_status != ACL_SUCCESS) {
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE " << table_name << " table aclrtMallocHost failed for PE " << host.mype
                              << ", bytes=" << table_bytes << ", ret: " << host_status);
        return false;
    }
    std::fill_n(table.host, host.npes, nullptr);
    const auto device_status =
        aclrtMalloc(reinterpret_cast<void**>(&table.device), table_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (device_status != ACL_SUCCESS) {
        SHM_LOG_ERROR(
            "PCIe HOST_SIDE " << table_name << " table aclrtMalloc failed for PE " << host.mype
                              << ", bytes=" << table_bytes << ", ret: " << device_status);
        return false;
    }
    return true;
}

int pcie_host_heap_t::build_peer_tables(
    aclshmem_device_host_state_t& host, aclshmem_device_host_state_t& device, aclshmemi_bootstrap_handle_t* boot,
    bool pool_ready)
{
    // Allocate all three Host peer tables to satisfy the existing update_device_state() contract.
    // PCIe HOST_SIDE currently supports only AIV MTE, so all RDMA and SDMA entries remain null.
    const bool ready = pool_ready && allocate_peer_table(host, "P2P", p2p) && allocate_peer_table(host, "RDMA", rdma) &&
                       allocate_peer_table(host, "SDMA", sdma);
    const auto ret = aclshmemi_collective_status_gate(ready ? ACLSHMEM_SUCCESS : ACLSHMEM_SMEM_ERROR, host.npes, boot);
    if (ret != ACLSHMEM_SUCCESS) {
        return ret;
    }
    const auto alias_base = reinterpret_cast<uintptr_t>(alias);
    for (int pe = first_pe; pe < first_pe + local_pes; ++pe) {
        p2p.host[pe] = reinterpret_cast<void*>(alias_base + (pe - first_pe) * stride);
    }
    host.host_heap_base = p2p.host[host.mype];
    host.p2p_host_heap_base = p2p.host;
    host.rdma_host_heap_base = rdma.host;
    host.sdma_host_heap_base = sdma.host;
    device.p2p_host_heap_base = p2p.device;
    device.rdma_host_heap_base = rdma.device;
    device.sdma_host_heap_base = sdma.device;
    return ACLSHMEM_SUCCESS;
}

int aclshmemi_init_backend::prepare_host_heap(entity_member& elem)
{
    auto& state = *elem.entity_host_state;
    auto* boot = elem.entity_boot_handle;
    auto local = probe_host_capability(elem, device_id);
    std::vector<host_capability> peers;
    std::vector<uint8_t> peer_layout_valid;
    try {
        peers.resize(state.npes);
        peer_layout_valid.resize(state.npes);
    } catch (const std::bad_alloc&) {
        SHM_LOG_ERROR(
            "HOST_SIDE capability receive buffer allocation failed for PE " << state.mype << ", npes=" << state.npes);
    }
    auto ret = host_heap_status(peers.empty() || peer_layout_valid.empty() ? ACLSHMEM_MALLOC_FAILED : ACLSHMEM_SUCCESS);
    if (ret != ACLSHMEM_SUCCESS) {
        return ret;
    }
    ret = boot->allgather(&local, peers.data(), sizeof(local), boot);
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("HOST_SIDE capability allgather failed for PE " << state.mype << ", ret: " << ret);
        return ret;
    }
    const auto rejected = std::find_if(peers.begin(), peers.end(), [&](const auto& peer) {
        return peer.link != PCIE_LINK || !peer.supported || peer.size != local.size;
    });
    if (rejected != peers.end()) {
        // Preserve legacy VMM selection when every successful query reports HCCS or UB.
        if (HAS_FABRIC_HOST_HEAP && std::all_of(peers.begin(), peers.end(), [](const auto& peer) {
                return peer.link == LINK_QUERY_FAILED || peer.link == HCCS_LINK || peer.link == UB_LINK;
            })) {
            if (local.link == LINK_QUERY_FAILED) {
                SHM_LOG_WARN("HOST_SIDE using legacy Fabric VMM after link query failed for PE " << state.mype);
            }
            elem.host_heap_backend = host_heap_backend_t::vmm;
            return ACLSHMEM_SUCCESS;
        }
        SHM_LOG_WARN(
            "HOST_SIDE heap disabled: no common backend. PCIe rejected at PE "
            << (rejected - peers.begin()) << ", link=" << rejected->link << ", supported=" << rejected->supported
            << ", peer heap bytes=" << rejected->size << ", local heap bytes=" << local.size);
        return ACLSHMEM_SUCCESS;
    }
    int first = -1;
    int count = 0;
    bool contiguous = true;
    for (int pe = 0; pe < state.npes; ++pe) {
        if (std::strcmp(local.boot_id, peers[pe].boot_id) == 0) {
            if (first < 0) {
                first = pe;
            }
            contiguous &= pe == first + count;
            ++count;
        }
    }
    const auto stride = ALIGN_UP(local.size, ACLSHMEM_HEAP_ALIGNMENT_SIZE);
    const uint8_t is_layout_valid = contiguous && count > 0 && stride >= local.size && stride > 0 &&
                                    stride <= static_cast<uint64_t>(std::numeric_limits<off_t>::max()) / count;
    if (!is_layout_valid) {
        SHM_LOG_WARN(
            "PCIe HOST_SIDE invalid layout on PE " << state.mype << ", first_pe=" << first << ", local_pes=" << count
                                                   << ", contiguous=" << contiguous << ", heap bytes=" << local.size
                                                   << ", stride=" << stride);
    }
    ret = boot->allgather(&is_layout_valid, peer_layout_valid.data(), sizeof(is_layout_valid), boot);
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("PCIe HOST_SIDE layout allgather failed for PE " << state.mype << ", ret: " << ret);
        return ret;
    }
    const auto invalid_peer = std::find(peer_layout_valid.begin(), peer_layout_valid.end(), 0);
    if (invalid_peer != peer_layout_valid.end()) {
        SHM_LOG_WARN(
            "PCIe HOST_SIDE heap disabled: invalid local PE group or pool size at PE "
            << (invalid_peer - peer_layout_valid.begin()));
        return ACLSHMEM_SUCCESS;
    }
    std::unique_ptr<pcie_host_heap_t> pool;
    try {
        pool = std::make_unique<pcie_host_heap_t>();
#ifdef DEBUG_MODE
        pool->requests.resize(state.npes);
#endif
    } catch (const std::bad_alloc&) {
        pool.reset();
        SHM_LOG_ERROR("PCIe HOST_SIDE heap state allocation failed for PE " << state.mype << ", device " << device_id);
    }
    ret = host_heap_status(pool ? ACLSHMEM_SUCCESS : ACLSHMEM_MALLOC_FAILED);
    if (ret != ACLSHMEM_SUCCESS) {
        return ret;
    }
    // Record the validated local layout. The first allocation creates the shared pool.
    pool->first_pe = first;
    pool->local_pes = count;
    pool->stride = stride;
    pool->bytes = count * stride;

    elem.pcie_host_heap = std::move(pool);
    elem.host_heap_backend = host_heap_backend_t::pcie;
    SHM_LOG_INFO(
        "PCIe HOST_SIDE group: PE=" << state.mype << ", first_pe=" << first << ", local_pes=" << count
                                    << ", npes=" << state.npes);
    return ACLSHMEM_SUCCESS;
}

int pcie_host_heap_t::build(
    aclshmem_device_host_state_t& host, aclshmem_device_host_state_t& device, aclshmemi_bootstrap_handle_t* boot)
{
    shared_file file;
    ACLSHMEM_CHECK_RET(open_shared_object(host, boot, file));
    ACLSHMEM_CHECK_RET(map_shared_object(host, boot, file));

    // Even a failed registration must join the collective in build_peer_tables.
    const bool pool_ready = register_pool(host);
    return build_peer_tables(host, device, boot, pool_ready);
}

int pcie_host_heap_t::setup(
    aclshmem_device_host_state_t& host, aclshmem_device_host_state_t& device, aclshmemi_bootstrap_handle_t* boot)
{
    if (allocation_disabled) {
        return ACLSHMEM_SMEM_ERROR;
    }

    // Keep rollback in setup so every failed stage disables allocation and releases local resources.
    const auto ret = build(host, device, boot);
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR("PCIe HOST_SIDE heap setup failed for PE " << host.mype << ", ret: " << ret);
        allocation_disabled = true;
        (void)release();
    }
    return ret;
}

int pcie_host_heap_t::release()
{
    if (may_be_published) {
        SHM_LOG_ERROR("PCIe HOST_SIDE heap release blocked: device state may still reference the heap");
        return ACLSHMEM_SMEM_ERROR;
    }
    int status = ACLSHMEM_SUCCESS;
    const auto release_table = [&](const char* table_name, void**& cpu, void**& npu) {
        if (npu != nullptr) {
            const auto ret = aclrtFree(npu);
            if (ret == ACL_SUCCESS) {
                npu = nullptr;
            } else {
                SHM_LOG_ERROR("PCIe HOST_SIDE " << table_name << " table aclrtFree failed, ret: " << ret);
                status = ACLSHMEM_SMEM_ERROR;
            }
        }
        if (cpu != nullptr) {
            const auto ret = aclrtFreeHost(cpu);
            if (ret == ACL_SUCCESS) {
                cpu = nullptr;
            } else {
                SHM_LOG_ERROR("PCIe HOST_SIDE " << table_name << " table aclrtFreeHost failed, ret: " << ret);
                status = ACLSHMEM_SMEM_ERROR;
            }
        }
    };
    release_table("P2P", p2p.host, p2p.device);
    release_table("RDMA", rdma.host, rdma.device);
    release_table("SDMA", sdma.host, sdma.device);
    if (is_registered) {
        // Keep the mapping intact if unregister fails: the runtime may still reference it.
        const auto ret = aclrtHostUnregister(cpu);
        if (ret != ACL_SUCCESS) {
            SHM_LOG_ERROR("PCIe HOST_SIDE aclrtHostUnregister failed, pool bytes=" << bytes << ", ret: " << ret);
            return ACLSHMEM_SMEM_ERROR;
        }
        is_registered = false;
        alias = nullptr;
    }
    if (cpu != nullptr) {
        if (munmap(cpu, bytes) != 0) {
            const int error = errno;
            SHM_LOG_ERROR("PCIe HOST_SIDE munmap failed, pool bytes=" << bytes << ", errno: " << error);
            return ACLSHMEM_SMEM_ERROR;
        }
        cpu = nullptr;
    }
    return status;
}

#else
int aclshmemi_init_backend::prepare_host_heap(entity_member& elem)
{
    if constexpr (HAS_FABRIC_HOST_HEAP) {
        elem.host_heap_backend = host_heap_backend_t::vmm;
    }
    return ACLSHMEM_SUCCESS;
}

int pcie_host_heap_t::setup(aclshmem_device_host_state_t&, aclshmem_device_host_state_t&, aclshmemi_bootstrap_handle_t*)
{
    return ACLSHMEM_INNER_ERROR;
}

int pcie_host_heap_t::release() { return ACLSHMEM_SUCCESS; }
#endif // ACLSHMEMI_PCIE_HOST_HEAP_ENABLED

void pcie_host_heap_t::detach(aclshmem_device_host_state_t& host, aclshmem_device_host_state_t& device)
{
    host.host_heap_base = nullptr;
    host.p2p_host_heap_base = nullptr;
    host.rdma_host_heap_base = nullptr;
    host.sdma_host_heap_base = nullptr;
    device.host_heap_base = nullptr;
    device.p2p_host_heap_base = nullptr;
    device.rdma_host_heap_base = nullptr;
    device.sdma_host_heap_base = nullptr;
}

void* pcie_host_heap_t::cpu_address(const aclshmem_device_host_state_t& host, const void* ptr, size_t length) const
{
    const auto base = reinterpret_cast<uintptr_t>(host.host_heap_base);
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    const auto size = host.heap_size;
    if (allocation_disabled || cpu == nullptr || base == 0 || address < base || address - base > size ||
        length > size - (address - base)) {
        return nullptr;
    }
    const auto slot_offset = (host.mype - first_pe) * stride;
    return static_cast<char*>(cpu) + slot_offset + (address - base);
}
