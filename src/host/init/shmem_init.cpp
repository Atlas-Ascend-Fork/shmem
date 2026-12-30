/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <iostream>
#include <sstream>
#include <functional>
#include <algorithm>
#include <iterator>
#include <limits>
#include <memory>
#include <vector>
#include "securec.h"

#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "acl/error_codes/rt_error_codes.h"
#include "shmemi_host_common.h"
#include "shmemi_init.h"
#include "gm2gm/shmemi_device_rma.h"
#include "entity/mem_entity_def.h"
#include "shmemi_user_buffer_heap.h"
#include "shmemi_device_capabilities.h"
#include "shmemi_qp_plan.h"
#include "shmemi_qp_preset.h"
#include "transport_def.h"
#include "host/shmem_host_def.h"
#include "prof/prof_util.h"
#include "shmemi_scope_guard.h"
#include "utils/exception/shmem_exception_report.h"
#include "recovery/shmem_resume.h"
#include "utils/under_api/dl_api.h"
#include "utils/under_api/dl_acl_api.h"
#include "utils/under_api/dl_hcomm_api.h"
#include "mem_entity_entry.h"
#include "host_device/shmemi_host_meta.h"

#define DEFAULT_MY_PE (-1)
#define DEFAULT_N_PES (-1)

constexpr int DEFAULT_TEVENT = 0;
constexpr int DEFAULT_BLOCK_NUM = 1;

constexpr uint32_t DEFAULT_MTE_UB_SIZE = 16 * 1024;
constexpr uint32_t DEFAULT_SDMA_UB_SIZE = 64;
constexpr int64_t DEFAULT_SDMA_UB_OFFSET = 191 * 1024;
constexpr uint32_t DEFAULT_RDMA_UB_SIZE = ACLSHMEM_RDMA_MTE_STAGING_UB_SIZE;
constexpr int64_t DEFAULT_RDMA_UB_OFFSET = 190 * 1024;
// UDMA PIPE_MTE3 stages one full WQE block in UB; 128 B covers current data-mover opcodes.
constexpr uint32_t DEFAULT_UDMA_UB_SIZE = ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE;
constexpr int64_t DEFAULT_UDMA_UB_OFFSET = 189 * 1024;

static_assert(
    512ULL + SYNC_POOL_SIZE + SYNC_COUNTERS_SIZE <= ACLSHMEM_EXTRA_SIZE,
    "ACLSHMEM_EXTRA_SIZE must cover all allocator-backed internal control objects");

// initializer
#define ACLSHMEM_DEVICE_HOST_STATE_INITIALIZER                                                    \
    {                                                                                             \
        (1 << 16) + sizeof(aclshmem_device_host_state_t),  /* version */                          \
        (DEFAULT_MY_PE),                                   /* mype */                             \
        (DEFAULT_N_PES),                                   /* npes */                             \
        NULL,                                              /* heap_base */                        \
        NULL,                                              /* host_heap_base */                   \
        NULL,                                              /* p2p_device_heap_base */             \
        NULL,                                              /* rdma_device_heap_base */            \
        NULL,                                              /* sdma_device_heap_base */            \
        NULL,                                              /* p2p_heap_host_base */               \
        NULL,                                              /* rdma_heap_host_base */              \
        NULL,                                              /* sdma_heap_host_base */              \
        {},                                                /* topo_list */                        \
        SIZE_MAX,                                          /* heap_size */                        \
        {NULL},                                            /* team_pools */                       \
        0,                                                 /* sync_pool */                        \
        0,                                                 /* sync_counter */                     \
        0,                                                 /* core_sync_pool */                   \
        0,                                                 /* core_sync_counter */                \
        false,                                             /* aclshmem_is_aclshmem_initialized */ \
        false,                                             /* aclshmem_is_aclshmem_created */     \
        {0, DEFAULT_MTE_UB_SIZE, 0},                       /* aclshmem_mte_config */              \
        {DEFAULT_SDMA_UB_OFFSET, DEFAULT_SDMA_UB_SIZE, 0}, /* aclshmem_sdma_config */             \
        {DEFAULT_RDMA_UB_OFFSET, DEFAULT_RDMA_UB_SIZE, 0}, /* aclshmem_rdma_config */             \
        {DEFAULT_UDMA_UB_OFFSET, DEFAULT_UDMA_UB_SIZE, 0}, /* aclshmem_udma_config */             \
        0,                                                 /* qp_info */                          \
        0,                                                 /* sdma_workspace_addr */              \
        NULL,                                              /* aclshmem_prof_pe_t */               \
        0,                                                 /* signal_addr */                      \
    }

aclshmem_device_host_state_t g_state = ACLSHMEM_DEVICE_HOST_STATE_INITIALIZER;
aclshmem_host_state_t g_state_host = {nullptr, DEFAULT_TEVENT, DEFAULT_BLOCK_NUM, 0};

// bootstrap plugin_hdl
void* plugin_hdl = nullptr;
aclshmemi_bootstrap_handle_t g_boot_handle;
aclshmemi_bootstrap_hook_t g_boot_abort_hook = nullptr;
aclshmemi_bootstrap_hook_t g_boot_stop_listening_hook = nullptr;
std::shared_ptr<memory_manager> aclshmemi_memory_manager = nullptr;
std::shared_ptr<memory_manager> aclshmemi_host_memory_manager = nullptr;

// Count Used to guard Multi instance scenario
static int g_init_manager_count = 0;
aclshmemi_init_backend* init_manager = nullptr;

// Protect instance context access
static std::mutex g_aclshmem_ctx_mutex;
static shm::transport::UdmaQpConfig g_udma_qp_config{};
static shm::transport::TransportOptions::RdmaQpConfig g_rdma_qp_config{};
static shm::transport::SdmaQpConfig g_sdma_qp_config{};
static bool g_qp_config_frozen = false;
static bool g_dynamic_meta = false;
static uint32_t g_sync_timeout_us = ACLSHMEM_SYNC_TIMEOUT_DEFAULT_US;

// Instance context used to store global_resources
struct aclshmem_context {
    shm::recovery::ResumeState recovery;
    uint64_t instance_id = 0;
    bool local_abort_supported = false;
    bool abort_in_progress = false;
    bool finalize_in_progress = false;
    bool finalize_heaps_released = false;
    bool finalize_backend_released = false;
    bool init_rollback_pending = false;
    bool rollback_team_pending = false;
    bool device_state_initialized = false;
    bool meta_cleanup_pending = false;

    aclshmem_device_host_state_t state = ACLSHMEM_DEVICE_HOST_STATE_INITIALIZER;
    aclshmem_host_state_t host_state = {nullptr, DEFAULT_TEVENT, DEFAULT_BLOCK_NUM};
    aclshmemi_team_context team_context{};

    void* bootstrap_plugin_hdl = nullptr;
    aclshmemi_bootstrap_handle_t boot_handle{};
    aclshmemi_bootstrap_hook_t bootstrap_abort_hook = nullptr;
    aclshmemi_bootstrap_hook_t bootstrap_stop_listening_hook = nullptr;

    std::shared_ptr<memory_manager> dev_mem_manager = nullptr;
    std::shared_ptr<memory_manager> host_mem_manager = nullptr;
    aclshmemi_exception_report_context_t exception_report_context{};
    aclshmem_prof_pe_t host_profs{};

    explicit aclshmem_context(uint64_t id) : instance_id(id) {}
};

// g_instance_ctx for global use
aclshmem_instance_ctx* g_instance_ctx = new aclshmem_instance_ctx{0, nullptr};

std::map<uint32_t, aclshmem_instance_ctx*> aclshmem_ctx_domain = {{0, g_instance_ctx}};
std::map<uint32_t, aclshmem_context*> aclshmem_resource_domain = {{0, new aclshmem_context(0)}};

namespace {

bool aclshmemi_parse_port_strict(const std::string& port_str, uint16_t& port)
{
    constexpr int max_port = 65535;
    try {
        size_t parsed_len = 0;
        int port_int = std::stoi(port_str, &parsed_len);
        if (parsed_len != port_str.size() || port_int < 0 || port_int > max_port) {
            return false;
        }
        port = static_cast<uint16_t>(port_int);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}
} // namespace

// Historical option_attr.version values. All of them decode as the legacy 120-byte layout:
// runtime_config is absent and every runtime knob behaves as ACLSHMEM_CONFIG_DEFAULT.
constexpr int32_t LEGACY_VERSION_MEMSET = 0;
constexpr int32_t LEGACY_VERSION_OPTIONAL_ATTR_SIZE = (1 << 16) + 24;       // old header NSDMI
constexpr int32_t LEGACY_VERSION_INIT_ATTR_120 = (1 << 16) + 120;           // old helpers, sizeof(attr)
constexpr int32_t LEGACY_VERSION_STALE_RECOMPILED_HELPER = (1 << 16) + 184; // unfixed helper vs new header

constexpr int32_t LEGACY_VERSION_RECOMPILED_HELPER_512 = (1 << 16) + 512;

// The 184-byte layout carries runtime_config only.
constexpr int32_t LEGACY_VERSION_RUNTIME_CONFIG = (2 << 16) + 184;

static int32_t decode_runtime_config(const aclshmemx_init_attr_t* attributes, aclshmem_runtime_config_t* request)
{
    *request = aclshmem_runtime_config_t{};
    const int32_t version = attributes->option_attr.version;
    if (version == ACLSHMEM_INIT_ATTR_VERSION || version == LEGACY_VERSION_RUNTIME_CONFIG) {
        const aclshmem_runtime_config_t& config = attributes->runtime_config;
        if (static_cast<uint32_t>(config.udma_shared_jetty) > static_cast<uint32_t>(ACLSHMEM_CONFIG_ENABLED)) {
            SHM_LOG_ERROR(
                "runtime_config.udma_shared_jetty has an invalid tri-state value: "
                << static_cast<uint32_t>(config.udma_shared_jetty));
            return ACLSHMEM_INVALID_PARAM;
        }
        if (!std::all_of(
                std::begin(config.reserved), std::end(config.reserved), [](uint32_t value) { return value == 0; })) {
            SHM_LOG_ERROR("runtime_config.reserved must be all zero for unknown slots.");
            return ACLSHMEM_INVALID_PARAM;
        }
        *request = config;
        return ACLSHMEM_SUCCESS;
    }
    if (version == LEGACY_VERSION_MEMSET || version == LEGACY_VERSION_OPTIONAL_ATTR_SIZE ||
        version == LEGACY_VERSION_INIT_ATTR_120 || version == LEGACY_VERSION_STALE_RECOMPILED_HELPER ||
        version == LEGACY_VERSION_RECOMPILED_HELPER_512) {
        if (version == LEGACY_VERSION_STALE_RECOMPILED_HELPER || version == LEGACY_VERSION_RECOMPILED_HELPER_512) {
            SHM_LOG_WARN(
                "Stale helper version "
                << std::hex << version << std::dec
                << " is interpreted as the legacy 120-byte layout; appended configurations are ignored. "
                   "Preserve the version written by the header's default member initializer.");
        }
        return ACLSHMEM_SUCCESS;
    }
    SHM_LOG_ERROR(
        "Unsupported option_attr.version: "
        << std::hex << version << std::dec
        << "; preserve the version written by the header's default member initializer.");
    return ACLSHMEM_INVALID_PARAM;
}

// Called with g_aclshmem_ctx_mutex held. The result is published only after initialization succeeds.
static int32_t resolve_sync_timeout(const aclshmemx_init_attr_t* attributes, uint32_t& effective_timeout_us)
{
    effective_timeout_us = g_sync_timeout_us;
    if (attributes->option_attr.version != ACLSHMEM_INIT_ATTR_VERSION) {
        return ACLSHMEM_SUCCESS;
    }
    if (!std::all_of(std::begin(attributes->reserved), std::end(attributes->reserved), [](uint64_t value) {
            return value == 0;
        })) {
        SHM_LOG_ERROR("init attributes reserved slots must be all zero.");
        return ACLSHMEM_INVALID_PARAM;
    }
    const auto& timeout = attributes->timeout_config;
    if (timeout.struct_size != sizeof(aclshmem_timeout_config_t) ||
        !std::all_of(
            std::begin(timeout.reserved), std::end(timeout.reserved), [](uint32_t value) { return value == 0; })) {
        SHM_LOG_ERROR("timeout_config has an unsupported struct_size or nonzero reserved slots.");
        return ACLSHMEM_INVALID_PARAM;
    }
    if (timeout.sync_timeout_us != 0) {
        effective_timeout_us = timeout.sync_timeout_us;
    }
    if (g_qp_config_frozen && effective_timeout_us != g_sync_timeout_us) {
        SHM_LOG_ERROR("Runtime sync timeout conflicts with the frozen process configuration.");
        return ACLSHMEM_NOT_SUPPORTED;
    }
    return ACLSHMEM_SUCCESS;
}

// Resolve shared-jetty mode against the frozen process configuration while holding g_aclshmem_ctx_mutex.
static int32_t apply_runtime_config(const aclshmem_runtime_config_t& request, bool& effective_enabled)
{
    const aclshmem_config_state_t state = request.udma_shared_jetty;
    if (g_qp_config_frozen) {
        const bool frozen_enabled = g_udma_qp_config.sharedJettyEnabled;
        const bool conflicts = (state == ACLSHMEM_CONFIG_ENABLED && !frozen_enabled) ||
                               (state == ACLSHMEM_CONFIG_DISABLED && frozen_enabled);
        SHM_VALIDATE_RETURN(
            !conflicts,
            "Runtime configuration conflicts with the frozen process-level shared-jetty mode; it cannot change "
            "while an ACLSHMEM instance is initialized.",
            ACLSHMEM_NOT_SUPPORTED);
        // DEFAULT (never conflicts) or a matching explicit value: keep the frozen mode.
        effective_enabled = frozen_enabled;
        return ACLSHMEM_SUCCESS;
    }
    bool enabled = g_udma_qp_config.sharedJettyEnabled;
    if (state == ACLSHMEM_CONFIG_ENABLED) {
        enabled = true;
    } else if (state == ACLSHMEM_CONFIG_DISABLED) {
        enabled = false;
    }
    // Fail fast when an effective enable cannot be delivered: load libhcomm on demand (the later
    // LoadExtendLibrary becomes a no-op) and reject a runtime missing the channel config symbols,
    // rather than silently degrading to independent queues.
    if (enabled && (shm::DlHcommApi::LoadLibrary() != ACLSHMEM_SUCCESS || !shm::DlHcommApi::HasChannelConfigApis())) {
        SHM_LOG_ERROR("Shared jetty requires the channel config APIs which this libhcomm.so does not provide; "
                      "upgrade the CANN runtime or keep runtime_config.udma_shared_jetty disabled.");
        return ACLSHMEM_NOT_SUPPORTED;
    }
    effective_enabled = enabled;
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmemi_state_init_attr(aclshmemx_init_attr_t* attributes, uint64_t heap_size)
{
    int32_t status = ACLSHMEM_SUCCESS;
    g_state.mype = attributes->my_pe;
    g_state.npes = attributes->n_pes;
    g_state.heap_size = heap_size;

    aclrtStream stream = nullptr;
    ACLSHMEM_CHECK_RET(aclrtCreateStream(&stream));
    g_state_host.default_stream = stream;
    g_state_host.default_event_id = DEFAULT_TEVENT;
    g_state_host.default_block_num = DEFAULT_BLOCK_NUM;
    return status;
}

bool is_valid_data_op_engine_type(data_op_engine_type_t value)
{
    constexpr uint32_t valid_mask = (static_cast<uint32_t>(ACLSHMEM_DATA_OP_MAX) << 1) - 1;
    uint32_t int_value = static_cast<uint32_t>(value);
    return int_value > 0 && (int_value & ~valid_mask) == 0;
}

bool is_valid_qp_num(uint32_t qp_num, uint32_t max_qp_num)
{
    constexpr uint32_t min_qp_num = 1U;
    return qp_num >= min_qp_num && qp_num <= max_qp_num;
}

bool aclshmemi_user_buffer_heap_engine_supported(data_op_engine_type_t engine)
{
    constexpr uint32_t mte_engine = static_cast<uint32_t>(ACLSHMEM_DATA_OP_MTE);
#if defined(ACLSHMEM_SOC_950)
    constexpr uint32_t supported_engines = mte_engine | static_cast<uint32_t>(ACLSHMEM_DATA_OP_UDMA);
#else
    constexpr uint32_t supported_engines = mte_engine;
#endif
    const uint32_t requested_engines = static_cast<uint32_t>(engine);
    return requested_engines != 0 && (requested_engines & ~supported_engines) == 0;
}

static int32_t check_common_attr(aclshmemx_init_attr_t* attributes)
{
    SHM_LOG_DEBUG(
        "check_attr my_pe=" << attributes->my_pe << " n_pes=" << attributes->n_pes
                            << " local_mem_size=" << attributes->local_mem_size
                            << " shm_init_timeout=" << attributes->option_attr.shm_init_timeout
                            << " control_operation_timeout=" << attributes->option_attr.control_operation_timeout);
    SHM_VALIDATE_RETURN(attributes->my_pe >= 0, "my_pe is less than zero", ACLSHMEM_INVALID_VALUE);
    SHM_VALIDATE_RETURN(attributes->n_pes > 0, "n_pes is less than or equal to zero", ACLSHMEM_INVALID_VALUE);
    SHM_VALIDATE_RETURN(attributes->n_pes <= ACLSHMEM_MAX_PES, "n_pes is too large", ACLSHMEM_INVALID_VALUE);
    SHM_VALIDATE_RETURN(
        attributes->my_pe < attributes->n_pes, "my_pe is greater than or equal to n_pes", ACLSHMEM_INVALID_PARAM);
    SHM_VALIDATE_RETURN(
        attributes->option_attr.shm_init_timeout != 0, "shm_init_timeout is zero", ACLSHMEM_INVALID_VALUE);
    SHM_VALIDATE_RETURN(
        attributes->option_attr.control_operation_timeout != 0, "control_operation_timeout is zero",
        ACLSHMEM_INVALID_VALUE);
    SHM_VALIDATE_RETURN(
        attributes->option_attr.data_op_engine_type > 0, "data_op_engine_type is invalid", ACLSHMEM_INVALID_VALUE);
    SHM_ASSERT_RETURN(
        is_valid_data_op_engine_type(attributes->option_attr.data_op_engine_type), ACLSHMEM_INVALID_VALUE);
    return ACLSHMEM_SUCCESS;
}

int32_t check_attr(aclshmemx_init_attr_t* attributes)
{
    ACLSHMEM_CHECK_RET(check_common_attr(attributes));
    SHM_VALIDATE_RETURN(
        attributes->local_mem_size > 0, "local_mem_size less than or equal to 0", ACLSHMEM_INVALID_VALUE);
    SHM_ASSERT_RETURN(attributes->local_mem_size <= ACLSHMEM_MAX_LOCAL_SIZE, ACLSHMEM_INVALID_VALUE);
    return ACLSHMEM_SUCCESS;
}

static int32_t check_user_buffer_heap_attr(aclshmemx_init_attr_t* attributes)
{
    ACLSHMEM_CHECK_RET(check_common_attr(attributes));
    SHM_ASSERT_RETURN(attributes->local_mem_size <= ACLSHMEM_MAX_LOCAL_SIZE, ACLSHMEM_INVALID_VALUE);
    SHM_ASSERT_RETURN(attributes->local_mem_size % ACLSHMEM_PAGE_SIZE == 0, ACLSHMEM_INVALID_PARAM);
    SHM_ASSERT_RETURN(
        aclshmemi_user_buffer_heap_engine_supported(attributes->option_attr.data_op_engine_type),
        ACLSHMEM_NOT_SUPPORTED);
    return ACLSHMEM_SUCCESS;
}

static bool checked_add_u64(uint64_t lhs, uint64_t rhs, uint64_t* result)
{
    if (result == nullptr || lhs > std::numeric_limits<uint64_t>::max() - rhs) {
        return false;
    }
    *result = lhs + rhs;
    return true;
}

static bool checked_mul_size(size_t lhs, size_t rhs, size_t* result)
{
    if (result == nullptr || (rhs != 0 && lhs > std::numeric_limits<size_t>::max() / rhs)) {
        return false;
    }
    *result = lhs * rhs;
    return true;
}

shm::UserBufferHeapInput::~UserBufferHeapInput()
{
#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
    for (auto& entry : entries) {
        if (entry.handle_ownership != shm::UserBufferHandleOwnership::RETAINED || entry.mem_handle == nullptr) {
            continue;
        }
        const auto ret = aclrtFreePhysical(entry.mem_handle);
        if (ret != ACL_SUCCESS) {
            SHM_LOG_WARN("Failed to release retained buffer allocation handle, ret=" << ret);
        }
        entry.mem_handle = nullptr;
    }
#endif
}

#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
static bool reserved_fields_are_zero(const uint64_t* reserved, size_t count)
{
    return reserved != nullptr && std::all_of(reserved, reserved + count, [](uint64_t value) { return value == 0; });
}

static int32_t validate_and_normalize_buffer_property(
    int32_t current_device, size_t index, bool validate_device_ownership, aclrtPhysicalMemProp* property)
{
    SHM_ASSERT_RETURN(property != nullptr, ACLSHMEM_INVALID_PARAM);
    if (property->handleType != ACL_MEM_HANDLE_TYPE_NONE ||
        property->allocationType != ACL_MEM_ALLOCATION_TYPE_PINNED ||
        property->location.type != ACL_MEM_LOCATION_TYPE_DEVICE ||
        (property->memAttr != ACL_HBM_MEM_HUGE && property->memAttr != ACL_HBM_MEM_HUGE1G)) {
        SHM_LOG_ERROR(
            "Unsupported physical allocation properties for buffer "
            << index << ": handleType=" << static_cast<int>(property->handleType)
            << ", allocationType=" << static_cast<int>(property->allocationType) << ", locationType="
            << static_cast<int>(property->location.type) << ", locationId=" << property->location.id
            << ", currentDevice=" << current_device << ", memAttr=" << static_cast<int>(property->memAttr));
        return ACLSHMEM_NOT_SUPPORTED;
    }
    if (validate_device_ownership) {
        int32_t current_logic_device = -1;
        const auto map_status = shm::DlAclApi::RtGetLogicDevIdByUserDevId(current_device, &current_logic_device);
        if (map_status != ACLSHMEM_SUCCESS || current_logic_device < 0) {
            SHM_LOG_ERROR(
                "Failed to map current user device " << current_device
                                                     << " to a Driver logic device, ret=" << map_status);
            return ACLSHMEM_NOT_SUPPORTED;
        }
        if (property->location.id != current_logic_device) {
            SHM_LOG_ERROR(
                "Buffer " << index << " belongs to Driver logic device " << property->location.id
                          << ", currentUserDevice=" << current_device
                          << ", currentLogicDevice=" << current_logic_device);
            return ACLSHMEM_NOT_SUPPORTED;
        }
        // Subsequent ACL APIs take a user-visible device ID and perform their own user-to-logic conversion.
        property->location.id = current_device;
    }
    return ACLSHMEM_SUCCESS;
}

static int32_t query_buffer_property(
    aclrtDrvMemHandle mem_handle, int32_t current_device, size_t index, aclrtPhysicalMemProp* property)
{
    SHM_ASSERT_RETURN(mem_handle != nullptr && property != nullptr, ACLSHMEM_INVALID_PARAM);
    auto acl_status = shm::DlAclApi::AclrtMemGetAllocationPropertiesFromHandle(mem_handle, property);
    if (acl_status == ACLSHMEM_UNDER_API_UNLOAD || acl_status == ACL_ERROR_RT_FEATURE_NOT_SUPPORT) {
        property->handleType = ACL_MEM_HANDLE_TYPE_NONE;
        property->allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
        property->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        property->location.id = current_device;
        property->memAttr = ACL_HBM_MEM_HUGE;
        property->reserve = 0;
        SHM_LOG_WARN(
            "Physical allocation property query is not supported; deferring buffer "
            << index << " handle validation to export/map");
    } else if (acl_status != ACL_SUCCESS) {
        SHM_LOG_ERROR(
            "aclrtMemGetAllocationPropertiesFromHandle failed for buffer " << index << ", ret=" << acl_status);
        return ACLSHMEM_NOT_SUPPORTED;
    }
    return validate_and_normalize_buffer_property(current_device, index, acl_status == ACL_SUCCESS, property);
}

static int32_t validate_user_buffer_metadata(size_t buffer_count, int32_t npes)
{
    if (buffer_count == 0 || buffer_count > shm::kMaxBuffers || npes <= 0) {
        return ACLSHMEM_INVALID_PARAM;
    }

    size_t metadata_count = 0;
    size_t metadata_bytes = 0;
    if (buffer_count == std::numeric_limits<size_t>::max() ||
        !checked_mul_size(buffer_count + 1, static_cast<size_t>(npes), &metadata_count) ||
        !checked_mul_size(metadata_count, sizeof(hybm_exchange_info), &metadata_bytes)) {
        return ACLSHMEM_INVALID_VALUE;
    }
    if (buffer_count + 1 > std::numeric_limits<uint32_t>::max() || metadata_bytes > shm::kMaxBufferMetadataBytes) {
        return ACLSHMEM_INVALID_VALUE;
    }
    return ACLSHMEM_SUCCESS;
}

static int32_t validate_buffer_descriptor(
    const aclshmemx_buffer_desc_t& source, const shm::UserBufferHeapInput& input, size_t index)
{
    if (source.addr == nullptr || source.size == 0 ||
        !reserved_fields_are_zero(source.reserved, sizeof(source.reserved) / sizeof(source.reserved[0])) ||
        (source.optional_attr != nullptr &&
         !reserved_fields_are_zero(
             source.optional_attr->reserved,
             sizeof(source.optional_attr->reserved) / sizeof(source.optional_attr->reserved[0])))) {
        return ACLSHMEM_INVALID_PARAM;
    }

    const uintptr_t source_base = reinterpret_cast<uintptr_t>(source.addr);
    if (source.size > static_cast<uint64_t>(std::numeric_limits<uintptr_t>::max() - source_base)) {
        return ACLSHMEM_INVALID_VALUE;
    }
    const uintptr_t source_end = source_base + static_cast<uintptr_t>(source.size);
    for (size_t previous_index = 0; previous_index < index; ++previous_index) {
        const auto& previous = input.entries[previous_index];
        const uintptr_t previous_base = reinterpret_cast<uintptr_t>(previous.source_base);
        const uintptr_t previous_end = previous_base + static_cast<uintptr_t>(previous.size);
        if (source_base < previous_end && previous_base < source_end) {
            return ACLSHMEM_INVALID_PARAM;
        }
    }
    return ACLSHMEM_SUCCESS;
}

static int32_t acquire_buffer_handle(
    const aclshmemx_buffer_desc_t& source, int32_t current_device, size_t index, shm::UserBufferHeapInput* input)
{
    SHM_ASSERT_RETURN(input != nullptr && index < input->entries.size(), ACLSHMEM_INVALID_PARAM);
    auto& destination = input->entries[index];
    if (source.optional_attr != nullptr && source.optional_attr->mem_handle != nullptr) {
        destination.mem_handle = static_cast<aclrtDrvMemHandle>(source.optional_attr->mem_handle);
        destination.handle_ownership = shm::UserBufferHandleOwnership::CALLER;
    } else {
        const auto status = aclrtMemRetainAllocationHandle(source.addr, &destination.mem_handle);
        if (status != ACL_SUCCESS || destination.mem_handle == nullptr) {
            SHM_LOG_ERROR("aclrtMemRetainAllocationHandle failed for buffer " << index << ", ret=" << status);
            return ACLSHMEM_INVALID_PARAM;
        }
        destination.handle_ownership = shm::UserBufferHandleOwnership::RETAINED;
    }
    for (size_t previous_index = 0; previous_index < index; ++previous_index) {
        if (input->entries[previous_index].mem_handle == destination.mem_handle) {
            return ACLSHMEM_INVALID_PARAM;
        }
    }
    return query_buffer_property(destination.mem_handle, current_device, index, &destination.property);
}

static int32_t validate_buffer_mapping(const aclshmemx_buffer_desc_t& source, size_t index, shm::UserBufferEntry* entry)
{
    SHM_ASSERT_RETURN(entry != nullptr, ACLSHMEM_INVALID_PARAM);
    size_t granularity = 0;
    const auto status =
        aclrtMemGetAllocationGranularity(&entry->property, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity);
    if (status != ACL_SUCCESS || granularity == 0) {
        SHM_LOG_ERROR(
            "aclrtMemGetAllocationGranularity failed for buffer " << index << ", ret=" << status
                                                                  << ", granularity=" << granularity);
        return ACLSHMEM_NOT_SUPPORTED;
    }

    const uintptr_t source_base = reinterpret_cast<uintptr_t>(source.addr);
    if (source_base % granularity != 0 || entry->size % granularity != 0 || entry->segment_offset % granularity != 0) {
        SHM_LOG_ERROR(
            "Unaligned buffer " << index << ": sourceBase=" << source_base << ", size=" << entry->size
                                << ", segmentOffset=" << entry->segment_offset << ", granularity=" << granularity);
        return ACLSHMEM_INVALID_PARAM;
    }

    const auto* optional_attr = source.optional_attr;
    entry->has_fabric_handle = optional_attr != nullptr && optional_attr->fabric_handle != nullptr;
    if (entry->has_fabric_handle) {
        std::memcpy(&entry->fabric_handle, optional_attr->fabric_handle, sizeof(entry->fabric_handle));
    }
    return ACLSHMEM_SUCCESS;
}

static int32_t calculate_user_buffer_layout(
    uint64_t external_bytes, uint64_t local_mem_size, uint32_t buffer_count, shm::UserBufferHeapLayoutHeader* header)
{
    SHM_ASSERT_RETURN(header != nullptr, ACLSHMEM_INVALID_PARAM);
    uint64_t user_bytes = 0;
    uint64_t owned_bytes = 0;
    uint64_t heap_size = 0;
    if (!checked_add_u64(external_bytes, local_mem_size, &user_bytes) || user_bytes > ACLSHMEM_MAX_LOCAL_SIZE ||
        !checked_add_u64(local_mem_size, ACLSHMEM_EXTRA_SIZE, &owned_bytes) ||
        !checked_add_u64(external_bytes, owned_bytes, &heap_size)) {
        return ACLSHMEM_INVALID_VALUE;
    }
    if (heap_size % ACLSHMEM_PAGE_SIZE != 0) {
        return ACLSHMEM_INVALID_PARAM;
    }

    header->buffer_count = buffer_count;
    header->external_bytes = external_bytes;
    header->allocatable_bytes = local_mem_size;
    header->heap_size = heap_size;
    return ACLSHMEM_SUCCESS;
}

static int32_t build_local_layout_header(
    const aclshmemx_buffer_desc_t* buffers, size_t buffer_count, const aclshmemx_init_attr_t* attributes,
    std::unique_ptr<shm::UserBufferHeapInput>* input, shm::UserBufferHeapLayoutHeader* header)
{
    SHM_ASSERT_RETURN(attributes != nullptr && input != nullptr && header != nullptr, ACLSHMEM_INVALID_PARAM);
    *header = {};
    if (buffers == nullptr) {
        header->local_status = ACLSHMEM_INVALID_PARAM;
        return header->local_status;
    }
    header->local_status = validate_user_buffer_metadata(buffer_count, attributes->n_pes);
    if (header->local_status != ACLSHMEM_SUCCESS) {
        return header->local_status;
    }

    std::unique_ptr<shm::UserBufferHeapInput> local_input;
    try {
        local_input = std::make_unique<shm::UserBufferHeapInput>();
        local_input->entries.resize(buffer_count);
    } catch (const std::bad_alloc&) {
        header->local_status = ACLSHMEM_MALLOC_FAILED;
        return header->local_status;
    }

    int32_t current_device = -1;
    auto acl_status = aclrtGetDevice(&current_device);
    if (acl_status != ACL_SUCCESS) {
        SHM_LOG_ERROR("aclrtGetDevice failed while normalizing user buffer heap, ret=" << acl_status);
        header->local_status = ACLSHMEM_NOT_SUPPORTED;
        return header->local_status;
    }

    uint64_t external_bytes = 0;
    for (size_t i = 0; i < buffer_count; ++i) {
        const auto& src = buffers[i];
        header->local_status = validate_buffer_descriptor(src, *local_input, i);
        if (header->local_status != ACLSHMEM_SUCCESS) {
            return header->local_status;
        }
        auto& dst = local_input->entries[i];
        dst.source_base = src.addr;
        dst.size = src.size;
        dst.segment_offset = external_bytes;
        header->local_status = acquire_buffer_handle(src, current_device, i, local_input.get());
        if (header->local_status == ACLSHMEM_SUCCESS) {
            header->local_status = validate_buffer_mapping(src, i, &dst);
        }
        if (header->local_status != ACLSHMEM_SUCCESS) {
            return header->local_status;
        }
        if (!checked_add_u64(external_bytes, src.size, &external_bytes)) {
            header->local_status = ACLSHMEM_INVALID_VALUE;
            return header->local_status;
        }
    }

    header->local_status = calculate_user_buffer_layout(
        external_bytes, attributes->local_mem_size, static_cast<uint32_t>(buffer_count), header);
    if (header->local_status != ACLSHMEM_SUCCESS) {
        return header->local_status;
    }

    *input = std::move(local_input);
    return ACLSHMEM_SUCCESS;
}

static int32_t validate_layout_headers(const std::vector<shm::UserBufferHeapLayoutHeader>& headers, int32_t npes)
{
    SHM_ASSERT_RETURN(npes > 0 && headers.size() == static_cast<size_t>(npes), ACLSHMEM_INVALID_PARAM);
    for (int32_t pe = 0; pe < npes; ++pe) {
        if (headers[pe].local_status != ACLSHMEM_SUCCESS) {
            return headers[pe].local_status;
        }
    }
    const auto& expected = headers[0];
    for (int32_t pe = 1; pe < npes; ++pe) {
        const auto& current = headers[pe];
        if (current.buffer_count != expected.buffer_count || current.external_bytes != expected.external_bytes ||
            current.allocatable_bytes != expected.allocatable_bytes || current.heap_size != expected.heap_size) {
            return ACLSHMEM_INVALID_PARAM;
        }
    }
    return ACLSHMEM_SUCCESS;
}

static int32_t validate_size_vectors(
    const shm::UserBufferHeapInput& input, int32_t npes, aclshmemi_bootstrap_handle_t* boot_handle)
{
    SHM_ASSERT_RETURN(boot_handle != nullptr && boot_handle->allgather != nullptr, ACLSHMEM_INVALID_PARAM);
    SHM_ASSERT_RETURN(!input.entries.empty(), ACLSHMEM_INVALID_PARAM);
    size_t local_bytes = 0;
    size_t gathered_count = 0;
    if (!checked_mul_size(input.entries.size(), sizeof(uint64_t), &local_bytes) ||
        local_bytes > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        !checked_mul_size(input.entries.size(), static_cast<size_t>(npes), &gathered_count)) {
        return ACLSHMEM_INVALID_VALUE;
    }
    std::vector<uint64_t> local_sizes;
    std::vector<uint64_t> all_sizes;
    try {
        local_sizes.resize(input.entries.size());
        all_sizes.resize(gathered_count);
    } catch (const std::bad_alloc&) {
        return ACLSHMEM_MALLOC_FAILED;
    }
    for (size_t i = 0; i < input.entries.size(); ++i) {
        local_sizes[i] = input.entries[i].size;
    }
    ACLSHMEM_CHECK_RET(
        boot_handle->allgather(local_sizes.data(), all_sizes.data(), static_cast<int>(local_bytes), boot_handle));
    for (int32_t pe = 0; pe < npes; ++pe) {
        for (size_t i = 0; i < local_sizes.size(); ++i) {
            if (all_sizes[static_cast<size_t>(pe) * local_sizes.size() + i] != local_sizes[i]) {
                return ACLSHMEM_INVALID_PARAM;
            }
        }
    }
    return ACLSHMEM_SUCCESS;
}
#endif

int32_t aclshmemi_collective_status_gate(int32_t local_status, int32_t npes, aclshmemi_bootstrap_handle_t* boot_handle)
{
    SHM_ASSERT_RETURN(boot_handle != nullptr, ACLSHMEM_INVALID_PARAM);
    SHM_ASSERT_RETURN(boot_handle->allgather != nullptr, ACLSHMEM_INVALID_PARAM);
    SHM_ASSERT_RETURN(npes > 0 && npes <= ACLSHMEM_MAX_PES, ACLSHMEM_INVALID_PARAM);

    // Reuse host storage without allocating on a PE before it joins the collective.
    static std::mutex status_mutex;
    static std::array<int32_t, ACLSHMEM_MAX_PES> all_status{};
    std::lock_guard<std::mutex> status_lock(status_mutex);
    int32_t status =
        boot_handle->allgather(&local_status, all_status.data(), static_cast<int>(sizeof(local_status)), boot_handle);
    ACLSHMEM_CHECK_RET(status);

    for (int32_t pe = 0; pe < npes; ++pe) {
        if (all_status[pe] != ACLSHMEM_SUCCESS) {
            return all_status[pe];
        }
    }
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmemi_control_barrier_all() { return init_manager->aclshmemi_control_barrier_all(); }

int32_t is_alloc_size_symmetric(size_t size) { return init_manager->is_alloc_size_symmetric(size); }

int32_t update_device_state()
{
    return init_manager->update_device_state((void*)&g_state, sizeof(aclshmem_device_host_state_t));
}

int32_t aclshmemx_init_status(void)
{
    if (!g_state.is_aclshmem_created)
        return ACLSHMEM_STATUS_NOT_INITIALIZED;
    else if (!g_state.is_aclshmem_initialized)
        return ACLSHMEM_STATUS_SHM_CREATED;
    else if (g_state.is_aclshmem_initialized)
        return ACLSHMEM_STATUS_IS_INITIALIZED;
    else
        return ACLSHMEM_STATUS_INVALID;
}

int aclshmemx_set_attr_uniqueid_args(
    int my_pe, int n_pes, int64_t local_mem_size, aclshmemx_uniqueid_t* uid, aclshmemx_init_attr_t* aclshmem_attr)
{
    /* Save to uid_args */
    SHM_ASSERT_RETURN(local_mem_size <= ACLSHMEM_MAX_LOCAL_SIZE, ACLSHMEM_INVALID_VALUE);
    SHM_ASSERT_RETURN(n_pes <= ACLSHMEM_MAX_PES, ACLSHMEM_INVALID_VALUE);
    SHM_ASSERT_RETURN(my_pe < ACLSHMEM_MAX_PES, ACLSHMEM_INVALID_VALUE);
    aclshmemi_bootstrap_uid_state_t* uid_args = (aclshmemi_bootstrap_uid_state_t*)(uid);
    void* comm_args = reinterpret_cast<void*>(uid_args);
    aclshmem_attr->comm_args = comm_args;
    aclshmem_attr->my_pe = my_pe;
    aclshmem_attr->n_pes = n_pes;
    aclshmem_attr->local_mem_size = local_mem_size;

    return ACLSHMEM_SUCCESS;
}

static int32_t validate_qp_num_for_engine(
    data_op_engine_type_t engine, uint32_t qp_num, uint32_t cached_vector_core_count = 0)
{
    switch (engine) {
        case ACLSHMEM_DATA_OP_SDMA: {
            if (cached_vector_core_count != 0) {
                const uint32_t maximum = std::min<uint32_t>(cached_vector_core_count, ACLSHMEM_MAX_AIV_PER_NPU);
                if (!is_valid_qp_num(qp_num, maximum)) {
                    SHM_LOG_ERROR("invalid SDMA qp num: " << qp_num << ", supported range is [1, " << maximum << "]");
                    return ACLSHMEM_INVALID_VALUE;
                }
                return ACLSHMEM_SUCCESS;
            }
            // Standalone setters retain their pre-init capability-query fallback semantics.
            int device_id = -1;
            int64_t vector_core_num = 0;
            (void)aclrtGetDevice(&device_id);
            auto query_ret = aclrtGetDeviceInfo(device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector_core_num);
            if (query_ret != ACL_SUCCESS || vector_core_num <= 0) {
                query_ret = aclGetDeviceCapability(device_id, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &vector_core_num);
            }
            const uint32_t max_qp_num =
                (query_ret == ACL_SUCCESS && vector_core_num > 0) ?
                    std::min<uint32_t>(static_cast<uint32_t>(vector_core_num), ACLSHMEM_MAX_AIV_PER_NPU) :
                    ACLSHMEM_MAX_AIV_PER_NPU;
            if (!is_valid_qp_num(qp_num, max_qp_num)) {
                SHM_LOG_ERROR("invalid SDMA qp num: " << qp_num << ", supported range is [1, " << max_qp_num << "]");
                return ACLSHMEM_INVALID_VALUE;
            }
            return ACLSHMEM_SUCCESS;
        }
        case ACLSHMEM_DATA_OP_ROCE:
#if !defined(ACLSHMEM_RDMA_V2_SUPPORT)
            SHM_LOG_WARN("ROCE QP count configuration requires RDMA v2 support.");
            return ACLSHMEM_NOT_SUPPORTED;
#else
            [[fallthrough]];
#endif
        case ACLSHMEM_DATA_OP_UDMA:
            if (!is_valid_qp_num(qp_num, ACLSHMEM_MAX_QP_NUM)) {
                SHM_LOG_ERROR(
                    "Invalid QP count " << qp_num << " for engine " << engine << ", supported range is [1, "
                                        << ACLSHMEM_MAX_QP_NUM << "]");
                return ACLSHMEM_INVALID_VALUE;
            }
            return ACLSHMEM_SUCCESS;
        default:
            SHM_LOG_WARN("QP count configuration does not support engine " << engine);
            return ACLSHMEM_NOT_SUPPORTED;
    }
}

shm::transport::UdmaQpConfig aclshmemi_make_udma_qp_config(
    const shm::transport::UdmaQpConfig& preset, uint32_t count, bool shared_jetty)
{
    auto config = preset;
    config.qpNum = count;
    config.sharedJettyEnabled = shared_jetty;
    config.netLayerPolicy.erase(config.netLayerPolicy.lower_bound(count), config.netLayerPolicy.end());
    return config;
}

struct RuntimeQpCounts {
    uint32_t sdma = 1;
    uint32_t udma = 1;
    uint32_t rdma = 1;
};

static int32_t resolve_runtime_qp_counts(
    const aclshmem_runtime_config_t& fixed, const RuntimeQpCounts& presets, RuntimeQpCounts& out, uint32_t aiv_count)
{
    out.sdma = fixed.sdma_qp_num != 0 ? fixed.sdma_qp_num : presets.sdma;
    out.udma = fixed.udma_qp_num != 0 ? fixed.udma_qp_num : presets.udma;
    out.rdma = fixed.rdma_qp_num != 0 ? fixed.rdma_qp_num : presets.rdma;
    auto ret = validate_qp_num_for_engine(ACLSHMEM_DATA_OP_SDMA, out.sdma, aiv_count);
    if (ret != ACLSHMEM_SUCCESS) {
        return ret;
    }
    ret = validate_qp_num_for_engine(ACLSHMEM_DATA_OP_UDMA, out.udma);
    if (ret != ACLSHMEM_SUCCESS) {
        return ret;
    }
#if defined(ACLSHMEM_RDMA_V2_SUPPORT)
    return validate_qp_num_for_engine(ACLSHMEM_DATA_OP_ROCE, out.rdma);
#else
    return fixed.rdma_qp_num != 0 ? ACLSHMEM_NOT_SUPPORTED : ACLSHMEM_SUCCESS;
#endif
}

static int32_t validate_qp_net_layer_value(uint32_t layer)
{
    if (layer == ACLSHMEM_NET_LAYER_DEFAULT || layer <= ACLSHMEM_NET_LAYER_1) {
        return ACLSHMEM_SUCCESS;
    }
    return layer <= ACLSHMEM_NET_LAYER_3 ? ACLSHMEM_NOT_SUPPORTED : ACLSHMEM_INVALID_VALUE;
}

template <typename Block>
static int32_t read_qp_config_block(const Block* ref, Block& block)
{
    const auto address = reinterpret_cast<uintptr_t>(ref);
    if (address % alignof(Block) != 0) {
        return ACLSHMEM_INVALID_PARAM;
    }
    uint32_t header[2]{};
    if (memcpy_s(header, sizeof(header), reinterpret_cast<const void*>(address), sizeof(header)) != EOK) {
        return ACLSHMEM_INVALID_PARAM;
    }
    if (header[1] != 1) {
        return ACLSHMEM_NOT_SUPPORTED;
    }
    if (header[0] != sizeof(Block)) {
        return ACLSHMEM_INVALID_PARAM;
    }
    if (memcpy_s(&block, sizeof(block), reinterpret_cast<const void*>(address), sizeof(block)) != EOK) {
        return ACLSHMEM_INVALID_PARAM;
    }
    return std::all_of(std::begin(block.reserved), std::end(block.reserved), [](uint32_t v) { return v == 0; }) ?
               ACLSHMEM_SUCCESS :
               ACLSHMEM_INVALID_PARAM;
}

static int32_t decode_qp_bitmap(
    const uint64_t* words, uint32_t peers, uint32_t width, uint32_t N, uint32_t me, uint32_t Q,
    shm::transport::QpBitmapConfig& out)
try {
    if (words == nullptr) {
        return peers == 0 && width == 0 ? ACLSHMEM_SUCCESS : ACLSHMEM_INVALID_PARAM;
    }
    const uint32_t W = static_cast<uint32_t>((uint64_t{Q} + 63) / 64);
    if (peers != N || width != W) {
        return ACLSHMEM_INVALID_VALUE;
    }
    shm::transport::QpBitmapConfig decoded;
    decoded.specified = true;
    decoded.peerCount = N;
    decoded.wordsPerPeer = W;
    decoded.words.assign(words, words + static_cast<size_t>(N) * W);
    for (uint32_t p = 0; p < N; ++p) {
        const auto* row = decoded.words.data() + static_cast<size_t>(p) * W;
        if (p == me) {
            if (std::any_of(row, row + W, [](uint64_t v) { return v != 0; })) {
                return ACLSHMEM_INVALID_VALUE;
            }
        } else if ((row[0] & 1) == 0) {
            return ACLSHMEM_INVALID_VALUE;
        }
        if (Q % 64 != 0 && (row[W - 1] >> (Q % 64)) != 0) {
            return ACLSHMEM_INVALID_VALUE;
        }
    }
    out = std::move(decoded);
    return ACLSHMEM_SUCCESS;
} catch (const std::bad_alloc&) {
    return ACLSHMEM_MALLOC_FAILED;
}

static int32_t decode_udma_qp_config(
    const aclshmem_udma_qp_config_t* ref, uint32_t N, uint32_t me, shm::transport::UdmaQpConfig& effective)
try {
    if (ref == nullptr) {
        return ACLSHMEM_SUCCESS;
    }
    aclshmem_udma_qp_config_t block{};
    ACLSHMEM_CHECK_RET(read_qp_config_block(ref, block));
#ifdef ACLSHMEM_RELAY_SUPPORT
    if (block.qp_bitmap != nullptr) {
        return ACLSHMEM_NOT_SUPPORTED;
    }
#endif
    ACLSHMEM_CHECK_RET(decode_qp_bitmap(
        block.qp_bitmap, block.peer_count, block.words_per_peer, N, me, effective.qpNum, effective.qpBitmap));
    if (block.qp_net_layer != nullptr) {
#if !defined(ACLSHMEM_SOC_950) || defined(ACLSHMEM_RELAY_SUPPORT)
        return ACLSHMEM_NOT_SUPPORTED;
#endif
        effective.netLayerPolicy.clear();
        for (uint32_t q = 0; q < effective.qpNum; ++q) {
            const uint32_t layer = block.qp_net_layer[q];
            ACLSHMEM_CHECK_RET(validate_qp_net_layer_value(layer));
            if (layer != ACLSHMEM_NET_LAYER_DEFAULT) {
                effective.netLayerPolicy[q] = layer;
            }
        }
    }
    return ACLSHMEM_SUCCESS;
}

catch (const std::bad_alloc&) {
    return ACLSHMEM_MALLOC_FAILED;
}

static int32_t decode_rdma_qp_config(
    const aclshmem_rdma_qp_config_t* ref, uint32_t N, uint32_t me,
    shm::transport::TransportOptions::RdmaQpConfig& effective)
{
    if (ref == nullptr) {
        return ACLSHMEM_SUCCESS;
    }
    aclshmem_rdma_qp_config_t block{};
    ACLSHMEM_CHECK_RET(read_qp_config_block(ref, block));
#ifndef ACLSHMEM_RDMA_V2_SUPPORT
    if (block.qp_bitmap != nullptr) {
        return ACLSHMEM_NOT_SUPPORTED;
    }
#endif
    ACLSHMEM_CHECK_RET(decode_qp_bitmap(
        block.qp_bitmap, block.peer_count, block.words_per_peer, N, me, effective.qpNum, effective.qpBitmap));
    return ACLSHMEM_SUCCESS;
}

int aclshmemx_set_qp_num(data_op_engine_type_t engine, uint32_t qp_num)
{
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    if (g_qp_config_frozen) {
        SHM_LOG_ERROR("QP configuration cannot be changed while an ACLSHMEM instance is initialized.");
        return ACLSHMEM_NOT_SUPPORTED;
    }
    const auto validation = validate_qp_num_for_engine(engine, qp_num);
    if (validation != ACLSHMEM_SUCCESS) {
        return validation;
    }
    switch (engine) {
        case ACLSHMEM_DATA_OP_SDMA: {
            g_sdma_qp_config.qpNum = qp_num;
            break;
        }
        case ACLSHMEM_DATA_OP_ROCE:
            g_rdma_qp_config.qpNum = qp_num;
            break;
        case ACLSHMEM_DATA_OP_UDMA:
            if (!g_udma_qp_config.netLayerPolicy.empty() && g_udma_qp_config.netLayerPolicy.rbegin()->first >= qp_num) {
                SHM_LOG_ERROR(
                    "UDMA qp num " << qp_num << " would invalidate configured QP index "
                                   << g_udma_qp_config.netLayerPolicy.rbegin()->first);
                return ACLSHMEM_INVALID_VALUE;
            }
            g_udma_qp_config.qpNum = qp_num;
            break;
        default:
            return ACLSHMEM_NOT_SUPPORTED;
    }
    SHM_LOG_INFO("set qp num success, engine=" << engine << ", qp_num=" << qp_num);
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmemi_get_qp_preset(data_op_engine_type_t engine, uint32_t* qp_num)
{
    if (qp_num == nullptr) {
        return ACLSHMEM_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    switch (engine) {
        case ACLSHMEM_DATA_OP_UDMA:
            *qp_num = g_udma_qp_config.qpNum;
            return ACLSHMEM_SUCCESS;
        case ACLSHMEM_DATA_OP_ROCE:
#ifdef ACLSHMEM_RDMA_V2_SUPPORT
            *qp_num = g_rdma_qp_config.qpNum;
            return ACLSHMEM_SUCCESS;
#else
            return ACLSHMEM_NOT_SUPPORTED;
#endif
        default:
            return ACLSHMEM_NOT_SUPPORTED;
    }
}

int aclshmemx_get_qp_num(data_op_engine_type_t engine, uint32_t* qp_num)
{
    if (qp_num == nullptr) {
        SHM_LOG_ERROR("Failed to get QP count: qp_num output pointer is null, engine=" << engine);
        return ACLSHMEM_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    if (engine != ACLSHMEM_DATA_OP_SDMA && engine != ACLSHMEM_DATA_OP_UDMA && engine != ACLSHMEM_DATA_OP_ROCE) {
        return ACLSHMEM_NOT_SUPPORTED;
    }
#if !defined(ACLSHMEM_RDMA_V2_SUPPORT)
    if (engine == ACLSHMEM_DATA_OP_ROCE) {
        return ACLSHMEM_NOT_SUPPORTED;
    }
#endif
    if (g_state.is_aclshmem_initialized) {
        return init_manager->get_qp_num(g_instance_ctx->id, engine, qp_num);
    }
    switch (engine) {
        case ACLSHMEM_DATA_OP_SDMA:
            *qp_num = g_sdma_qp_config.qpNum;
            return ACLSHMEM_SUCCESS;
        case ACLSHMEM_DATA_OP_ROCE:
            *qp_num = g_rdma_qp_config.qpNum;
            return ACLSHMEM_SUCCESS;
        case ACLSHMEM_DATA_OP_UDMA:
            *qp_num = g_udma_qp_config.qpNum;
            return ACLSHMEM_SUCCESS;
        default:
            SHM_LOG_ERROR("Failed to get QP count: unsupported engine=" << engine);
            return ACLSHMEM_NOT_SUPPORTED;
    }
}

int aclshmemx_set_qp_net_layer(data_op_engine_type_t engine, uint32_t qp_idx, aclshmemx_net_layer_t net_layer)
{
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    if (engine != ACLSHMEM_DATA_OP_UDMA) {
        SHM_LOG_ERROR("QP netLayer policy only supports the UDMA engine, engine=" << engine);
        return ACLSHMEM_NOT_SUPPORTED;
    }
#if !defined(ACLSHMEM_SOC_950) || defined(ACLSHMEM_RELAY_SUPPORT)
    SHM_LOG_ERROR("UDMA QP netLayer policy requires direct UDMA on Ascend950.");
    return ACLSHMEM_NOT_SUPPORTED;
#endif
    if (g_qp_config_frozen) {
        SHM_LOG_ERROR("UDMA QP netLayer policy cannot be changed while an ACLSHMEM instance is initialized.");
        return ACLSHMEM_NOT_SUPPORTED;
    }
    if (qp_idx >= g_udma_qp_config.qpNum) {
        SHM_LOG_ERROR("invalid UDMA QP index " << qp_idx << ", qp_num=" << g_udma_qp_config.qpNum);
        return ACLSHMEM_INVALID_VALUE;
    }
    const uint32_t layer = static_cast<uint32_t>(net_layer);
    if (net_layer == ACLSHMEM_NET_LAYER_DEFAULT) {
        g_udma_qp_config.netLayerPolicy.erase(qp_idx);
        return ACLSHMEM_SUCCESS;
    }
    ACLSHMEM_CHECK_RET(validate_qp_net_layer_value(layer));
    g_udma_qp_config.netLayerPolicy[qp_idx] = layer;
    return ACLSHMEM_SUCCESS;
}

int aclshmemx_get_qp_net_layer(
    data_op_engine_type_t engine, int peer, uint32_t qp_idx, aclshmemx_net_layer_t* net_layer)
{
    if (net_layer == nullptr) {
        SHM_LOG_ERROR(
            "Failed to get QP netLayer: net_layer output pointer is null, engine=" << engine << ", peer=" << peer
                                                                                   << ", qp_idx=" << qp_idx);
        return ACLSHMEM_INVALID_VALUE;
    }
    if (engine != ACLSHMEM_DATA_OP_UDMA) {
        SHM_LOG_ERROR("Failed to get QP netLayer: unsupported engine=" << engine);
        return ACLSHMEM_NOT_SUPPORTED;
    }
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    if (init_manager == nullptr || g_instance_ctx == nullptr) {
        SHM_LOG_ERROR("Failed to get QP netLayer: ACLSHMEM is not initialized.");
        return ACLSHMEM_NOT_INITED;
    }
    if (peer < 0 || peer >= g_state.npes) {
        SHM_LOG_ERROR(
            "Failed to get QP netLayer: peer " << peer << " is outside [0, " << g_state.npes << "), qp_idx=" << qp_idx);
        return ACLSHMEM_INVALID_VALUE;
    }
    uint32_t resolved_layer = 0;
    const int ret =
        init_manager->get_qp_net_layer(g_instance_ctx->id, engine, static_cast<uint32_t>(peer), qp_idx, resolved_layer);
    if (ret != ACLSHMEM_SUCCESS) {
        SHM_LOG_ERROR(
            "Failed to get QP netLayer from transport manager, instance_id="
            << g_instance_ctx->id << ", peer=" << peer << ", qp_idx=" << qp_idx << ", ret=" << ret);
        return ret;
    }
    *net_layer = static_cast<aclshmemx_net_layer_t>(resolved_layer);
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmemi_signal_finalize()
{
    if (g_state.signal_addr != 0) {
        aclshmem_free(reinterpret_cast<void*>(g_state.signal_addr));
        g_state.signal_addr = 0;
    }
    return ACLSHMEM_SUCCESS;
}

size_t aclshmemi_signal_region_size(int32_t npes)
{
    constexpr size_t align_size = 512;
    // Keep the first signal word for the regular signal APIs. The remaining
    // symmetric words are used by team-local host collectives to exchange a
    // failure bit without involving non-members in a world bootstrap call.
    // Reserve one status slot per participating PE, rather than the global
    // maximum, so small multi-instance jobs do not waste symmetric heap.
    const size_t status_words = static_cast<size_t>(npes) + 2;
    return ALIGN_TO(status_words * sizeof(int32_t), align_size);
}

int32_t aclshmemi_signal_init()
{
    const size_t signal_size = aclshmemi_signal_region_size(g_state.npes);
    g_state.signal_addr = (uint64_t)aclshmem_malloc(signal_size);
    if (g_state.signal_addr == 0) {
        SHM_LOG_ERROR("malloc signal failed.");
        return ACLSHMEM_INNER_ERROR;
    }
    auto ret = aclrtMemset((void*)g_state.signal_addr, signal_size, 0, signal_size);
    if (ret != 0) {
        aclshmemi_signal_finalize();
        SHM_LOG_ERROR("memset signal failed. ret=" << ret);
        return ACLSHMEM_INNER_ERROR;
    }
    return ACLSHMEM_SUCCESS;
}

static int32_t aclshmemi_instance_port_selection(aclshmemx_init_attr_t* attributes)
{
    // 1. Get Port Range From Environment
    const char* env_port_range = std::getenv("SHMEM_INSTANCE_PORT_RANGE");
    if (env_port_range == nullptr) {
        SHM_LOG_ERROR("The environment variable SHMEM_INSTANCE_PORT_RANGE is not set.");
        return ACLSHMEM_INVALID_VALUE;
    }

    std::string env_port_range_str(env_port_range);
    std::size_t env_pos = env_port_range_str.find(':');
    if (env_pos == std::string::npos) {
        SHM_LOG_ERROR("SHMEM_INSTANCE_PORT_RANGE format should be start_port:end_port");
        return ACLSHMEM_INVALID_VALUE;
    }

    uint16_t start_port;
    uint16_t end_port;
    std::string start_port_str = env_port_range_str.substr(0, env_pos);
    std::string end_port_str = env_port_range_str.substr(env_pos + 1, env_port_range_str.size());
    if (!aclshmemi_parse_port_strict(start_port_str, start_port)) {
        SHM_LOG_ERROR("Invalid start_port value: " << start_port_str << ", must be in range [0, 65535]");
        return ACLSHMEM_INVALID_VALUE;
    }
    if (!aclshmemi_parse_port_strict(end_port_str, end_port)) {
        SHM_LOG_ERROR("Invalid end_port value: " << end_port_str << ", must be in range [0, 65535]");
        return ACLSHMEM_INVALID_VALUE;
    }
    if (end_port < start_port) {
        SHM_LOG_ERROR("SHMEM_INSTANCE_PORT_RANGE: start_port " << start_port << " exceeds end_port " << end_port);
        return ACLSHMEM_INVALID_VALUE;
    }

    // 2. Check if instance_id is valid
    int max_instance_num = end_port - start_port;
    uint64_t instance_id = attributes->instance_id;
    if (instance_id > static_cast<uint64_t>(max_instance_num)) {
        SHM_LOG_ERROR(
            "instance_id " << instance_id << " exceeds max_instance_num " << max_instance_num << " in default mode");
        return ACLSHMEM_INVALID_VALUE;
    }
    uint16_t port = start_port + static_cast<uint16_t>(instance_id);

    // 3. If ip_port is null, return
    if (attributes->ip_port[0] == '\0') {
        SHM_LOG_ERROR("init with my_rank:" << attributes->my_pe << " ip_port is nullptr!");
        return ACLSHMEM_INVALID_VALUE;
    }

    // 4. replace ip_port in attributes
    std::string ip_port_str(attributes->ip_port);
    std::size_t pos;
    if (ip_port_str.find("tcp6://") == 0) {
        std::size_t bracketEnd = ip_port_str.find(']');
        if (bracketEnd == std::string::npos || bracketEnd + 2 >= ip_port_str.size() ||
            ip_port_str[bracketEnd + 1] != ':') {
            SHM_LOG_ERROR("ip_port format should be tcp6://[ipv6_addr]:port");
            return ACLSHMEM_INVALID_VALUE;
        }
        pos = bracketEnd + 1;
    } else {
        pos = ip_port_str.find(':', ip_port_str.find(':') + 1);
    }
    if (pos == std::string::npos) {
        SHM_LOG_ERROR("ip_port format should be ip:port");
        return ACLSHMEM_INVALID_VALUE;
    }

    uint16_t input_port;
    std::string input_port_str = ip_port_str.substr(pos + 1, ip_port_str.size());
    if (!aclshmemi_parse_port_strict(input_port_str, input_port)) {
        SHM_LOG_ERROR("Invalid input_port value: " << input_port_str << ", must be in range [0, 65535]");
        return ACLSHMEM_INVALID_VALUE;
    }
    if (input_port != 0) {
        SHM_LOG_ERROR("input_port must be 0 in default mode, but input_port is " << input_port);
        return ACLSHMEM_INVALID_VALUE;
    }

    std::string instance_ipport = ip_port_str.substr(0, pos) + ":" + std::to_string(port);
    if (instance_ipport.empty()) {
        SHM_LOG_ERROR("my_rank:" << attributes->my_pe << " instance ipport is nullptr!");
        return ACLSHMEM_INVALID_VALUE;
    }

    // 5. Write port in attributes
    size_t ipport_len = std::min(instance_ipport.size(), static_cast<std::size_t>(ACLSHMEM_MAX_IP_PORT_LEN - 1));
    std::copy_n(instance_ipport.c_str(), ipport_len, attributes->ip_port);
    attributes->ip_port[ipport_len] = '\0';

    return ACLSHMEM_SUCCESS;
}

static int aclshmemi_instance_ctx_create(aclshmemx_bootstrap_t bootstrap_flags, aclshmemx_init_attr_t* attributes)
{
    uint64_t instance_id = attributes->instance_id;
    // Preserve the initialization range error before bootstrap or entity-ID narrowing.
    if (instance_id > (shm::HYBM_ENTITY_NUM_MAX - 1) / 2) {
        return ACLSHMEM_INVALID_VALUE;
    }
    if (instance_id == 0) {
        // Do Nothing.
        return ACLSHMEM_SUCCESS;
    }

    // Check if Repeat
    if (aclshmem_ctx_domain.find(instance_id) != aclshmem_ctx_domain.end() ||
        aclshmem_resource_domain.find(instance_id) != aclshmem_resource_domain.end()) {
        SHM_LOG_WARN("Instance " << instance_id << " already exists ! Please don't repeat create !");
        return ACLSHMEM_SUCCESS;
    }

    // MPI communicators do not require a TCP endpoint; pure UID also skips selection.
    const bool use_mpi =
        (bootstrap_flags & ACLSHMEMX_INIT_WITH_UNIQUEID) == 0 && (bootstrap_flags & ACLSHMEMX_INIT_WITH_MPI) != 0;
    if (!use_mpi && (attributes->ip_port[0] != '\0' || attributes->comm_args == nullptr)) {
        ACLSHMEM_CHECK_RET(aclshmemi_instance_port_selection(attributes));
    }

    // Create aclshmem_instance_ctx
    aclshmem_instance_ctx* aclshmem_ctx = new (std::nothrow) aclshmem_instance_ctx{attributes->instance_id, nullptr};
    if (aclshmem_ctx == nullptr) {
        SHM_LOG_ERROR("Failed to allocate memory for aclshmem_instance_ctx.");
        return ACLSHMEM_INNER_ERROR;
    }
    aclshmem_ctx_domain[attributes->instance_id] = aclshmem_ctx;

    aclshmem_context* aclshmem_resource_ctx = new (std::nothrow) aclshmem_context(attributes->instance_id);
    if (aclshmem_resource_ctx == nullptr) {
        SHM_LOG_ERROR("Failed to allocate memory for aclshmem_context.");
        aclshmem_ctx_domain.erase(attributes->instance_id);
        delete aclshmem_ctx;
        return ACLSHMEM_INNER_ERROR;
    }
    aclshmem_resource_domain[attributes->instance_id] = aclshmem_resource_ctx;

    SHM_LOG_INFO(
        "PE: " << attributes->my_pe << " USING SHMEM Multi-Instance Mode ! Now Ctx set to Instance " << instance_id
               << " !");
    return ACLSHMEM_SUCCESS;
}

static int aclshmemi_instance_ctx_destroy(uint64_t instance_id)
{
    if (instance_id == 0) {
        // Do Nothing.
        return ACLSHMEM_SUCCESS;
    }

    // if destroy an active context
    if (instance_id == g_instance_ctx->id) {
        // Set active context to Instance 0
        aclshmemx_instance_ctx_set_impl(0);
    }

    // Release Resource
    auto it_resource = aclshmem_resource_domain.find(instance_id);
    if (it_resource == aclshmem_resource_domain.end()) {
        SHM_LOG_ERROR("Instance " << instance_id << " not exists! Illegal Context Destroy!");
        return ACLSHMEM_INNER_ERROR;
    }
    delete it_resource->second;
    aclshmem_resource_domain.erase(it_resource);

    auto it_ctx = aclshmem_ctx_domain.find(instance_id);
    if (it_ctx == aclshmem_ctx_domain.end()) {
        SHM_LOG_ERROR("Instance " << instance_id << " not exists! Illegal Context Destroy!");
        return ACLSHMEM_INNER_ERROR;
    }
    delete it_ctx->second;
    aclshmem_ctx_domain.erase(it_ctx);

    return ACLSHMEM_SUCCESS;
}

aclshmem_instance_ctx* aclshmemx_instance_ctx_get()
{
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    return g_instance_ctx;
}

int32_t aclshmemi_enqueue_current_instance_quiet(aclrtStream& stream)
{
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    if (g_instance_ctx == nullptr) {
        return ACLSHMEM_NOT_INITED;
    }
    const uint64_t instance_id = g_instance_ctx->id;
    if (instance_id > (shm::HYBM_ENTITY_NUM_MAX - 1) / 2) {
        return ACLSHMEM_INVALID_PARAM;
    }
    const auto it = aclshmem_resource_domain.find(static_cast<uint32_t>(instance_id));
    if (it == aclshmem_resource_domain.end() || it->second == nullptr) {
        return ACLSHMEM_NOT_INITED;
    }
    if (!g_state.is_aclshmem_initialized) {
        return ACLSHMEM_NOT_INITED;
    }
    if (stream == nullptr) {
        stream = g_state_host.default_stream;
    }
    return aclshmemi_post_instance_quiet(instance_id, stream, g_state_host.default_block_num);
}

int aclshmemx_instance_ctx_set(uint64_t instance_id)
{
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    return aclshmemx_instance_ctx_set_impl(instance_id);
}

// Inner Context set Interface, No Lock.
int aclshmemx_instance_ctx_set_impl(uint64_t instance_id)
{
    if (aclshmem_ctx_domain.find(instance_id) != aclshmem_ctx_domain.end()) {
        aclshmem_instance_ctx* new_ctx = aclshmem_ctx_domain[instance_id];
        aclshmem_context* new_context = aclshmem_resource_domain[instance_id];
        aclshmem_context* current_context = aclshmem_resource_domain[g_instance_ctx->id];

        // Global_vars write back
        current_context->state = g_state;
        current_context->host_state = g_state_host;
        current_context->bootstrap_plugin_hdl = plugin_hdl;
        current_context->boot_handle = g_boot_handle;
        current_context->bootstrap_abort_hook = g_boot_abort_hook;
        current_context->bootstrap_stop_listening_hook = g_boot_stop_listening_hook;
        current_context->dev_mem_manager = aclshmemi_memory_manager;
        current_context->host_mem_manager = aclshmemi_host_memory_manager;
        aclshmemi_exception_report_save_context(current_context->exception_report_context);
        aclshmemi_team_switch_context(current_context->team_context, new_context->team_context);

        // Set Global_vars by new_context
        g_state = new_context->state;
        g_state_host = new_context->host_state;
        plugin_hdl = new_context->bootstrap_plugin_hdl;
        g_boot_handle = new_context->boot_handle;
        g_boot_abort_hook = new_context->bootstrap_abort_hook;
        g_boot_stop_listening_hook = new_context->bootstrap_stop_listening_hook;
        aclshmemi_memory_manager = new_context->dev_mem_manager;
        aclshmemi_host_memory_manager = new_context->host_mem_manager;
        aclshmemi_exception_report_restore_context(new_context->exception_report_context);

        // Set New aclshmem context
        g_instance_ctx = aclshmem_ctx_domain[instance_id];

        return ACLSHMEM_SUCCESS;
    }
    SHM_LOG_ERROR("Context Set failed ! Can't find instance " << instance_id << " !");
    return ACLSHMEM_INNER_ERROR;
}

enum class InitHeapMode : uint8_t {
    DEFAULT_HEAP,
    USER_BUFFER_HEAP,
};

static int32_t aclshmemi_release_instance_heaps(bool collective)
{
    for (auto heap : {DEVICE_SIDE, HOST_SIDE}) {
        if (collective && heap == HOST_SIDE && !init_manager->supports_host_heap()) {
            break;
        }
        int32_t status = init_manager->remove_heap(heap, collective);
        if (collective) {
            status = aclshmemi_collective_status_gate(status, g_state.npes, &g_boot_handle);
        }
        ACLSHMEM_CHECK_RET(status);
        status = init_manager->release_heap(heap);
        if (collective) {
            status = aclshmemi_collective_status_gate(status, g_state.npes, &g_boot_handle);
        }
        ACLSHMEM_CHECK_RET(status);
    }
    return ACLSHMEM_SUCCESS;
}

static int32_t aclshmemi_release_instance_backend(aclshmem_context& context)
{
    if (context.device_state_initialized) {
        bool ref_released = false;
        const int32_t status = init_manager->finalize_device_state(&ref_released);
        if (ref_released) {
            context.device_state_initialized = false;
        }
        if (status != ACLSHMEM_SUCCESS) {
            context.meta_cleanup_pending = true;
            return status;
        }
    } else if (context.meta_cleanup_pending) {
        ACLSHMEM_CHECK_RET(hybm_retry_pending_meta());
        context.meta_cleanup_pending = false;
    }
    return init_manager->release_aclshmem_entity(context.instance_id);
}

static int32_t aclshmemi_rollback_instance_resources(aclshmem_context& context)
{
    // Keep the entity available for another rollback attempt if cleanup fails.
    ACLSHMEM_CHECK_RET(hybm_retry_pending_meta());
    if (g_state_host.default_stream != nullptr) {
        ACLSHMEM_CHECK_RET(aclrtDestroyStreamForce(g_state_host.default_stream));
        g_state_host.default_stream = nullptr;
    }
    if (context.rollback_team_pending) {
        ACLSHMEM_CHECK_RET(aclshmemi_team_finalize(false));
        context.rollback_team_pending = false;
    }
    memory_manager_destroy();
    ACLSHMEM_CHECK_RET(aclshmemi_release_instance_heaps(false));
    ACLSHMEM_CHECK_RET(aclshmemi_release_instance_backend(context));
    return hybm_retry_pending_meta();
}

static void aclshmemi_put_init_manager(bool reset_config)
{
    if (--g_init_manager_count == 0) {
        delete init_manager;
        init_manager = nullptr;
    }
    if (init_manager == nullptr && reset_config) {
        g_rdma_qp_config = shm::transport::TransportOptions::RdmaQpConfig{};
        g_udma_qp_config = shm::transport::UdmaQpConfig{};
        g_sdma_qp_config = shm::transport::SdmaQpConfig{};
        g_qp_config_frozen = false;
        g_dynamic_meta = false;
        g_sync_timeout_us = ACLSHMEM_SYNC_TIMEOUT_DEFAULT_US;
    }
}

static int32_t aclshmemi_init_attr_impl(
    aclshmemx_bootstrap_t bootstrap_flags, aclshmemx_init_attr_t* attributes, InitHeapMode heap_mode,
    const void* buffer_descs, size_t buffer_count, int32_t preparation_status, int32_t& cleanup_status)
{
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    SHM_ASSERT_RETURN(attributes != nullptr, ACLSHMEM_INVALID_PARAM);
    // Port selection writes a resolved endpoint into the caller's prefix. Restore it on
    // failure so correcting only the rejected configuration is sufficient for a retry.
    char original_ip_port[ACLSHMEM_MAX_IP_PORT_LEN];
    std::memcpy(original_ip_port, attributes->ip_port, sizeof(original_ip_port));
    auto attr_guard = shm::utils::make_scope_guard(static_cast<void*>(nullptr), [&](void*) {
        std::memcpy(attributes->ip_port, original_ip_port, sizeof(original_ip_port));
    });
    const bool use_user_buffer_heap = heap_mode == InitHeapMode::USER_BUFFER_HEAP;
    int32_t ret;
    uint64_t id = attributes->instance_id;

    // Multi-instance create ctx. Only install rollback for newly created
    // instances — re-init of an existing instance must not destroy it on failure.
    const uint64_t previous_instance_id = g_instance_ctx->id;
    bool is_new_instance = (id != 0 && aclshmem_ctx_domain.find(id) == aclshmem_ctx_domain.end());
    ACLSHMEM_CHECK_RET(aclshmemi_instance_ctx_create(bootstrap_flags, attributes));
    auto cleanup_context = [id, is_new_instance, previous_instance_id](void*) {
        if (is_new_instance && !aclshmem_resource_domain.at(id)->init_rollback_pending) {
            (void)aclshmemi_instance_ctx_destroy(id);
        }
        if (g_instance_ctx->id != previous_instance_id) {
            (void)aclshmemx_instance_ctx_set_impl(previous_instance_id);
        }
    };
    auto ctx_guard = shm::utils::make_scope_guard(static_cast<void*>(nullptr), std::ref(cleanup_context));
    ACLSHMEM_CHECK_RET(aclshmemx_instance_ctx_set_impl(id));
    // A rejected re-init must never install rollback for the live instance.
    auto& context = *aclshmem_resource_domain.at(id);
    ACLSHMEM_CHECK_RET(
        context.init_rollback_pending || aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED,
        "SHMEM has been initialized, do not call init interface repeatedly!", ACLSHMEM_INNER_ERROR);

    bool init_succeeded = false;
    bool bootstrap_initialized = false;
    bool backend_counted = false;
    bool entity_bound = false;
    auto init_abort_guard = shm::utils::make_scope_guard(static_cast<void*>(nullptr), [&](void*) {
        if (init_succeeded) {
            return;
        }

        SHM_LOG_WARN("ACL SHMEM initialization failed; releasing partial resources without synchronization.");
        g_state.is_aclshmem_initialized = false;
        if (init_manager != nullptr && entity_bound) {
            cleanup_status = aclshmemi_rollback_instance_resources(context);
        }
        if (bootstrap_initialized) {
            aclshmemi_bootstrap_abort();
        }
        if (cleanup_status != ACLSHMEM_SUCCESS) {
            context.init_rollback_pending = true;
            g_state.is_aclshmem_created = true;
            SHM_LOG_ERROR("Initialization rollback is incomplete, retry with finalize, ret=" << cleanup_status);
        } else if (backend_counted) {
            aclshmemi_put_init_manager(false);
        }
    });

    // config init
    ACLSHMEM_CHECK_RET(aclshmemx_set_log_level(aclshmem_log::ERROR_LEVEL));
    ACLSHMEM_CHECK_RET(
        use_user_buffer_heap ? check_user_buffer_heap_attr(attributes) : check_attr(attributes),
        "An error occurred while checking the initialization attributes. Please check the initialization parameters.");
    if (bootstrap_flags == ACLSHMEMX_INIT_WITH_UNIQUEID || bootstrap_flags == ACLSHMEMX_INIT_WITH_DEFAULT) {
        constexpr uint32_t max_seconds = std::numeric_limits<int32_t>::max() / 1000U;
        const auto& options = attributes->option_attr;
        SHM_VALIDATE_RETURN(
            options.shm_init_timeout <= max_seconds && options.control_operation_timeout <= max_seconds,
            "Config Store timeouts must be <= " << max_seconds
                                                << " seconds, shm_init_timeout=" << options.shm_init_timeout
                                                << ", control_operation_timeout=" << options.control_operation_timeout,
            ACLSHMEM_INVALID_VALUE);
    }
    aclshmem_runtime_config_t runtime_config_request{};
    ACLSHMEM_CHECK_RET(
        decode_runtime_config(attributes, &runtime_config_request),
        "Failed to decode the initialization attributes (unsupported version or malformed runtime_config).");
    // Phase 1: compute the effective mode only; phase 2 publishes it at the success tail.
    bool shared_jetty_effective = false;
    ACLSHMEM_CHECK_RET(
        apply_runtime_config(runtime_config_request, shared_jetty_effective),
        "Failed to apply the runtime configuration from the initialization attributes.");

    RuntimeQpCounts counts;
    const RuntimeQpCounts presets{g_sdma_qp_config.qpNum, g_udma_qp_config.qpNum, g_rdma_qp_config.qpNum};
    uint32_t aiv_count = 0;
    uint32_t sync_timeout_effective = ACLSHMEM_SYNC_TIMEOUT_DEFAULT_US;
    int32_t local_config_status = preparation_status;
    if (local_config_status == ACLSHMEM_SUCCESS) {
        for (const auto& entry : aclshmem_resource_domain) {
            if (entry.second != nullptr && entry.second->init_rollback_pending) {
                SHM_LOG_ERROR(
                    "Instance " << entry.first << " has an incomplete initialization rollback; retry finalize first.");
                local_config_status = ACLSHMEM_INNER_ERROR;
                break;
            }
        }
    }
    if (local_config_status == ACLSHMEM_SUCCESS) {
        local_config_status = hybm_retry_pending_meta();
    }
    const bool dynamic_meta = g_qp_config_frozen ? g_dynamic_meta : aclshmemi_meta_dynamic_requested() != 0;
    if (local_config_status == ACLSHMEM_SUCCESS) {
        local_config_status = resolve_sync_timeout(attributes, sync_timeout_effective);
    }
    if (local_config_status == ACLSHMEM_SUCCESS) {
        local_config_status = shm::QueryVectorCoreCount(aiv_count);
    }
    if (local_config_status == ACLSHMEM_SUCCESS) {
        local_config_status = resolve_runtime_qp_counts(runtime_config_request, presets, counts, aiv_count);
    }
#ifdef ACLSHMEM_RELAY_SUPPORT
    if (local_config_status == ACLSHMEM_SUCCESS &&
        (attributes->option_attr.data_op_engine_type & ACLSHMEM_DATA_OP_UDMA) != 0 && counts.udma != 1) {
        SHM_LOG_ERROR("UDMA relay requires effective Q=1, requested=" << counts.udma);
        local_config_status = ACLSHMEM_NOT_SUPPORTED;
    }
#endif
    // Every PE joins bootstrap even when its local timeout or count is invalid. No transport resources
    // are created until the collective gate has accepted every PE's configuration.
    ACLSHMEM_CHECK_RET(aclshmemi_bootstrap_init(bootstrap_flags, attributes));
    bootstrap_initialized = true;
    if (attributes->my_pe != g_boot_handle.mype || attributes->n_pes != g_boot_handle.npes) {
        SHM_LOG_ERROR("Initialization PE attributes do not match the bootstrap communication group.");
        local_config_status = ACLSHMEM_INVALID_PARAM;
    }
    ACLSHMEM_CHECK_RET(aclshmemi_collective_status_gate(local_config_status, g_boot_handle.npes, &g_boot_handle));

    shm::transport::UdmaQpConfig udma_qp_config_for_entity;
    shm::transport::TransportOptions::RdmaQpConfig rdma_qp_config_for_entity;
    const auto engines = static_cast<uint32_t>(attributes->option_attr.data_op_engine_type);
    local_config_status = [&]() -> int32_t {
        try {
            udma_qp_config_for_entity =
                aclshmemi_make_udma_qp_config(g_udma_qp_config, counts.udma, shared_jetty_effective);
            rdma_qp_config_for_entity = g_rdma_qp_config;
            rdma_qp_config_for_entity.qpNum = counts.rdma;
            if ((runtime_config_request.udma_qp_config != nullptr && (engines & ACLSHMEM_DATA_OP_UDMA) == 0) ||
                (runtime_config_request.rdma_qp_config != nullptr && (engines & ACLSHMEM_DATA_OP_ROCE) == 0)) {
                return ACLSHMEM_NOT_SUPPORTED;
            }
            ACLSHMEM_CHECK_RET(decode_udma_qp_config(
                runtime_config_request.udma_qp_config, attributes->n_pes, attributes->my_pe,
                udma_qp_config_for_entity));
            return decode_rdma_qp_config(
                runtime_config_request.rdma_qp_config, attributes->n_pes, attributes->my_pe, rdma_qp_config_for_entity);
        } catch (const std::bad_alloc&) {
            return ACLSHMEM_MALLOC_FAILED;
        }
    }();
    ACLSHMEM_CHECK_RET(aclshmemi_collective_status_gate(local_config_status, g_boot_handle.npes, &g_boot_handle));
    ACLSHMEM_CHECK_RET(shm::ConfirmRuntimeQpPlan(
        attributes->n_pes, attributes->my_pe, counts.sdma, udma_qp_config_for_entity, rdma_qp_config_for_entity,
        engines, g_boot_handle));
    rdma_qp_config_for_entity.planConfirmed = true;

    uint64_t heap_size = attributes->local_mem_size + ACLSHMEM_EXTRA_SIZE;
    uint64_t external_bytes = 0;
    std::unique_ptr<shm::UserBufferHeapInput> user_buffer_heap_input;
    if (use_user_buffer_heap) {
#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
        const auto* buffers = static_cast<const aclshmemx_buffer_desc_t*>(buffer_descs);
        shm::UserBufferHeapLayoutHeader local_header{};
        local_header.local_status = shm::DlApi::LoadAclLibrary();
        if (local_header.local_status == ACLSHMEM_SUCCESS) {
            (void)build_local_layout_header(buffers, buffer_count, attributes, &user_buffer_heap_input, &local_header);
        }
        std::vector<shm::UserBufferHeapLayoutHeader> all_headers;
        try {
            all_headers.resize(static_cast<size_t>(attributes->n_pes));
        } catch (const std::bad_alloc&) {
            return ACLSHMEM_MALLOC_FAILED;
        }
        ACLSHMEM_CHECK_RET(g_boot_handle.allgather(
            &local_header, all_headers.data(), static_cast<int>(sizeof(local_header)), &g_boot_handle));
        ACLSHMEM_CHECK_RET(validate_layout_headers(all_headers, attributes->n_pes));
        SHM_ASSERT_RETURN(user_buffer_heap_input != nullptr, ACLSHMEM_INNER_ERROR);
        ACLSHMEM_CHECK_RET(validate_size_vectors(*user_buffer_heap_input, attributes->n_pes, &g_boot_handle));
        external_bytes = local_header.external_bytes;
        heap_size = local_header.heap_size;
#else
        return ACLSHMEM_NOT_SUPPORTED;
#endif
    }
    ACLSHMEM_CHECK_RET(aclshmemi_state_init_attr(attributes, heap_size));

    // init backend for memory manager
    g_init_manager_count++;
    backend_counted = true;
    if (init_manager == nullptr) {
        init_manager = new aclshmemi_init_backend();
    } else {
        SHM_LOG_INFO("init_manager already exists, skipping creation. ");
    }

    // aclshmem_entity init. The entity snapshot carries this attempt's effective mode, not the
    // still-unpublished process default.
    ACLSHMEM_CHECK_RET(init_manager->bind_aclshmem_entity(
        attributes, &g_state, &g_boot_handle, std::move(user_buffer_heap_input), udma_qp_config_for_entity,
        rdma_qp_config_for_entity, counts.sdma, sync_timeout_effective));
    entity_bound = true;
    ACLSHMEM_CHECK_RET(init_manager->init_device_state(dynamic_meta));
    context.device_state_initialized = true;
    auto exception_guard =
        shm::utils::make_scope_guard(static_cast<void*>(nullptr), [](void*) { aclshmemi_exception_report_finalize(); });
    ACLSHMEM_CHECK_RET(aclshmemi_exception_report_apply_deferred_config(attributes->option_attr.data_op_engine_type));
    int32_t reserve_status = init_manager->reserve_heap();
    if (use_user_buffer_heap) {
        ACLSHMEM_CHECK_RET(aclshmemi_collective_status_gate(reserve_status, attributes->n_pes, &g_boot_handle));
    } else {
        ACLSHMEM_CHECK_RET(reserve_status);
    }
    ACLSHMEM_CHECK_RET(init_manager->setup_heap());

    // shmem submodules init
    auto* allocator_base = static_cast<uint8_t*>(g_state.heap_base) + external_bytes;
    ACLSHMEM_CHECK_RET(memory_manager_initialize(allocator_base, g_state.heap_size - external_bytes));

    if constexpr (aclshmemi_init_backend::HAS_HOST_HEAP_BACKEND) {
        // Select and prepare the Host heap backend. Setup is deferred until the first allocation.
        // Reserve can create an entity before failing to reserve its address space.
        const int32_t host_reserve_status = init_manager->reserve_heap(HOST_SIDE);
        ACLSHMEM_CHECK_RET(aclshmemi_collective_status_gate(host_reserve_status, attributes->n_pes, &g_boot_handle));
    }
    // Reuse the same capability value already accepted by the configuration gate.
    ACLSHMEM_CHECK_RET(aclshmemi_signal_init());
    context.rollback_team_pending = true;
    ACLSHMEM_CHECK_RET(aclshmemi_team_init(g_state.mype, g_state.npes, aiv_count));
    ACLSHMEM_CHECK_RET(aclshmemi_sync_init());
    g_state.is_aclshmem_initialized = true;
    auto current_context = aclshmem_resource_domain.find(g_instance_ctx->id);
    ACLSHMEM_CHECK_RET(
        current_context == aclshmem_resource_domain.end() || current_context->second == nullptr,
        "Current instance profiling context does not exist.", ACLSHMEM_INNER_ERROR);
    ACLSHMEM_CHECK_RET(prof_util_init(&current_context->second->host_profs, &g_state));
    ACLSHMEM_CHECK_RET(update_device_state());
    ACLSHMEM_CHECK_RET(aclshmemi_control_barrier_all());
    SHM_LOG_INFO("The ACLSHMEM pe: " << aclshmem_my_pe() << " init success.");
    current_context->second->local_abort_supported =
        (bootstrap_flags & ACLSHMEMX_INIT_WITH_UNIQUEID) != 0 || (bootstrap_flags & ACLSHMEMX_INIT_WITH_MPI) == 0;
    exception_guard.release();
    init_succeeded = true;
    context.rollback_team_pending = false;
    // Phase 2: publish the effective mode exactly when the freeze takes effect, so a failed
    // attempt never leaks its configuration.
    g_udma_qp_config.sharedJettyEnabled = shared_jetty_effective;
    g_sync_timeout_us = sync_timeout_effective;
    g_dynamic_meta = dynamic_meta;
    SHM_LOG_INFO(
        "runtime config applied: udma_shared_jetty request="
        << static_cast<uint32_t>(runtime_config_request.udma_shared_jetty) << ", effective=" << shared_jetty_effective
        << ", sync_timeout_us=" << sync_timeout_effective);
    g_qp_config_frozen = true;
    init_abort_guard.release();
    attr_guard.release();
    ctx_guard.release();
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmemi_init_attr_from_binding(
    aclshmemx_bootstrap_t bootstrap_flags, aclshmemx_init_attr_t* attributes, int32_t preparation_status,
    bool with_buffers, const aclshmemx_buffer_desc_t* buffers, size_t buffer_count)
{
#ifndef HAS_ACLRT_MEM_FABRIC_HANDLE
    if (with_buffers) {
        return ACLSHMEM_NOT_SUPPORTED;
    }
#endif
    const auto mode = with_buffers ? InitHeapMode::USER_BUFFER_HEAP : InitHeapMode::DEFAULT_HEAP;
    int32_t cleanup_status = ACLSHMEM_SUCCESS;
    const auto status = aclshmemi_init_attr_impl(
        bootstrap_flags, attributes, mode, buffers, buffer_count, preparation_status, cleanup_status);
    return cleanup_status == ACLSHMEM_SUCCESS ? status : cleanup_status;
}

int32_t aclshmemx_init_attr(aclshmemx_bootstrap_t bootstrap_flags, aclshmemx_init_attr_t* attributes)
{
    return aclshmemi_init_attr_from_binding(bootstrap_flags, attributes, ACLSHMEM_SUCCESS, false, nullptr, 0);
}

int32_t aclshmemx_init_attr_with_buffers(
    aclshmemx_bootstrap_t bootstrap_flags, aclshmemx_init_attr_t* attributes, const aclshmemx_buffer_desc_t* buffers,
    size_t buffer_count)
{
    return aclshmemi_init_attr_from_binding(bootstrap_flags, attributes, ACLSHMEM_SUCCESS, true, buffers, buffer_count);
}

static int32_t aclshmemi_finalize_impl(uint64_t instance_id, bool collective = true)
{
    // Only switch context when finalizing a non-active instance; finalizing the
    // currently active instance needs no switch (globals already hold its state).
    // set_impl also validates that instance_id exists, preventing accidental
    // release of the active instance when an unknown id is passed.
    if (instance_id != g_instance_ctx->id) {
        ACLSHMEM_CHECK_RET(aclshmemx_instance_ctx_set_impl(instance_id));
    }

    SHM_LOG_INFO("The instance : " << instance_id << ", The pe: " << aclshmem_my_pe() << " begins to finalize.");
    if (init_manager == nullptr) {
        // A previous partial init/finalize can have retired its backend while the
        // entity layer still owns an arena. Retry locally when no instance remains.
        ACLSHMEM_CHECK_RET(hybm_retry_pending_meta());
        SHM_LOG_INFO("init_manager is null finalize success.");
        g_state.is_aclshmem_initialized = false;
        ACLSHMEM_CHECK_RET(aclshmemi_instance_ctx_destroy(instance_id));
        return ACLSHMEM_SUCCESS;
    }

    auto* context = aclshmem_resource_domain.at(instance_id);
    if (context->init_rollback_pending) {
        ACLSHMEM_CHECK_RET(aclshmemi_rollback_instance_resources(*context));
        context->init_rollback_pending = false;
        aclshmemi_put_init_manager(g_qp_config_frozen);
        return aclshmemi_instance_ctx_destroy(instance_id);
    }
    if (collective && context->abort_in_progress) {
        return ACLSHMEM_NOT_SUPPORTED;
    }
    if (!g_state.is_aclshmem_created && !context->abort_in_progress && !context->finalize_in_progress) {
        return ACLSHMEM_NOT_INITED;
    }
    if (!collective) {
        if (g_state_host.default_stream != nullptr) {
            ACLSHMEM_CHECK_RET(aclrtDestroyStreamForce(g_state_host.default_stream));
            g_state_host.default_stream = nullptr;
        }
        context->abort_in_progress = true;
        g_state.is_aclshmem_initialized = false;
    }

    if (!context->finalize_in_progress) {
        // A failed finalization may already have destroyed part of the instance.
        context->recovery.retired = true;
        if (g_init_manager_count == 1) {
            aclshmemi_exception_report_finalize();
        }
        if (collective) {
            ACLSHMEM_CHECK_RET(init_manager->synchronize_host_heap());
            ACLSHMEM_CHECK_RET(aclshmemi_control_barrier_all());
        }
        ACLSHMEM_CHECK_RET(init_manager->finalize_host_heap_before_hbm(collective));
        ACLSHMEM_CHECK_RET(aclshmemi_team_finalize(collective));
        if (collective) {
            ACLSHMEM_CHECK_RET(aclshmemi_signal_finalize());
        } else {
            // Signal and team buffers within the symmetric heap are reclaimed with it.
            g_state.signal_addr = 0;
        }
        memory_manager_destroy();
        g_state.is_aclshmem_initialized = false;
        context->finalize_in_progress = true;
        context->recovery = {};
    }

    if (!context->finalize_heaps_released) {
        ACLSHMEM_CHECK_RET(aclshmemi_release_instance_heaps(collective));
        context->finalize_heaps_released = true;
    }

    // Every rank reaches this gate, even if it already released its local backend.
    int32_t backend_status = ACLSHMEM_SUCCESS;
    if (!context->finalize_backend_released) {
        backend_status = aclshmemi_release_instance_backend(*context);
        context->finalize_backend_released = backend_status == ACLSHMEM_SUCCESS;
    }
    if (backend_status == ACLSHMEM_SUCCESS) {
        backend_status = hybm_retry_pending_meta();
    }
    if (collective) {
        backend_status = aclshmemi_collective_status_gate(backend_status, g_state.npes, &g_boot_handle);
        if (backend_status != ACLSHMEM_SUCCESS) {
            // Keep initialization blocked until all ranks finish backend cleanup.
            g_state.is_aclshmem_created = true;
        }
    }
    ACLSHMEM_CHECK_RET(backend_status);

    int32_t firstCleanupStatus = ACLSHMEM_SUCCESS;
    auto recordCleanupStatus = [&](int32_t status, const char* operation) {
        if (status == ACLSHMEM_SUCCESS) {
            return;
        }
        SHM_LOG_ERROR(operation << " failed during finalize, ret=" << status);
        if (firstCleanupStatus == ACLSHMEM_SUCCESS) {
            firstCleanupStatus = status;
        }
    };

    if (collective) {
        if (g_state_host.default_stream != nullptr) {
            auto ret = aclrtSynchronizeStream(g_state_host.default_stream);
            recordCleanupStatus(ret, "synchronize default stream");
            ret = aclrtDestroyStream(g_state_host.default_stream);
            recordCleanupStatus(ret, "destroy default stream");
            g_state_host.default_stream = nullptr;
        }

        // Synchronize all ranks before destroying the store, so that no rank
        // can start the next init while another rank's store is still alive.
        recordCleanupStatus(aclshmemi_control_barrier_all(), "finalize control barrier");

        // The barrier only proves that every rank reached finalize; the store owner may still accept
        // connections while it tears down. Close the listener first and confirm it through the
        // remaining links, so that the next init of a faster rank can never join this round's store.
        recordCleanupStatus(aclshmemi_bootstrap_stop_listening(), "finalize stop listening");
        recordCleanupStatus(aclshmemi_control_barrier_all(), "finalize listening barrier");
    }
    recordCleanupStatus(aclshmemi_bootstrap_finalize(), "finalize bootstrap");

    aclshmemi_put_init_manager(true);
    if (firstCleanupStatus == ACLSHMEM_SUCCESS) {
        SHM_LOG_INFO("The pe: " << aclshmem_my_pe() << " finalize success.");
    } else {
        SHM_LOG_ERROR(
            "The pe: " << aclshmem_my_pe() << " completed finalize cleanup with error: " << firstCleanupStatus);
    }
    g_state.is_aclshmem_initialized = false;
    context->abort_in_progress = false;
    context->finalize_in_progress = false;
    context->finalize_heaps_released = false;
    context->finalize_backend_released = false;
    g_state.is_aclshmem_created = false;
    context->local_abort_supported = false;
    recordCleanupStatus(aclshmemi_instance_ctx_destroy(instance_id), "destroy instance context");
    return firstCleanupStatus;
}

int32_t aclshmemx_finalize(uint64_t instance_id)
{
    SHM_LOG_INFO("aclshmemx_finalize called with instance_id=" << instance_id);
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    return aclshmemi_finalize_impl(instance_id);
}

int32_t aclshmemx_abort(void)
{
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    const uint64_t instance_id = g_instance_ctx->id;
    const auto context = aclshmem_resource_domain.find(instance_id);
    if (context == aclshmem_resource_domain.end() || init_manager == nullptr ||
        (!g_state.is_aclshmem_initialized && !context->second->abort_in_progress &&
         !context->second->finalize_in_progress)) {
        return ACLSHMEM_NOT_INITED;
    }
    if (!context->second->local_abort_supported) {
        return ACLSHMEM_NOT_SUPPORTED;
    }
    return aclshmemi_finalize_impl(instance_id, false);
}

int32_t aclshmem_finalize(void)
{
    SHM_LOG_INFO("aclshmem_finalize called.");
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    return aclshmemi_finalize_impl(g_instance_ctx->id);
}

void aclshmem_info_get_version(int* major, int* minor)
{
    SHM_ASSERT_RET_VOID(major != nullptr && minor != nullptr);
    *major = ACLSHMEM_MAJOR_VERSION;
    *minor = ACLSHMEM_MINOR_VERSION;
}

void aclshmem_info_get_name(char* name)
{
    SHM_ASSERT_RET_VOID(name != nullptr);
    std::ostringstream oss;
    oss << "ACLSHMEM v" << ACLSHMEM_VENDOR_MAJOR_VER << "." << ACLSHMEM_VENDOR_MINOR_VER << "."
        << ACLSHMEM_VENDOR_PATCH_VER;
    auto version_str = oss.str();
    size_t i;
    for (i = 0; i < ACLSHMEM_MAX_NAME_LEN - 1 && version_str[i] != '\0'; i++) {
        name[i] = version_str[i];
    }
    name[i] = '\0';
}

int32_t aclshmemx_get_uniqueid(aclshmemx_uniqueid_t* uid)
{
    int status = aclshmemx_set_log_level(aclshmem_log::ERROR_LEVEL);

    aclshmemi_bootstrap_handle_t pre_init_handle{};
    ACLSHMEM_CHECK_RET(
        aclshmemi_bootstrap_pre_init(ACLSHMEMX_INIT_WITH_UNIQUEID, &pre_init_handle),
        "Get uniqueid failed during the bootstrap preloading step.");

    aclshmemx_uniqueid_t default_uid{};
    default_uid.version = ACLSHMEM_UNIQUEID_VERSION;
    *uid = default_uid;
    if (pre_init_handle.pre_init_ops) {
        status = pre_init_handle.pre_init_ops->get_unique_id((void*)uid);
        if (status != ACLSHMEM_SUCCESS) {
            SHM_LOG_ERROR("Get uniqueid failed during the get uniqueid step.");
        }
    } else {
        SHM_LOG_ERROR("Pre_init_ops is empty, unique_id cannot be obtained.");
        status = ACLSHMEM_INVALID_PARAM;
    }
    aclshmemi_bootstrap_pre_init_free(&pre_init_handle);
    return status;
}

int32_t aclshmemx_set_log_level(int level)
{
    // use env first, input level secondly, user may change level from env instead call func
    const char* in_level = std::getenv("SHMEM_LOG_LEVEL");
    if (in_level != nullptr) {
        auto tmp_level = std::string(in_level);
        if (tmp_level == "DEBUG") {
            level = aclshmem_log::DEBUG_LEVEL;
        } else if (tmp_level == "INFO") {
            level = aclshmem_log::INFO_LEVEL;
        } else if (tmp_level == "WARN") {
            level = aclshmem_log::WARN_LEVEL;
        } else if (tmp_level == "ERROR") {
            level = aclshmem_log::ERROR_LEVEL;
        } else if (tmp_level == "FATAL") {
            level = aclshmem_log::FATAL_LEVEL;
        }
    }

    return aclshmem_log::aclshmem_out_logger::Instance().set_log_level(static_cast<aclshmem_log::log_level>(level));
}

int32_t aclshmemx_set_conf_store_tls(bool enable, const char* tls_info, const uint32_t tls_info_len)
{
    g_boot_handle.tls_enable = enable;
    g_boot_handle.tls_info = tls_info;
    g_boot_handle.tls_info_len = tls_info_len;

    return ACLSHMEM_SUCCESS;
}

void aclshmem_rank_exit(int status)
{
    SHM_LOG_DEBUG("aclshmem_rank_exit is work ,status: " << status);
    exit(status);
}

int32_t aclshmemx_set_config_store_tls_key(
    const char* tls_pk, const uint32_t tls_pk_len, const char* tls_pk_pw, const uint32_t tls_pk_pw_len,
    const aclshmem_decrypt_handler decrypt_handler)
{
    g_boot_handle.tls_pk = tls_pk;
    g_boot_handle.tls_pk_len = tls_pk_len;
    g_boot_handle.tls_pk_pw = tls_pk_pw;
    g_boot_handle.tls_pk_pw_len = tls_pk_pw_len;
    g_boot_handle.decrypt_handler = decrypt_handler;

    return ACLSHMEM_SUCCESS;
}

int32_t aclshmemx_set_extern_logger(void (*func)(int level, const char* msg))
{
    aclshmem_log::aclshmem_out_logger::Instance().set_extern_log_func(func);
    return ACLSHMEM_SUCCESS;
}

void aclshmem_global_exit(int status)
{
    if (g_boot_handle.is_bootstraped == true) {
        g_boot_handle.global_exit(status, &g_boot_handle);
    }
    SHM_LOG_WARN("Bootstrap not initialized. Global_exit Do nothing. ");
}

void aclshmemx_show_prof()
{
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    auto current_context = aclshmem_resource_domain.find(g_instance_ctx->id);
    if (current_context == aclshmem_resource_domain.end()) {
        SHM_LOG_ERROR("Current instance profiling context does not exist.");
        return;
    }
    prof_data_print(&current_context->second->host_profs, &g_state, nullptr, true);
}

void aclshmemx_get_prof(aclshmem_prof_pe_t** out_profs, bool verbose)
{
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    if (out_profs != nullptr) {
        *out_profs = nullptr;
    }
    // 如果 verbose 为 false 且 out_profs 为 nullptr，直接返回
    if (!verbose && out_profs == nullptr) {
        return;
    }
    auto current_context = aclshmem_resource_domain.find(g_instance_ctx->id);
    if (current_context == aclshmem_resource_domain.end()) {
        SHM_LOG_ERROR("Current instance profiling context does not exist.");
        return;
    }
    prof_data_print(&current_context->second->host_profs, &g_state, out_profs, verbose);
}

int aclshmemx_resume(aclshmemx_resume_mode_t mode)
{
    std::lock_guard<std::mutex> lock(g_aclshmem_ctx_mutex);
    if (!g_instance_ctx || !init_manager || !g_state.is_aclshmem_initialized) {
        return ACLSHMEM_NOT_INITED;
    }
    const auto it = aclshmem_resource_domain.find(g_instance_ctx->id);
    if (it == aclshmem_resource_domain.end() || it->second == nullptr) {
        return ACLSHMEM_NOT_INITED;
    }
    auto& context = *it->second;
    if (context.finalize_in_progress || context.abort_in_progress) {
        return ACLSHMEM_NOT_INITED;
    }
    return shm::recovery::public_resume_status(shm::recovery::reconnect_locked(context.recovery, mode));
}
