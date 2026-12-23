/**
 * @cond IGNORE_COPYRIGHT
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * @endcond
 */
#ifndef SHMEM_HOST_DEF_H
#define SHMEM_HOST_DEF_H
#include <climits>
#include <stddef.h>
#include <stdint.h>

#include "host_device/shmem_common_types.h"
#include "host_device/shmem_common_macros.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @defgroup group_constants Constants
 * @{
 */

/// \brief Inner length of the unique ID buffer for ACLSHMEM
constexpr uint16_t ACLSHMEM_UNIQUE_ID_INNER_LEN = 124;
/// \brief Default timeout value (in seconds) for ACLSHMEM operations
constexpr int DEFAULT_TIMEOUT = 120;
/// \brief Maximum number of QPs per peer connection.
constexpr uint32_t ACLSHMEM_MAX_QP_NUM = 56;

/**@} */

/**
 * @defgroup group_macros Macros
 * @{
 */
/// \def ACLSHMEM_HOST_API
/// \brief A macro that identifies a function on the host side.
#define ACLSHMEM_HOST_API __attribute__((visibility("default")))

/// \def ACLSHMEM_MAJOR_VERSION
/// \brief Macros that define major version info of ACLSHMEM
#define ACLSHMEM_MAJOR_VERSION 1

/// \def ACLSHMEM_MINOR_VERSION
/// \brief Macros that define minor version info of ACLSHMEM
#define ACLSHMEM_MINOR_VERSION 1

/// \def ACLSHMEM_MAX_NAME_LEN
/// \brief Maximum length of the name string in ACLSHMEM (including null terminator)
#define ACLSHMEM_MAX_NAME_LEN 256

/// \def ACLSHMEM_VENDOR_MAJOR_VER
/// \brief Macros that define vendor major version info of ACLSHMEM
#define ACLSHMEM_VENDOR_MAJOR_VER 1

/// \def ACLSHMEM_VENDOR_MINOR_VER
/// \brief Macros that define vendor minor version info of ACLSHMEM
#define ACLSHMEM_VENDOR_MINOR_VER 1

/// \def ACLSHMEM_VENDOR_PATCH_VER
/// \brief Macros that define vendor patch version info of ACLSHMEM
#define ACLSHMEM_VENDOR_PATCH_VER 1

/// \def ACLSHMEM_MAX_IP_PORT_LEN
/// \brief Maximum length of the IP and port string in ACLSHMEM (including null terminator)
#define ACLSHMEM_MAX_IP_PORT_LEN 64

/**@} */ // end of group_macros

/**
 * @defgroup group_enums Enumerations
 * @{
 */

using Result = int32_t;

/**
 * @brief Error code for the ACLSHMEM library.
 */
enum aclshmem_error_code_t : int {
    ACLSHMEM_SUCCESS = 0,            ///< Task execution was successful.
    ACLSHMEM_INVALID_PARAM = -1,     ///< There is a problem with the parameters.
    ACLSHMEM_INVALID_VALUE = -2,     ///< There is a problem with the range of the value of the parameter.
    ACLSHMEM_SMEM_ERROR = -3,        ///< There is a problem with SMEM.
    ACLSHMEM_INNER_ERROR = -4,       ///< This is a problem caused by an internal error.
    ACLSHMEM_NOT_INITED = -5,        ///< This is a problem caused by an uninitialization.
    ACLSHMEM_BOOTSTRAP_ERROR = -6,   ///< This is a problem with BOOTSTRAP.
    ACLSHMEM_TIMEOUT_ERROR = -7,     ///< This is a problem caused by TIMEOUT.
    ACLSHMEM_MALLOC_FAILED = -8,     ///< This is a problem when malloc.
    ACLSHMEM_DL_FUNC_FAILED = -9,    ///< This is a problem when dll func failed.
    ACLSHMEM_INNER_TIMEOUT = -10,    ///< This is a problem when inner timeout.
    ACLSHMEM_UNDER_API_UNLOAD = -11, ///< This is a problem when under api lib load failed.
    ACLSHMEM_NOT_SUPPORTED = -100,   ///< This is a problem when function not supported.
};
#define shmem_error_code_t aclshmem_error_code_t

/**
 * @brief In-place fault recovery modes for aclshmemx_resume().
 */
enum aclshmemx_resume_mode_t : unsigned int {
    ACLSHMEMX_RESUME_RECONNECT = 1U, ///< Replace data channels within a frozen WORLD.
    ACLSHMEMX_RESUME_KEEP_LINK = 0U, ///< Reserved; not supported in this implementation.
};

/**
 * @brief init flags
 */
enum aclshmemx_bootstrap_t : unsigned int {
    ACLSHMEMX_INIT_WITH_DEFAULT =
        1U << 0, ///< Default mode: Priority is ipport > uid (comm_args), if neither provided returns error
    ACLSHMEMX_INIT_WITH_MPI = 1U << 1,      ///< MPI mode
    ACLSHMEMX_INIT_WITH_UNIQUEID = 1U << 3, ///< Unique ID mode
    ACLSHMEMX_INIT_MAX = 1U << 31
};
#define shmemx_bootstrap_t aclshmemx_bootstrap_t

/**
 * @brief The state of the ACLSHMEM library initialization.
 */
enum aclshmemx_init_status_t {
    ACLSHMEM_STATUS_NOT_INITIALIZED = 0, ///< Uninitialized.
    ACLSHMEM_STATUS_SHM_CREATED,         ///< Instance is unusable while initialization or cleanup is incomplete.
    ACLSHMEM_STATUS_IS_INITIALIZED,      ///< Initialization is complete.
    ACLSHMEM_STATUS_INVALID = INT_MAX,   ///< Invalid status code.
};
#define shmem_init_status_t aclshmemx_init_status_t

/**
 * @brief Different transports supported by ACLSHMEM library.
 */
enum aclshmem_transport_t : uint8_t {
    ACLSHMEM_TRANSPORT_MTE = 1 << 0,  ///< MTE Transport.
    ACLSHMEM_TRANSPORT_ROCE = 1 << 1, ///< RDMA Transport (RoCE).
    ACLSHMEM_TRANSPORT_SDMA = 1 << 2, ///< SDMA Transport.
    ACLSHMEM_TRANSPORT_UDMA = 1 << 3, ///< UDMA Transport.
};
#define shmem_transport_t aclshmem_transport_t

/**@} */ // end of group_enums

/**
 * @defgroup group_structs Structs
 * @{
 */

/**
 * @struct aclshmem_init_optional_attr_t
 * @brief Optional parameter for the attributes used for initialization.
 *
 * - int version: version
 * - data_op_engine_type_t data_op_engine_type: data_op_engine_type
 * - uint32_t shm_init_timeout: shm_init_timeout
 * - uint32_t shm_create_timeout: shm_create_timeout
 * - uint32_t control_operation_timeout: control_operation_timeout
 * - int32_t sockFd: sock_fd for apply port in advance
 */
typedef struct {
    int version;
    data_op_engine_type_t data_op_engine_type;
    uint32_t shm_init_timeout;
    uint32_t shm_create_timeout;
    uint32_t control_operation_timeout;
    int32_t sockFd;
} aclshmem_init_optional_attr_t;
#define shmem_init_optional_attr_t aclshmem_init_optional_attr_t

/**
 * @brief Tri-state of a runtime configuration knob carried in aclshmemx_init_attr_t::runtime_config.
 *
 * DEFAULT means "not specified in this call": it uses the library default until the first successful
 * initialization and inherits the frozen process-level value afterwards; DISABLED/ENABLED are
 * explicit overrides and must match the frozen value while any instance is initialized. The
 * distinction is reserved for the future configuration-file priority system: explicit attr value >
 * file default > library default.
 */
typedef enum : uint32_t {
    ACLSHMEM_CONFIG_DEFAULT = 0,  ///< Not specified in this call.
    ACLSHMEM_CONFIG_DISABLED = 1, ///< Explicitly disabled.
    ACLSHMEM_CONFIG_ENABLED = 2,  ///< Explicitly enabled.
} aclshmem_config_state_t;
#define shmem_config_state_t aclshmem_config_state_t

/** Per-instance UDMA plan. The block and arrays are borrowed until init returns;
 * initialization copies their values, so callers may then release or modify them.
 * qp_bitmap is row-major: n_pes rows, ceil(Q/64) uint64 words per row;
 * q is bit (q % 64) of word (q / 64). peer_count/words_per_peer must match.
 * The self row is zero; every other row includes QP0; bits >= Q are zero;
 * both ends must select the same q. A null bitmap requires both dimensions zero
 * and inherits the dense plan. Explicit bitmaps require direct UDMA; relay rejects them.
 * An unreachable peer requested by an explicit bitmap fails initialization collectively.
 * Default direct plans may skip unreachable peers when combined with other data engines.
 * Q is the effective instance UDMA QP count. A nonzero runtime_config.udma_qp_num
 * specifies Q; zero inherits the process count preset. A null qp_net_layer inherits
 * process layer entries with q < Q. A non-null array replaces the instance layer
 * policy and must contain Q readable values indexed by original q. DEFAULT uses
 * default routing for that q. The process policy is unchanged. Explicit arrays
 * require direct UDMA on Ascend950 and work with or without -multi_link.
 * -multi_link only changes automatic default routing.
 * Only established (peer,q) slots may be used by Device QP APIs. q < Q alone
 * does not imply a connection: Q=8 with bits 0/7 leaves q=1 unavailable.
 * Bad versions/backends return NOT_SUPPORTED; malformed dimensions/bitmaps return
 * INVALID_VALUE; bad size/reserved fields return INVALID_PARAM.
 */
typedef struct aclshmem_udma_qp_config {
    uint32_t struct_size = sizeof(aclshmem_udma_qp_config);
    uint32_t version = 1;
    uint32_t peer_count = 0;
    uint32_t words_per_peer = 0;
    const uint64_t* qp_bitmap = nullptr;
    const uint32_t* qp_net_layer = nullptr;
    uint32_t reserved[8] = {};
} aclshmem_udma_qp_config_t;

/** Per-instance RDMA plan, available for explicit bitmaps on RDMA v2 only.
 * Layout, row-major bit numbering, dimensions, null rules, QP0, tail-bit,
 * symmetry and borrowing/copying follow the bitmap format above.
 * Unsupported versions/backends return NOT_SUPPORTED; malformed dimensions/bitmaps
 * return INVALID_VALUE; bad size/reserved fields return INVALID_PARAM.
 * Q is the logical index-space bound, not the number of selected connections.
 * Only successfully established (peer,q) slots may be used by Device QP APIs.
 */
typedef struct aclshmem_rdma_qp_config {
    uint32_t struct_size = sizeof(aclshmem_rdma_qp_config);
    uint32_t version = 1;
    uint32_t peer_count = 0;
    uint32_t words_per_peer = 0;
    const uint64_t* qp_bitmap = nullptr;
    uint32_t reserved[10] = {};
} aclshmem_rdma_qp_config_t;

static_assert(sizeof(aclshmem_udma_qp_config_t) == 64 && alignof(aclshmem_udma_qp_config_t) == 8, "UDMA block ABI");
static_assert(sizeof(aclshmem_rdma_qp_config_t) == 64 && alignof(aclshmem_rdma_qp_config_t) == 8, "RDMA block ABI");
static_assert(offsetof(aclshmem_udma_qp_config_t, qp_bitmap) == 16, "UDMA bitmap ABI");
static_assert(offsetof(aclshmem_udma_qp_config_t, qp_net_layer) == 24, "UDMA layer ABI");
static_assert(offsetof(aclshmem_rdma_qp_config_t, qp_bitmap) == 16, "RDMA bitmap ABI");
static_assert(offsetof(aclshmem_udma_qp_config_t, version) == 4, "UDMA version ABI");
static_assert(offsetof(aclshmem_udma_qp_config_t, peer_count) == 8, "UDMA peer count ABI");
static_assert(offsetof(aclshmem_udma_qp_config_t, words_per_peer) == 12, "UDMA word count ABI");
static_assert(offsetof(aclshmem_udma_qp_config_t, reserved) == 32, "UDMA reserved ABI");
static_assert(offsetof(aclshmem_rdma_qp_config_t, version) == 4, "RDMA version ABI");
static_assert(offsetof(aclshmem_rdma_qp_config_t, peer_count) == 8, "RDMA peer count ABI");
static_assert(offsetof(aclshmem_rdma_qp_config_t, words_per_peer) == 12, "RDMA word count ABI");
static_assert(offsetof(aclshmem_rdma_qp_config_t, reserved) == 24, "RDMA reserved ABI");

/**
 * @struct aclshmem_runtime_config_t
 * @brief Runtime configuration appended to aclshmemx_init_attr_t.
 *
 * - aclshmem_config_state_t udma_shared_jetty: shared-jetty mode of the UDMA engine (Ascend950
 *   only). DEFAULT means "not specified" (library default until the first successful
 *   initialization, the frozen value afterwards); ENABLED requires the channel config APIs of the
 *   running libhcomm.so (otherwise initialization fails with ACLSHMEM_NOT_SUPPORTED).
 * - uint32_t sdma_qp_num: local stream count; 0 inherits the process preset, otherwise
 *   1..min(device vector-core count, ACLSHMEM_MAX_AIV_PER_NPU).
 * - uint32_t udma_qp_num: logical per-peer QP count; 0 inherits, otherwise 1..ACLSHMEM_MAX_QP_NUM.
 * - uint32_t rdma_qp_num: logical per-peer QP count; explicit input requires RDMA v2.
 *   The supported range is 1..ACLSHMEM_MAX_QP_NUM; 0 inherits the process preset.
 * Counts are fixed for the initialized instance and do not change process presets.
 * - udma_qp_config/rdma_qp_config: optional typed Host pointers to complete, 8-byte-aligned configuration blocks;
 *   blocks and arrays must remain readable and unchanged until init returns. nullptr inherits defaults.
 *   For example, set config.qp_bitmap = bitmap and runtime_config.rdma_qp_config = &config.
 *   These are Host pointers, not Device addresses; initialization copies the configuration values.
 * - uint32_t reserved[8]: reserved for future ABI-compatible extensions. New consumers take slots
 *   in order, an all-zero word means "not specified", and unknown non-zero words are rejected.
 */
typedef struct aclshmem_runtime_config {
    aclshmem_config_state_t udma_shared_jetty = ACLSHMEM_CONFIG_DEFAULT;
    uint32_t sdma_qp_num = 0;
    uint32_t udma_qp_num = 0;
    uint32_t rdma_qp_num = 0;
    const aclshmem_udma_qp_config_t* udma_qp_config = nullptr;
    const aclshmem_rdma_qp_config_t* rdma_qp_config = nullptr;
    uint32_t reserved[8] = {};
} aclshmem_runtime_config_t;
#define shmem_runtime_config_t aclshmem_runtime_config_t

static_assert(sizeof(aclshmem_runtime_config_t) == 64, "Runtime config size must remain 64 bytes");
static_assert(alignof(aclshmem_runtime_config_t) == 8, "Runtime config alignment must remain 8 bytes");
static_assert(offsetof(aclshmem_runtime_config_t, sdma_qp_num) == 4, "SDMA count ABI offset");
static_assert(offsetof(aclshmem_runtime_config_t, udma_qp_num) == 8, "UDMA count ABI offset");
static_assert(offsetof(aclshmem_runtime_config_t, rdma_qp_num) == 12, "RDMA count ABI offset");
static_assert(offsetof(aclshmem_runtime_config_t, udma_qp_config) == 16, "UDMA reference ABI offset");
static_assert(offsetof(aclshmem_runtime_config_t, rdma_qp_config) == 24, "RDMA reference ABI offset");
static_assert(offsetof(aclshmem_runtime_config_t, reserved) == 32, "Runtime reserved ABI offset");

/**
 * @struct aclshmem_timeout_config_t
 * @brief Timeout configuration appended to the initialization attributes.
 *
 * struct_size identifies this configuration layout and must equal sizeof(aclshmem_timeout_config_t).
 * sync_timeout_us is the collective/software-local and RoCE team synchronization threshold in
 * microseconds. Zero means unspecified: checks are disabled initially, and later instances inherit
 * the frozen process value. Explicit thresholds must match while any instance is initialized.
 * All reserved entries must be zero; future timeout settings may use these slots.
 */
typedef struct aclshmem_timeout_config {
    uint32_t struct_size = sizeof(aclshmem_timeout_config);
    uint32_t sync_timeout_us = 0;
    uint32_t reserved[14] = {};
} aclshmem_timeout_config_t;

/**
 * @struct aclshmemx_init_attr_t
 * @brief Mandatory parameter for attributes used for initialization.
 *
 * - int my_pe: The pe of the current process.
 * - int n_pes: The total pe number of all processes.
 * - char ip_port[ACLSHMEM_MAX_IP_PORT_LEN]: The ip and port of the communication server. The port must not conflict
 *   with other modules and processes.
 * - uint64_t local_mem_size: For aclshmemx_init_attr(), the user-allocation capacity of the default symmetric
 *   heap. For aclshmemx_init_attr_with_buffers(), the user-allocation capacity appended after the fixed
 *   user-buffer prefix; descriptor sizes are not included in this value. Memory in this capacity is available
 *   through the public symmetric-allocation interfaces.
 * - aclshmem_init_optional_attr_t option_attr: Optional Parameters.
 * - void *comm_args: Parameters required for communication during the bootstrap phase when initializing different
 * flags.
 * - aclshmem_runtime_config_t runtime_config: Shared mode and per-initialization QP counts; see
 *   aclshmem_runtime_config_t.
 * - aclshmem_timeout_config_t timeout_config: Timeout thresholds; see aclshmem_timeout_config_t.
 * - uint64_t reserved[33]: General extension space; all entries must be zero. Keeps the total size
 *   at 512 bytes with 8-byte alignment on supported 64-bit platforms.
 *   The attribute layout (whether appended configurations are read) is selected by option_attr.version, so callers must
 * not overwrite option_attr wholesale and clobber the version written by the default member initializer.
 */
typedef struct aclshmemx_init_attr_t {
    int my_pe;
    int n_pes;
    char ip_port[ACLSHMEM_MAX_IP_PORT_LEN] = {};
    uint64_t local_mem_size;
    aclshmem_init_optional_attr_t option_attr = {(3 << 16) + sizeof(aclshmemx_init_attr_t),
                                                 ACLSHMEM_DATA_OP_MTE,
                                                 DEFAULT_TIMEOUT,
                                                 DEFAULT_TIMEOUT,
                                                 DEFAULT_TIMEOUT,
                                                 0};
    void* comm_args = nullptr;
    uint64_t instance_id = 0;
    aclshmem_runtime_config_t runtime_config = {};
    aclshmem_timeout_config_t timeout_config = {};
    uint64_t reserved[33] = {};
} aclshmemx_init_attr_t;
#define shmem_init_attr_t aclshmemx_init_attr_t

/// \brief Format-3 marker written by the default member initializer of
/// aclshmemx_init_attr_t::option_attr.version (high 16 bits: format number, low 16 bits: total
/// attribute byte size). Historical values {0, (1<<16)+24, (1<<16)+120, (1<<16)+184, (1<<16)+512} are decoded
/// as the legacy 120-byte layout without appended configurations. Format 2 / 184 bytes
/// carries runtime_config, including the QP count requests. Format 3 / 512 bytes appends timeout_config
/// and general reserved space without moving the existing fields.
constexpr int32_t ACLSHMEM_INIT_ATTR_VERSION = (3 << 16) + sizeof(aclshmemx_init_attr_t);

/**
 * @struct aclshmemx_uniqueid_t
 * @brief Structure required for SHMEM unique ID (uid) initialization
 *
 * - int32_t version: version.
 * - int my_pe: The pe of the current process.
 * - int n_pes: The total pe number of all processes.
 * - char internal[ACLSHMEM_UNIQUE_ID_INNER_LEN]: Internal information of uid.
 */
typedef struct {
    int32_t version;
    int my_pe;
    int n_pes;
    char internal[ACLSHMEM_UNIQUE_ID_INNER_LEN];
} aclshmemx_uniqueid_t;
#define shmem_uniqueid_t aclshmemx_uniqueid_t

/**@} */ // end of group_structs

/**
 * @brief Callback function of private key password decryptor, see aclshmemx_set_config_store_tls_key
 *
 * @param cipherText       [in] the encrypted text(private password)
 * @param cipherTextLen    [in] the length of encrypted text
 * @param plainText        [out] the decrypted text(private password)
 * @param plainTextLen     [out] the length of plainText
 */
typedef int (*aclshmem_decrypt_handler)(
    const char* cipherText, size_t cipherTextLen, char* plainText, size_t& plainTextLen);
#define shmem_decrypt_handler aclshmem_decrypt_handler
/**
 * @addtogroup group_constants
 * @{
 */
/// \brief Version number of the ACLSHMEM unique ID structure
constexpr int32_t ACLSHMEM_UNIQUEID_VERSION = (1 << 16) + sizeof(aclshmemx_uniqueid_t);
/**@} */ // end of group_constants

/**
 * @addtogroup group_macros
 * @{
 */
/// \def ACLSHMEM_UNIQUEID_INITIALIZER
/// \brief Initializer macro for the ACLSHMEM unique ID structure
#define ACLSHMEM_UNIQUEID_INITIALIZER    \
    {                                    \
        ACLSHMEM_UNIQUEID_VERSION, { 0 } \
    }

/**@} */ // end of group_macros
#ifdef __cplusplus
}
#endif

#endif
