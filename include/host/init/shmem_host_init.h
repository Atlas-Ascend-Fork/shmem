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
#ifndef SHMEM_HOST_INIT_H
#define SHMEM_HOST_INIT_H

#include "host/shmem_host_def.h"
#include "host_device/shmem_common_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Opaque device physical-allocation handle accepted by the user-buffer initialization API.
 *
 * The concrete runtime handle type is intentionally hidden from the public ACLSHMEM ABI. Pass the handle value
 * returned by the platform runtime without transferring ownership.
 */
typedef void* aclshmemx_drv_mem_handle_t;

/**
 * @brief Opaque pointer to a fabric share handle accepted by the user-buffer initialization API.
 *
 * The pointer addresses a platform-provided share-handle value. ACLSHMEM copies the value during initialization and
 * does not retain the pointer.
 */
typedef const void* aclshmemx_mem_fabric_handle_t;

/**
 * @struct aclshmemx_buffer_optional_attr_t
 * @brief Optional sharing attributes for one caller-provided device buffer.
 *
 * @details
 * - `mem_handle` is optional. The caller retains ownership of a non-NULL handle and must keep it valid until
 *   ACLSHMEM finalization completes. A non-NULL handle must identify the single physical allocation that backs the
 *   descriptor's complete `[addr, addr + size)` range. When NULL, ACLSHMEM obtains and owns the references it needs.
 * - `fabric_handle` is optional. The pointed-to value must remain valid until
 *   aclshmemx_init_attr_with_buffers() returns; ACLSHMEM copies the value and does not take ownership. A non-NULL
 *   fabric handle must describe the same complete physical allocation as `addr` and `mem_handle`, when both handles
 *   are supplied. ACLSHMEM does not validate handle-to-address association; the caller must satisfy this precondition.
 * - `reserved` is reserved for future ABI-compatible extensions. The caller must initialize every element to zero.
 */
typedef struct aclshmemx_buffer_optional_attr_t {
    aclshmemx_drv_mem_handle_t mem_handle = nullptr;
    aclshmemx_mem_fabric_handle_t fabric_handle = nullptr;
    uint64_t reserved[6] = {};
} aclshmemx_buffer_optional_attr_t;

/**
 * @struct aclshmemx_buffer_desc_t
 * @brief Describes one caller-mapped device buffer used as a fixed segment of the symmetric heap.
 *
 * @details
 * - `addr` is required and identifies the base of an existing local device-buffer mapping. The mapping must remain
 *   valid until the collective initialization call returns. Descriptor order defines the fixed symmetric prefix.
 * - `size` is required, is measured in bytes, must be nonzero, and must be aligned to the allocation's minimum
 *   granularity.
 * - `optional_attr` may be NULL. A non-NULL structure must remain valid until
 *   aclshmemx_init_attr_with_buffers() returns; ACLSHMEM does not take ownership.
 * - `reserved` is reserved for future ABI-compatible extensions. The caller must initialize every element to zero.
 */
typedef struct aclshmemx_buffer_desc_t {
    void* addr = nullptr;
    uint64_t size = 0;
    const aclshmemx_buffer_optional_attr_t* optional_attr = nullptr;
    uint64_t reserved[5] = {};
} aclshmemx_buffer_desc_t;

static_assert(sizeof(aclshmemx_buffer_optional_attr_t) == 64, "aclshmemx_buffer_optional_attr_t must be 64 bytes.");
static_assert(
    alignof(aclshmemx_buffer_optional_attr_t) == alignof(uint64_t),
    "aclshmemx_buffer_optional_attr_t must be 8-byte aligned.");
static_assert(sizeof(aclshmemx_buffer_desc_t) == 64, "aclshmemx_buffer_desc_t must be 64 bytes.");
static_assert(alignof(aclshmemx_buffer_desc_t) == alignof(uint64_t), "aclshmemx_buffer_desc_t must be 8-byte aligned.");

/**
 * @brief Query the current initialization status.
 *
 * @return Returns initialization status. Returning ACLSHMEM_STATUS_IS_INITIALIZED indicates that initialization is
 *         complete. All return types can be found in <b>\ref aclshmemx_init_status_t</b>.
 */
ACLSHMEM_HOST_API int aclshmemx_init_status(void);
#define shmem_init_status aclshmemx_init_status

/**
 * @brief get the unique id and return it by input argument uid. This function need run with PTA.
 *
 * @param uid               [out] a ptr to uid generate by shmem
 * @return Returns 0 on success or an error code on failure
 */
ACLSHMEM_HOST_API int aclshmemx_get_uniqueid(aclshmemx_uniqueid_t* uid);
#define shmem_get_uniqueid aclshmemx_get_uniqueid

/**
 * @brief init process with unique id. This function need run with PTA.
 *
 * @param my_pe                 [in] Local PE ID, must be less than the maximum supported PEs (my_pe < ACLSHMEM_MAX_PES)
 * @param n_pes                 [in] Total number of PEs, must be less than or equal to the maximum supported PEs (n_pes
 * <= ACLSHMEM_MAX_PES)
 * @param local_mem_size        [in] Allocated local memory size , must be less than the maximum supported local memory
 * size (local_mem_size < ACLSHMEM_MAX_LOCAL_SIZE)
 * @param uid                   [in] Unique ID obtained from <b>aclshmemx_get_uniqueid()</b>
 * @param aclshmem_attr         [in/out] Attribute struct, output parameter of this interface and input parameter for
 * subsequent initialization functions <b>aclshmemx_init_attr()</b>
 * @return Returns 0 on success or an error code on failure
 */
ACLSHMEM_HOST_API int aclshmemx_set_attr_uniqueid_args(
    int my_pe, int n_pes, int64_t local_mem_size, aclshmemx_uniqueid_t* uid, aclshmemx_init_attr_t* aclshmem_attr);
#define shmem_set_attr_uniqueid_args aclshmemx_set_attr_uniqueid_args

/**
 * @brief Set the process-wide count preset for one data-operation engine.
 *
 * Call while no ACLSHMEM instance is initialized. Each engine starts with a preset of 1.
 * A successful call replaces that engine's preset. A failed call leaves it unchanged.
 * A zero count in runtime_config inherits the preset. A nonzero count applies only to
 * that initialization. All participating PEs must agree on the effective counts and
 * engine mask for the instance, even when they obtain the values from different sources.
 *
 * @param[in] engine One of ACLSHMEM_DATA_OP_SDMA, ACLSHMEM_DATA_OP_UDMA or ACLSHMEM_DATA_OP_ROCE.
 * @param[in] qp_num For SDMA, the requested number of device-local streams when a transport
 *            is created, from 1 through min(device vector-core count, ACLSHMEM_MAX_AIV_PER_NPU) at initialization.
 *            For UDMA and ROCE, the number of logical QP indices per peer, from 1 through
 *            ACLSHMEM_MAX_QP_NUM. UDMA relay initialization requires an effective count of 1.
 *            ROCE count configuration requires an Ascend950 RDMA v2 build (XSCALE or HNS_1825).
 * @note Lowering the UDMA preset requires clearing explicit network-layer entries outside
 *       the new range first. While any instance is initialized, every setter call returns
 *       ACLSHMEM_NOT_SUPPORTED, including a request for the existing value. Finalizing the
 *       last instance resets all presets to 1. Calls are serialized with initialization and finalization.
 * @return ACLSHMEM_SUCCESS on success, ACLSHMEM_INVALID_VALUE for an invalid count or a
 *         conflicting UDMA policy index, or ACLSHMEM_NOT_SUPPORTED for an unsupported request.
 */
ACLSHMEM_HOST_API int aclshmemx_set_qp_num(data_op_engine_type_t engine, uint32_t qp_num);

typedef enum : uint32_t {
    ACLSHMEM_NET_LAYER_0 = 0U,                /**< Supported by aclshmemx_set_qp_net_layer; typically direct MESH. */
    ACLSHMEM_NET_LAYER_1 = 1U,                /**< Supported by aclshmemx_set_qp_net_layer; typically switched CLOS. */
    ACLSHMEM_NET_LAYER_2 = 2U,                /**< Reserved; not supported by aclshmemx_set_qp_net_layer. */
    ACLSHMEM_NET_LAYER_3 = 3U,                /**< Reserved; not supported by aclshmemx_set_qp_net_layer. */
    ACLSHMEM_NET_LAYER_DEFAULT = 0xFFFFFFFFU, /**< Clear the explicit policy and restore default route selection. */
} aclshmemx_net_layer_t;

/**
 * @brief Set or clear the process-wide UDMA routing policy for one logical QP.
 *
 * @note Supported by direct UDMA on Ascend950. Use this API to configure each QP's network layer at runtime.
 *       Explicit layers work with or without -multi_link. This option only changes automatic default routing.
 *       A2/A3 and relay do not support this setter.
 * @note Call after configuring the process QP count preset and before ACLSHMEM initialization.
 *       Repeated calls for the same QP replace the previous value. Pass ACLSHMEM_NET_LAYER_DEFAULT to remove that
 * entry. Unspecified QPs use default routing: prefer MESH, otherwise rotate among available CLOS routes. The
 * -multi_link automatic defaults rotate unspecified QPs among available MESH/CLOS routes within the same layer-0
 * instance. Explicit entries override the default policy.
 * @note Currently supports effective layers 0 and 1. Policy layer 0 selects direct MESH; policy layer 1 selects
 *       switched CLOS, including raw layer-0 CLOS routes. Same-domain peers without a candidate for an explicitly
 *       requested layer fail route preparation. Cross-domain peers ignore explicit layer requests and select
 *       reachable CLOS routes, so one QP may resolve to different effective layers for different peers.
 * @note To configure only the UDMA QP count for an instance, set a nonzero value in
 *       attributes->runtime_config.udma_qp_num. No call to aclshmemx_set_qp_num is needed for that case.
 *       A zero value inherits the process preset. The instance count leaves the preset unchanged.
 *       This setter validates qp_idx against the process preset, so set the preset high enough for any
 *       QP index you want to configure explicitly. At initialization, only policy entries with indices
 *       below the effective instance count apply. Higher entries remain in the process policy.
 *       Clear out-of-range entries before lowering the process preset.
 *       To select layers for one instance, pass a qp_net_layer array through runtime_config.udma_qp_config.
 *       The array replaces the instance's inherited policy and has one entry per effective logical QP.
 *       DEFAULT uses default routing for that QP. A null array inherits the process policy within the
 *       effective QP range. The process policy is unchanged. See aclshmem_udma_qp_config_t.
 * @note All participating PEs must use the same effective QP count, explicit QP index set and requested layers.
 *       Use the same automatic-default build setting across PEs. Configuration is frozen while any instance is alive.
 *       Finalizing the last instance clears explicit entries; configure them again before the next init cycle.
 *
 * To set only the instance's UDMA QP count, use prepared attributes with UDMA enabled.
 * Every participating PE uses the same count and calls the collective initialization.
 * @code
 * attributes->runtime_config.udma_qp_num = 3;
 * int ret = aclshmemx_init_attr(bootstrap_flags, attributes);
 * if (ret != ACLSHMEM_SUCCESS) {
 *     return ret;
 * }
 * @endcode
 *
 * To set the instance's QP count and layers together, use prepared attributes with UDMA enabled.
 * Each participating PE supplies the same effective count and layer policy. Initialization validates
 * the native configuration and checks the effective policy collectively. Keep the block and array
 * readable and unchanged until initialization returns.
 * @code
 * const uint32_t layers[] = {
 *     ACLSHMEM_NET_LAYER_DEFAULT, ACLSHMEM_NET_LAYER_DEFAULT, ACLSHMEM_NET_LAYER_1};
 * aclshmem_udma_qp_config_t config{};
 * config.qp_net_layer = layers;
 * auto instance_attributes = *attributes;
 * instance_attributes.runtime_config.udma_qp_num = 3;
 * instance_attributes.runtime_config.udma_qp_config = &config;
 * int ret = aclshmemx_init_attr(bootstrap_flags, &instance_attributes);
 * if (ret != ACLSHMEM_SUCCESS) {
 *     return ret;
 * }
 * @endcode
 *
 * To configure a network layer for QP2 before initialization, first set the process-wide
 * UDMA QP count preset to 3. Both setters operate on the local process.
 * @code
 * int ret = aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 3);
 * if (ret != ACLSHMEM_SUCCESS) {
 *     return ret;
 * }
 * ret = aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 2, ACLSHMEM_NET_LAYER_1);
 * if (ret != ACLSHMEM_SUCCESS) {
 *     return ret;
 * }
 * @endcode
 *
 * When using the process-wide setters, run ConfigureQpLayers on every participating PE before
 * calling aclshmemx_init_attr. Each PE
 * must report its local result through the application's existing process coordination mechanism,
 * even if a setter fails. If any PE reports an error, all PEs must skip initialization.
 * Once all PEs have confirmed success, all participating PEs call aclshmemx_init_attr with
 * their prepared attributes.
 *
 * @code
 * int ConfigureQpLayers()
 * {
 *     int ret = aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 3);
 *     if (ret != ACLSHMEM_SUCCESS) {
 *         return ret;
 *     }
 *     ret = aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 0, ACLSHMEM_NET_LAYER_0);
 *     if (ret != ACLSHMEM_SUCCESS) {
 *         return ret;
 *     }
 *     ret = aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 2, ACLSHMEM_NET_LAYER_1);
 *     if (ret != ACLSHMEM_SUCCESS) {
 *         return ret;
 *     }
 *     // QP1 uses default routing. Clearing QP2 restores its default routing too.
 *     return aclshmemx_set_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, 2, ACLSHMEM_NET_LAYER_DEFAULT);
 * }
 * @endcode
 *
 * @param engine              [in] Data operation engine; only direct UDMA on Ascend950 is supported.
 * @param qp_idx              [in] QP index in [0, current process UDMA count preset).
 * @param net_layer           [in] Effective layer 0 (MESH), 1 (CLOS), or DEFAULT (clear the explicit entry).
 *                                Layers 2/3 are reserved and return ACLSHMEM_NOT_SUPPORTED.
 * @return ACLSHMEM_SUCCESS on success, otherwise an ACLSHMEM error code.
 */
ACLSHMEM_HOST_API int aclshmemx_set_qp_net_layer(
    data_op_engine_type_t engine, uint32_t qp_idx, aclshmemx_net_layer_t net_layer);

/**
 * @brief Query the effective network layer used by one established peer/QP route.
 *
 * @note Call this interface after ACLSHMEM initialization has completed.
 *
 * @param engine              [in] Data operation engine; currently only UDMA is supported.
 * @param peer                [in] Remote PE in the current instance.
 * @param qp_idx              [in] UDMA QP index for the remote PE.
 * @param net_layer           [out] Effective network layer of the route selected during initialization.
 * @return ACLSHMEM_SUCCESS on success, otherwise an ACLSHMEM error code.
 */
/** For an initialized direct UDMA instance, an unestablished peer/QP slot returns
 * ACLSHMEM_INVALID_VALUE, even when qp_idx < logical Q. The output is modified
 * only on success. NOT_INITED indicates no initialized instance; unsupported
 * engines/backends return NOT_SUPPORTED. Python tuple values are meaningful
 * only when status is SUCCESS.
 */
ACLSHMEM_HOST_API int aclshmemx_get_qp_net_layer(
    data_op_engine_type_t engine, int peer, uint32_t qp_idx, aclshmemx_net_layer_t* net_layer);

/**
 * @brief Query the QP count for one engine in the current Host context.
 *
 * Before the current context is initialized, the result is the process preset for
 * the engine. After successful initialization, the result is the effective count
 * for that instance and engine, including in a single-PE instance. For SDMA it is
 * the configured local stream count. For UDMA and ROCE, logical QP indices range
 * from zero through count minus one. The result does not report physical resources
 * created for a particular peer. Changing the caller's attributes after initialization
 * leaves the result unchanged. A new instance with a zero count inherits the process preset.
 *
 * @note Host context selection is process-wide. If threads can switch instances,
 *       serialize aclshmemx_instance_ctx_set() and the dependent query together.
 * @param[in] engine One of ACLSHMEM_DATA_OP_SDMA, ACLSHMEM_DATA_OP_UDMA or ACLSHMEM_DATA_OP_ROCE.
 * @param[out] qp_num Non-null output pointer. Use the value only on success.
 * @return ACLSHMEM_SUCCESS on success, ACLSHMEM_INVALID_VALUE for a null output pointer,
 *         or ACLSHMEM_NOT_SUPPORTED for an unsupported engine or an engine disabled in the
 *         initialized instance. ROCE queries require RDMA v2.
 */
ACLSHMEM_HOST_API int aclshmemx_get_qp_num(data_op_engine_type_t engine, uint32_t* qp_num);

/**
 * @brief Initialize the resources required for ACLSHMEM task based on attributes.
 *        Attributes can be created by users or obtained by calling <b>aclshmemx_set_attr_uniqueid_args()</b>.
 *        if the self-created attr structure is incorrect, the initialization will fail.
 *        It is recommended to build the attributes by <b>aclshmemx_set_attr_uniqueid_args()</b>.
 *
 * @note Select engines with attributes->option_attr.data_op_engine_type. For each engine,
 *       a nonzero count in attributes->runtime_config requests that count for this instance.
 *       Zero inherits the process preset set by aclshmemx_set_qp_num() (initially 1).
 *       Counts are validated even for disabled engines. All PEs in the instance must agree
 *       on the engine mask and effective counts, which remain fixed until finalization.
 *       Per-instance requests leave the process presets unchanged. See aclshmemx_set_qp_num()
 *       for the lifetime of those presets and aclshmem_runtime_config_t for each field's range.
 *       - udma_shared_jetty (tri-state, Ascend950 only): controls whether peers resolving to the same
 *         (local EID, qp slot) share one underlying jetty (one SQ/CQ ring and one queue state) on the UDMA
 *         engine; with a single QP this reduces to the same local EID.
 *         ACLSHMEM_CONFIG_DEFAULT means "not specified in this call": it uses the library default
 *         (disabled) until the first successful initialization, and inherits the frozen process-level
 *         value afterwards; ENABLED/DISABLED are explicit overrides and must match the frozen value.
 *         Enabling requires the channel config APIs of the running libhcomm.so; on an older runtime,
 *         initialization fails with ACLSHMEM_NOT_SUPPORTED instead of silently creating independent queues.
 *         Keeping it disabled works on old and new runtimes alike. reserved must be all zero
 *         (ACLSHMEM_INVALID_PARAM otherwise).
 * @note The first initialization selects experimental dynamic metadata allocation with aclrtMalloc
 *       when an external dynamic metadata module is already loaded. Otherwise it uses the fixed
 *       address. Dynamic mode requires a Runtime with aclrtGetSymbolAddress and every operator
 *       accessing SHMEM metadata in the process must support dynamic addressing. To build such an external operator,
 * define ACLSHMEM_DEVICE_META_ROOT and compile every mixed-code target in its device image with -dc, including
 * intermediate OBJECT and STATIC targets. Link the final target once with libshmem_device.a from the same backend as
 * libshmem.so, using --cce-fatobj-link and the device architecture option used for compilation. Keep the existing
 * libshmem.so link. The selected mode stays in effect until the last instance is finalized. Initialization reports
 * allocation or symbol publication failures.
 * @note Set attributes->timeout_config.sync_timeout_us for the collective/software-local sync timeout
 *       in microseconds. Start with aclshmemx_init_attr_t attr{} to preserve the layout defaults. Zero means
 * unspecified (disabled before the first successful init; the frozen value afterwards). Explicit values must fit in
 * uint32_t ([1, ACLSHMEM_SYNC_TIMEOUT_MAX_US]). A conflicting explicit value while any instance is alive returns
 * ACLSHMEM_NOT_SUPPORTED. Failed initialization does not publish the value; finalizing the last instance disables
 * timeout checks. Hardware SyncAll is not interrupted. RoCE team synchronization and its signal/CQ polling use this
 * threshold; standalone quiet and ordinary point-to-point waits keep their existing behavior. Configure each PE before
 * initialization. A timeout traps on the device. Check the error returned by host stream synchronization.
 *       - The attribute layout is selected by attributes->option_attr.version, written by the header's
 *         default member initializer. Do not overwrite option_attr wholesale. Historical values
 *         {0, 0x00010018, 0x00010078, 0x000100B8, 0x00010200} are interpreted as the legacy 120-byte layout and
 *         runtime_config is ignored (all DEFAULT); unknown version values are rejected with
 *         ACLSHMEM_INVALID_PARAM.
 *       - The effective shared-jetty mode is fixed for the process from the first
 *   successful initialization until the last instance is finalized. During this
 *   period, DEFAULT uses the frozen mode and a conflicting explicit request fails
 *   with ACLSHMEM_NOT_SUPPORTED. All PEs in an instance must resolve to the same
 *   mode. On first initialization, DEFAULT selects the local default (disabled).
 *   With sharing enabled, quiet covers the operations associated with the shared
 *   queue. See the serialization requirement below. Initialization and finalization
 *   are serialized within each process.
 * @note Serialization constraint: while shared jetty is enabled, all operations that mutate the queue
 *       state of one sharing group -- every UDMA submission (put/get/atomic), quiet, and the in-path
 *       capacity polling, issued from any thread, stream, or core -- must be issued serially by the
 *       caller; only operations on different jetties may run in parallel. The data path adds no
 *       concurrency protection to the queue index advance, so intra-group concurrency safety is the
 *       caller's responsibility. See the shared jetty notes on aclshmemx_udma_quiet() for the matching
 *       device-side contract.
 *
 * @note With DEFAULT bootstrap, failed initialization does not provide session isolation for an
 *       immediate retry on the same endpoint. All PEs must finish the failed attempt before retrying.
 *       Use a new endpoint, or generate and distribute a new UID for UNIQUEID bootstrap. Reusing an
 *       endpoint requires the application to ensure that the previous service and connections have
 *       fully closed. A fixed delay alone does not guarantee this. For nonzero DEFAULT instances,
 *       select a new SHMEM_INSTANCE_PORT_RANGE (the input port remains zero) to change the endpoint.
 *
 * @note With MPI bootstrap, each instance duplicates the communicator supplied through comm_args.
 *       Only intracommunicators are supported, including MPI_COMM_WORLD, MPI_COMM_SELF and
 *       application-created subgroups. The bootstrap plugin rejects intercommunicators before
 *       bootstrap collectives. Custom communicators require the application to initialize MPI.
 *       A null comm_args selects MPI_COMM_WORLD. All members must participate, and my_pe/n_pes
 *       must match the supplied communicator's rank/size. If the application initialized MPI, it must
 *       finalize MPI after all of its MPI-bootstrapped instances have been finalized.
 *       If ACLSHMEM initialized MPI, finalizing the last live MPI-bootstrapped instance also
 *       invokes MPI_Finalize. Coordinate this collective across the connected MPI processes
 *       and use the thread that initialized MPI for this final call.
 *       A failed attempt that has already initialized MPI leaves it active for retry. If the
 *       application abandons the retry and has no live MPI-bootstrapped instance, it must call
 *       MPI_Finalize collectively on the initializing thread before exit if MPI_Initialized
 *       reports true and MPI_Finalized reports false.
 *
 * @param bootstrap_flags   [in] bootstrap_flags for init.
 * @param attributes        [in] Pointer to the user-defined attributes.
 * @return Returns 0 on success or an error code on failure
 */
ACLSHMEM_HOST_API int aclshmemx_init_attr(aclshmemx_bootstrap_t bootstrap_flags, aclshmemx_init_attr_t* attributes);
#define shmem_init_attr aclshmemx_init_attr

/**
 * @brief Initialize ACLSHMEM with caller-mapped device buffers as the fixed prefix of the symmetric heap.
 *
 * The descriptors form a fixed symmetric-heap prefix in array order. All PEs must provide the same buffer_count,
 * the same size at each descriptor index, and the same attributes->local_mem_size. The local_mem_size bytes form
 * the allocatable capacity after that fixed prefix and do not include any descriptor's size.
 *
 * @param bootstrap_flags [in] Bootstrap mode used for initialization.
 * @param attributes      [in] Initialization attributes; local_mem_size may be zero for this interface.
 * @param buffers         [in] Non-NULL array of caller-provided device-buffer descriptors. The array and referenced
 *                             optional attributes must remain valid until this function returns.
 * @param buffer_count    [in] Number of descriptors in buffers; must be greater than zero.
 * @retval ACLSHMEM_SUCCESS Initialization completed successfully on every PE.
 * @retval ACLSHMEM_INVALID_PARAM A required pointer, descriptor field, alignment, reserved field, or cross-PE
 *                                layout is invalid or inconsistent.
 * @retval ACLSHMEM_INVALID_VALUE A size, count, or derived heap range is outside the supported range.
 * @retval ACLSHMEM_NOT_SUPPORTED The requested buffer attributes or initialization configuration is unsupported.
 * @return Other ACLSHMEM error codes may report bootstrap, allocation, mapping, or initialization failures.
 * @note Execution domain: Host only. This blocking collective returns after all PEs publish a complete symmetric
 *       heap and all initialization control operations finish.
 * @note This entry uses the same QP count resolution and validation as aclshmemx_init_attr().
 *       Select the engines separately with option_attr.data_op_engine_type. For caller-mapped
 *       buffers, supported engine masks are MTE, UDMA, or MTE | UDMA on Ascend950, and MTE
 *       on other supported targets. A count field does not enable its engine.
 * @note Thread safety: Initialization and finalization are serialized by ACLSHMEM. Do not modify descriptors or
 *       their optional attributes while this function is executing.
 */
ACLSHMEM_HOST_API int aclshmemx_init_attr_with_buffers(
    aclshmemx_bootstrap_t bootstrap_flags, aclshmemx_init_attr_t* attributes, const aclshmemx_buffer_desc_t* buffers,
    size_t buffer_count);

/**
 * @brief Release all resources used by the CURRENT instance of the ACLSHMEM library.
 *
 *        Single-instance mode: finalizes instance 0, behaving identically to the
 *        legacy no-argument API.
 *
 *        Multi-instance mode: finalizes the instance currently active, i.e. the one
 *        most recently selected via aclshmemx_instance_ctx_set (or instance 0 if no
 *        instance has been set). To release a specific instance with this API, call
 *        aclshmemx_instance_ctx_set(instance_id) first, then call this function.
 *        After finalization, if the destroyed instance was non-zero, the context
 *        falls back to instance 0.
 *
 *        For multi-instance scenarios it is recommended to use aclshmemx_finalize
 *        directly, which releases a specific instance by id without an explicit
 *        context switch.
 *
 *        If collective heap cleanup fails, all PEs must retry finalize
 *        before reinitializing the instance. After a failed initialization
 *        leaves local cleanup pending, select the same instance and check
 *        aclshmemx_init_status(). If it reports ACLSHMEM_STATUS_SHM_CREATED,
 *        call finalize locally to finish cleanup before retrying initialization.
 *
 * @return Returns 0 on success or an error code on failure
 */
ACLSHMEM_HOST_API int aclshmem_finalize(void);
#define shmem_finalize aclshmem_finalize

/**
 * @brief Release resources of a SPECIFIC instance (multi-instance extension).
 *        Switches to the target instance context first (if it is not already
 *        active), then finalizes it. After finalization, if the destroyed
 *        instance was non-zero, the context falls back to instance 0.
 *        Recommended for multi-instance scenarios.
 *        See aclshmem_finalize() for recovery after incomplete initialization
 *        or heap cleanup.
 *
 * @param instance_id the unique identifier of the instance to finalize.
 * @return Returns 0 on success or an error code on failure
 */
ACLSHMEM_HOST_API int aclshmemx_finalize(uint64_t instance_id);
#define shmemx_finalize aclshmemx_finalize

/**
 * @brief Releases the active local SHMEM instance without collective synchronization.
 * Select the target with aclshmemx_instance_ctx_set() before calling this API.
 * Destroying a nonzero instance switches the active context to instance 0.
 * @return ACLSHMEM_SUCCESS on success, or a nonzero error code.
 * @note The target instance must use non-MPI bootstrap. Other instances may remain active.
 * Serialize instance selection and abort together against context switches and
 * host operations that use the active instance.
 * Stop work on application streams, ensure that no in-flight device work or peer
 * can still access the target's heap, and keep its device context current.
 * Abort forcibly destroys the instance's default stream.
 * Validation and default-stream destruction failures leave heap teardown unstarted.
 * If team, heap or backend cleanup fails, the instance is no longer usable and
 * collective finalize is rejected. Select the same instance and retry abort
 * before reinitializing it. Resources already released are skipped on retry.
 * Bootstrap shutdown can report an error after the backend has been released.
 * In this case the instance context is still retired.
 * Total abort time depends on the local resource cleanup.
 */
ACLSHMEM_HOST_API int aclshmemx_abort(void);

/**
 * @brief returns the major and minor version.
 *
 * @param major [out] major version
 *
 * @param minor [out] minor version
 */
ACLSHMEM_HOST_API void aclshmem_info_get_version(int* major, int* minor);
#define shmem_info_get_version aclshmem_info_get_version

/**
 * @brief returns the vendor defined name string.
 *
 * @param name [out] name
 */
ACLSHMEM_HOST_API void aclshmem_info_get_name(char* name);
#define shmem_info_get_name aclshmem_info_get_name

/**
 * @brief Set the TLS private key and password, and register a decrypt key password handler.
 *
 * @param tls_pk the content of tls private key
 * @param tls_pk_len length of tls private key
 * @param tls_pk_pw the content of tls private key password
 * @param tls_pk_pw_len length of tls private key password
 * @param decrypt_handler decrypt function pointer
 * @return Returns 0 on success or an error code on failure
 */
ACLSHMEM_HOST_API int32_t aclshmemx_set_config_store_tls_key(
    const char* tls_pk, const uint32_t tls_pk_len, const char* tls_pk_pw, const uint32_t tls_pk_pw_len,
    const aclshmem_decrypt_handler decrypt_handler);
#define shmem_set_config_store_tls_key aclshmemx_set_config_store_tls_key

/**
 * @brief exit all ranks.
 *
 * @param status [in] exit status code
 */
ACLSHMEM_HOST_API void aclshmem_global_exit(int status);
#define shmem_global_exit aclshmem_global_exit

/**
 * @brief aclshmemx_set_conf_store_tls.
 *
 * @param enable whether to enable tls
 * @param tls_info the format described in memfabric SECURITYNOTE.md, if disabled tls_info won't be use
 * @param tls_info_len length of tls_info, if disabled tls_info_len won't be use
 * @return Returns 0 on success or an error code on failure
 */
ACLSHMEM_HOST_API int32_t aclshmemx_set_conf_store_tls(bool enable, const char* tls_info, const uint32_t tls_info_len);
#define shmem_set_conf_store_tls aclshmemx_set_conf_store_tls

/**
 * @brief Get the current instance context.
 *
 * @return Returns a pointer to the current instance context on success or NULL on failure.
 */
ACLSHMEM_HOST_API aclshmem_instance_ctx* aclshmemx_instance_ctx_get();

/**
 * @brief Set the current instance context by instance_id.
 *
 * @param instance_id the unique identifier of the instance to set as the current context.
 * @return Returns 0 on success or an error code on failure
 */
ACLSHMEM_HOST_API int aclshmemx_instance_ctx_set(uint64_t instance_id);

/**
 * @brief Collectively rebuild data channels on the selected ACLSHMEM instance.
 *
 * One call rebuilds the data channels. Call it after WORLD-wide isolation of old kernels, DMA, retries and
 * inbound writes and verification of retained mappings, in identical instance order
 * on every PE. Keep submissions frozen until every communication library and instance has succeeded
 * on every PE. Successful RECONNECT preserves symmetric allocations, teams, and Bootstrap.
 * The caller is responsible for restoring application data and deciding which operations to replay.
 * All PEs must select the same instance and call resume with the same mode in the same order. When threads
 * share a process, serialize instance selection and resume with other operations on the current instance.
 * On failure, keep WORLD submissions frozen and finalize the affected initialized instance on all PEs.
 *
 * The following configurations return ACLSHMEM_NOT_SUPPORTED:
 * - Instances initialized with SDMA, including mixed engine configurations and Ascend 950 CMO-only use.
 * - ROCE on an instance other than instance 0.
 * - Multi-PE UDMA or ROCE instances without a library-managed device heap, with caller-provided device
 *   buffers, or with an allocated host heap (D2H).
 *
 * Platform and engine availability (subject to runtime and topology support):
 * - Ascend A2 and A3 (Ascend910B build): MTE, ROCE (IN_DIE), and MTE + ROCE.
 * - Ascend 950: MTE, UDMA, ROCE (XSCALE or HNS_1825), and MTE combined with either network engine.
 * - ROCE requires RDMA support enabled at build time. UDMA is available on Ascend 950.
 * - RDMA + UDMA on Ascend 950 uses the existing composite transport; asymmetric connection failures
 *   may cause mismatched collective calls.
 * The instance and heap restrictions above apply to all platforms.
 *
 * @param mode [in] ACLSHMEMX_RESUME_RECONNECT. The reserved ACLSHMEMX_RESUME_KEEP_LINK mode returns
 *        ACLSHMEM_NOT_SUPPORTED.
 * @return ACLSHMEM_SUCCESS on success or a negative ACLSHMEM error code on failure.
 */
ACLSHMEM_HOST_API int aclshmemx_resume(aclshmemx_resume_mode_t mode);

#ifdef __cplusplus
}
#endif

#endif
