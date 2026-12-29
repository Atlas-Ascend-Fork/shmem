/**
 * @cond IGNORE_COPYRIGHT
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * @endcond
 */
#ifndef SHMEM_DEVICE_UDMA_H
#define SHMEM_DEVICE_UDMA_H

#include <stdint.h>

#include "kernel_operator.h"
#include "device/shmem_def.h"
#include "host_device/shmem_common_types.h"

typedef struct {
    uint32_t cqe;   ///< Completion queue event enable. Valid values: 0 or 1.
    uint32_t se;    ///< Solicited event enable. Reserved, must be 0 until supported.
    uint32_t fence; ///< Fence enable. Valid values: 0 or 1.
    uint32_t odr;   ///< Ordering domain restriction. Valid values: 0..7.
} aclshmemx_udma_op_config_t;

inline constexpr uint32_t ACLSHMEMX_UDMA_ODR_NO = 0b000U;
inline constexpr uint32_t ACLSHMEMX_UDMA_ODR_RO = 0b101U;
inline constexpr uint32_t ACLSHMEMX_UDMA_ODR_SO = 0b110U;
inline constexpr aclshmemx_udma_op_config_t ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_NO};
inline constexpr aclshmemx_udma_op_config_t ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_NO};
inline constexpr aclshmemx_udma_op_config_t ACLSHMEMX_UDMA_OP_CONFIG_RO{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t ACLSHMEMX_UDMA_OP_CONFIG_SO{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};
inline constexpr aclshmemx_udma_op_config_t ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_NO};

/**
 * @anchor udma_op_config_contract
 * @par UDMA op config contract
 * - CONFIG must have static storage duration because it is passed as a C++17 non-type template parameter by reference.
 * - CONFIG.cqe must be 0 or 1. Immediate NBI, atomic, and aggregate submit operations require CONFIG.cqe=1; aggregate
 *   defer operations require CONFIG.cqe=0.
 * - CONFIG.se is reserved and must be 0 until supported.
 * - CONFIG.fence must be 0 or 1. The fence bit is written to the WQE as-is.
 * - CONFIG.odr selects the WQE ordering domain. No Order (NO) is 0b000, Relax Order (RO) is 0b101, and Strong Order
 *   (SO) is 0b110.
 * - ACLSHMEMX_UDMA_OP_CONFIG_SO publishes a Strong Order WQE. It is used on the later ordering point, such as an
 *   atomic flag update after one or more UDMA Put operations to the same PE/QP, and ensures preceding Relax Order or
 *   Strong Order WQEs complete before the Strong Order WQE is executed. No Order WQEs are not covered by this ordering
 *   guarantee.
 *
 * Example for data-then-flag ordering:
 * @code
 * aclshmemx_udma_put_nbi<T, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(dst, src, buf, elem_size, pe, sync_id);
 * aclshmemx_udma_atomic_add<uint32_t, ACLSHMEMX_UDMA_OP_CONFIG_SO>(flag, 1U, pe);
 * @endcode
 */

/**
 * @anchor udma_qp_selection_contract
 * @par UDMA logical QP selection
 * QP-specific operations require a QP established for the target PE, including quiet and batch submission.
 * For Q=4 and peer bitmap 0b0101, QP0 and QP2 are available; QP1 and QP3 are unconnected slots.
 * Logical QP indices retain their original values. Default-QP operations and atomics require an established QP0.
 */

/**
 * @anchor udma_submit_action_contract
 * @par UDMA submit action contract
 * UDMA defer/submit overloads add operations to a caller-managed batch through
 * @ref aclshmemx_defer_t and @ref aclshmemx_submit_t.
 * - Action overloads support PIPE_MTE3 only.
 * - Use one initialized @ref aclshmemx_submit_state_t for one active batch.
 * - Every call in a batch must use the same operation kind, state, PE arguments, buf base, and sync_id.
 * - Immediate non-aggregate UDMA NBI calls require CONFIG.cqe=1.
 * - Defer calls require CONFIG.cqe=0 and default to ODR=NO. The submit call requires CONFIG.cqe=1 and defaults to
 *   ODR=NO to add the completion checkpoint covering the batch.
 * - UDMA op config defaults to the NO ordering domain. Pass an explicit CONFIG when RO or SO ordering is required.
 * - For QP-specific overloads, all defer and submit calls in one aggregate batch must use the same qp_idx;
 *   if they differ, the qp_idx passed to the submit call is used.
 * - n is the total number of operations in the batch, including the final submit call. The batch must be
 *   smaller than the SQ ring depth.
 * - @p buf is caller-provided UB scratch. Its capacity must be at least 64 * n bytes and must not exceed the
 *   caller's available UB capacity; split larger batches into multiple submit batches.
 * - The submit call contributes one operation to n, submits all pending operations, and resets pending_count after a
 *   successful submit.
 * - On a submit failure, the calling device kernel is aborted and the submit state is not reset.
 * - After submit, call @ref aclshmemx_udma_quiet for the target PE before consuming Get destinations or reusing
 *   Put sources whose contents must remain stable.
 */

/**
 * @name aclshmemx_udma_get_nbi
 * @brief Asynchronously copy contiguous data from symmetric address on the specified PE to the local PE.
 *
 * @warning When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same PE are not
 *          supported.
 *
 * @details Common semantics:
 * - @p dst is a local destination address and @p src is a symmetric source address.
 * - @p elem_size is the number of T elements; one UDMA get request transfers at most 256 MB.
 * - After submitting asynchronous requests, call @ref aclshmemx_udma_quiet before reading @p dst.
 *
 * @{
 */
/**
 * @brief Pointer overload with immediate submission.
 *
 * @tparam T                  Element type of the transfer.
 * @tparam WQE_PIPE           Pipe used to publish the operation. PIPE_MTE3 stages one operation in @p buf;
 *                            PIPE_S writes directly and ignores @p buf / @p sync_id.
 * @param dst               [in] Local destination address.
 * @param src               [in] Symmetric source address on the target PE specified by pe.
 * @param buf               [in] Local UB scratch used when WQE_PIPE == PIPE_MTE3; ignored when WQE_PIPE == PIPE_S.
 * @param elem_size         [in] Number of elements transferred by this Get operation.
 * @param pe                [in] Target PE that owns src.
 * @param sync_id           [in] Hardware event ID used by the PIPE_MTE3 path. Ignored when WQE_PIPE == PIPE_S.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_get_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, uint32_t sync_id = 0);

/**
 * @brief Adds the current nonblocking UDMA Get operation to a batch and keeps the batch pending.
 *
 * @details See @ref udma_submit_action_contract. Finish the batch with an aclshmemx_submit_t action.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Local destination address.
 * @param src               [in] Symmetric source address on the target PE specified by pe.
 * @param buf               [in] Local UB workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Get operation.
 * @param pe                [in] Target PE that owns src.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_defer_t action referencing the batch's initialized
 *                          aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>
ACLSHMEM_DEVICE void aclshmemx_udma_get_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, uint32_t sync_id,
    aclshmemx_defer_t action);

/**
 * @brief Adds the current nonblocking UDMA Get operation and submits all operations in the batch.
 *
 * @details See @ref udma_submit_action_contract. After submit, call aclshmemx_udma_quiet(pe) before reading
 *          or reusing dst.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Local destination address.
 * @param src               [in] Symmetric source address on the target PE specified by pe.
 * @param buf               [in] Local UB workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Get operation.
 * @param pe                [in] Target PE that owns src.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_submit_t action referencing the same aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_get_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, uint32_t sync_id,
    aclshmemx_submit_t action);

/**
 * @brief GlobalTensor overload with immediate submission.
 *
 * @tparam T                  Element type of the transfer.
 * @tparam WQE_PIPE           Pipe used to publish the operation. PIPE_MTE3 stages one operation in @p buf;
 *                            PIPE_S writes directly and ignores @p buf / @p sync_id.
 * @param dst               [in] Local GlobalTensor for the destination data.
 * @param src               [in] Remote symmetric GlobalTensor for the source data on the target PE specified by pe.
 * @param buf               [in] Local UB LocalTensor used when WQE_PIPE == PIPE_MTE3; ignored when WQE_PIPE == PIPE_S.
 * @param elem_size         [in] Number of elements transferred by this Get operation.
 * @param pe                [in] Target PE that owns src.
 * @param sync_id           [in] Hardware event ID used by the PIPE_MTE3 path. Ignored when WQE_PIPE == PIPE_S.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_get_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, uint32_t sync_id = 0);

/**
 * @brief Adds the current nonblocking UDMA Get operation to a batch and keeps the batch pending.
 *
 * @details See @ref udma_submit_action_contract. Finish the batch with an aclshmemx_submit_t action.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Local GlobalTensor for the destination data.
 * @param src               [in] Remote symmetric GlobalTensor for the source data on the target PE specified by pe.
 * @param buf               [in] Local UB LocalTensor workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Get operation.
 * @param pe                [in] Target PE that owns src.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_defer_t action referencing the batch's initialized
 *                          aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>
ACLSHMEM_DEVICE void aclshmemx_udma_get_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, uint32_t sync_id, aclshmemx_defer_t action);

/**
 * @brief Adds the current nonblocking UDMA Get operation and submits all operations in the batch.
 *
 * @details See @ref udma_submit_action_contract. After submit, call aclshmemx_udma_quiet(pe) before reading
 *          or reusing dst.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Local GlobalTensor for the destination data.
 * @param src               [in] Remote symmetric GlobalTensor for the source data on the target PE specified by pe.
 * @param buf               [in] Local UB LocalTensor workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Get operation.
 * @param pe                [in] Target PE that owns src.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_submit_t action referencing the same aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_get_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, uint32_t sync_id, aclshmemx_submit_t action);
/** @} */

/**
 * @name aclshmemx_udma_put_nbi
 * @brief Asynchronously copy contiguous data on the local PE to symmetric address on the specified PE.
 *
 * @warning When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same PE are not
 *          supported.
 *
 * @details Common semantics:
 * - @p dst is a symmetric destination address and @p src is a local source address.
 * - @p elem_size is the number of T elements; one UDMA put request transfers at most 256 MB.
 * - After submitting asynchronous requests, call @ref aclshmemx_udma_quiet before reading the destination data or
 *   reusing buffers whose contents must remain stable.
 *
 * @{
 */
/**
 * @brief Pointer overload with immediate submission.
 *
 * @tparam T                  Element type of the transfer.
 * @tparam WQE_PIPE           Pipe used to publish the operation. PIPE_MTE3 stages one operation in @p buf;
 *                            PIPE_S writes directly and ignores @p buf / @p sync_id.
 * @param dst               [in] Symmetric destination address on the target PE specified by pe.
 * @param src               [in] Local source address.
 * @param buf               [in] Local UB scratch used when WQE_PIPE == PIPE_MTE3; ignored when WQE_PIPE == PIPE_S.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param pe                [in] Target PE that owns dst.
 * @param sync_id           [in] Hardware event ID used by the PIPE_MTE3 path. Ignored when WQE_PIPE == PIPE_S.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_put_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, uint32_t sync_id = 0);

/**
 * @brief Adds the current nonblocking UDMA Put operation to a batch and keeps the batch pending.
 *
 * @details See @ref udma_submit_action_contract. Finish the batch with an aclshmemx_submit_t action;
 *          src must remain valid and unchanged until quiet returns.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Symmetric destination address on the target PE specified by pe.
 * @param src               [in] Local source address.
 * @param buf               [in] Local UB workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param pe                [in] Target PE that owns dst.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_defer_t action referencing the batch's initialized
 *                          aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>
ACLSHMEM_DEVICE void aclshmemx_udma_put_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, uint32_t sync_id,
    aclshmemx_defer_t action);

/**
 * @brief Adds the current nonblocking UDMA Put operation and submits all operations in the batch.
 *
 * @details See @ref udma_submit_action_contract. After submit, call aclshmemx_udma_quiet(pe);
 *          src must remain valid and unchanged until it returns.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Symmetric destination address on the target PE specified by pe.
 * @param src               [in] Local source address.
 * @param buf               [in] Local UB workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param pe                [in] Target PE that owns dst.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_submit_t action referencing the same aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_put_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, uint32_t sync_id,
    aclshmemx_submit_t action);

/**
 * @brief GlobalTensor overload with immediate submission.
 *
 * @tparam T                  Element type of the transfer.
 * @tparam WQE_PIPE           Pipe used to publish the operation. PIPE_MTE3 stages one operation in @p buf;
 *                            PIPE_S writes directly and ignores @p buf / @p sync_id.
 * @param dst               [in] Remote symmetric GlobalTensor for the destination data on the target PE specified by
 * pe.
 * @param src               [in] Local GlobalTensor for the source data.
 * @param buf               [in] Local UB LocalTensor used when WQE_PIPE == PIPE_MTE3; ignored when WQE_PIPE == PIPE_S.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param pe                [in] Target PE that owns dst.
 * @param sync_id           [in] Hardware event ID used by the PIPE_MTE3 path. Ignored when WQE_PIPE == PIPE_S.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_put_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, uint32_t sync_id);

/**
 * @brief Adds the current nonblocking UDMA Put operation to a batch and keeps the batch pending.
 *
 * @details See @ref udma_submit_action_contract. Finish the batch with an aclshmemx_submit_t action;
 *          src must remain valid and unchanged until quiet returns.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Remote symmetric GlobalTensor for the destination data on the target PE specified by
 * pe.
 * @param src               [in] Local GlobalTensor for the source data.
 * @param buf               [in] Local UB LocalTensor workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param pe                [in] Target PE that owns dst.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_defer_t action referencing the batch's initialized
 *                          aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>
ACLSHMEM_DEVICE void aclshmemx_udma_put_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, uint32_t sync_id, aclshmemx_defer_t action);

/**
 * @brief Adds the current nonblocking UDMA Put operation and submits all operations in the batch.
 *
 * @details See @ref udma_submit_action_contract. After submit, call aclshmemx_udma_quiet(pe);
 *          src must remain valid and unchanged until it returns.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Remote symmetric GlobalTensor for the destination data on the target PE specified by
 * pe.
 * @param src               [in] Local GlobalTensor for the source data.
 * @param buf               [in] Local UB LocalTensor workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param pe                [in] Target PE that owns dst.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_submit_t action referencing the same aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_put_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, uint32_t sync_id, aclshmemx_submit_t action);
/** @} */

/**
 * @name aclshmemx_udma_put_value_nbi
 * @brief Asynchronously write one inline scalar value to a symmetric address on the specified PE with UDMA.
 *
 * @warning When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same PE are not
 *          supported.
 *
 * @details The value travels inside the WRITE WQE (inline write) instead of being read from a local source buffer,
 *          so the caller does not provide a source address. A normal return only means the WQE was submitted; it
 *          does not mean the value is visible on @p pe. Call @ref aclshmemx_udma_quiet before reading the remote
 *          destination or reusing resources that the write depends on.
 *
 * @tparam T                  Element type of the value. Supported types are int8_t, uint8_t, int16_t, uint16_t,
 *                            half, bfloat16_t, int32_t, uint32_t, float, int64_t, uint64_t and double.
 *                            sizeof(T) must not exceed 8 bytes.
 * @tparam CONFIG             WQE control configuration. Requires CONFIG.cqe != 0.
 * @param dst               [in] Symmetric destination address on the target PE specified by pe.
 * @param value             [in] Value written to dst.
 * @param pe                [in] Valid remote PE that owns dst. Must satisfy 0 <= pe < aclshmem_n_pes() and
 *                          pe != aclshmem_my_pe(), and the UDMA connection to pe must already be established
 *                          during SHMEM initialization.
 * @note Device-side interface. Call it from an AICore kernel after SHMEM initialization.
 * @note The void return cannot report a rejected target. In a debug build a self target aborts the kernel;
 *       release builds rely on the caller to satisfy the preconditions above.
 *
 * @{
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_put_value_nbi(__gm__ T* dst, T value, int pe);
/** @} */

/**
 * @name aclshmemx_udma_put_reduce_nbi
 * @brief Asynchronously write local data to a symmetric address on the specified PE while reducing it into the
 *        remote destination with UDMA.
 *
 * @warning When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same PE are not
 *          supported.
 *
 * @details The remote UDMA engine combines each source element with the existing destination element using
 *          @p REDUCE_OP. A normal return only means the WQE was submitted; it does not mean the reduction is
 *          visible on @p pe. Call @ref aclshmemx_udma_quiet before reading the destination or reusing @p src.
 *
 * @tparam T                  Element type of the reduction. Supported types are int8_t, int16_t, int32_t, uint32_t,
 *                            half, float and bfloat16_t.
 * @tparam REDUCE_OP          Element-wise reduction operation applied on the destination: ACLSHMEMX_REDUCE_ADD,
 *                            ACLSHMEMX_REDUCE_MAX or ACLSHMEMX_REDUCE_MIN. The public aclshmemx_reduce_op_t type is
 *                            shared with the other data-plane engines; unsupported operations are rejected at compile
 *                            time.
 * @tparam CONFIG             WQE control configuration. Requires CONFIG.cqe != 0.
 * @param dst               [in] Symmetric destination address on the target PE specified by pe.
 * @param src               [in] Local source address; it is read by the local UDMA engine and need not be in
 *                          symmetric memory.
 * @param elem_size         [in] Number of T elements to reduce. One request must not exceed 256 MB.
 * @param pe                [in] Valid remote PE that owns dst. Must satisfy 0 <= pe < aclshmem_n_pes() and
 *                          pe != aclshmem_my_pe(), and the UDMA connection to pe must already be established
 *                          during SHMEM initialization.
 * @note Device-side interface. Call it from an AICore kernel after SHMEM initialization.
 * @note The void return cannot report a rejected target. In a debug build a self target aborts the kernel;
 *       release builds rely on the caller to satisfy the preconditions above.
 *
 * @{
 */
template <
    typename T, aclshmemx_reduce_op_t REDUCE_OP,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_put_reduce_nbi(__gm__ T* dst, __gm__ T* src, uint32_t elem_size, int pe);
/** @} */

/**
 * @name aclshmemx_udma_get_reduce_nbi
 * @brief Asynchronously read remote data from a symmetric address on the specified PE while reducing it into the
 *        local destination with UDMA.
 *
 * @warning When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same PE are not
 *          supported.
 *
 * @details The local UDMA engine combines each remote source element with the existing local destination element
 *          using @p REDUCE_OP: dst[i] = dst[i] OP src[i]. @p dst must contain valid initial values before the call;
 *          otherwise the reduction result is undefined. A normal return only means the WQE was submitted; it does
 *          not mean the reduction is complete. Call @ref aclshmemx_udma_quiet before reading @p dst.
 *
 * @tparam T                  Element type of the reduction. Supported types are int8_t, int16_t, int32_t, uint32_t,
 *                            half, float and bfloat16_t.
 * @tparam REDUCE_OP          Element-wise reduction operation applied on the local destination: ACLSHMEMX_REDUCE_ADD,
 *                            ACLSHMEMX_REDUCE_MAX or ACLSHMEMX_REDUCE_MIN. The public aclshmemx_reduce_op_t type is
 *                            shared with the other data-plane engines; unsupported operations are rejected at compile
 *                            time.
 * @tparam CONFIG             WQE control configuration. Requires CONFIG.cqe != 0.
 * @param dst               [in] Local destination address on the calling PE, which is also the accumulation side of
 *                          the reduction.
 * @param src               [in] Symmetric source address on the target PE specified by pe.
 * @param elem_size         [in] Number of T elements to reduce. One request must not exceed 256 MB.
 * @param pe                [in] Valid remote PE that owns src. Must satisfy 0 <= pe < aclshmem_n_pes() and
 *                          pe != aclshmem_my_pe(), and the UDMA connection to pe must already be established
 *                          during SHMEM initialization.
 * @note Device-side interface. Call it from an AICore kernel after SHMEM initialization.
 * @note The void return cannot report a rejected target. In a debug build a self target aborts the kernel;
 *       release builds rely on the caller to satisfy the preconditions above.
 *
 * @{
 */
template <
    typename T, aclshmemx_reduce_op_t REDUCE_OP,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_get_reduce_nbi(__gm__ T* dst, __gm__ T* src, uint32_t elem_size, int pe);
/** @} */

/**
 * @anchor udma_sge_contract
 * @par Multi-SGE operation contract
 * - SGE descriptors must reside in Global Memory and remain valid and unchanged until the call returns;
 *   descriptors and the PIPE_MTE3 scratch may be reused after return.
 * - Each len is a positive byte count; reserved must be 0; the total length must not exceed 256 MB.
 * - PIPE_MTE3 requires a 32-byte-aligned UB scratch of at least 256 bytes; PIPE_S ignores it.
 * - pe must be a connected remote PE different from the calling PE. Serialize UDMA operations and quiet calls as
 *   required by @ref aclshmemx_udma_quiet, including shared-connection peers.
 * - Callers satisfy these preconditions; release builds do not validate them; diagnostics require device debug
 *   checks.
 */

/**
 * @brief Multi-SGE overload of @ref aclshmemx_udma_put_nbi.
 * @details Gathers the local segments in @p src_sges order into one contiguous remote region. See
 * @ref udma_sge_contract. Call @ref aclshmemx_udma_quiet before reusing the source buffers.
 *
 * @tparam T                  Element type used to type @p dst.
 * @tparam WQE_PIPE           PIPE_MTE3 uses @p wqe_buf; PIPE_S ignores it.
 * @param dst               [in] Symmetric destination address on PE @p pe; the remote range must cover the total
 *                          SGE length.
 * @param src_sges          [in] Local SGE array in Global Memory; addr is a 64-bit GM address and array order is
 *                          data order.
 * @param wqe_buf           [in] UB scratch for PIPE_MTE3; see @ref udma_sge_contract; ignored by PIPE_S.
 * @param sge_count         [in] Number of entries in @p src_sges; 1..13.
 * @param pe                [in] Connected non-self PE that owns @p dst; see @ref udma_sge_contract.
 * @param sync_id           [in] Event ID for PIPE_MTE3; ignored by PIPE_S.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_put_nbi(
    __gm__ T* dst, __gm__ const aclshmemx_sge_t* src_sges, __ubuf__ uint8_t* wqe_buf, uint32_t sge_count, int pe,
    uint32_t sync_id = 0);

/**
 * @brief Multi-SGE overload of @ref aclshmemx_udma_get_nbi.
 * @details Scatters one contiguous remote region into the local segments in @p dst_sges order. See
 * @ref udma_sge_contract. Call @ref aclshmemx_udma_quiet before reading the destination ranges.
 *
 * @tparam T                  Element type used to type @p src.
 * @tparam WQE_PIPE           PIPE_MTE3 uses @p wqe_buf; PIPE_S ignores it.
 * @param dst_sges          [in] Local destination SGE array in Global Memory; addr is a 64-bit GM address and
 *                          array order is data order.
 * @param src               [in] Symmetric source address on PE @p pe; the remote range must cover the total SGE
 *                          length.
 * @param wqe_buf           [in] UB scratch for PIPE_MTE3; see @ref udma_sge_contract; ignored by PIPE_S.
 * @param sge_count         [in] Number of entries in @p dst_sges; 1..6.
 * @param pe                [in] Connected non-self PE that owns @p src; see @ref udma_sge_contract.
 * @param sync_id           [in] Event ID for PIPE_MTE3; ignored by PIPE_S.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_get_nbi(
    __gm__ const aclshmemx_sge_t* dst_sges, __gm__ T* src, __ubuf__ uint8_t* wqe_buf, uint32_t sge_count, int pe,
    uint32_t sync_id = 0);

/**
 * @brief Direct-mode asynchronous UDMA Get on an explicitly selected QP.
 * @note qp_idx must name a QP established for pe and be smaller than the initialized UDMA QP count.
 *       See @ref udma_qp_selection_contract. The caller must honor the sparse selection in release builds.
 * @note A single request transfers at most 256 MB. A normal return only means the WQE was submitted; call
 *       aclshmemx_udma_qp_quiet(pe, qp_idx) before reading @p dst.
 *
 * @tparam T                Element type of the transfer.
 * @tparam WQE_PIPE         Pipe used to publish the operation. PIPE_MTE3 stages one operation in @p buf;
 *                          PIPE_S writes directly and ignores @p buf and @p sync_id.
 * @param dst               [in] Local destination address.
 * @param src               [in] Symmetric source address on the target PE specified by pe.
 * @param buf               [in] Local UB scratch used when WQE_PIPE == PIPE_MTE3; it must provide at least
 *                          ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE bytes. Ignored when WQE_PIPE == PIPE_S.
 * @param elem_size         [in] Number of elements transferred by this Get operation.
 * @param pe                [in] Target PE that owns src.
 * @param qp_idx            [in] QP index selected for this operation. Must be in range and established for the target
 * PE.
 * @param sync_id           [in] Hardware event ID used by the PIPE_MTE3 path. Ignored when WQE_PIPE == PIPE_S.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_get_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, uint32_t qp_idx, uint32_t sync_id = 0);

/**
 * @brief Adds a direct-mode UDMA Get operation on an explicitly selected QP to a batch.
 * @details See @ref udma_submit_action_contract. Finish the batch with an aclshmemx_submit_t action and call
 *          aclshmemx_udma_qp_quiet(pe, qp_idx) before reading @p dst.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_get_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, uint32_t qp_idx, uint32_t sync_id,
    aclshmemx_defer_t action);

/**
 * @brief Adds a direct-mode UDMA Get operation on an explicitly selected QP and submits the active batch.
 * @details See @ref udma_submit_action_contract. After submit, call aclshmemx_udma_qp_quiet(pe, qp_idx) before
 *          reading @p dst.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_get_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, uint32_t qp_idx, uint32_t sync_id,
    aclshmemx_submit_t action);

/**
 * @brief GlobalTensor/LocalTensor overload of @ref aclshmemx_udma_qp_get_nbi.
 * @note The QP range, 256 MB request limit, scratch capacity, and completion requirements are the same as the
 *       pointer overload. Call aclshmemx_udma_qp_quiet(pe, qp_idx) before reading @p dst.
 *
 * @tparam T                Element type of the transfer.
 * @tparam WQE_PIPE         Pipe used to publish the operation. PIPE_MTE3 stages one operation in @p buf;
 *                          PIPE_S writes directly and ignores @p buf and @p sync_id.
 * @param dst               [in] Local GlobalTensor for the destination data.
 * @param src               [in] Remote symmetric GlobalTensor for the source data on the target PE specified by pe.
 * @param buf               [in] Local UB LocalTensor used when WQE_PIPE == PIPE_MTE3; its backing buffer must provide
 *                          at least ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE bytes. Ignored when WQE_PIPE == PIPE_S.
 * @param elem_size         [in] Number of elements transferred by this Get operation.
 * @param pe                [in] Target PE that owns src.
 * @param qp_idx            [in] QP index selected for this operation. Must be in range and established for the target
 * PE.
 * @param sync_id           [in] Hardware event ID used by the PIPE_MTE3 path. Ignored when WQE_PIPE == PIPE_S.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_get_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, uint32_t qp_idx, uint32_t sync_id = 0);

template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_get_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, uint32_t qp_idx, uint32_t sync_id, aclshmemx_defer_t action);

template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_get_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, uint32_t qp_idx, uint32_t sync_id, aclshmemx_submit_t action);

/**
 * @brief Direct-mode asynchronous UDMA Put on an explicitly selected QP.
 * @note qp_idx must name a QP established for pe and be smaller than the initialized UDMA QP count.
 *       See @ref udma_qp_selection_contract. The caller must honor the sparse selection in release builds.
 * @note A single request transfers at most 256 MB. A normal return only means the WQE was submitted; call
 *       aclshmemx_udma_qp_quiet(pe, qp_idx) before reusing @p src or relying on remote visibility.
 *
 * @tparam T                Element type of the transfer.
 * @tparam WQE_PIPE         Pipe used to publish the operation. PIPE_MTE3 stages one operation in @p buf;
 *                          PIPE_S writes directly and ignores @p buf and @p sync_id.
 * @param dst               [in] Symmetric destination address on the target PE specified by pe.
 * @param src               [in] Local source address.
 * @param buf               [in] Local UB scratch used when WQE_PIPE == PIPE_MTE3; it must provide at least
 *                          ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE bytes. Ignored when WQE_PIPE == PIPE_S.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param pe                [in] Target PE that owns dst.
 * @param qp_idx            [in] QP index selected for this operation. Must be in range and established for the target
 * PE.
 * @param sync_id           [in] Hardware event ID used by the PIPE_MTE3 path. Ignored when WQE_PIPE == PIPE_S.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_put_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, uint32_t qp_idx, uint32_t sync_id = 0);

/**
 * @brief Adds a direct-mode UDMA Put operation on an explicitly selected QP to a batch.
 * @details See @ref udma_submit_action_contract. Finish the batch with an aclshmemx_submit_t action and call
 *          aclshmemx_udma_qp_quiet(pe, qp_idx) before reusing @p src or relying on remote visibility.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_put_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, uint32_t qp_idx, uint32_t sync_id,
    aclshmemx_defer_t action);

/**
 * @brief Adds a direct-mode UDMA Put operation on an explicitly selected QP and submits the active batch.
 * @details See @ref udma_submit_action_contract. After submit, call aclshmemx_udma_qp_quiet(pe, qp_idx) before
 *          reusing @p src or relying on remote visibility.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_put_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, uint32_t qp_idx, uint32_t sync_id,
    aclshmemx_submit_t action);

/**
 * @brief GlobalTensor/LocalTensor overload of @ref aclshmemx_udma_qp_put_nbi.
 * @note The QP range, 256 MB request limit, scratch capacity, and completion requirements are the same as the
 *       pointer overload. Call aclshmemx_udma_qp_quiet(pe, qp_idx) before reusing @p src or relying on remote
 *       visibility.
 *
 * @tparam T                Element type of the transfer.
 * @tparam WQE_PIPE         Pipe used to publish the operation. PIPE_MTE3 stages one operation in @p buf;
 *                          PIPE_S writes directly and ignores @p buf and @p sync_id.
 * @param dst               [in] Remote symmetric GlobalTensor for the destination data on the target PE specified by
 * pe.
 * @param src               [in] Local GlobalTensor for the source data.
 * @param buf               [in] Local UB LocalTensor used when WQE_PIPE == PIPE_MTE3; its backing buffer must provide
 *                          at least ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE bytes. Ignored when WQE_PIPE == PIPE_S.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param pe                [in] Target PE that owns dst.
 * @param qp_idx            [in] QP index selected for this operation. Must be in range and established for the target
 * PE.
 * @param sync_id           [in] Hardware event ID used by the PIPE_MTE3 path. Ignored when WQE_PIPE == PIPE_S.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_put_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, uint32_t qp_idx, uint32_t sync_id = 0);

template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_put_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, uint32_t qp_idx, uint32_t sync_id, aclshmemx_defer_t action);

template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_put_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, uint32_t qp_idx, uint32_t sync_id, aclshmemx_submit_t action);

/**
 * @brief Asynchronous relay-mode UDMA Put. Copy contiguous data from local PE to symmetric address on
 *        pe, while egressing on the local source EID that reaches relay_pe. The fabric forwards
 *        the packet via relay_pe to pe. Use this to spread traffic across multiple physical
 *        links between the same pair of nodes for higher aggregate bandwidth.
 *        Requires building with ACLSHMEM_RELAY_SUPPORT=ON.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 *        pe are not supported.
 *
 * @note  Preconditions on the PE arguments (all must hold, where myPe is the calling PE and
 *        rankCount is the total number of PEs):
 *          - 0 <= pe < rankCount and 0 <= relay_pe < rankCount
 *          - pe != relay_pe
 *          - pe != myPe and relay_pe != myPe (self is not a valid actual/relay target)
 *        If any precondition is violated the call submits nothing and returns immediately; in a
 *        debug build it aborts the kernel instead. Because the return type is void, the caller
 *        cannot detect a skipped submission at runtime -- validate the arguments before calling.
 * @note  Completion semantics: this is a non-blocking (_nbi) call. A normal return only means the
 *        WQE was published to the send queue; it does NOT mean the transfer finished or that the
 *        data is visible on pe. Call aclshmemx_udma_quiet(pe) (or a higher-level barrier) before
 *        reading the result or reusing @p src to guarantee completion and remote visibility.
 * @note  A single UDMA put request transfers at most 256 MB (256 * 1024 * 1024 bytes). @p elem_size
 *        is the number of T elements, so the transfer size is @p elem_size * sizeof(T) bytes. Split
 *        larger transfers into multiple put requests whose byte size does not exceed 256 MB.
 *
 * @tparam T                  Element type of the transfer.
 * @tparam WQE_PIPE           Pipe used to publish the WQE to the SQ ring. See @ref aclshmemx_udma_put_nbi
 *                            for semantics. PIPE_MTE3 (default) stages the WQE in the caller-provided
 *                            UB scratch (see @p buf) and DataCopyPads it to HBM in one shot; PIPE_S
 *                            scalar-writes the SQE/SGE block directly to HBM and ignores @p buf /
 *                            @p sync_id. Other pipe values are not supported.
 *
 * @param dst               [in] Pointer on Symmetric memory of the destination data (on pe).
 * @param src               [in] Pointer on local device of the source data.
 * @param buf               [in] Pointer on local UB. Used as WQE staging scratch when
 *                               WQE_PIPE == PIPE_MTE3 (must hold one full WQE block; 256 B is safe
 *                               for all current opcodes); ignored when WQE_PIPE == PIPE_S.
 * @param elem_size         [in] Number of elements in the destination and source arrays.
 * @param pe                [in] PE number of the actual destination. Must satisfy the preconditions above.
 * @param relay_pe          [in] PE whose port path is used to forward the packet. Must satisfy the
 *                               preconditions above.
 * @param sync_id           [in] Hardware event ID used by the MTE3->S sync after DataCopyPad in the
 *                               PIPE_MTE3 path. Ignored when WQE_PIPE == PIPE_S. Defaults to 0 for
 *                               backward compatibility with existing callers.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_relay_put_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, int relay_pe, uint32_t sync_id = 0);

/**
 * @brief Adds the current nonblocking relay UDMA Put operation to a batch and keeps the batch pending.
 *
 * @details See @ref udma_submit_action_contract. Same PE-argument preconditions as the immediate relay Put
 *          overload. Finish the batch with an aclshmemx_submit_t action; src must remain valid and unchanged until
 *          quiet returns.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Symmetric destination address on pe.
 * @param src               [in] Local source address.
 * @param buf               [in] Local UB workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param pe                [in] Actual destination PE.
 * @param relay_pe          [in] PE whose port path is used to forward the packet.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_defer_t action referencing the batch's initialized
 *                          aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>
ACLSHMEM_DEVICE void aclshmemx_udma_relay_put_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, int relay_pe, uint32_t sync_id,
    aclshmemx_defer_t action);

/**
 * @brief Adds the current nonblocking relay UDMA Put operation and submits all operations in the batch.
 *
 * @details See @ref udma_submit_action_contract. Same PE-argument preconditions as the immediate relay Put
 *          overload. After submit, call aclshmemx_udma_quiet(pe); src must remain valid and unchanged until it
 *          returns.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Symmetric destination address on pe.
 * @param src               [in] Local source address.
 * @param buf               [in] Local UB workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param pe                [in] Actual destination PE.
 * @param relay_pe          [in] PE whose port path is used to forward the packet.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_submit_t action referencing the same aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_relay_put_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, int relay_pe, uint32_t sync_id,
    aclshmemx_submit_t action);

/**
 * @brief GlobalTensor/LocalTensor overload of @ref aclshmemx_udma_relay_put_nbi.
 *
 * @note  Same PE-argument preconditions and non-blocking completion semantics as the bare-pointer
 *        overload: invalid (pe, relay_pe) combinations submit nothing (abort in debug) and cannot be
 *        detected via the void return; a normal return only means the WQE was published, so call
 *        aclshmemx_udma_quiet(pe) before consuming the result or reusing @p src.
 * @note  A single UDMA put request transfers at most 256 MB (256 * 1024 * 1024 bytes); split larger
 *        transfers into multiple put requests whose byte size (@p elem_size * sizeof(T)) does not
 *        exceed 256 MB.
 *
 * @tparam T                  Element type of the transfer.
 * @tparam WQE_PIPE           Pipe used to publish the WQE. See the bare-pointer overload for semantics.
 *
 * @param dst               [in] GlobalTensor on Symmetric memory of the destination data (on pe).
 * @param src               [in] GlobalTensor on local device of the source data.
 * @param buf               [in] LocalTensor on local UB. WQE staging scratch when
 *                               WQE_PIPE == PIPE_MTE3; ignored when WQE_PIPE == PIPE_S.
 * @param elem_size         [in] Number of elements in the destination and source arrays.
 * @param pe                [in] PE number of the actual destination. Must satisfy the preconditions above.
 * @param relay_pe          [in] PE whose port path is used to forward the packet. Must satisfy the
 *                               preconditions above.
 * @param sync_id           [in] Hardware event ID used by the MTE3->S sync in the PIPE_MTE3 path.
 *                               Ignored when WQE_PIPE == PIPE_S. Defaults to 0.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_relay_put_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, int relay_pe, uint32_t sync_id = 0);

/**
 * @brief Adds the current nonblocking relay UDMA Put operation to a batch and keeps the batch pending.
 *
 * @details See @ref udma_submit_action_contract. Same PE-argument preconditions as the immediate relay Put
 *          overload. Finish the batch with an aclshmemx_submit_t action; src must remain valid and unchanged until
 *          quiet returns.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Remote symmetric GlobalTensor for the destination data on pe.
 * @param src               [in] Local GlobalTensor for the source data.
 * @param buf               [in] Local UB LocalTensor workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param pe                [in] Actual destination PE.
 * @param relay_pe          [in] PE whose port path is used to forward the packet.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_defer_t action referencing the batch's initialized
 *                          aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>
ACLSHMEM_DEVICE void aclshmemx_udma_relay_put_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, int relay_pe, uint32_t sync_id, aclshmemx_defer_t action);

/**
 * @brief Adds the current nonblocking relay UDMA Put operation and submits all operations in the batch.
 *
 * @details See @ref udma_submit_action_contract. Same PE-argument preconditions as the immediate relay Put
 *          overload. After submit, call aclshmemx_udma_quiet(pe); src must remain valid and unchanged until it
 *          returns.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Remote symmetric GlobalTensor for the destination data on pe.
 * @param src               [in] Local GlobalTensor for the source data.
 * @param buf               [in] Local UB LocalTensor workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param pe                [in] Actual destination PE.
 * @param relay_pe          [in] PE whose port path is used to forward the packet.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_submit_t action referencing the same aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_relay_put_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, int relay_pe, uint32_t sync_id, aclshmemx_submit_t action);

/**
 * @brief Asynchronous relay-mode UDMA Get. Symmetric to @ref aclshmemx_udma_relay_put_nbi.
 *        Requires building with ACLSHMEM_RELAY_SUPPORT=ON.
 *
 * @note  Preconditions on the PE arguments (all must hold, where myPe is the calling PE and
 *        rankCount is the total number of PEs):
 *          - 0 <= pe < rankCount and 0 <= relay_pe < rankCount
 *          - pe != relay_pe
 *          - pe != myPe and relay_pe != myPe (self is not a valid actual/relay target)
 *        If any precondition is violated the call submits nothing and returns immediately; in a
 *        debug build it aborts the kernel instead. Because the return type is void, the caller
 *        cannot detect a skipped submission at runtime -- validate the arguments before calling.
 * @note  Completion semantics: this is a non-blocking (_nbi) call. A normal return only means the
 *        WQE was published to the send queue; it does NOT mean the transfer finished or that @p dst
 *        holds the fetched data. Call aclshmemx_udma_quiet(pe) (or a higher-level barrier) before
 *        reading @p dst to guarantee completion.
 * @note  A single UDMA get request transfers at most 256 MB (256 * 1024 * 1024 bytes). @p elem_size
 *        is the number of T elements, so the transfer size is @p elem_size * sizeof(T) bytes. Split
 *        larger transfers into multiple get requests whose byte size does not exceed 256 MB.
 *
 * @tparam T                  Element type of the transfer.
 * @tparam WQE_PIPE           Pipe used to publish the WQE. See @ref aclshmemx_udma_relay_put_nbi.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param src               [in] Pointer on Symmetric memory of the source data (on pe).
 * @param buf               [in] Pointer on local UB. WQE staging scratch when
 *                               WQE_PIPE == PIPE_MTE3; ignored when WQE_PIPE == PIPE_S.
 * @param elem_size         [in] Number of elements in the destination and source arrays.
 * @param pe                [in] PE number of the actual source. Must satisfy the preconditions above.
 * @param relay_pe          [in] PE whose port path is used to forward the packet. Must satisfy the
 *                               preconditions above.
 * @param sync_id           [in] Hardware event ID used by the MTE3->S sync in the PIPE_MTE3 path.
 *                               Ignored when WQE_PIPE == PIPE_S. Defaults to 0.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_relay_get_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, int relay_pe, uint32_t sync_id = 0);

/**
 * @brief Adds the current nonblocking relay UDMA Get operation to a batch and keeps the batch pending.
 *
 * @details See @ref udma_submit_action_contract. Same PE-argument preconditions as the immediate relay Get
 *          overload. Finish the batch with an aclshmemx_submit_t action.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Local destination address.
 * @param src               [in] Symmetric source address on pe.
 * @param buf               [in] Local UB workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Get operation.
 * @param pe                [in] Actual source PE.
 * @param relay_pe          [in] PE whose port path is used to forward the packet.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_defer_t action referencing the batch's initialized
 *                          aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>
ACLSHMEM_DEVICE void aclshmemx_udma_relay_get_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, int relay_pe, uint32_t sync_id,
    aclshmemx_defer_t action);

/**
 * @brief Adds the current nonblocking relay UDMA Get operation and submits all operations in the batch.
 *
 * @details See @ref udma_submit_action_contract. Same PE-argument preconditions as the immediate relay Get
 *          overload. After submit, call aclshmemx_udma_quiet(pe) before reading or reusing dst.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Local destination address.
 * @param src               [in] Symmetric source address on pe.
 * @param buf               [in] Local UB workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Get operation.
 * @param pe                [in] Actual source PE.
 * @param relay_pe          [in] PE whose port path is used to forward the packet.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_submit_t action referencing the same aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_relay_get_nbi(
    __gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe, int relay_pe, uint32_t sync_id,
    aclshmemx_submit_t action);

/**
 * @brief GlobalTensor/LocalTensor overload of @ref aclshmemx_udma_relay_get_nbi.
 *
 * @note  Same PE-argument preconditions and non-blocking completion semantics as the bare-pointer
 *        overload: invalid (pe, relay_pe) combinations submit nothing (abort in debug) and cannot be
 *        detected via the void return; a normal return only means the WQE was published, so call
 *        aclshmemx_udma_quiet(pe) before reading @p dst.
 * @note  A single UDMA get request transfers at most 256 MB (256 * 1024 * 1024 bytes); split larger
 *        transfers into multiple get requests whose byte size (@p elem_size * sizeof(T)) does not
 *        exceed 256 MB.
 *
 * @tparam T                  Element type of the transfer.
 * @tparam WQE_PIPE           Pipe used to publish the WQE. See the bare-pointer overload for semantics.
 *
 * @param dst               [in] GlobalTensor on local device of the destination data.
 * @param src               [in] GlobalTensor on Symmetric memory of the source data (on pe).
 * @param buf               [in] LocalTensor on local UB. WQE staging scratch when
 *                               WQE_PIPE == PIPE_MTE3; ignored when WQE_PIPE == PIPE_S.
 * @param elem_size         [in] Number of elements in the destination and source arrays.
 * @param pe                [in] PE number of the actual source. Must satisfy the preconditions above.
 * @param relay_pe          [in] PE whose port path is used to forward the packet. Must satisfy the
 *                               preconditions above.
 * @param sync_id           [in] Hardware event ID used by the MTE3->S sync in the PIPE_MTE3 path.
 *                               Ignored when WQE_PIPE == PIPE_S. Defaults to 0.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_relay_get_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, int relay_pe, uint32_t sync_id = 0);

/**
 * @brief Adds the current nonblocking relay UDMA Get operation to a batch and keeps the batch pending.
 *
 * @details See @ref udma_submit_action_contract. Same PE-argument preconditions as the immediate relay Get
 *          overload. Finish the batch with an aclshmemx_submit_t action.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Local GlobalTensor for the destination data.
 * @param src               [in] Remote symmetric GlobalTensor for the source data on pe.
 * @param buf               [in] Local UB LocalTensor workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Get operation.
 * @param pe                [in] Actual source PE.
 * @param relay_pe          [in] PE whose port path is used to forward the packet.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_defer_t action referencing the batch's initialized
 *                          aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>
ACLSHMEM_DEVICE void aclshmemx_udma_relay_get_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, int relay_pe, uint32_t sync_id, aclshmemx_defer_t action);

/**
 * @brief Adds the current nonblocking relay UDMA Get operation and submits all operations in the batch.
 *
 * @details See @ref udma_submit_action_contract. Same PE-argument preconditions as the immediate relay Get
 *          overload. After submit, call aclshmemx_udma_quiet(pe) before reading or reusing dst.
 *
 * @tparam WQE_PIPE           Must be PIPE_MTE3 for this action overload.
 * @param dst               [in] Local GlobalTensor for the destination data.
 * @param src               [in] Remote symmetric GlobalTensor for the source data on pe.
 * @param buf               [in] Local UB LocalTensor workspace shared by all calls in this batch.
 * @param elem_size         [in] Number of elements transferred by this Get operation.
 * @param pe                [in] Actual source PE.
 * @param relay_pe          [in] PE whose port path is used to forward the packet.
 * @param sync_id           [in] Hardware event ID used for MTE3 pipeline synchronization.
 * @param action            [in] aclshmemx_submit_t action referencing the same aclshmemx_submit_state_t.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_relay_get_nbi(
    const AscendC::GlobalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, const AscendC::LocalTensor<T>& buf,
    uint32_t elem_size, int pe, int relay_pe, uint32_t sync_id, aclshmemx_submit_t action);

/**
 * @brief Asynchronous interface. Copy a contiguous data from local to symmetric address on the specified PE and
 *        updating a remote signal flag on completion using UDMA.
 *        Template function for different data types.
 *        No-buf overload: not templated on WQE_PIPE and takes no UB scratch. Submits the WQE
 *        through the direct (non-staged) path, behaviorally equivalent to the buf-taking
 *        overload with WQE_PIPE = PIPE_S. Provided to match the original signature for
 *        backward compatibility with existing callers; new callers should use the buf-taking
 *        overload (which defaults to WQE_PIPE = PIPE_MTE3).
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 *        PE are not supported.
 *
 * @tparam T                  Element type of the transfer.
 *
 * @note A single UDMA put request transfers at most 256 MB
 *       (256 * 1024 * 1024 bytes). @p elem_size is the number of T
 *       elements, so the transfer size is @p elem_size * sizeof(T) bytes.
 *       Split larger transfers into multiple put requests whose byte size
 *       does not exceed 256 MB. After submitting one or more asynchronous
 *       requests, call the matching completion/synchronization interface,
 *       such as @ref aclshmemx_udma_quiet or the corresponding signal wait
 *       protocol, before reading the destination data or reusing buffers
 *       whose contents must remain stable.
 *
 * @param dst                 [in] Pointer on Symmetric memory of the destination data.
 * @param src                 [in] Pointer on local device of the source data.
 * @param elem_size           [in] Number of elements in the dest and source arrays.
 * @param sig_addr            [in] Symmetric address of the signal word to be updated.
 * @param signal              [in] The value used to update sig_addr.
 * @param pe                  [in] PE number of the remote PE.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_put_signal_nbi(
    __gm__ T* dst, __gm__ T* src, uint32_t elem_size, __gm__ uint64_t* sig_addr, uint64_t signal, int pe);

/**
 * @brief Buf-taking overload of @ref aclshmemx_udma_put_signal_nbi. PIPE_MTE3 (default)
 *        stages the WRITE_WITH_NOTIFY WQE in the caller-provided UB scratch and
 *        DataCopyPads it to the SQ ring. PIPE_S falls through to the no-buf path and
 *        ignores @p buf and @p sync_id; provided so a single call site can be
 *        templated on WQE_PIPE.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 *        PE are not supported.
 *
 * @tparam T                  Element type of the transfer.
 * @tparam WQE_PIPE           PIPE_MTE3 (default) or PIPE_S; other pipes are not supported.
 *
 * @note A single UDMA put request transfers at most 256 MB
 *       (256 * 1024 * 1024 bytes). @p elem_size is the number of T
 *       elements, so the transfer size is @p elem_size * sizeof(T) bytes.
 *       Split larger transfers into multiple put requests whose byte size
 *       does not exceed 256 MB. After submitting one or more asynchronous
 *       requests, call the matching completion/synchronization interface,
 *       such as @ref aclshmemx_udma_quiet or the corresponding signal wait
 *       protocol, before reading the destination data or reusing buffers
 *       whose contents must remain stable.
 *
 * @param dst                 [in] Pointer on Symmetric memory of the destination data.
 * @param src                 [in] Pointer on local device of the source data.
 * @param elem_size           [in] Number of elements in the dest and source arrays.
 * @param sig_addr            [in] Symmetric address of the signal word to be updated.
 * @param signal              [in] The value used to update sig_addr.
 * @param pe                  [in] PE number of the remote PE.
 * @param buf                 [in] Pointer on local UB used as WQE staging scratch
 *                                 (must hold one full WRITE_WITH_NOTIFY WQE block;
 *                                 128 B is safe). Ignored when WQE_PIPE == PIPE_S.
 * @param sync_id             [in] Hardware event ID used by the MTE3->S sync after
 *                                 DataCopyPad in the PIPE_MTE3 path. Ignored when
 *                                 WQE_PIPE == PIPE_S. Defaults to 0.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_put_signal_nbi(
    __gm__ T* dst, __gm__ T* src, uint32_t elem_size, __gm__ uint64_t* sig_addr, uint64_t signal, int pe,
    __ubuf__ uint8_t* buf, uint32_t sync_id = 0);

/**
 * @brief Multi-SGE overload of @ref aclshmemx_udma_put_signal_nbi.
 * @details Gathers the local segments in @p src_sges order into one contiguous remote region before writing
 * @p sig_addr; @p sig_addr must not overlap the destination data. See @ref udma_sge_contract. The initiator calls
 * @ref aclshmemx_udma_quiet before reusing source buffers; the receiver uses signal-wait before consuming the data.
 *
 * @tparam T                  Element type used to type @p dst.
 * @tparam WQE_PIPE           PIPE_MTE3 uses @p buf; PIPE_S ignores it.
 * @param dst               [in] Symmetric destination address on PE @p pe; the remote range must cover the total
 *                          SGE length.
 * @param src_sges          [in] Local SGE array in Global Memory; addr is a 64-bit GM address and array order is
 *                          data order.
 * @param sge_count         [in] Number of entries in @p src_sges; 1..11.
 * @param sig_addr          [in] Symmetric signal word address on PE @p pe; must not overlap @p dst data.
 * @param signal            [in] Value written to @p sig_addr.
 * @param pe                [in] Connected non-self PE that owns @p dst; see @ref udma_sge_contract.
 * @param buf               [in] UB scratch for PIPE_MTE3; see @ref udma_sge_contract; ignored by PIPE_S.
 * @param sync_id           [in] Event ID for PIPE_MTE3; ignored by PIPE_S.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_put_signal_nbi(
    __gm__ T* dst, __gm__ const aclshmemx_sge_t* src_sges, uint32_t sge_count, __gm__ uint64_t* sig_addr,
    uint64_t signal, int pe, __ubuf__ uint8_t* buf, uint32_t sync_id = 0);

/**
 * @brief Direct-mode asynchronous UDMA Put with remote signal update on an explicitly selected QP.
 * @note The data write and signal update are encoded in one WRITE_WITH_NOTIFY WQE on @p qp_idx.
 *       Use an in-range QP established for the target PE. See @ref udma_qp_selection_contract.
 * @note A single request transfers at most 256 MB. A normal return only means the WQE was submitted; call
 *       aclshmemx_udma_qp_quiet(pe, qp_idx) or use the corresponding signal-wait protocol before reusing @p src.
 *
 * @tparam T                Element type of the transfer.
 * @param dst               [in] Symmetric destination address on the target PE specified by pe.
 * @param src               [in] Local source address.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param sig_addr          [in] Symmetric address of the signal word to update on the target PE.
 * @param signal            [in] Value written to sig_addr after the data transfer.
 * @param pe                [in] Target PE that owns dst and sig_addr.
 * @param qp_idx            [in] QP index selected for this operation. Must be in range and established for the target
 * PE.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_put_signal_nbi(
    __gm__ T* dst, __gm__ T* src, uint32_t elem_size, __gm__ uint64_t* sig_addr, uint64_t signal, int pe,
    uint32_t qp_idx);

/**
 * @brief Buf-taking overload of @ref aclshmemx_udma_qp_put_signal_nbi.
 * @note PIPE_MTE3 stages the selected-QP WRITE_WITH_NOTIFY WQE in @p buf. PIPE_S ignores @p buf and @p sync_id and
 *       uses the direct scalar-store path. Only direct-mode UDMA is supported.
 * @note A single request transfers at most 256 MB. A normal return only means the WQE was submitted; call
 *       aclshmemx_udma_qp_quiet(pe, qp_idx) or use the corresponding signal-wait protocol before reusing @p src.
 *
 * @tparam T                Element type of the transfer.
 * @tparam WQE_PIPE         Pipe used to publish the operation. Must be PIPE_MTE3 or PIPE_S.
 * @param dst               [in] Symmetric destination address on the target PE specified by pe.
 * @param src               [in] Local source address.
 * @param elem_size         [in] Number of elements transferred by this Put operation.
 * @param sig_addr          [in] Symmetric address of the signal word to update on the target PE.
 * @param signal            [in] Value written to sig_addr after the data transfer.
 * @param pe                [in] Target PE that owns dst and sig_addr.
 * @param qp_idx            [in] QP index selected for this operation. Must be in range and established for the target
 * PE.
 * @param buf               [in] Local UB scratch used when WQE_PIPE == PIPE_MTE3; it must provide at least
 *                          ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE bytes. Ignored when WQE_PIPE == PIPE_S.
 * @param sync_id           [in] Hardware event ID used by the PIPE_MTE3 path. Ignored when WQE_PIPE == PIPE_S.
 */
template <
    typename T, pipe_t WQE_PIPE = PIPE_MTE3,
    const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_qp_put_signal_nbi(
    __gm__ T* dst, __gm__ T* src, uint32_t elem_size, __gm__ uint64_t* sig_addr, uint64_t signal, int pe,
    uint32_t qp_idx, __ubuf__ uint8_t* buf, uint32_t sync_id = 0);

/**
 * @brief UDMA Quiet function. This synchronous function ensures all previous UDMA WQEs are completed
 * (data has arrived at the destination PE).
 *
 * @note  Shared jetty (runtime configuration, OFF by default): enable it on every PE via
 *        aclshmemx_init_attr_t::runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_ENABLED before
 *        initialization. On the direct-connect UDMA path, the peers resolved to the same
 *        (local eid_index, qp slot) share one underlying jetty, that is one SQ/CQ ring and one
 *        mutable queue state; with a single QP (or sharing disabled) this reduces to the same local
 *        eid_index. Peers outside the group land on different jetties and share nothing.
 * @note  This function drains only the QP 0 sharing group that @p pe belongs to: it waits for every
 *        submitted operation of that group, so quiet(any pe of the group) is equivalent to
 *        quiet(the whole group) and the wait range is wider than in the non-shared build. QP 1..N-1
 *        must be drained separately via aclshmemx_udma_qp_quiet(pe, qp_idx). Waiting longer is
 *        always safe, but do not enable shared jetty when exact per-PE completion semantics are
 *        required; use a per-PE signal/notify wait protocol instead.
 * @note  Serialization constraint: all operations that mutate the queue state of one sharing group
 *        -- every UDMA submission (put/get/atomic), quiet, and the in-path capacity polling -- must
 *        be issued serially by the caller. Different jetties may be driven in parallel. The data
 *        path adds no concurrency protection to the queue index advance, so intra-group
 *        concurrency safety is the caller's responsibility.
 *
 * @param pe                [in] PE number of the remote PE.
 */
ACLSHMEM_DEVICE void aclshmemx_udma_quiet(int pe);

/**
 * @brief Wait for all UDMA requests submitted to one direct-mode QP of a remote PE.
 * @note Use the same in-range, established QP as the submitted requests. See @ref udma_qp_selection_contract.
 *
 * @param pe                [in] PE number of the remote PE.
 * @param qp_idx            [in] QP index whose submitted requests are to be completed.
 */
ACLSHMEM_DEVICE void aclshmemx_udma_qp_quiet(int pe, uint32_t qp_idx);

/**
 * @brief Asynchronous interface. Add value to dst (remote symmetric address) on the specified PE pe,
 * and atomically update the dst without returning the value. Supported types: int32, uint32, int64, uint64, float.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param value             [in] Operand of atomic add
 * @param pe                [in] PE number of the remote PE.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_atomic_add(__gm__ T* dst, T value, int32_t pe);

/**
 * @brief Synchronous interface. Add value to dst (remote symmetric address) on the specified PE pe,
 * and return the previous content of dst. Supported types: int32, uint32, int64, uint64.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param value             [in] Operand of atomic add
 * @param pe                [in] PE number of the remote PE.
 * @return                  Return the previous content of dst.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE T aclshmemx_udma_atomic_fetch_add(__gm__ T* dst, T value, int32_t pe);

/**
 * @brief Synchronous interface. Conditionally update dst (remote symmetric address) on the specified PE pe
 * and return the previous content of dst. If cond and the remote dst value are equal,
 * then value is swapped into the remote dst; otherwise, the remote dst is unchanged. In either case, the old
 * value of the remote dest is returned. Supported types: int32, uint32, int64, uint64.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param cond              [in] condition for swap
 * @param value             [in] Operand of atomic add
 * @param pe                [in] PE number of the remote PE.
 * @return                  Return the previous content of dst.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE T aclshmemx_udma_atomic_compare_swap(__gm__ T* dst, T cond, T value, int32_t pe);

/**
 * @brief Synchronous interface. Fetch the contents of dst (remote symmetric address) on the specified PE pe
 * and return the contents. Supported types: int32, uint32, int64, uint64.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param pe                [in] PE number of the remote PE.
 * @return                  Return the contents of dst.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE T aclshmemx_udma_atomic_fetch(__gm__ T* dst, int32_t pe);

/**
 * @brief Synchronous interface. Set value to dst (remote symmetric address) on the specified PE pe
 * without returning a value. Supported types: int32, uint32, int64, uint64.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param value             [in] Value to be atomically written to the remote PE.
 * @param pe                [in] PE number of the remote PE.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_atomic_set(__gm__ T* dst, T value, int32_t pe);

/**
 * @brief Synchronous interface. Swap value to dst (remote symmetric address) on the specified PE pe
 * and return the previous contents of dst. Supported types: int32, uint32, int64, uint64.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param value             [in] Value to be atomically written to the remote PE.
 * @param pe                [in] PE number of the remote PE.
 * @return                  Return the previous contents of dst.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE T aclshmemx_udma_atomic_swap(__gm__ T* dst, T value, int32_t pe);

/**
 * @brief Synchronous interface. Increment dst (remote symmetric address) on the specified PE pe by one
 * and return the previous contents of dst. Supported types: int32, uint32, int64, uint64.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param pe                [in] PE number of the remote PE.
 * @return                  Return the previous contents of dst.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE T aclshmemx_udma_atomic_fetch_inc(__gm__ T* dst, int32_t pe);

/**
 * @brief Synchronous interface. Increment dst (remote symmetric address) on the specified PE pe by one
 * without returning a value. Supported types: int32, uint32, int64, uint64, float.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param pe                [in] PE number of the remote PE.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_atomic_inc(__gm__ T* dst, int32_t pe);

/**
 * @brief Synchronous interface. Perform a bitwise AND operation on dst (remote symmetric address) on the
 * specified PE pe with the operand value, and return the previous contents of dst. Supported types:
 * int32, uint32, int64, uint64.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param value             [in] Operand of bitwise AND operation.
 * @param pe                [in] PE number of the remote PE.
 * @return                  Return the previous contents of dst.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE T aclshmemx_udma_atomic_fetch_and(__gm__ T* dst, T value, int32_t pe);

/**
 * @brief Synchronous interface. Perform a bitwise AND operation on dst (remote symmetric address) on the
 * specified PE pe with the operand value, without returning a value. Supported types:
 * int32, uint32, int64, uint64.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param value             [in] Operand of bitwise AND operation.
 * @param pe                [in] PE number of the remote PE.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_atomic_and(__gm__ T* dst, T value, int32_t pe);

/**
 * @brief Synchronous interface. Perform a bitwise OR operation on dst (remote symmetric address) on the
 * specified PE pe with the operand value, and return the previous contents of dst. Supported types:
 * int32, uint32, int64, uint64.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param value             [in] Operand of bitwise OR operation.
 * @param pe                [in] PE number of the remote PE.
 * @return                  Return the previous contents of dst.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE T aclshmemx_udma_atomic_fetch_or(__gm__ T* dst, T value, int32_t pe);

/**
 * @brief Synchronous interface. Perform a bitwise OR operation on dst (remote symmetric address) on the
 * specified PE pe with the operand value, without returning a value. Supported types:
 * int32, uint32, int64, uint64.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param value             [in] Operand of bitwise OR operation.
 * @param pe                [in] PE number of the remote PE.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_atomic_or(__gm__ T* dst, T value, int32_t pe);

/**
 * @brief Synchronous interface. Perform a bitwise XOR operation on dst (remote symmetric address) on the
 * specified PE pe with the operand value, and return the previous contents of dst. Supported types:
 * int32, uint32, int64, uint64.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param value             [in] Operand of bitwise XOR operation.
 * @param pe                [in] PE number of the remote PE.
 * @return                  Return the previous contents of dst.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE T aclshmemx_udma_atomic_fetch_xor(__gm__ T* dst, T value, int32_t pe);

/**
 * @brief Synchronous interface. Perform a bitwise XOR operation on dst (remote symmetric address) on the
 * specified PE pe with the operand value, without returning a value. Supported types:
 * int32, uint32, int64, uint64.
 *        WARNING: When using UDMA as the underlying transport, concurrent RMA/AMO operations to the same
 * PE are not supported.
 *
 * @param dst               [in] Pointer on local device of the destination data.
 * @param value             [in] Operand of bitwise XOR operation.
 * @param pe                [in] PE number of the remote PE.
 */
template <typename T, const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemx_udma_atomic_xor(__gm__ T* dst, T value, int32_t pe);

#include "gm2gm/engine/shmem_device_udma.hpp" // IWYU pragma: keep

#endif
