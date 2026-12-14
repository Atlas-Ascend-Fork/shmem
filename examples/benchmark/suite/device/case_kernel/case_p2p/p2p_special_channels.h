/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_P2P_SPECIAL_CHANNELS_H
#define SHMEMI_BENCHMARK_P2P_SPECIAL_CHANNELS_H

#include <type_traits>
#include "p2p_channel.h"
#include "p2p_shape.h"

template <bool IS_PUT>
struct p2p_ub_channel_t {
    static constexpr auto backend = aclshmem_benchmark_backend_t::MTE;
    using options_t = aclshmem_benchmark_rma_options<backend>;
    static constexpr bool uses_qp_plan = false;
    static constexpr bool has_signal = false;
    static constexpr bool has_ub_endpoint = true;
    static constexpr bool correctness_uses_slots = false;
    static constexpr bool measurement_uses_slots = false;

    template <typename T, class Shape>
    __aicore__ static inline uint32_t staging_elements(const p2p_batch_t<T>& batch)
    {
        if constexpr (std::is_same_v<Shape, p2p_strided_shape_t>) {
            const auto& layout = batch.layout;
            return (layout.repeat - 1) * (IS_PUT ? layout.src_ld : layout.dst_ld) + layout.length;
        }
        return batch.element_count;
    }

    template <typename T>
    __aicore__ static inline void seed(const p2p_batch_t<T>& batch, uint32_t elements, uint32_t pe)
    {
        aclshmem_benchmark_get_to_ub<T, backend>(batch.ub, IS_PUT ? batch.src : batch.dst, elements, pe, batch.sync_id);
        aclshmem_benchmark_quiet<T, backend>(batch.ub, batch.ub_capacity_bytes, pe, 0, batch.sync_id);
    }

    template <typename T>
    __aicore__ static inline void store(const p2p_batch_t<T>& batch, uint32_t elements, uint32_t pe)
    {
        if constexpr (!IS_PUT) {
            aclshmem_benchmark_put_from_ub<T, backend>(batch.dst, batch.ub, elements, pe, batch.sync_id);
            aclshmem_benchmark_quiet<T, backend>(batch.ub, batch.ub_capacity_bytes, pe, 0, batch.sync_id);
        }
    }

    template <typename T, class Shape>
    __aicore__ static inline void issue(const p2p_batch_t<T>& batch, const Shape& shape)
    {
        if constexpr (IS_PUT) {
            aclshmem_benchmark_put_from_ub<T, aclshmem_benchmark_backend_t::MTE>(
                batch.dst, batch.ub, shape, batch.peer, batch.sync_id);
        } else {
            aclshmem_benchmark_get_to_ub<T, aclshmem_benchmark_backend_t::MTE>(
                batch.ub, batch.src, shape, batch.peer, batch.sync_id);
        }
    }

    template <typename T>
    __aicore__ static inline void complete(const p2p_batch_t<T>&)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};

template <bool IS_PUT, class Options>
struct p2p_l2_channel_t {
    using options_t = Options;
    static constexpr auto backend = aclshmem_benchmark_backend_t::MTE;
    static constexpr bool uses_qp_plan = false;
    static constexpr bool has_signal = false;
    static constexpr bool has_ub_endpoint = false;
    static constexpr bool correctness_uses_slots = false;
    static constexpr bool measurement_uses_slots = false;

    __aicore__ static inline void issue(const p2p_batch_t<int8_t>& batch, uint32_t element_count)
    {
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(batch.sync_id);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(batch.sync_id);
        if constexpr (IS_PUT) {
            aclshmem_benchmark_put_l2<backend, Options>(
                batch.dst, batch.src, batch.ub, batch.ub_capacity_bytes, element_count, batch.peer, batch.sync_id,
                batch.is_l2_enabled);
        } else {
            aclshmem_benchmark_get_l2<backend, Options>(
                batch.dst, batch.src, batch.ub, batch.ub_capacity_bytes, element_count, batch.peer, batch.sync_id,
                batch.is_l2_enabled);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(batch.sync_id);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(batch.sync_id);
    }

    __aicore__ static inline void complete(const p2p_batch_t<int8_t>&) { AscendC::PipeBarrier<PIPE_ALL>(); }
};

template <class Options>
struct p2p_signal_channel_t {
    using options_t = Options;
    static constexpr auto backend = aclshmem_benchmark_backend_t::UDMA;
    static constexpr bool uses_qp_plan = false;
    static constexpr bool has_signal = true;
    static constexpr bool has_ub_endpoint = false;
    static constexpr bool correctness_uses_slots = true;
    static constexpr bool measurement_uses_slots = true;

    template <typename T>
    __aicore__ static inline void issue(const p2p_batch_t<T>& batch, uint32_t element_count)
    {
        aclshmem_benchmark_put_signal<T, aclshmem_benchmark_backend_t::UDMA, Options>(
            batch.dst, batch.src, reinterpret_cast<__ubuf__ uint8_t*>(batch.ub), batch.ub_capacity_bytes, element_count,
            batch.signal_addr, batch.signal_value, batch.peer, batch.qp_index, batch.sync_id);
    }

    template <typename T>
    __aicore__ static inline void complete(const p2p_batch_t<T>& batch)
    {
        p2p_gm_channel_t<aclshmem_benchmark_backend_t::UDMA, true, Options>::complete(batch);
    }
};

#if defined(ACLSHMEM_RELAY_SUPPORT)
template <bool IS_PUT, class Options>
struct p2p_relay_channel_t {
    using options_t = Options;
    static constexpr bool uses_qp_plan = false;
    static constexpr bool has_signal = false;
    static constexpr auto backend = aclshmem_benchmark_backend_t::UDMA;
    static constexpr bool has_ub_endpoint = false;
    static constexpr bool correctness_uses_slots = true;
    static constexpr bool measurement_uses_slots = true;

    template <typename T>
    __aicore__ static inline void issue(const p2p_batch_t<T>& batch, uint32_t element_count)
    {
        if constexpr (IS_PUT) {
            aclshmem_benchmark_relay_put<T, backend, Options>(
                batch.dst, batch.src, batch.ub, batch.ub_capacity_bytes, element_count, batch.peer, batch.relay_pe,
                batch.sync_id);
        } else {
            aclshmem_benchmark_relay_get<T, backend, Options>(
                batch.dst, batch.src, batch.ub, batch.ub_capacity_bytes, element_count, batch.peer, batch.relay_pe,
                batch.sync_id);
        }
    }

    using aggregate_state_t = aclshmemx_submit_state_t;

    template <typename T>
    __aicore__ static inline void defer(const p2p_batch_t<T>& batch, uint32_t count, aggregate_state_t& state)
    {
        issue_aggregate(batch, count, aclshmemx_defer_t(state));
    }

    template <typename T>
    __aicore__ static inline void submit(const p2p_batch_t<T>& batch, uint32_t count, aggregate_state_t& state)
    {
        issue_aggregate(batch, count, aclshmemx_submit_t(state));
    }

    template <typename T, class Action>
    __aicore__ static inline void issue_aggregate(const p2p_batch_t<T>& batch, uint32_t element_count, Action action)
    {
        if constexpr (IS_PUT) {
            aclshmem_benchmark_aggregate_relay_put<T, backend, Options>(
                batch.dst, batch.src, batch.ub, batch.ub_capacity_bytes, element_count, batch.peer, batch.relay_pe,
                batch.sync_id, action);
        } else {
            aclshmem_benchmark_aggregate_relay_get<T, backend, Options>(
                batch.dst, batch.src, batch.ub, batch.ub_capacity_bytes, element_count, batch.peer, batch.relay_pe,
                batch.sync_id, action);
        }
    }

    template <typename T>
    __aicore__ static inline void complete(const p2p_batch_t<T>& batch)
    {
        p2p_gm_channel_t<backend, IS_PUT, Options>::complete(batch);
    }
};
#endif

#endif
