/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_P2P_SUBMIT_H
#define SHMEMI_BENCHMARK_P2P_SUBMIT_H

#include "p2p_batch.h"

struct p2p_plain_submit_t {
    template <class Channel, bool IS_SLOTTED, typename T, class Shape>
    __aicore__ static inline void run(p2p_batch_t<T>& batch, const Shape& shape)
    {
        for (uint32_t i = 0; i < batch.batch_rounds; ++i) {
            if constexpr (IS_SLOTTED) {
                p2p_select_request<Channel::has_signal, Channel::uses_qp_plan>(batch, i);
            }
            Channel::issue(batch, shape);
        }
    }
};

struct p2p_aggregate_submit_t {
    template <class Channel, bool IS_SLOTTED, typename T, class Shape>
    __aicore__ static inline void run(p2p_batch_t<T>& batch, const Shape& shape)
    {
        typename Channel::aggregate_state_t state{};
        const uint32_t last_request = batch.batch_rounds - 1;
        for (uint32_t i = 0; i < last_request; ++i) {
            if constexpr (IS_SLOTTED) {
                p2p_select_request<Channel::has_signal, Channel::uses_qp_plan>(batch, i);
            }
            Channel::defer(batch, shape, state);
        }
        if constexpr (IS_SLOTTED) {
            p2p_select_request<Channel::has_signal, Channel::uses_qp_plan>(batch, last_request);
        }
        Channel::submit(batch, shape, state);
    }
};

#endif
