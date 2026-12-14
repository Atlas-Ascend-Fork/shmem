/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_P2P_SCHEDULE_H
#define SHMEMI_BENCHMARK_P2P_SCHEDULE_H

#include <cstdint>
#include "p2p_types.h"

struct p2p_batch_schedule_t {
    uint64_t full_batches;
    uint32_t window_rounds;
    uint32_t tail_rounds;
};

inline bool p2p_signal_epoch_fits(uint64_t first_epoch, uint64_t rounds)
{
    const uint64_t last_epoch = UINT64_MAX - P2P_SIGNAL_BASE;
    return rounds == 0 || (first_epoch <= last_epoch && rounds - 1 <= last_epoch - first_epoch);
}

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
__aicore__
#endif
    inline p2p_batch_schedule_t
    p2p_split_rounds(uint64_t total_rounds, uint32_t window_rounds)
{
    return {total_rounds / window_rounds, window_rounds, static_cast<uint32_t>(total_rounds % window_rounds)};
}

#endif
