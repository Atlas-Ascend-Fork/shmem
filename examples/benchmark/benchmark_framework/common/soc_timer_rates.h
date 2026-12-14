/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_COMMON_SOC_TIMER_RATES_H
#define SHMEMI_BENCHMARK_COMMON_SOC_TIMER_RATES_H

#include <cstdint>

namespace shmem_benchmark {
namespace measurement {

constexpr uint64_t kAscend910BTimerHz = 50000000;
constexpr uint64_t kAscend950TimerHz = 1000000000;

} // namespace measurement
} // namespace shmem_benchmark

#endif
