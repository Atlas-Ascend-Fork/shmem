/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_HOST_MEASUREMENT_H
#define SHMEMI_BENCHMARK_HOST_MEASUREMENT_H

#include <cstdint>
#include <cstring>
#include "../../../benchmark_framework/common/soc_timer_rates.h"

namespace shmem_benchmark {
namespace measurement {

inline uint64_t cycle_frequency_hz(const char* soc_name)
{
    return soc_name != nullptr && std::strstr(soc_name, "Ascend950") != nullptr ? kAscend950TimerHz :
                                                                                  kAscend910BTimerHz;
}

} // namespace measurement
} // namespace shmem_benchmark

#endif
