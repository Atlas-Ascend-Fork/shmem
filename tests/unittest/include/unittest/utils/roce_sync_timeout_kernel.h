/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLSHMEM_ROCE_SYNC_TIMEOUT_KERNEL_H
#define ACLSHMEM_ROCE_SYNC_TIMEOUT_KERNEL_H
#include <cstdint>
enum class roce_sync_timeout_mode_t : uint32_t { NORMAL = 5, PUBLIC = 6 };
enum class roce_sync_timeout_fault_t : uint32_t { NONE = 0, MISSING_PE = 1 };
constexpr uint32_t ROCE_SYNC_TIMEOUT_TEST_SLOT_BYTES = 128;
constexpr uint32_t ROCE_SYNC_TIMEOUT_TEST_US = 100000;
void roce_sync_timeout_do(
    uint32_t blocks, void* stream, uint64_t config, roce_sync_timeout_mode_t mode, roce_sync_timeout_fault_t fault,
    uint32_t iterations, uint8_t* output);
#endif
