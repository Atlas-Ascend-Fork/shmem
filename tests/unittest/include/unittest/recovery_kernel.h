/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLSHMEM_UNITTEST_RECOVERY_KERNEL_H
#define ACLSHMEM_UNITTEST_RECOVERY_KERNEL_H

#include <cstdint>
#include "host_device/shmem_common_types.h"

void test_reconnect_team_sync(void* stream, aclshmem_team_t team, uint32_t* result, uint64_t config);
void test_reconnect_mte(uint32_t blocks, void* stream, uint8_t* symmetric, uint8_t* local, int op, uint64_t config);
void test_udma_instance_put(uint32_t blocks, void* stream, uint8_t* gva, uint64_t id);
void test_udma_instance_get(uint32_t blocks, void* stream, uint8_t* gva, uint64_t id);
void test_udma_reconnect_relay(uint32_t blocks, void* stream, uint8_t* gva);

#endif
