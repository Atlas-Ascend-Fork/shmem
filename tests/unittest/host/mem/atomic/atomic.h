/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ATOMIC_H
#define ATOMIC_H

#include <string>
#include "acl/acl.h"

inline bool is_hardware_atomic_supported()
{
    const char* soc_name = aclrtGetSocName();
    if (soc_name != nullptr && std::string(soc_name).find("Ascend950") != std::string::npos) {
        return true;
    }
    return false;
}

#define SKIP_IF_UNSUPPORTED_ATOMIC()                                   \
    do {                                                               \
        if (!is_hardware_atomic_supported()) {                         \
            GTEST_SKIP() << "hardware atomic tests require Ascend950"; \
        }                                                              \
    } while (0)

#endif // ATOMIC_H
