/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_QP_PRESET_H
#define SHMEMI_QP_PRESET_H
#include "host/init/shmem_host_init.h"
// Internal binding helper: prepare a new instance independently of the selected context.
ACLSHMEM_HOST_API int32_t aclshmemi_get_qp_preset(data_op_engine_type_t engine, uint32_t* qp_num);
// Pass local binding validation to the collective initialization status gate.
ACLSHMEM_HOST_API int32_t aclshmemi_init_attr_from_binding(
    aclshmemx_bootstrap_t bootstrap_flags, aclshmemx_init_attr_t* attributes, int32_t preparation_status,
    bool with_buffers, const aclshmemx_buffer_desc_t* buffers, size_t buffer_count);
#endif // SHMEMI_QP_PRESET_H
