# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

aclshmem_add_collective_example(rdma_perftest)
target_include_directories(rdma_perftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)

# Map the public build option onto sample-local flags. The sample must not
# re-interpret the library-private ACLSHMEMI_RDMA_K_BACKEND_* macros.
if(DEFINED ACLSHMEM_RDMA_BACKEND)
    string(TOUPPER "${ACLSHMEM_RDMA_BACKEND}" RDMA_BACKEND_UPPER)
    if(RDMA_BACKEND_UPPER STREQUAL "XSCALE")
        target_compile_definitions(rdma_perftest_kernel PRIVATE SHMEM_PERF_RDMA_BACKEND_XSCALE=1)
    elseif(RDMA_BACKEND_UPPER STREQUAL "HNS_1825")
        target_compile_definitions(rdma_perftest_kernel PRIVATE SHMEM_PERF_RDMA_BACKEND_HNS_1825=1)
    endif()
endif()
