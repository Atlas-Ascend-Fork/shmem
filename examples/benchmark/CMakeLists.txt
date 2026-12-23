# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# shmem_benchmark uses a module layout (suite/device for the kernel, suite/host for the host driver) that
# differs from the flat `${NAME}_kernel.cpp` + `main.cpp` layout expected by
# aclshmem_add_collective_example, so the two targets are declared explicitly here.

set(DEVICE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/suite/device)
set(worker "${ACLSHMEM_BENCHMARK_CASE}")
set(engine "${ACLSHMEM_BENCHMARK_ENGINE}")
if(worker STREQUAL "" OR engine STREQUAL "")
    message(FATAL_ERROR "Benchmark requires one case and one backend")
endif()
if(NOT SOC_TYPE MATCHES "^(Ascend950|Ascend910B)$")
    message(FATAL_ERROR "Unsupported Benchmark SoC: ${SOC_TYPE}")
endif()

set(p2p_backends mte sdma rdma)
set(available_cases p2p incast broadcast alltoall)
if(SOC_TYPE STREQUAL "Ascend950")
    list(APPEND p2p_backends udma)
    list(APPEND available_cases atomic)
endif()
if(NOT worker IN_LIST available_cases OR NOT engine IN_LIST p2p_backends OR
   (worker STREQUAL "atomic" AND engine STREQUAL "sdma") OR
   (worker MATCHES "^(incast|broadcast|alltoall)$" AND SOC_TYPE STREQUAL "Ascend950" AND engine STREQUAL "sdma"))
    message(FATAL_ERROR "Unsupported Benchmark pair ${worker}/${engine} for ${SOC_TYPE}")
endif()
if(ACLSHMEM_RELAY_SUPPORT AND (NOT worker STREQUAL "p2p" OR NOT engine STREQUAL "udma"))
    message(FATAL_ERROR "Benchmark Relay requires Ascend950 p2p/udma")
endif()
if(engine STREQUAL "rdma")
    if(NOT ACLSHMEM_RDMA_SUPPORT)
        message(FATAL_ERROR "Benchmark RDMA requires ACLSHMEM_RDMA_SUPPORT")
    endif()
    if(SOC_TYPE STREQUAL "Ascend950" AND NOT RDMA_BACKEND_UPPER MATCHES "^(XSCALE|HNS_1825)$")
        message(FATAL_ERROR "Ascend950 Benchmark RDMA requires XSCALE or HNS_1825")
    endif()
    if(worker STREQUAL "atomic" AND NOT RDMA_BACKEND_UPPER STREQUAL "XSCALE")
        message(FATAL_ERROR "Benchmark Atomic RDMA requires XSCALE")
    endif()
endif()

string(TOUPPER "${worker}" case_upper)
string(TOUPPER "${engine}" engine_upper)
set(pair_definitions BENCHMARK_HAS_${engine_upper} BENCHMARK_CASE_NAME="${worker}"
    BENCHMARK_BACKEND=${engine_upper} BENCHMARK_ENGINE_NAME="${engine}")
if(engine STREQUAL "rdma")
    list(APPEND pair_definitions BENCHMARK_TEAM_RDMA)
    if(SOC_TYPE STREQUAL "Ascend910B")
        list(APPEND pair_definitions BENCHMARK_RDMA_NAME="IN_DIE" BENCHMARK_RDMA_EXPLICIT_QP=0)
    else()
        list(APPEND pair_definitions BENCHMARK_RDMA_NAME="${RDMA_BACKEND_UPPER}" BENCHMARK_RDMA_EXPLICIT_QP=1)
        if(RDMA_BACKEND_UPPER STREQUAL "HNS_1825")
            list(APPEND pair_definitions BENCHMARK_RDMA_NO_AGGREGATE)
        endif()
    endif()
endif()

if(worker STREQUAL "p2p")
    set(kernel "${DEVICE_DIR}/case_kernel/case_p2p/backend/p2p_${engine}.cpp")
else()
    set(kernel "${DEVICE_DIR}/case_kernel/case_${worker}/${worker}_kernel.cpp")
endif()

add_library(shmem_benchmark_kernel SHARED)
target_sources(shmem_benchmark_kernel PRIVATE "${kernel}")
target_compile_definitions(shmem_benchmark_kernel PRIVATE ${pair_definitions})
target_compile_options(shmem_benchmark_kernel PRIVATE ${CMAKE_CCE_COMPILE_OPTIONS} ${CCE_AICORE_ARCH} ${SANITIZER_FLAGS})
target_include_directories(shmem_benchmark_kernel PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${CATLASS_ROOT}/include
    ${CATLASS_ROOT}/examples/common
    ${PROJECT_SOURCE_DIR}/examples/benchmark
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/examples/utils
    ${PROJECT_SOURCE_DIR}/src/device/
    ${PROJECT_SOURCE_DIR}/src/
    ${MPI_INCLUDE_PATH}
    $ENV{ASCEND_HOME_PATH}/tools/mssanitizer/include
)
target_link_options(shmem_benchmark_kernel PRIVATE --cce-fatobj-link ${CCE_AICORE_ARCH} ${SANITIZER_FLAGS})
find_library(UNIFIED_DLOG_LIB NAMES unified_dlog PATHS $ENV{ASCEND_HOME_PATH}/lib64)
if(UNIFIED_DLOG_LIB)
    target_link_libraries(shmem_benchmark_kernel PRIVATE unified_dlog)
endif()

add_executable(shmem_benchmark suite/host/host_runtime.cpp suite/host/common/runtime.cpp
    "suite/host/case/${worker}/${worker}_host.cpp")
target_compile_definitions(shmem_benchmark PRIVATE ${pair_definitions} BENCHMARK_CASE_${case_upper})
target_compile_options(shmem_benchmark PRIVATE ${CMAKE_CPP_COMPILE_OPTIONS})
target_include_directories(shmem_benchmark PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${CATLASS_ROOT}/examples/common
    ${PROJECT_SOURCE_DIR}/examples/benchmark
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/examples/utils
    ${PROJECT_SOURCE_DIR}/src/device/
    ${MPI_INCLUDE_PATH}
)
target_link_libraries(shmem_benchmark PRIVATE shmem shmem_benchmark_kernel)
target_compile_options(shmem_benchmark PRIVATE ${MPI_CXX_COMPILE_FLAGS})
