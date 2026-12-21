# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

file(GLOB_RECURSE TEST_KERNEL_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*_kernel.cpp")

# SIMT UDMA device kernels require CANN >= 9.2.0.
# Exclude them when the CANN version does not qualify so the remaining kernels
# still compile; this also drops the kernels from the test binary so the
# corresponding cases are not registered for batch execution.
if(NOT ACLSHMEM_SIMT_UDMA_SUPPORT OR ACLSHMEM_RELAY_SUPPORT)
    list(FILTER TEST_KERNEL_FILES EXCLUDE REGEX "simt_udma")
endif()

# Keep timeout fault-injection kernels isolated from the regular UT kernels.
list(FILTER TEST_KERNEL_FILES EXCLUDE REGEX "sync/barrier/sync_timeout_kernel[.]cpp$")
if(NOT SOC_TYPE STREQUAL "Ascend950" OR NOT ACLSHMEM_SIMT_SUPPORT)
    list(FILTER TEST_KERNEL_FILES EXCLUDE REGEX "multi_instance/simt_instance_routing_kernel[.]cpp$")
    list(FILTER TEST_KERNEL_FILES EXCLUDE REGEX "multi_instance/simt_instance_selection_kernel[.]cpp$")
    list(FILTER TEST_KERNEL_FILES EXCLUDE REGEX "multi_instance/simt_instance_extended_kernel[.]cpp$")
    list(FILTER TEST_KERNEL_FILES EXCLUDE REGEX "multi_instance/simt_instance_api_compile_kernel[.]cpp$")
    list(FILTER TEST_KERNEL_FILES EXCLUDE REGEX "multi_instance/simt_instance_header_compile_kernel[.]cpp$")
    list(FILTER TEST_KERNEL_FILES EXCLUDE REGEX "multi_instance/simt_amo_header_compile_kernel[.]cpp$")
endif()

if(NOT SOC_TYPE STREQUAL "Ascend950")
    list(FILTER TEST_KERNEL_FILES EXCLUDE REGEX "multi_instance/multi_instance_routing_kernel[.]cpp$")
endif()

set(CMAKE_C_COMPILER bisheng)
set(CMAKE_CXX_COMPILER bisheng)

add_library(aclshmem_unittest_device SHARED ${TEST_KERNEL_FILES} $<TARGET_OBJECTS:aclshmem_device> $<TARGET_OBJECTS:aclshmem_instance_quiet>)
# The UT executable already owns the production Host objects for coverage.
# Linking libshmem.so as well would duplicate/interpose their global state.
set_target_properties(aclshmem_unittest_device PROPERTIES ACLSHMEM_META_HOST_PROVIDED TRUE)

if(ACLSHMEM_SIMT_SUPPORT)
    target_compile_definitions(aclshmem_unittest_device PRIVATE USE_SIMT)
endif()

target_link_options(aclshmem_unittest_device PRIVATE --cce-fatobj-link)
target_compile_options(aclshmem_unittest_device PRIVATE ${CMAKE_CCE_COMPILE_OPTIONS} ${CCE_AICORE_ARCH})
aclshmem_target_meta(aclshmem_unittest_device)
target_include_directories(aclshmem_unittest_device PRIVATE
    ${PROJECT_SOURCE_DIR}/include/
    ${PROJECT_SOURCE_DIR}/src/
    ${PROJECT_SOURCE_DIR}/src/device/
    ${PROJECT_SOURCE_DIR}/tests/unittest/include
    ${PROJECT_SOURCE_DIR}/tests/unittest/team/team/
    ${PROJECT_SOURCE_DIR}/tests/unittest/team/team_allgather/
    ${PROJECT_SOURCE_DIR}/src/host/bootstrap/config_store
    ${PROJECT_SOURCE_DIR}/src/host/utils
)

add_library(aclshmem_sync_timeout_test_device SHARED sync/barrier/sync_timeout_kernel.cpp)
set_target_properties(aclshmem_sync_timeout_test_device PROPERTIES ACLSHMEM_META_HOST_PROVIDED TRUE)
target_compile_options(aclshmem_sync_timeout_test_device PRIVATE
    ${CMAKE_CCE_COMPILE_OPTIONS} ${CCE_AICORE_ARCH} -fvisibility=hidden)
target_link_options(aclshmem_sync_timeout_test_device PRIVATE --cce-fatobj-link)
aclshmem_target_meta(aclshmem_sync_timeout_test_device)
target_include_directories(aclshmem_sync_timeout_test_device PRIVATE
    $<TARGET_PROPERTY:aclshmem_unittest_device,INCLUDE_DIRECTORIES>)
if (ACLSHMEM_SIMT_SUPPORT)
    target_include_directories(aclshmem_unittest_device PRIVATE
        ${PROJECT_SOURCE_DIR}/src/device_simt/
    )
endif()

# Independent binaries verify publication to multiple registered modules.
foreach(id 1 2 3)
    add_library(aclshmem_dynamic_reader${id} SHARED mem/dynamic_address_reader.cpp)
    set_target_properties(aclshmem_dynamic_reader${id} PROPERTIES ACLSHMEM_META_HOST_PROVIDED TRUE)
    if(id EQUAL 1)
        set_target_properties(aclshmem_dynamic_reader${id} PROPERTIES ACLSHMEM_META_REQUEST_DYNAMIC TRUE)
    endif()
    target_compile_definitions(aclshmem_dynamic_reader${id} PRIVATE MODULE_ID=${id})
    if(id EQUAL 3)
        target_compile_definitions(aclshmem_dynamic_reader${id} PRIVATE MULTI_INSTANCE)
    endif()
    if(ACLSHMEM_UT_DYNAMIC_SIMT)
        target_compile_definitions(aclshmem_dynamic_reader${id} PRIVATE USE_SIMT)
    endif()
    if(ACLSHMEM_UT_DYNAMIC_SIMT_UDMA)
        target_compile_definitions(aclshmem_dynamic_reader${id} PRIVATE USE_SIMT_UDMA)
    endif()
    target_compile_options(aclshmem_dynamic_reader${id} PRIVATE
        ${CMAKE_CCE_COMPILE_OPTIONS} ${CCE_AICORE_ARCH})
    target_include_directories(aclshmem_dynamic_reader${id} PRIVATE
        ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/src/device ${PROJECT_SOURCE_DIR}/src/device_simt)
    target_link_libraries(aclshmem_dynamic_reader${id} PRIVATE ascendcl dl)
    # These fixtures close/reopen modules across SHMEM initialization cycles.
    # Keep this workaround local to the unload/reload tests.
    target_link_options(aclshmem_dynamic_reader${id} PRIVATE -Wl,-z,nodelete)
    aclshmem_target_meta(aclshmem_dynamic_reader${id})
endforeach()
