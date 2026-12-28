# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
set(CMAKE_LINK_DEPENDS_NO_SHARED 1)

if(SOC_TYPE STREQUAL "Ascend950" AND ACLSHMEM_SIMT_SUPPORT)
    set(ACLSHMEM_UT_DYNAMIC_SIMT ON)
else()
    set(ACLSHMEM_UT_DYNAMIC_SIMT OFF)
endif()
if(ACLSHMEM_UT_DYNAMIC_SIMT AND ACLSHMEM_SIMT_UDMA_SUPPORT AND NOT ACLSHMEM_RELAY_SUPPORT)
    set(ACLSHMEM_UT_DYNAMIC_SIMT_UDMA ON)
else()
    set(ACLSHMEM_UT_DYNAMIC_SIMT_UDMA OFF)
endif()

add_subdirectory(device)
add_subdirectory(host)
add_subdirectory(include)

# The mixed Host/Device tests complete device linking in their shared libraries.
set(CMAKE_CXX_COMPILER g++)
add_executable(aclshmem_unittest $<TARGET_OBJECTS:aclshmem_unittest_host>)
if(HAS_ACLRT_MEM_FABRIC_HANDLE)
    target_link_options(aclshmem_unittest PRIVATE -Wl,--wrap=aclrtMemSetAccess)
endif()
# Host initialization dlopens this plugin; build the matching revision for UTs.
add_dependencies(aclshmem_unittest aclshmem_bootstrap_config_store)
target_link_directories(aclshmem_unittest PRIVATE
    ${PROJECT_SOURCE_DIR}/3rdparty/googletest/lib
)
set_target_properties(aclshmem_unittest PROPERTIES
    LINK_FLAGS "-rdynamic"
)

target_link_options(aclshmem_unittest PRIVATE
    -Wl,--wrap=_ZN3shm9transport16TransportManager19CreateForDataOpTypeEj
    -Wl,--wrap=_Z19update_device_statev
    -Wl,--wrap=_ZN3shm8recovery23validate_mte_for_resumeEmRK28aclshmem_device_host_state_tRK21aclshmem_host_state_tPK13entity_member
    -Wl,--wrap=_ZN22aclshmemi_init_backend23release_aclshmem_entityEm
)

if(IS_NEW_VERSION)
    set(UT_LIBRARIES
        ascendc_runtime
        mmpa
        ascend_dump
        c_sec
        error_manager
        unified_dlog
        profapi
    )
else()
    set(UT_LIBRARIES "")
endif()

target_link_libraries(aclshmem_unittest PRIVATE
    ${UT_LIBRARIES} aclshmem_unittest_device aclshmem_sync_timeout_test_device)
# Keep the shared library even if its tests are reached only via GoogleTest registration.
target_link_libraries(aclshmem_unittest PRIVATE
    -Wl,--push-state,--no-as-needed aclshmem_unittest_include -Wl,--pop-state
    gtest gmock gcov shmem_utils)
target_compile_definitions(aclshmem_unittest_host PRIVATE
    ACLSHMEM_DYNAMIC_TEST_MODULE_DIR="$<TARGET_FILE_DIR:aclshmem_dynamic_reader1>")
if(ACLSHMEM_UT_DYNAMIC_SIMT)
    target_compile_definitions(aclshmem_unittest_host PRIVATE TEST_SIMT)
endif()
if(ACLSHMEM_UT_DYNAMIC_SIMT_UDMA)
    target_compile_definitions(aclshmem_unittest_host PRIVATE TEST_SIMT_UDMA)
endif()
add_dependencies(aclshmem_unittest
    aclshmem_dynamic_reader1 aclshmem_dynamic_reader2 aclshmem_dynamic_reader3
    aclshmem_bootstrap_config_store)
target_link_libraries(aclshmem_unittest PRIVATE dl)
if(ACLSHMEMI_PCIE_HOST_HEAP_ENABLED)
    target_link_libraries(aclshmem_unittest PRIVATE rt)
endif()

# MPI tests execute directly under mpiexec; they must not fork initialized MPI ranks.
if(TARGET aclshmem_bootstrap_mpi)
    find_package(MPI REQUIRED COMPONENTS CXX)
    add_executable(aclshmem_mpi_unittest mpi/mpi_bootstrap_test.cpp)
    target_include_directories(aclshmem_mpi_unittest PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/3rdparty/googletest/include)
    target_link_directories(aclshmem_mpi_unittest PRIVATE ${PROJECT_SOURCE_DIR}/3rdparty/googletest/lib)
    target_link_libraries(aclshmem_mpi_unittest PRIVATE shmem shmem_utils MPI::MPI_CXX gtest pthread)
    add_dependencies(aclshmem_mpi_unittest aclshmem_bootstrap_mpi)
else()
    message(STATUS "MPI bootstrap plugin is not built; MPI bootstrap tests are unavailable")
endif()
