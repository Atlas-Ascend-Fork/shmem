/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <mpi.h>
#include <cstdlib>
#include <new>
#include "host/shmem_host_def.h"
#include "utils/shmemi_logger.h"
#include "utils/shmemi_host_types.h"
#include "init/bootstrap/shmemi_bootstrap.h"

namespace {
struct MpiBootstrapState {
    MPI_Comm comm = MPI_COMM_NULL;
};

// The MPI plugin is loaded with RTLD_NODELETE: ownership must survive a failed
// initialization and the loader closing that attempt's reference to the plugin.
bool owns_mpi = false;
size_t live_communicators = 0;

int FinalizeOwnedMpi()
{
    if (!owns_mpi || live_communicators != 0) {
        return ACLSHMEM_SUCCESS;
    }
    int finalized = 0;
    ACLSHMEM_CHECK_RET(MPI_Finalized(&finalized));
    if (!finalized) {
        ACLSHMEM_CHECK_RET(MPI_Finalize());
    }
    owns_mpi = false;
    return ACLSHMEM_SUCCESS;
}

MPI_Comm GetCommunicator(aclshmemi_bootstrap_handle_t* handle)
{
    return static_cast<MpiBootstrapState*>(handle->bootstrap_state)->comm;
}

int ReleaseCommunicator(aclshmemi_bootstrap_handle_t* handle)
{
    auto* state = static_cast<MpiBootstrapState*>(handle->bootstrap_state);
    if (state == nullptr) {
        return ACLSHMEM_SUCCESS;
    }
    int finalized = 0;
    int status = MPI_Finalized(&finalized);
    if (status == MPI_SUCCESS) {
        status = finalized ? ACLSHMEM_INNER_ERROR : MPI_Comm_free(&state->comm);
    }
    delete state;
    handle->bootstrap_state = nullptr;
    --live_communicators;
    return status;
}

int MpiBarrier(aclshmemi_bootstrap_handle_t* handle) { return MPI_Barrier(GetCommunicator(handle)); }

int MpiAllgather(const void* sendbuf, void* recvbuf, int length, aclshmemi_bootstrap_handle_t* handle)
{
    return MPI_Allgather(sendbuf, length, MPI_BYTE, recvbuf, length, MPI_BYTE, GetCommunicator(handle));
}

int MpiAlltoall(const void* sendbuf, void* recvbuf, int length, aclshmemi_bootstrap_handle_t* handle)
{
    return MPI_Alltoall(sendbuf, length, MPI_BYTE, recvbuf, length, MPI_BYTE, GetCommunicator(handle));
}

void MpiGlobalExit(int status, aclshmemi_bootstrap_handle_t* handle)
{
    if (MPI_Abort(GetCommunicator(handle), status) != MPI_SUCCESS) {
        std::exit(1);
    }
}

int MpiFinalize(aclshmemi_bootstrap_handle_t* handle)
{
    const int status = ReleaseCommunicator(handle);
    if (status == MPI_SUCCESS) {
        return FinalizeOwnedMpi();
    }
    return status;
}
} // namespace

// Rollback is deliberately distinct from a successful instance's finalization:
// freeing the attempt's communicator must not terminate MPI before a retry.
int aclshmemi_bootstrap_plugin_abort(aclshmemi_bootstrap_handle_t* handle) { return ReleaseCommunicator(handle); }

int aclshmemi_bootstrap_plugin_init(void* mpi_comm, aclshmemi_bootstrap_handle_t* handle)
{
    int initialized = 0, finalized = 0;
    ACLSHMEM_CHECK_RET(MPI_Initialized(&initialized));
    ACLSHMEM_CHECK_RET(MPI_Finalized(&finalized));
    if (finalized) {
        SHM_LOG_ERROR("MPI has already been finalized; it cannot be reinitialized in this process.");
        return ACLSHMEM_NOT_SUPPORTED;
    }
    const MPI_Comm source = mpi_comm == nullptr ? MPI_COMM_WORLD : *static_cast<MPI_Comm*>(mpi_comm);
    if (!initialized && source != MPI_COMM_WORLD && source != MPI_COMM_SELF) {
        SHM_LOG_ERROR("A custom communicator requires MPI to be initialized by the application.");
        return ACLSHMEM_INVALID_PARAM;
    }
    if (!initialized) {
        ACLSHMEM_CHECK_RET(MPI_Init(nullptr, nullptr));
        owns_mpi = true;
    }
    int is_intercommunicator = 0;
    ACLSHMEM_CHECK_RET(MPI_Comm_test_inter(source, &is_intercommunicator));
    if (is_intercommunicator) {
        SHM_LOG_ERROR("MPI bootstrap requires an intracommunicator; intercommunicators are not supported.");
        return ACLSHMEM_NOT_SUPPORTED;
    }
    auto* state = new (std::nothrow) MpiBootstrapState{};
    const int local_allocation_failed = state == nullptr ? 1 : 0;
    int allocation_failed = 0;
    int status = MPI_Allreduce(&local_allocation_failed, &allocation_failed, 1, MPI_INT, MPI_MAX, source);
    if (status != MPI_SUCCESS || allocation_failed != 0) {
        delete state;
        return status != MPI_SUCCESS ? status : ACLSHMEM_MALLOC_FAILED;
    }
    status = MPI_Comm_dup(source, &state->comm);
    if (status != MPI_SUCCESS) {
        delete state;
        return status;
    }
    ++live_communicators;
    handle->bootstrap_state = state;
    status = MPI_Comm_rank(state->comm, &handle->mype);
    if (status == MPI_SUCCESS) {
        status = MPI_Comm_size(state->comm, &handle->npes);
    }
    if (status != MPI_SUCCESS) {
        (void)ReleaseCommunicator(handle);
        return status;
    }
    handle->allgather = MpiAllgather;
    handle->alltoall = MpiAlltoall;
    handle->barrier = MpiBarrier;
    handle->global_exit = MpiGlobalExit;
    handle->finalize = MpiFinalize;
    handle->pre_init_ops = nullptr;
    return ACLSHMEM_SUCCESS;
}
