# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run with torchrun --nproc_per_node=2 ... --mode default|uid|buffers|empty.

For a matching MPI plugin and mpi4py runtime, use mpiexec -n 2 ... --mode mpi.
Use an external timeout for every collective test. Buffer tests require CANN's
physical-memory and fabric-handle support, as does the native user-buffer API.
"""

import argparse
import ctypes
import gc
import os
import sys
import weakref
from contextlib import contextmanager

import torch
import torch.distributed as dist
import shmem


HEAP_BYTES = 64 * 1024 * 1024


def check_status(status, operation):
    if status != 0:
        raise AssertionError(f"{operation} failed: {status}")


def check_exports_and_owners():
    # The first lookup also exercises lazy loading of a newly exported type.
    desc = shmem.BufferDesc()
    expected = (
        'aclshmemx_get_uniqueid', 'aclshmemx_init_attr_with_buffers',
        'aclshmemx_get_buffer_ptr', 'aclshmemx_get_qp_num',
        'aclshmemx_set_qp_net_layer', 'aclshmemx_get_qp_net_layer',
        'aclshmemx_set_config_store_tls_key', 'aclshmemx_set_conf_store_tls',
        'BufferDesc', 'BufferOptionalAttr', 'NetLayer', 'OptionalAttr',
    )
    for name in expected:
        assert name in shmem.__all__, name
        assert getattr(shmem, name) is not None, name
    assert shmem.aclshmemx_set_conf_store_tls is shmem.set_conf_store_tls
    assert shmem.aclshmemx_set_config_store_tls_key is shmem.set_conf_store_tls_key
    check_status(shmem.aclshmemx_set_conf_store_tls(False, ''), 'disable TLS')

    attr = shmem.InitAttr()
    attr.my_pe, attr.n_pes = 1, 2
    assert (attr.my_rank, attr.n_ranks) == (1, 2)

    class Owner:
        def __init__(self):
            self.storage = ctypes.c_int(0)

    owner = Owner()
    owner_ref = weakref.ref(owner)
    address = ctypes.addressof(owner.storage)
    attr.set_comm_args(address, owner)
    del owner
    gc.collect()
    assert owner_ref() is not None and attr.comm_args == address
    for invalid in (True, -1, 1 << 128):
        for obj, name in ((attr, 'comm_args'), (desc, 'addr')):
            try:
                setattr(obj, name, invalid)
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted invalid {name}: {invalid}")
    assert owner_ref() is not None, 'failed assignment lost the previous owner'
    attr.comm_args = 0
    gc.collect()
    assert owner_ref() is None

    optional = shmem.BufferOptionalAttr()
    optional.mem_handle = address
    desc.optional_attr = optional
    del optional
    gc.collect()
    assert desc.optional_attr.mem_handle == address
    desc.optional_attr = None
    assert desc.optional_attr is None
    check_status(shmem.aclshmemx_set_qp_num(shmem.OpEngineType.SDMA, 1), 'set QP count')
    status, count = shmem.aclshmemx_get_qp_num(shmem.OpEngineType.SDMA)
    check_status(status, 'query QP count')
    assert count == 1


class MemLocation(ctypes.Structure):
    _fields_ = [('id', ctypes.c_uint32), ('type', ctypes.c_int)]


class PhysicalMemProp(ctypes.Structure):
    _fields_ = [('handle_type', ctypes.c_int), ('allocation_type', ctypes.c_int),
                ('mem_attr', ctypes.c_int), ('location', MemLocation), ('reserved', ctypes.c_uint64)]


@contextmanager
def mapped_buffers():
    runtime = ctypes.CDLL('libascendcl.so')
    pointer = ctypes.c_void_p
    size = ctypes.c_size_t
    functions = {
        'aclrtGetDevice': [ctypes.POINTER(ctypes.c_int)],
        'aclrtMemGetAllocationGranularity': [ctypes.POINTER(PhysicalMemProp), ctypes.c_int, ctypes.POINTER(size)],
        'aclrtMallocPhysical': [ctypes.POINTER(pointer), size, ctypes.POINTER(PhysicalMemProp), ctypes.c_uint64],
        'aclrtReserveMemAddress': [ctypes.POINTER(pointer), size, size, pointer, ctypes.c_uint64],
        'aclrtMapMem': [pointer, size, size, pointer, ctypes.c_uint64],
        'aclrtUnmapMem': [pointer], 'aclrtReleaseMemAddress': [pointer], 'aclrtFreePhysical': [pointer],
        'aclrtMemset': [pointer, size, ctypes.c_int, size],
        'aclrtMemcpy': [pointer, size, pointer, size, ctypes.c_int],
    }
    for name, args in functions.items():
        getattr(runtime, name).argtypes = args
        getattr(runtime, name).restype = ctypes.c_int
    device_id = ctypes.c_int()
    check_status(runtime.aclrtGetDevice(ctypes.byref(device_id)), 'current device')
    # Public Runtime enum values: NONE=0, PINNED=0, HBM_MEM_HUGE=4, DEVICE=1.
    prop = PhysicalMemProp(0, 0, 4, MemLocation(device_id.value, 1), 0)
    granularity = size()
    check_status(runtime.aclrtMemGetAllocationGranularity(ctypes.byref(prop), 0, ctypes.byref(granularity)),
                 'allocation granularity')
    resources, buffers = [], []
    try:
        for _ in range(2):
            handle, address = pointer(), pointer()
            check_status(runtime.aclrtMallocPhysical(ctypes.byref(handle), granularity.value,
                                                    ctypes.byref(prop), 0), 'allocate physical memory')
            resources.append([handle, address, False])
            check_status(runtime.aclrtReserveMemAddress(ctypes.byref(address), granularity.value, 0, None, 0),
                         'reserve address')
            check_status(runtime.aclrtMapMem(address, granularity.value, 0, handle, 0), 'map memory')
            resources[-1][2] = True
            desc = shmem.BufferDesc()
            desc.addr, desc.size = address.value, granularity.value
            # Always hand over the allocation handle: without it SHMEM retains one
            # itself and releases it during finalize, after which the caller's own
            # aclrtFreePhysical fails with 507899 on some CANN releases.
            desc.optional_attr = shmem.BufferOptionalAttr()
            desc.optional_attr.mem_handle = handle.value
            buffers.append(desc)
        yield buffers, runtime
    finally:
        test_error = sys.exc_info()[1]
        cleanup_errors = []
        for handle, address, mapped in reversed(resources):
            try:
                if mapped:
                    check_status(runtime.aclrtUnmapMem(address), 'unmap memory')
                if address.value:
                    check_status(runtime.aclrtReleaseMemAddress(address), 'release address')
                check_status(runtime.aclrtFreePhysical(handle), 'free physical memory')
            except Exception as exc:
                cleanup_errors.append(f'buffer {address.value}: {exc}')
        if cleanup_errors:
            message = 'Buffer cleanup failed: ' + ' | '.join(cleanup_errors)
            if test_error is None:
                raise AssertionError(message)
            if hasattr(test_error, 'add_note'):
                test_error.add_note(message)
            else:
                print(message, file=sys.stderr)


def check_mpi_peer_mapping(allocation, communicator):
    from mpi4py import MPI

    world_rank = MPI.COMM_WORLD.Get_rank()
    rank = communicator.Get_rank()
    size = communicator.Get_size()
    assert size >= 2, 'MPI mapping test requires at least two PEs'
    peer = (rank + 1) % size
    expected = communicator.allgather(world_rank)[peer]
    runtime = ctypes.CDLL('libascendcl.so')
    memcpy = runtime.aclrtMemcpy
    memcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    memcpy.restype = ctypes.c_int
    value = ctypes.c_int(world_rank)
    width = ctypes.sizeof(value)
    check_status(memcpy(allocation, width, ctypes.byref(value), width, 1), 'write WORLD rank')
    communicator.Barrier()
    actual = ctypes.c_int(-1)
    peer_ptr = shmem.aclshmem_ptr(allocation, peer)
    status = memcpy(ctypes.byref(actual), width, peer_ptr, width, 2) if peer_ptr else None
    communicator.Barrier()
    assert peer_ptr, f'could not translate symmetric address for PE {peer}'
    check_status(status, 'read peer WORLD rank')
    assert actual.value == expected, f'PE {peer}: expected WORLD rank {expected}, got {actual.value}'


def run(mode, rank, nranks, device, communicator=None):
    from shmem import core
    from shmem.core.utils import AclshmemError

    attr = shmem.InitAttr()
    attr.my_pe, attr.n_pes, attr.local_mem_size = rank, nranks, HEAP_BYTES
    attr.ip_port = 'tcp://{}:{}'.format(os.environ.get('MASTER_ADDR', '127.0.0.1'),
                                      os.environ.get('SHMEM_INIT_TEST_PORT', '18761'))
    flags = shmem.InitMode.DEFAULT
    if mode == 'uid':
        uid = shmem.UniqueId()
        if rank == 0:
            check_status(shmem.aclshmemx_get_uniqueid(uid), 'get unique ID')
        payload = [uid.to_bytes() if rank == 0 else None]
        dist.broadcast_object_list(payload, src=0)
        uid = shmem.UniqueId.from_bytes(payload[0])
        check_status(shmem.aclshmemx_set_attr_uniqueid_args(rank, nranks, HEAP_BYTES, uid, attr), 'UID attributes')
        del uid
        gc.collect()
        flags = shmem.InitMode.UNIQUEID
    elif mode == 'mpi':
        from mpi4py import MPI
        attr.set_comm_args(MPI._addressof(communicator), communicator)
        flags = shmem.InitMode.MPI

    if mode == 'empty':
        status = shmem.aclshmemx_init_attr_with_buffers(flags, attr, [])
        assert status != 0, 'empty user-buffer sequence unexpectedly succeeded'
        # Complete collective rollback before retrying with a fresh bootstrap endpoint.
        dist.barrier()
        address, port = attr.ip_port.rsplit(':', 1)
        attr.ip_port = f'{address}:{int(port) + 1}'
        try:
            core.init_attr(attr, flags, [])
        except AclshmemError as exc:
            assert 'ret=' in str(exc)
        else:
            raise AssertionError('core discarded native initialization failure')
        return

    if mode == 'buffers':
        with mapped_buffers() as (buffers, runtime):
            # The native user-buffer initializer permits zero allocatable tail capacity.
            attr.local_mem_size = 0
            core.init_attr(attr, flags, buffers)
            try:
                for desc in buffers:
                    alias = shmem.aclshmemx_get_buffer_ptr(desc.addr)
                    assert alias != 0
                    assert shmem.aclshmemx_get_buffer_ptr(desc.addr + 32) == alias + 32
                    check_status(runtime.aclrtMemset(alias, desc.size, rank + 17, 32), 'write buffer alias')
                    result = (ctypes.c_ubyte * 32)()
                    check_status(runtime.aclrtMemcpy(result, 32, alias, 32, 2), 'read buffer alias')
                    assert bytes(result) == bytes([rank + 17]) * 32
                assert shmem.aclshmemx_get_buffer_ptr(0) == 0
                assert shmem.my_pe() == rank and shmem.pe_count() == nranks
            finally:
                core.finalize()
    else:
        core.init_attr(attr, flags)
        try:
            assert shmem.my_pe() == rank and shmem.pe_count() == nranks
            allocation = shmem.aclshmem_malloc(64)
            assert allocation != 0
            try:
                if mode == 'mpi' and nranks > 1:
                    check_mpi_peer_mapping(allocation, communicator)
            finally:
                shmem.aclshmem_free(allocation)
        finally:
            core.finalize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('default', 'uid', 'buffers', 'empty', 'mpi'), required=True)
    mode = parser.parse_args().mode
    if mode == 'mpi':
        from mpi4py import MPI
        if MPI.COMM_WORLD.Get_size() < 2:
            parser.error('MPI mode requires at least two WORLD ranks')
        # Exercise peer address translation with a nontrivial communicator rank order.
        comm = MPI.COMM_WORLD.Split(0, -MPI.COMM_WORLD.Get_rank())
        device = int(os.environ.get('MPI_LOCALRANKID', MPI.COMM_WORLD.Get_rank()))
        torch.npu.set_device(device)
        check_exports_and_owners()
        try:
            run(mode, comm.Get_rank(), comm.Get_size(), device, comm)
        finally:
            comm.Free()
        # Only one WORLD rank enters SHMEM here. Falling back to WORLD would
        # require the other rank to participate in the MPI bootstrap.
        if MPI.COMM_WORLD.Get_rank() == 0:
            run(mode, 0, 1, device, MPI.COMM_SELF)
            print('init alignment mpi subgroup: PASS', flush=True)
        MPI.COMM_WORLD.Barrier()
    else:
        device = int(os.environ.get('LOCAL_RANK', '0'))
        torch.npu.set_device(device)
        check_exports_and_owners()
        dist.init_process_group('gloo')
        try:
            run(mode, dist.get_rank(), dist.get_world_size(), device)
        finally:
            dist.destroy_process_group()
    print(f'init alignment {mode}: PASS', flush=True)


if __name__ == '__main__':
    main()
