# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Run against an installed SHMEM wheel on two local NPU devices."""

import argparse
import ctypes
import multiprocessing as mp


NOT_INITED = -5
NOT_SUPPORTED = -100
HEAP_BYTES = 64 * 1024 * 1024


def check_status(status, operation):
    assert status == 0, f"{operation}: {status}"


def worker(rank, first_npu, peer, rendezvous):
    import shmem

    for name in ("aclshmemx_abort", "aclshmemx_resume", "ResumeMode"):
        assert name in shmem.__all__
    assert int(shmem.ResumeMode.KEEP_LINK) == 0
    assert int(shmem.ResumeMode.RECONNECT) == 1
    assert shmem.aclshmemx_abort() == NOT_INITED
    assert shmem.aclshmemx_resume(shmem.ResumeMode.RECONNECT) == NOT_INITED
    try:
        shmem.aclshmemx_resume(None)
    except TypeError:
        pass
    else:
        raise AssertionError("resume accepted an invalid mode")

    acl = ctypes.CDLL("libascendcl.so")
    device = first_npu + rank
    check_status(acl.aclInit(None), "aclInit")
    check_status(acl.aclrtSetDevice(device), "aclrtSetDevice")
    check_status(shmem.aclshmemx_set_conf_store_tls(False, ""), "disable TLS")

    def initialize():
        if rank == 0:
            uid = shmem.UniqueId()
            check_status(shmem.aclshmemx_get_uniqueid(uid), "get UID")
            peer.send_bytes(uid.to_bytes())
        else:
            uid = shmem.UniqueId.from_bytes(peer.recv_bytes())
        attr = shmem.InitAttr()
        check_status(shmem.aclshmemx_set_attr_uniqueid_args(rank, 2, HEAP_BYTES, uid, attr), "set attributes")
        attr.option_attr.data_op_engine_type = shmem.OpEngineType.MTE
        check_status(shmem.aclshmemx_init_attr(shmem.InitMode.UNIQUEID, attr), "init")
        check_status(shmem.aclshmemx_instance_ctx_set(0), "select instance")

    initialize()
    ptr = shmem.aclshmem_malloc(64)
    acl.aclrtMemset.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t]
    acl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    check_status(acl.aclrtMemset(ptr, 64, rank + 1, 64), "fill symmetric allocation")
    shmem.aclshmem_barrier_all()
    check_status(shmem.aclshmemx_resume(shmem.ResumeMode.RECONNECT), "RECONNECT")
    data = ctypes.create_string_buffer(64)
    check_status(acl.aclrtMemcpy(data, 64, ptr, 64, 2), "read symmetric allocation")
    assert data.raw == bytes([rank + 1]) * 64
    shmem.aclshmem_barrier_all()
    shmem.aclshmem_free(ptr)
    check_status(shmem.aclshmem_finalize(), "finalize resumed instance")
    rendezvous.wait()

    initialize()
    assert shmem.aclshmemx_resume(shmem.ResumeMode.KEEP_LINK) == NOT_SUPPORTED
    check_status(shmem.aclshmem_finalize(), "finalize rejected instance")
    rendezvous.wait()

    initialize()
    shmem.aclshmem_barrier_all()
    rendezvous.wait()
    # Rank 0 must complete abort before rank 1 enters it, proving the local semantics.
    if rank == 1:
        rendezvous.wait()
    check_status(shmem.aclshmemx_abort(), "abort")
    if rank == 0:
        rendezvous.wait()
    assert shmem.aclshmemx_init_status() == shmem.InitStatus.NOT_INITIALIZED
    assert shmem.aclshmemx_abort() == NOT_INITED
    rendezvous.wait()
    check_status(acl.aclrtResetDevice(device), "aclrtResetDevice")
    check_status(acl.aclFinalize(), "aclFinalize")
    print(f"PE {rank}: Python recovery APIs passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-npu", type=int, default=0)
    args = parser.parse_args()
    ctx = mp.get_context("spawn")
    rendezvous = ctx.Barrier(2, timeout=90)
    peers = ctx.Pipe()
    children = [ctx.Process(target=worker, args=(rank, args.first_npu, peers[rank], rendezvous)) for rank in range(2)]
    try:
        for child in children:
            child.start()
        for child in children:
            child.join(120)
        assert all(child.exitcode == 0 for child in children), [child.exitcode for child in children]
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join()
        for peer in peers:
            peer.close()


if __name__ == "__main__":
    main()
