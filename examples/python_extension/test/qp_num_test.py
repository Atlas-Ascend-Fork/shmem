# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Python regression tests for aclshmemx_set_qp_num."""
import os
import re

import torch
import torch.distributed as dist
import torch_npu
import shmem as ash
from shmem._soc import select_backend


G_IP_PORT = "tcp://127.0.0.1:8669"
LOCAL_MEM_SIZE = 1024 * 1024 * 1024
MAX_QP_NUM = 56
MAX_AIV_PER_NPU = 72


def assert_nonzero(ret, description):
    if ret == 0:
        raise ValueError(f"[ERROR] {description} unexpectedly succeeded")


def has_rdma_v2_backend():
    """Match the runtime backend detection used by rdma_perftest/run.sh."""
    drivers = os.environ.get("IBV_EXTEND_DRIVERS", "")
    return bool(
        re.search(r"xscale|libxscale_nda\.so", drivers, re.IGNORECASE)
        or re.search(r"hns.*1825|libhrn5-rdma", drivers, re.IGNORECASE)
    )


def run_sparse_qp_config_value_tests():
    """Ownership and integer validation do not require an initialized engine."""
    source = [[0], [9]]
    config = ash.UdmaQpConfig(qp_bitmap=source,
                              qp_net_layer=[ash.NetLayer.DEFAULT] * 4)
    source[1][0] = 1
    assert config.qp_bitmap == [[0], [9]]
    copied = config.qp_bitmap
    copied[1][0] = 3
    assert config.qp_bitmap == [[0], [9]]
    config.qp_bitmap = copied
    assert config.qp_bitmap == [[0], [3]]
    runtime = ash.RuntimeConfig()
    runtime.udma_qp_num = 4
    runtime.udma_qp_config = config
    attr = ash.InitAttr()
    attr.runtime_config = runtime
    config.qp_bitmap = [[0], [1]]
    assert attr.runtime_config.udma_qp_config.qp_bitmap == [[0], [1]]
    assert attr.runtime_config.udma_qp_num == 4
    for invalid in ([[0], [-1]], [[0], [1 << 64]], [[0], [1, 2]]):
        try:
            config.qp_bitmap = invalid
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid bitmap was accepted")
    for invalid in ([-1], [1 << 32], [1.5]):
        try:
            config.qp_net_layer = invalid
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid layer element was accepted")
    config.qp_bitmap = None
    config.qp_net_layer = None
    assert config.qp_bitmap is None and config.qp_net_layer is None
    runtime.rdma_qp_config = ash.RdmaQpConfig(qp_bitmap=[[0], [1]])
    assert runtime.rdma_qp_config.qp_bitmap == [[0], [1]]


def run_sparse_instance_tests(engine, field, config_class):
    """Optional real-backend regression: A remains selected while B inherits preset 8."""
    rank, ranks = dist.get_rank(), dist.get_world_size()
    os.environ.setdefault("SHMEM_INSTANCE_PORT_RANGE", "27000:28023")
    assert ash.aclshmemx_set_qp_num(engine, 8) == 0
    live = []

    def make_attr(instance, count, mask, empty=False):
        attr = ash.InitAttr()
        attr.instance_id = instance
        attr.my_rank, attr.n_ranks = rank, ranks
        attr.local_mem_size = LOCAL_MEM_SIZE
        attr.ip_port = "tcp://127.0.0.1:0"
        attr.option_attr.data_op_engine_type = engine
        setattr(attr.runtime_config, f"{field}_qp_num", count)
        config = config_class() if empty else config_class(
            qp_bitmap=[[0 if peer == rank else mask] for peer in range(ranks)])
        setattr(attr.runtime_config, f"{field}_qp_config", config)
        return attr

    try:
        assert ash.aclshmem_init(make_attr(1, 4, 5)) == 0
        live.append(1)
        for empty in (True, False):
            assert ash.aclshmemx_instance_ctx_set(1) == 0
            assert ash.aclshmem_init(make_attr(2, 0, 0x81, empty)) == 0
            live.append(2)
            for instance, expected in ((2, 8), (1, 4), (2, 8)):
                assert ash.aclshmemx_instance_ctx_set(instance) == 0
                assert ash.aclshmemx_get_qp_num(engine) == (0, expected)
            assert ash.aclshmemx_finalize(2) == 0
            live.remove(2)
            assert ash.aclshmemx_instance_ctx_set(1) == 0
            assert ash.aclshmemx_get_qp_num(engine) == (0, 4)
    finally:
        for instance in reversed(live):
            ash.aclshmemx_finalize(instance)


def run_qp_num_tests():
    run_sparse_qp_config_value_tests()
    pe = dist.get_rank()

    config = ash.RuntimeConfig()
    for field in ("sdma_qp_num", "udma_qp_num", "rdma_qp_num"):
        if getattr(config, field) != 0:
            raise ValueError(f"[ERROR] {field} must default to inheritance")
        setattr(config, field, 4)
        if getattr(config, field) != 4:
            raise ValueError(f"[ERROR] {field} round trip failed")
        setattr(config, field, 0)
    status, preset = ash.aclshmemx_get_qp_num(ash.OpEngineType.SDMA)
    if status != 0 or preset < 1:
        raise ValueError(f"[ERROR] preset query failed: {(status, preset)}")

    # This also verifies the package-level lazy export and pybind symbol.
    if not callable(ash.aclshmemx_set_qp_num):
        raise ValueError("[ERROR] aclshmemx_set_qp_num is not exported")

    is_ascend950 = select_backend() == "950"
    rdma_v2_enabled = is_ascend950 and has_rdma_v2_backend()

    # Unsupported engines and values must be rejected before initialization.
    assert_nonzero(ash.aclshmemx_set_qp_num(ash.OpEngineType.MTE, 1), "MTE QP configuration")
    # SDMA is supported with range [1, min(vector-core count, ACLSHMEM_MAX_AIV_PER_NPU)].
    assert_nonzero(ash.aclshmemx_set_qp_num(ash.OpEngineType.SDMA, 0), "zero SDMA QP configuration")
    assert_nonzero(
        ash.aclshmemx_set_qp_num(ash.OpEngineType.SDMA, MAX_AIV_PER_NPU + 1),
        "out-of-range SDMA QP configuration",
    )
    ret = ash.aclshmemx_set_qp_num(ash.OpEngineType.SDMA, 1)
    if ret != 0:
        raise ValueError(f"[ERROR] valid SDMA qp_num=1 failed: {ret}")
    if is_ascend950:
        assert_nonzero(ash.aclshmemx_set_qp_num(ash.OpEngineType.UDMA, 0), "zero QP configuration")
        assert_nonzero(
            ash.aclshmemx_set_qp_num(ash.OpEngineType.UDMA, MAX_QP_NUM + 1),
            "out-of-range QP configuration",
        )
        for qp_num in (1, MAX_QP_NUM):
            ret = ash.aclshmemx_set_qp_num(ash.OpEngineType.UDMA, qp_num)
            if ret != 0:
                raise ValueError(f"[ERROR] valid UDMA qp_num={qp_num} failed: {ret}")
    else:
        print(f"pe[{pe}]: [SKIP] UDMA QP tests require Ascend950")

    if rdma_v2_enabled:
        for qp_num in (1, MAX_QP_NUM):
            ret = ash.aclshmemx_set_qp_num(ash.OpEngineType.ROCE, qp_num)
            if ret != 0:
                raise ValueError(f"[ERROR] valid ROCE qp_num={qp_num} failed: {ret}")
    else:
        assert_nonzero(
            ash.aclshmemx_set_qp_num(ash.OpEngineType.ROCE, 1),
            "ROCE QP configuration without an Ascend950 RDMA v2 backend",
        )

    # Use MTE for initialization so this regression test does not require a
    # UDMA data transfer; the process-wide QP setting is frozen nevertheless.
    ret = ash.set_conf_store_tls(False, "")
    if ret != 0:
        raise ValueError(f"[ERROR] set_conf_store_tls failed: {ret}")
    attributes = ash.InitAttr()
    attributes.my_rank = pe
    attributes.n_ranks = dist.get_world_size()
    attributes.local_mem_size = LOCAL_MEM_SIZE
    attributes.ip_port = G_IP_PORT
    attributes.option_attr.data_op_engine_type = ash.OpEngineType.MTE
    attributes.runtime_config = config
    attributes.runtime_config.udma_qp_num = 2
    ret = ash.aclshmem_init(attributes)
    if ret != 0:
        raise ValueError(f"[ERROR] aclshmem_init failed: {ret}")

    try:
        status, _ = ash.aclshmemx_get_qp_num(ash.OpEngineType.SDMA)
        assert_nonzero(status, "query for an engine not enabled by initialization")
        assert_nonzero(
            ash.aclshmemx_set_qp_num(ash.OpEngineType.SDMA, 1),
            "QP configuration after initialization",
        )
    finally:
        ret = ash.aclshmem_finalize()
        if ret != 0:
            raise ValueError(f"[ERROR] finalize failed: {ret}")

    status, preset = ash.aclshmemx_get_qp_num(ash.OpEngineType.SDMA)
    if status != 0 or preset != 1:
        raise ValueError(f"[ERROR] preset reset failed: {(status, preset)}")

    # Positive binding coverage: copy assignment and nested mutation must both reach native init.
    for preset, requested in ((1, 2), (2, 0)):
        ret = ash.aclshmemx_set_qp_num(ash.OpEngineType.SDMA, preset)
        if ret != 0:
            raise ValueError(f"[ERROR] SDMA preset failed: {ret}")
        attributes.option_attr.data_op_engine_type = ash.OpEngineType.SDMA
        config.sdma_qp_num = requested if requested != 0 else 1
        attributes.runtime_config = config
        if requested == 0:
            # Leave the copied value different so this round checks nested mutation.
            attributes.runtime_config.sdma_qp_num = 0
        ret = ash.aclshmem_init(attributes)
        if ret != 0:
            raise ValueError(f"[ERROR] SDMA initialization failed: {ret}")
        try:
            result = ash.aclshmemx_get_qp_num(ash.OpEngineType.SDMA)
            if result != (0, 2):
                raise ValueError(f"[ERROR] effective SDMA count failed: {result}")
            status, _ = ash.aclshmemx_get_qp_num(ash.OpEngineType.UDMA)
            assert_nonzero(status, "disabled UDMA query")
        finally:
            ret = ash.aclshmem_finalize()
            if ret != 0:
                raise ValueError(f"[ERROR] SDMA finalize failed: {ret}")
        result = ash.aclshmemx_get_qp_num(ash.OpEngineType.SDMA)
        if result != (0, 1):
            raise ValueError(f"[ERROR] SDMA preset reset failed: {result}")

    status, preset = ash.aclshmemx_get_qp_num(ash.OpEngineType.SDMA)
    if status != 0 or preset != 1:
        raise ValueError(f"[ERROR] preset reset failed: {(status, preset)}")

    print(f"pe[{pe}]: qp_num_test passed")


if __name__ == "__main__":
    local_pe = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl", rank=local_pe)
    run_qp_num_tests()
    # Explicitly opt in only on a backend supported by the environment.
    sparse_backend = os.environ.get("SHMEM_TEST_SPARSE_BACKEND", "")
    if sparse_backend == "udma":
        raise ValueError("Explicit UDMA bitmaps are not supported")
    elif sparse_backend == "rdma":
        run_sparse_instance_tests(ash.OpEngineType.ROCE, "rdma", ash.RdmaQpConfig)
    print("qp_num_test.py running success!")
