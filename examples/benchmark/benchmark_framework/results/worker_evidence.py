# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check Atomic readback evidence against the frozen point."""
from ..common import DTYPE_BYTES, require
from .result_parser import expect_counts, expect_fields


def _last_old_bits(op, batch, iterations, dtype):
    """PE0 observes the last slot after all preceding groups, as in atomic_host.cpp."""
    previous = iterations - 1
    if op in ("swap", "compare_swap"):
        value = 1 if previous else batch + 1
    elif op in ("fetch_inc", "fetch_add"):
        value = batch + previous
    elif op == "fetch_and":
        value = 2 * batch - 1 - int(previous > 0)
    elif op == "fetch_or":
        value = 2 * batch + int(previous > 0)
    elif op == "fetch_xor":
        value = batch ^ (previous % 2)
    else:  # fetch
        value = batch
    return value % (1 << (8 * DTYPE_BYTES[dtype]))


def atomic(row):
    ex, details = row["execution"], row["details"]
    op, engine, issuer = row["operation"], row["engine"], row["rank"] == 0
    returning = op.startswith("fetch") or op in ("swap", "compare_swap")
    posted = engine == "mte" or (engine == "udma" and op in ("inc", "add")) or (engine == "rdma" and not returning)
    policy = (("roce" if engine == "rdma" else engine) + "_group_quiet") if posted else "primitive_internal"
    expect_fields(ex, subbackend={"rdma": "XSCALE", "udma": "direct", "mte": "native"}[engine],
                  peer=1, qp_per_peer=1, api_variant="default",
                  completion_policy=policy, api="aclshmem_benchmark_atomic_" + op)
    if issuer and returning:
        expect_fields(details, last_old_bits=_last_old_bits(op, ex["batch"], ex["iterations"], row["dtype"]))
    else:
        require("last_old_bits" not in details, "unexpected Atomic old value")
    groups = ex["iterations"] if issuer else 0
    expect_fields(details, completed_groups=groups, has_old=issuer and returning,
                  checked_batch_slots=0 if issuer else ex["batch"], checked_guard_bytes=0)
    expect_fields(row["validation"], status="pass", checked_messages=0, checked_bytes=0, failures=0)
    if row["phase"] == "measurement":
        expect_fields(details, sample_index=0)
        expect_counts(row["counts"], scope="per_pe", interval="measurement", source="completed_groups",
                      atomic_operations=groups * ex["batch"], quiet_calls=groups if posted else 0,
                      data_rma_calls=0, issued_rma_bytes=0, sync_calls=0, barrier_calls=0, preload_rma_calls=0)
    else:
        require(row["counts"] is None, "invalid Atomic correctness counts")
