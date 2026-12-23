# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate the two-PE Atomic worker against its operation and staging limits."""
from ...common import configured_queues, require
from ...common.constants import ATOMIC_STAGING_BYTES, MTE_USER_UB_BYTES
from ..config_rules import validate_staging


def validate_config(raw):
    engine, case, measure = raw["engine"], raw["case_config"], raw["measurement"]
    resources, params = raw["resources"], raw["engine_config"]
    require(raw["launch"]["world_size"] == 2 and case["participants_list"] == [0, 1],
            "Atomic requires PE0 to PE1 in a two-PE WORLD")
    require(resources["cores"] == 1 and configured_queues(raw) == 1 and not params.get("udma_shared_jetty"),
            "Atomic requires one core and one private QP")
    require(raw["api_variant"] == "default" and params["mode"] == "plain" and resources["completion_every"] == 1,
            "Atomic requires the default API, plain mode and completion_every=1")
    require(engine != "mte" or case["atomic_operation"].split("_")[-1] not in ("and", "or", "xor"),
            "case_config.atomic_operation: MTE has no bitwise Atomic API")
    dtype = case["dtype"]
    if measure["atomic_mode"] == "lat":
        require(case["atomic_batch"] == 1 and (engine == "rdma" or dtype in ("uint32", "uint64")),
                "Atomic latency requires atomic_batch=1 and a supported integer dtype")
    else:
        require(dtype == "uint64" and measure["iterations"] == 1, "Atomic batch requires uint64 and iterations=1")
    validate_staging(resources, ATOMIC_STAGING_BYTES[engine], MTE_USER_UB_BYTES)
