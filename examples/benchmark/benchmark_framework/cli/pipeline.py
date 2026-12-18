# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Prepare raw or resolved inputs for Plan and the full run."""
from ..common import read_json, write_json


def prepare_plan(config_path, *, resolved_path, environment_path, environment_source,
                 build_dir=None, soc_type=None, rdma_backend=None):
    """Resolve and archive inputs, then freeze the Plan.

    The resolved artifact is saved before any environment read/collection so a
    later failure still leaves the validated request on disk.
    """
    from ..environment import load_environment
    from ..plan import create_plan
    from ..schema import load_resolved, resolve
    if config_path is None:
        resolved = load_resolved(resolved_path)
    else:
        resolved = resolve(read_json(config_path))
        write_json(resolved_path, resolved, replace=False)
    ranks = resolved["config"]["launch"]["rank_map"]
    snapshot = load_environment(environment_source, device_ids=[rank["device_id"] for rank in ranks])
    if environment_path is not None:
        write_json(environment_path, snapshot, replace=False)
    return create_plan(resolved, environment=snapshot, build_dir=build_dir,
                       soc_type=soc_type, rdma_backend=rdma_backend)
