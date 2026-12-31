# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Environment stage. Import snapshot validation or collection explicitly."""


def load_environment(source=None, *, device_ids=None):
    """Collect local facts or validate an independently supplied snapshot."""
    from .environment_json_validator import validate_environment
    if source is None:
        from .machine_environment_collector import collect_environment
        snapshot = collect_environment(device_ids=device_ids)
    else:
        from ..common import read_json
        snapshot = read_json(source)
    return validate_environment(snapshot)
