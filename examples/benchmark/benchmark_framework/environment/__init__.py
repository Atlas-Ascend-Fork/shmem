# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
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
