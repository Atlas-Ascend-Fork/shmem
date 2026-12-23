# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Dispatch requests after JSON Schema validation."""
from .atomic_config_validator import validate_config as validate_atomic
from .direct_config_rules import validate_direct
from .p2p_config_validator import validate_config as validate_p2p

CASES = {
    "atomic": validate_atomic,
    "p2p": validate_p2p,
    "broadcast": validate_direct,
    "incast": validate_direct,
    "alltoall": validate_direct,
}
