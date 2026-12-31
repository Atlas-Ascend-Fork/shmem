# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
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
