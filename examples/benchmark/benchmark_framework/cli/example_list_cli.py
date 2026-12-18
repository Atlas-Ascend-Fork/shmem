# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Adapted from the original benchmark by huangxiaolan.
"""List request examples shipped with this checkout; this is not a device capability probe."""

from ..common import read_json
from ..common.project_paths import CONFIG_ROOT


def list_examples():
    directory = CONFIG_ROOT / 'examples'
    for path in sorted(directory.glob('*.json')):
        config = read_json(path)
        print(f"{path.name}: case={config['case']}, engine={config['engine']}, operation={config['operation']}")
    return 0
