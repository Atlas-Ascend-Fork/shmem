# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Read a software version and the path to its evidence."""
import re
from pathlib import Path


def read_software_version(paths):
    for path in paths:
        try:
            contents = Path(path).read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if contents:
            match = re.search(r"^(?:version|toolkit_upgrade_version)\s*[:=]\s*[\[\"']?([^\s\]\"']+)",
                              contents, re.I | re.M)
            if match:
                return {"version": match[1], "source": str(path)}
    return {"version": None, "source": None}
