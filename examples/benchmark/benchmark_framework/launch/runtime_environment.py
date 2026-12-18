# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Restore recorded toolchain and communication settings for native processes."""
import os
from ..common import COMMUNICATION_VARIABLES
from ..plan.build.spec import binary_path


def build_runtime_environment(plan):
    """Return explicit overrides only; never serialize the entire shell environment."""
    home = plan["build"]["cann_home"]
    host = plan["environment"]["host"]
    hdk_source = plan["environment"]["software"].get("hdk", {}).get("source")
    directory = binary_path(plan["build"]).parent.parent
    path = type(directory)
    driver_home = path(hdk_source).parent if hdk_source else path("/usr/local/Ascend/driver")
    library_dirs = [str(directory / "lib")]
    library_dirs += [str(path(home) / "lib64"), str(driver_home / "lib64/driver")]
    # Saved extra paths may include provider libraries. Build outputs take precedence.
    library_dirs += [item for item in (host.get("ld_library_path") or "").split(":") if item]
    result = {"ASCEND_HOME_PATH": home, "ASCEND_TOOLKIT_HOME": home,
              "ASCEND_RT_VISIBLE_DEVICES": host.get("ascend_rt_visible_devices"),
              "LD_LIBRARY_PATH": ":".join(dict.fromkeys(library_dirs))}
    communication = host.get("communication_environment", {})
    result.update({name: communication.get(name) for name in COMMUNICATION_VARIABLES})
    return result


def apply_environment(overrides):
    """Return the child environment and just the effective, recorded overrides."""
    env = os.environ.copy()
    for key, value in overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    key = "LD_LIBRARY_PATH"
    if key in overrides and overrides[key] is not None:
        paths = (overrides[key] + ":" + os.environ.get(key, "")).split(":")
        env[key] = ":".join(dict.fromkeys(p for p in paths if p))
    return env, {name: env.get(name) for name in overrides}
