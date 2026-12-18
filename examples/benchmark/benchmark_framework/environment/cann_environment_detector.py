# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Identify the selected CANN installation from explicit variables or the active compiler."""
import os
import re
import shutil
from pathlib import Path


def cann_version(home):
    """Match CMake's first existing version.info, including an unreadable or invalid one."""
    evidence = []
    for name in ('opp/version.info', 'version.info'):
        path = Path(home) / name
        if path.exists():
            try:
                text = path.read_text(encoding='utf-8', errors='replace')
            except OSError:
                text = ''
            match = re.search(r'Version="?([0-9]+\.[0-9]+\.[0-9]+)', text)
            evidence.append(dict(source=str(path), version=match[1] if match else None))
    selected = evidence[0] if evidence else dict(source=None, version=None)
    if len(evidence) == 2 and evidence[1]['version'] != selected['version']:
        selected['alternate'] = evidence[1]
    return selected


def collect_cann_environment():
    home, home_source = None, None
    for name in ('ASCEND_HOME_PATH', 'ASCEND_TOOLKIT_HOME'):
        value = os.environ.get(name, '').strip()
        if value:
            home, home_source = value, name
            break
    version = None
    if home is None:
        # Only the compiler actually selected by PATH is evidence. Do not choose
        # another installed SDK or an old environment.json's cached version.
        compiler = shutil.which('bisheng', path=os.environ['PATH']) if os.environ.get('PATH') else None
        if compiler:
            binary = Path(compiler).resolve()
            home = str(binary.parent.parent)
            # Some SDK bin entries point into a compiler subdirectory. Prefer
            # an ancestor with version evidence and the same public bin/bisheng.
            for candidate in binary.parents:
                entry = candidate / 'bin/bisheng'
                if entry.is_file() and entry.resolve() == binary:
                    found = cann_version(candidate)
                    if found['source'] is not None:
                        version, home = found, str(candidate)
                        break
            home_source = 'PATH:bisheng'
    if version is None:
        # No ancestor carried a version; read it from the real compiler home.
        version = cann_version(home) if home else dict(source=None, version=None)
    version.update(home=home, home_source=home_source)
    return version
