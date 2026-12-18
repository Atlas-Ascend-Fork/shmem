# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Fill a fixed template; output needs neither HTTP nor external assets."""
import json
from pathlib import Path
from ..common import atomic_output, require

ASSETS = Path(__file__).with_name('assets')


def _safe_integers(value):
    if type(value) is int and abs(value) > 2**53-1:
        return str(value)
    if isinstance(value, dict):
        return {key: _safe_integers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe_integers(item) for item in value]
    return value


def render_html(model, output):
    output = Path(output)
    require(not output.exists(), 'report output already exists')
    data = json.dumps(_safe_integers(model), ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    data = data.replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
    data = data.replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    template = (ASSETS/'report.template.html').read_text(encoding='utf-8')
    # Replace data last so placeholder-like strings in logs cannot become code.
    template = template.replace('/* REPORT_STYLE */', (ASSETS/'report.css').read_text(encoding='utf-8'))
    template = template.replace('/* REPORT_SCRIPT */', (ASSETS/'report.js').read_text(encoding='utf-8'))
    template = template.replace('__REPORT_DATA_JSON__', data)
    with atomic_output(output) as stream:
        stream.write(template)
