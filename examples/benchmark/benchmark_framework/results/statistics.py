# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Statistics are computed on trial metrics, never on pooled bytes/time."""
import math
import statistics


def describe(values):
    if not values:
        return dict(n=0, median=None, min=None, max=None, mean=None, stddev=None, cv_pct=None,
                    q1=None, q3=None)
    ordered = sorted(values)
    def quantile(q):
        at = (len(ordered)-1)*q
        lo, hi = math.floor(at), math.ceil(at)
        return ordered[lo] + (ordered[hi]-ordered[lo])*(at-lo)
    mean = statistics.mean(values)
    sd = statistics.pstdev(values) if len(values) > 1 else None
    return dict(n=len(values), median=statistics.median(values), min=min(values), max=max(values),
                mean=mean, stddev=sd, cv_pct=sd/abs(mean)*100 if sd is not None and mean else None,
                q1=quantile(.25), q3=quantile(.75))
