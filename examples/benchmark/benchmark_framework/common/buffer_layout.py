# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""The suite's plan_buffers layout and SHMEM limits on its 64-bit host targets."""
from . import require
from .constants import CACHE_LINE, HEAP_REQUEST_GRANULARITY_BYTES, MAX_LOCAL_SIZE, UINT64_MAX


def align_up(size, alignment):
    return (size + alignment - 1) // alignment * alignment


def check_arena_budget(arena, budget, where):
    heap = align_up(arena, HEAP_REQUEST_GRANULARITY_BYTES)
    # Every intermediate offset and span is bounded by heap for positive regions.
    require(heap <= UINT64_MAX, f"{where}: aligned SHMEM heap {heap} B exceeds uint64/size_t {UINT64_MAX}")
    require(arena <= budget, f"{where}: arena needs {arena} B, resources.max_arena_bytes={budget} B")
    require(heap <= MAX_LOCAL_SIZE,
            f"{where}: arena {arena} B needs an aligned SHMEM heap of {heap} B, limit {MAX_LOCAL_SIZE} B")


def check_buffer_budget(dst, src, results, budget, where):
    src_off = align_up(dst, CACHE_LINE)
    arena = align_up(src_off + src, CACHE_LINE) + results
    check_arena_budget(arena, budget, where)


def p2p_buffer_layout(config, point, *, check):
    """Symmetric span for ordinary P2P, a budget floor for Host-specific paths."""
    cores = config["resources"]["cores"]
    span = point["size_bytes"] + cores * point.get("core_offset_bytes", 0)
    stride = 0
    if check:
        validation = config["validation"]
        stride = align_up(span + 1, CACHE_LINE)
        span = CACHE_LINE + min(validation["correctness_iterations"], validation["window_epochs"]) * stride
    timing = config["launch"]["world_size"] * cores * CACHE_LINE
    return dict(slot_stride_bytes=stride, signal_offset_bytes=0, arena_bytes=2 * align_up(span, CACHE_LINE) + timing)
