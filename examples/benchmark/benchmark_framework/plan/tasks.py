# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Decode the frozen grid in point order. A failed check stops its dependent trials."""
from ..common import UDMA_SELECTOR_FIELDS, p2p_attributes, supports_p2p_shared_jetty
from ..common.buffer_layout import p2p_buffer_layout
from ..common.p2p_schedule import p2p_result_schedule, p2p_schedule


def _p2p(config, layout, check):
    attrs = p2p_attributes(config)
    case, engine = config["case_config"], config["engine_config"]
    schedule = p2p_schedule(config, check, attrs)
    fields = dict(cores=attrs["cores"], qp_per_peer=attrs["qp_per_peer"], mode=attrs["submit_kind"],
                  size_scope=case["size_scope"],
                  warmup_iterations=0 if check else config["measurement"]["warmup"],
                  correctness_epochs=schedule["logical_rounds"] if check else 0,
                  schedule=p2p_result_schedule(attrs, schedule))
    if layout["qp"]:
        fields["qp_plan"] = layout["qp"]
    if attrs["backend"] == "udma":
        fields.update({k: engine[k] for k in UDMA_SELECTOR_FIELDS})
    if supports_p2p_shared_jetty(config, attrs):
        fields["udma_shared_jetty"] = engine["udma_shared_jetty"]
    if attrs["protocol"] == "relay":
        fields["relay_pe"], = set(case["participants_list"]) - set(case["pairs"][0])
    return attrs["operation"], fields


def sizes(config):
    return config["case_config"]["sizes_bytes"]


def tasks(plan):
    config, layout = plan["config"], plan["layout"]
    phases = [True, False] if config["validation"]["mode"] == "full" else [False]
    templates = [_p2p(config, layout, check) for check in phases]
    for index, size in enumerate(sizes(config)):
        point = layout["points"][index]
        for check, (op, fields) in zip(phases, templates):
            fields = dict(fields, requested_size_bytes=size)
            if "core_offset_bytes" in point:
                fields["core_offset_bytes"] = point["core_offset_bytes"]
                fields["schedule"] = dict(fields["schedule"], **p2p_buffer_layout(config, point, check=check))
            phase = "correctness" if check else "measurement"
            for trial in [None] if check else range(config["measurement"]["repetitions"]):
                key = f"p{index}.check" if check else f"p{index}.t{trial}"
                yield dict(id=key, point=index, trial=trial, phase=phase, operation=op,
                           size=point["size_bytes"], execution=fields)
