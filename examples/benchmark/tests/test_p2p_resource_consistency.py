# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare the Python planner with the native P2P helpers offline using a C++17 compiler."""
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from benchmark_framework.common import BenchmarkError, read_json
from benchmark_framework.common.p2p_qp_layout import aggregate_staging_bytes, qp_plan
from benchmark_framework.schema import resolve


def _check_native(assertions):
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "check.cpp"
        source.write_text('#include "p2p_qp_layout.h"\n' + "\n".join(assertions) + "\n", encoding="utf-8")
        subprocess.run([*compiler, "-std=c++17", "-I", str(ROOT / "suite"), "-c", str(source),
                        "-o", str(source.with_suffix(".o"))], check=True)


class P2PResourceConsistency(unittest.TestCase):
    def test_qp_workspace(self):
        raw = read_json(ROOT / "config/examples/p2p_udma_multi_qp_3c8q.json")
        assertions = []
        for capacity, expected in [(1536, [512, 768, 512]), (1504, [448, 704, 448])]:
            raw["resources"]["ub_bytes_per_owner"] = capacity
            config = resolve(raw)["config"]
            strides = qp_plan(config)["workspace_bytes_per_qp_by_core"]
            self.assertEqual(strides, expected)
            for qps, stride in zip(config["engine_config"]["core_qp_map"], strides):
                assertions.append(f"static_assert(p2p_qp_workspace_stride({capacity}, {len(qps)}) == {stride});")
        _check_native(assertions)

    def test_rdma_aggregate(self):
        raw = read_json(ROOT / "config/examples/p2p_rdma.json")
        raw["engine_config"]["mode"] = "aggregate"
        # Raise the default 64 KiB ceiling so the batch limit can be tested independently.
        raw["resources"].update(cores=1, max_ub_bytes_per_owner=131136)
        required = aggregate_staging_bytes("rdma", 1023)
        self.assertEqual(required, 131008)
        # The native helper accepts byte counts. Python requires 32-byte aligned capacities.
        assertions = [f"static_assert(!p2p_rdma_aggregate_budget_fits(1023, {required - 1}));"]
        for batch, capacity, fits in [(511, 65472, True), (512, 65536, False),
                                      (1023, required, True), (1023, required - 32, False), (1024, 131136, False)]:
            raw["resources"].update(completion_every=batch, ub_bytes_per_owner=capacity)
            raw["measurement"].update(iterations=batch, warmup=batch)
            with self.subTest(batch=batch, capacity=capacity):
                if fits:
                    resolve(raw)
                else:
                    with self.assertRaisesRegex(BenchmarkError, "RDMA aggregate"):
                        resolve(raw)
            native = f"p2p_rdma_aggregate_budget_fits({batch}, {capacity})"
            assertions.append(f"static_assert({native} == {str(fits).lower()});")
        _check_native(assertions)


if __name__ == "__main__":
    unittest.main()
