#!/bin/bash
#---------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#---------------------------------------------------------------------------------------------------------
# Smoke test: install built wheel and verify basic functionality.
#
# Usage: bash tests/package_smoke/run_install_smoke.sh [wheel_path]
#   If wheel_path is omitted, auto-discovers dist/cann_shmem-*.whl in the project root.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." &>/dev/null && pwd)"

# ---------- locate wheel ----------
if [ $# -ge 1 ]; then
    WHEEL="$1"
else
    # auto-discover
    wheels=("$PROJECT_ROOT"/dist/cann_shmem-*.whl)
    if [ ! -f "${wheels[0]}" ]; then
        echo "[ERROR] No wheel found under $PROJECT_ROOT/dist/ (cann_shmem-*.whl)"
        exit 1
    fi
    WHEEL="${wheels[0]}"
fi

echo "===== Smoke test wheel: $WHEEL ====="

# ---------- Step 1: install wheel ----------
echo "===== [1/4] Installing wheel ====="
pip install --force-reinstall "$WHEEL"
echo "===== Installation done ====="

# ---------- Step 2: import shmem and native-backed subpackages ----------
echo "===== [2/4] Importing shmem modules ====="
python3 -c "
import shmem
print('shmem imported successfully')
"
python3 -c "
import shmem.core
assert shmem._NATIVE_LIBRARIES_LOADED, 'Native libraries were not preloaded before importing shmem.core'
print('shmem.core imported successfully (native libraries loaded)')
"
python3 -c "
import shmem.core.rma
assert shmem._NATIVE_LIBRARIES_LOADED, 'Native libraries were not preloaded before importing shmem.core.rma'
print('shmem.core.rma imported successfully (native libraries loaded)')
"
echo -n "  version: "
shmem-config --version
echo "===== Import OK ====="

# ---------- Step 3: shmem-config --backend ----------
echo "===== [3/4] shmem-config --backend ====="
backend=$(shmem-config --backend 2>&1)
echo "Backend: $backend"
echo "===== --backend OK ====="

# ---------- Step 4: shmem-config --diagnose ----------
echo "===== [4/4] shmem-config --diagnose ====="
diagnose_output=$(shmem-config --diagnose 2>&1)
echo "$diagnose_output"

# verify it's valid JSON
echo "$diagnose_output" | python3 -c "import sys,json; json.load(sys.stdin)" || {
    echo "[ERROR] shmem-config --diagnose did not produce valid JSON"
    exit 1
}
echo "===== --diagnose OK ====="

# ---------- verify key CLI entry-points ----------
echo "===== Bonus: verify --ldflags, --rpath, --include, --lib, --version ====="
for cmd in --ldflags --rpath --include --lib --version; do
    echo -n "  $cmd -> "
    shmem-config "$cmd"
done
echo "===== All CLI checks passed ====="

echo "===== Verify packaged headers ====="
python3 - <<'PY'
import shmem
import re
from pathlib import Path
from collections import deque

package_root = Path(shmem.__file__).resolve().parent
local_include_pattern = re.compile(r'^\s*#\s*include\s*"([^"\\]+)"', re.MULTILINE)
external_includes = {
    "acl/acl.h",
    "acl/acl_rt.h",
    "kernel_operator.h",
    "simt_api/asc_bf16.h",
    "simt_api/asc_fp16.h",
    "simt_api/asc_simt.h",
    "simt_api/device_functions.h",
    "sanitizer_report.h",
    "stdint.h",
    "utils/debug/asc_assert.h",
    "utils/debug/asc_printf.h",
}
pending = deque([package_root / "include" / "shmem.h"])
visited = set()
missing = set()

while pending:
    header = pending.popleft()
    if header in visited or not header.is_file():
        continue
    visited.add(header)
    for raw_include in local_include_pattern.findall(header.read_text(errors="replace")):
        include = Path(raw_include)
        candidates = (
            header.parent / include,
            package_root / "include" / include,
            package_root / "src" / include,
            package_root / "src" / "device_simt" / include,
            package_root / "src" / "device" / include,
            package_root / "src" / "host_device" / include,
            package_root / include,
        )
        resolved = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
        if resolved is None:
            if raw_include not in external_includes:
                missing.add(raw_include)
            continue
        if resolved.is_relative_to(package_root) and resolved.suffix in {".h", ".hpp"}:
            pending.append(resolved)

if missing:
    raise SystemExit(f"Unresolved local includes in packaged headers: {sorted(missing)}")
if not visited:
    raise SystemExit("No packaged headers were traversed from include/shmem.h")
print(f"Verified {len(visited)} packaged headers and their local includes")
PY
echo "===== Headers OK ====="

echo "===== SMOKE TEST PASSED ====="
