#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

if [[ $# -lt 4 || ! -x "$1" || ! "$2" =~ ^[0-9]+$ || ! "$3" =~ ^[0-9]+$ || "$2" == "$3" ]]; then
    echo "Usage: bash $0 WORKER DEVICE0 DEVICE1 NEW_LOG_DIR [--backend BACKEND] [--size SIZE_BYTES] [--cores CORES] [--core-offset-bytes GAP_BYTES]" >&2
    exit 2
fi
worker=$1
devices=("$2" "$3")
logs=$4
shift 4

backend=mte
size_bytes=4096
cores=1
core_offset_bytes=0
while (( $# >= 2 )); do
    case "$1" in
        --backend) backend=$2 ;;
        --size) size_bytes=$2 ;;
        --cores) cores=$2 ;;
        --core-offset-bytes) core_offset_bytes=$2 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift 2
done
if (( $# )); then
    echo "Missing value for $1" >&2
    exit 2
fi
if [[ ! $backend =~ ^(mte|sdma|udma|rdma)$ || ! $size_bytes =~ ^[1-9][0-9]*$ ||
      ! $cores =~ ^[1-9][0-9]*$ || ! $core_offset_bytes =~ ^[0-9]+$ ]]; then
    echo "Use --backend mte|sdma|udma|rdma, positive --size and --cores, and a nonnegative --core-offset-bytes" >&2
    exit 2
fi
mkdir -- "$logs"

"$worker" --native-features > "$logs/features.txt"
read -r case_feature backend_feature soc_feature variant < "$logs/features.txt"
if [[ $case_feature != case=p2p || $backend_feature != "backend=$backend" ||
      ! $soc_feature =~ ^soc=Ascend(950|910B)$ ]]; then
    echo "Expected a P2P $backend worker for Ascend950 or Ascend910B (see $logs/features.txt)" >&2
    exit 1
fi

operation=put
qp_per_peer=$cores
udma_args=()
qp_contract="p2p_execution_contract=qp-map-v3 compiled_channel=gm,multi_qp"
case "$backend:$variant" in
    mte:) qp_per_peer=1 ;;
    sdma:"$qp_contract")
        if [[ $soc_feature == soc=Ascend950 ]]; then
            operation=get
        fi
        ;;
    udma:"$qp_contract") udma_args=(--udma-wqe-pipe mte3 --udma-order no --udma-fence 0) ;;
    rdma:"rdma_backend=XSCALE $qp_contract"|rdma:"rdma_backend=HNS_1825 $qp_contract") ;;
    rdma:rdma_backend=IN_DIE)
        if [[ $cores != 1 ]]; then
            echo "IN_DIE RDMA smoke uses one core" >&2
            exit 2
        fi
        ;;
    *) echo "Unsupported P2P smoke build (see $logs/features.txt)" >&2; exit 1 ;;
esac

common=(--case p2p --pes 2 --backend "$backend" --source-memory HBM --destination-memory HBM
    --layout-kind contiguous --submit-kind plain --protocol rma --operation "$operation"
    --size-scope total --requested-size-bytes "$size_bytes"
    --cores "$cores" --datatype float --size "$size_bytes" --qp-per-peer "$qp_per_peer" --ub-size 4096 --validate full
    --window-rounds 1 --completion-every-requested 1
    --measurement-mode latency --mode-source explicit --max-arena-bytes 1073741824
    --vector-capacity runtime "${udma_args[@]}")
if [[ $variant == *"$qp_contract" ]]; then
    ids=()
    for ((core=0; core<cores; ++core)); do
        ids+=("$core")
    done
    common+=(--core-qp-offsets "${ids[*]} $cores" --qp-ids "${ids[*]}" --qp-channel gm)
fi
if [[ $core_offset_bytes != 0 ]]; then
    common+=(--core-offset-bytes "$core_offset_bytes")
fi
pids=()
cleanup() {
    if (( ${#pids[@]} )); then
        kill "${pids[@]}" 2>/dev/null || true
        sleep 0.2
        kill -KILL "${pids[@]}" 2>/dev/null || true
        for rank in "${!pids[@]}"; do
            rc=0
            wait "${pids[$rank]}" || rc=$?
            echo "$rc" > "$logs/$phase.rank$rank.rc"
        done
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_phase() {
    phase=$1
    shift
    local deadline=$((SECONDS + 90)) rank pid rc
    # Reserve a loopback port briefly. Never connect to the bootstrap listener to probe it.
    local port
    port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    for rank in 0 1; do
        local -a cmd=("$worker" --pe-id "$rank" --fnpu "${devices[$rank]}"
            --ipport "tcp://127.0.0.1:$port" "${common[@]}" "$@")
        printf '%q ' "${cmd[@]}" > "$logs/$phase.rank$rank.cmd"
        printf '\n' >> "$logs/$phase.rank$rank.cmd"
        "${cmd[@]}" > "$logs/$phase.rank$rank.log" 2>&1 &
        pids+=("$!")
        if ((rank == 0)); then
            pid=$!
            until grep -Fxq 'BENCH_DEVICE_READY 0' "$logs/$phase.rank0.log" &&
                ss -H -ltnp "sport = :$port" | grep -F "pid=$pid," > "$logs/$phase.listener"; do
                if ((SECONDS >= deadline)) || ! kill -0 "$pid" 2>/dev/null; then
                    echo "$phase rank 0 stopped or timed out before bootstrap (see $logs)" >&2
                    return 1
                fi
                sleep 0.1
            done
        fi
    done
    while (( ${#pids[@]} )); do
        for rank in "${!pids[@]}"; do
            if ! kill -0 "${pids[$rank]}" 2>/dev/null; then
                rc=0
                wait "${pids[$rank]}" || rc=$?
                echo "$rc" > "$logs/$phase.rank$rank.rc"
                unset 'pids[rank]'
                if ((rc != 0)); then
                    echo "$phase rank $rank exited $rc (see $logs)" >&2
                    return 1
                fi
            fi
        done
        if ((SECONDS >= deadline)); then
            echo "$phase timed out (see $logs)" >&2
            return 1
        fi
        if (( ${#pids[@]} )); then
            sleep 0.1
        fi
    done
    python3 - "$phase" "$logs" "$backend" "$operation" "$size_bytes" "$cores" "$core_offset_bytes" "$variant" <<'PY'
import json
import math
from pathlib import Path
import sys

phase, logs, backend, operation, size_bytes, cores, core_offset_bytes, variant = sys.argv[1:]
size_bytes, cores, core_offset_bytes = int(size_bytes), int(cores), int(core_offset_bytes)
receiver = 1 if operation == "put" else 0
for rank in (0, 1):
    path = Path(logs) / f"{phase}.rank{rank}.log"
    lines = path.read_text().splitlines()
    rows = [json.loads(line[len("BENCH_RESULT "):]) for line in lines if line.startswith("BENCH_RESULT ")]
    epochs = [0, 1] if phase == "correctness" else [None]
    if [row["epoch"] for row in rows] != epochs or any(line.startswith("BENCH_FAILURE ") for line in lines):
        raise SystemExit(f"{path}: incomplete or failed receipts")
    for row in rows:
        expected = (phase, rank, "p2p", backend, operation, size_bytes, "pass")
        keys = ("phase", "rank", "worker", "engine", "operation", "size_bytes", "status")
        validation = row["validation"]
        if (tuple(row[key] for key in keys) != expected or row["world_size"] != 2
                or row["execution"]["cores"] != cores
                or type(row["execution"].get("core_offset_bytes")) is not int
                or row["execution"]["core_offset_bytes"] != core_offset_bytes
                or row["execution"]["schedule"]["correctness_window"] != (len(epochs) if phase == "correctness" else 0)
                or validation["status"] != ("pass" if rank == receiver else "not_applicable")
                or validation["checked_bytes"] != (size_bytes if rank == receiver else 0)
                or validation["failures"] != 0):
            raise SystemExit(f"{path}: invalid result or validation")
        if "p2p_execution_contract=qp-map-v3" in variant:
            qp_plan = row["execution"].get("qp_plan", {})
            if qp_plan.get("workspace_bytes_per_qp_by_core") != [4096] * cores:
                raise SystemExit(f"{path}: incorrect per-core QP workspace receipt")
        timing = row["timing"]
        if phase == "measurement" and rank == 0:
            cycles, frequency = timing["total_cycles"], timing["frequency_hz"]
            if cycles <= 0 or frequency <= 0 or not math.isfinite(cycles / frequency):
                raise SystemExit(f"{path}: invalid timing")
            print(f"{phase} rank {rank}: {cycles} cycles, {cycles / frequency:.9g} s")
        elif timing is not None:
            raise SystemExit(f"{path}: unexpected timing")
    print(f"{phase} rank {rank}: {len(rows)} valid receipt(s)")
PY
}

run_phase correctness --warmup-iterations 0 --correctness-epochs 2 --logical-rounds 2 --correctness-window 2
run_phase measurement --warmup-iterations 2 --correctness-epochs 0 --logical-rounds 10 --correctness-window 0
