#!/bin/bash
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

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
BIN="${PROJECT_ROOT}/build/bin/udma_sparse_demo"
unset DEVICE_IDS LOCAL_PES
IPPORT=""
TOTAL_PES=""
FIRST_PE=""
QP_NUM=4
PLAN=sparse
ITERATIONS=2
CONFIG_MODE=instance-instance
LAYERS=DEFAULT

usage() {
    echo "Usage: bash $0 [-device_ids 0,1,...] [-ipport tcp://IPv4:PORT]"
    echo "               [-pes N -fpe R]"
    echo "               [-qp_count 4|8] [-plan sparse|qp0|dense|full|mixed] [-iterations 1..100]"
    echo "               [-config process-process|process-instance|instance-process|instance-instance]"
    echo "               [-layers DEFAULT|MESH|CLOS|BOTH]"
    echo "               With only -pes N, use logical devices 0 through N-1 (default N=2)."
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
    esac
    if [[ $# -lt 2 ]]; then
        usage >&2
        exit 2
    fi
    case "$1" in
        -device_ids) DEVICE_IDS="$2" ;;
        -ipport) IPPORT="$2" ;;
        -pes) TOTAL_PES="$2" ;;
        -fpe) FIRST_PE="$2" ;;
        -qp_count) QP_NUM="$2" ;;
        -plan) PLAN="$2" ;;
        -iterations) ITERATIONS="$2" ;;
        -config) CONFIG_MODE="$2" ;;
        -layers) LAYERS="${2^^}" ;;
        *) usage >&2; exit 2 ;;
    esac
    shift 2
done

if [[ ! "$QP_NUM" =~ ^(4|8)$ || ! "$PLAN" =~ ^(sparse|qp0|dense|full|mixed)$ ||
       ! "$ITERATIONS" =~ ^([1-9]|[1-9][0-9]|100)$ ||
       ! "$CONFIG_MODE" =~ ^(process-process|process-instance|instance-process|instance-instance)$ ||
       ! "$LAYERS" =~ ^(DEFAULT|MESH|CLOS|BOTH)$ ]]; then
    usage >&2
    exit 2
fi
if [[ -v DEVICE_IDS ]]; then
    if [[ ! "$DEVICE_IDS" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]]; then
        echo "-device_ids requires a comma-separated list of distinct nonnegative logical device IDs" >&2
        exit 2
    fi
    IFS=',' read -r -a DEVICES <<< "$DEVICE_IDS"
    declare -A SEEN_DEVICES=()
    for device in "${DEVICES[@]}"; do
        if [[ -n "${SEEN_DEVICES[$device]:-}" ]]; then
            echo "-device_ids must not contain duplicate device IDs" >&2
            exit 2
        fi
        SEEN_DEVICES[$device]=1
    done
    LOCAL_PES=${#DEVICES[@]}
fi
TOTAL_PES=${TOTAL_PES:-${LOCAL_PES:-2}}
FIRST_PE=${FIRST_PE:-0}
if [[ ! "$TOTAL_PES" =~ ^[1-9][0-9]{0,9}$ || ! "$FIRST_PE" =~ ^(0|[1-9][0-9]{0,9})$ ]]; then
    echo "-pes must be a positive integer and -fpe a nonnegative integer" >&2
    exit 2
fi
# Match ACLSHMEM_MAX_PES in the C++ entry point before generating device IDs.
LOCAL_PES=${LOCAL_PES:-$TOTAL_PES}
if (( TOTAL_PES < 2 || TOTAL_PES > 16384 || FIRST_PE + LOCAL_PES > TOTAL_PES )); then
    echo "Require 2 to 16384 global PEs and a local PE range within -pes" >&2
    exit 2
fi
if (( LOCAL_PES < TOTAL_PES )) && [[ -z "$IPPORT" ]]; then
    echo "Multi-host runs require a common -ipport reachable by all PEs" >&2
    exit 2
fi
if [[ ! -v DEVICE_IDS ]]; then
    DEVICES=()
    for ((device = 0; device < LOCAL_PES; ++device)); do
        DEVICES+=("$device")
    done
    printf -v DEVICE_IDS '%s,' "${DEVICES[@]}"
    DEVICE_IDS=${DEVICE_IDS%,}
fi
IPPORT=${IPPORT:-"tcp://127.0.0.1:$((20000 + RANDOM % 30000))"}
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "Source the CANN set_env.sh before running this demo" >&2
    exit 1
fi
if [[ ! -x "$BIN" ]]; then
    echo "Build first: bash scripts/build.sh -examples -soc_type Ascend950" >&2
    exit 1
fi
if ! command -v timeout >/dev/null; then
    echo "GNU timeout is required to bound a stalled initialization or device operation" >&2
    exit 1
fi
DEMO_TIMEOUT=${DEMO_TIMEOUT:-180}
if [[ ! "$DEMO_TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
    echo "DEMO_TIMEOUT must be a positive integer in seconds" >&2
    exit 2
fi
export LD_LIBRARY_PATH="${PROJECT_ROOT}/build/lib:${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH:-}"
export SHMEM_UID_SESSION_ID="${SHMEM_UID_SESSION_ID:-${IPPORT#tcp://}}"
# timeout uses a process group, so a stalled run also terminates its PE children.
exec timeout --signal=TERM --kill-after=10s "${DEMO_TIMEOUT}s" \
    "$BIN" "$DEVICE_IDS" "$IPPORT" "$QP_NUM" "$PLAN" "$ITERATIONS" "$CONFIG_MODE" "$LAYERS" "$TOTAL_PES" "$FIRST_PE"
