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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BIN="${PROJECT_ROOT}/build/bin/udma_put_value_reduce"
export PROJECT_ROOT
export LD_LIBRARY_PATH="${PROJECT_ROOT}/build/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

PE_SIZE=2
GNPU_NUM=""
FIRST_PE=0
FIRST_NPU=0
IPPORT="tcp://127.0.0.1:8899"
MAX_PES=16384
IPPORT_MAX_LENGTH=63
IPPORT_MIN_PORT=1025
IPPORT_MAX_PORT=65535
DEMO_TIMEOUT="${DEMO_TIMEOUT:-180}"

usage() {
    cat <<EOF
Usage: $0 [-pes N] [-gnpus N] [-fpe ID] [-fnpu ID] [-ipport ADDR]

  -pes N         Global number of PEs (default: 2, range: 2..16384)
  -gnpus N       Number of PEs/NPUs on this machine (default: -pes)
  -fpe ID        First global PE ID on this machine (default: 0)
  -fnpu ID       First NPU card ID on this machine (default: 0)
  -ipport ADDR   Bootstrap address, tcp://IP:PORT or IP:PORT (default: tcp://127.0.0.1:8899)
EOF
}

validate_uint() {
    local option="$1"
    local value="$2"
    local minimum="$3"
    if [[ ! "${value}" =~ ^(0|[1-9][0-9]{0,8})$ ]] || (( 10#${value} < minimum )); then
        echo "Error: ${option} must be an integer >= ${minimum}." >&2
        exit 2
    fi
}

validate_ipport() {
    local value="$1"
    if [[ "${value}" != *"://"* ]]; then
        value="tcp://${value}"
    fi
    if (( ${#value} > IPPORT_MAX_LENGTH )); then
        echo "Error: -ipport is too long (max ${IPPORT_MAX_LENGTH} characters)." >&2
        exit 2
    fi
    if [[ ! "${value}" =~ ^tcp://([A-Za-z0-9][A-Za-z0-9.-]*):([0-9]+)$ ]]; then
        echo "Error: -ipport must use tcp://IP:PORT or IP:PORT format." >&2
        exit 2
    fi
    local port="${BASH_REMATCH[2]}"
    if (( 10#${port} < IPPORT_MIN_PORT || 10#${port} > IPPORT_MAX_PORT )); then
        echo "Error: -ipport port must be in [${IPPORT_MIN_PORT}, ${IPPORT_MAX_PORT}]." >&2
        exit 2
    fi
    IPPORT="${value}"
}

require_value() {
    if (( $# < 2 )) || [[ -z "$2" || "$2" == -* ]]; then
        echo "Error: $1 requires a value." >&2
        usage >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -pes) require_value "$@"; PE_SIZE="$2"; shift 2 ;;
        -gnpus) require_value "$@"; GNPU_NUM="$2"; shift 2 ;;
        -fpe) require_value "$@"; FIRST_PE="$2"; shift 2 ;;
        -fnpu) require_value "$@"; FIRST_NPU="$2"; shift 2 ;;
        -ipport) require_value "$@"; IPPORT="$2"; shift 2 ;;
        *) echo "Error: Unknown option $1." >&2; usage >&2; exit 2 ;;
    esac
done

validate_uint -pes "${PE_SIZE}" 2
PE_SIZE=$((10#${PE_SIZE}))
if (( PE_SIZE > MAX_PES )); then
    echo "Error: -pes must not exceed ${MAX_PES}." >&2
    exit 2
fi
GNPU_NUM="${GNPU_NUM:-${PE_SIZE}}"
validate_uint -gnpus "${GNPU_NUM}" 1
GNPU_NUM=$((10#${GNPU_NUM}))
validate_uint -fpe "${FIRST_PE}" 0
FIRST_PE=$((10#${FIRST_PE}))
validate_uint -fnpu "${FIRST_NPU}" 0
FIRST_NPU=$((10#${FIRST_NPU}))
if (( FIRST_PE + GNPU_NUM > PE_SIZE )); then
    echo "Error: -fpe + -gnpus must not exceed -pes." >&2
    exit 2
fi
validate_ipport "${IPPORT}"

if [[ ! "${DEMO_TIMEOUT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: DEMO_TIMEOUT must be a positive integer." >&2
    exit 2
fi
if ! command -v timeout >/dev/null 2>&1; then
    echo "Error: GNU timeout is required." >&2
    exit 1
fi

if [[ ! -x "${BIN}" ]]; then
    echo "Error: binary not found: ${BIN}. Build with: bash scripts/build.sh -examples -soc_type Ascend950" >&2
    exit 1
fi

export SHMEM_UID_SESSION_ID="${SHMEM_UID_SESSION_ID:-${IPPORT#tcp://}}"
cd "${PROJECT_ROOT}"

pids=()
terminate_children() {
    if (( ${#pids[@]} == 0 )); then
        return 0
    fi
    local pid
    for pid in "${pids[@]}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
        fi
    done
    for pid in "${pids[@]}"; do
        wait "${pid}" 2>/dev/null || true
    done
}

handle_signal() {
    terminate_children
    exit 130
}

trap handle_signal INT TERM

for ((idx = 0; idx < GNPU_NUM; ++idx)); do
    pe_id=$((FIRST_PE + idx))
    echo "Launching PE ${pe_id}/${PE_SIZE} on NPU $((FIRST_NPU + idx)), bootstrap=${IPPORT}"
    timeout --signal=TERM --kill-after=5s "${DEMO_TIMEOUT}s" \
        "${BIN}" "${PE_SIZE}" "${pe_id}" "${IPPORT}" "${GNPU_NUM}" "${FIRST_PE}" "${FIRST_NPU}" &
    pids+=("$!")
done

ret=0
remaining=${#pids[@]}
while (( remaining > 0 )); do
    status=0
    wait -n || status=$?
    remaining=$((remaining - 1))
    if (( status != 0 )); then
        ret=${status}
        terminate_children
        break
    fi
done

trap - INT TERM
exit "${ret}"
