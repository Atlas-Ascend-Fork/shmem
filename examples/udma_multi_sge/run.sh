#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -uo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd ${script_dir}/../../ && pwd)"
export PROJECT_ROOT=${project_root}
export LD_LIBRARY_PATH=${PROJECT_ROOT}/build/lib:${LD_LIBRARY_PATH:-}

PE_SIZE=2
IPPORT="tcp://127.0.0.1:8899"
GNPU_NUM=2
FIRST_PE=0
FIRST_NPU=0

usage() {
    echo "Usage: $0 [-pes N] [-ipport ADDR] [-gnpus N] [-fpe N] [-fnpu N]" >&2
}

require_value() {
    if (( $# < 2 )); then
        echo "Error: $1 requires a value." >&2
        usage
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -pes)   require_value "$@"; PE_SIZE="$2"; shift 2 ;;
        -ipport) require_value "$@"; IPPORT="$2"; shift 2 ;;
        -gnpus) require_value "$@"; GNPU_NUM="$2"; shift 2 ;;
        -fpe)   require_value "$@"; FIRST_PE="$2"; shift 2 ;;
        -fnpu)  require_value "$@"; FIRST_NPU="$2"; shift 2 ;;
        *) echo "Error: Unknown option $1." >&2; usage; exit 1 ;;
    esac
done

if ! [[ "${PE_SIZE}" =~ ^[0-9]+$ ]] || (( PE_SIZE < 2 )); then
    echo "-pes must be an integer >= 2" >&2
    exit 1
fi
if ! [[ "${GNPU_NUM}" =~ ^[0-9]+$ ]] || (( GNPU_NUM < PE_SIZE )); then
    echo "-gnpus must be an integer >= -pes" >&2
    exit 1
fi

export SHMEM_UID_SESSION_ID="${IPPORT#tcp://}"
cd ${PROJECT_ROOT}

pids=()
terminate_children() {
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

for ((pe = 0; pe < PE_SIZE; ++pe)); do
    ./build/bin/udma_multi_sge "${PE_SIZE}" "${pe}" "${IPPORT}" "${GNPU_NUM}" "${FIRST_PE}" "${FIRST_NPU}" &
    pids+=("$!")
done

ret=0
remaining=${#pids[@]}
while (( remaining > 0 )); do
    wait -n
    r=$?
    (( remaining -= 1 ))
    if (( r != 0 )); then
        ret=$r
        terminate_children
        break
    fi
done

trap - INT TERM
exit "${ret}"
