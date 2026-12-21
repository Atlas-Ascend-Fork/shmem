#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
CURRENT_DIR=$(pwd)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_ROOT=$( dirname $(dirname "$SCRIPT_DIR"))
GNPU_NUM="8"
export SHMEM_UID_SESSION_ID=127.0.0.1:8899
export LD_LIBRARY_PATH=${PROJECT_ROOT}/build/lib:${ASCEND_HOME_PATH}/lib64:$LD_LIBRARY_PATH
pids=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -pes)
            if [ -n "$2" ]; then
                PE_SIZE="$2"
                 if [[ "$GNPU_NUM" -gt "$PE_SIZE" ]]; then
                    GNPU_NUM="$PE_SIZE"
                    echo "Because GNPU_NUM is greater than PE_SIZE, GNPU_NUM is assigned the value of PE_SIZE=${PE_SIZE}."
                fi
                shift 2
            else
                echo "Error: -pes requires a value."
                exit 1
            fi
            ;;
        *)
            echo "Error: Unknown option $1."
            exit 1
            ;;
    esac
done

cleanup() {
    if (( ${#pids[@]} )); then
        kill "${pids[@]}" 2>/dev/null || true
        sleep 0.2
        kill -KILL "${pids[@]}" 2>/dev/null || true
        wait 2>/dev/null || true
    fi
}

# Waiting in rank order can hide a failed PE behind a blocked collective.
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for (( idx =0; idx < ${GNPU_NUM}; idx = idx + 1 )); do
    ${PROJECT_ROOT}/build/bin/rma_d2h_demo ${GNPU_NUM} $idx &
    pid=$!
    pids+=("$pid")
    echo "$pid background process recorded"
done

while (( ${#pids[@]} )); do
    for rank in "${!pids[@]}"; do
        pid=${pids[rank]}
        if kill -0 "$pid" 2>/dev/null; then
            continue
        fi
        wait "$pid"
        status=$?
        unset 'pids[rank]'
        if (( status != 0 )); then
            echo "PE $rank failed with status $status, stopping remaining PEs" >&2
            exit "$status"
        fi
    done
    if (( ${#pids[@]} )); then
        sleep 0.1
    fi
done
