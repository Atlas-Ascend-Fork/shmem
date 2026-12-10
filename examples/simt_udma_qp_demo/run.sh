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
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || exit 1
PROJECT_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd) || exit 1

PES="2"
FIRST_PE="0"
LOCAL_PES=""
MODE="all"
QP_COUNT="2"
ELEMS="1048576"
HEAP_MB="1024"
FIRST_NPU="0"
IPPORT=""

while (( $# > 0 )); do
    if (( $# < 2 )) || [[ -z "$2" || "$2" == -* ]]; then
        echo "Missing value for $1" >&2
        exit 1
    fi
    case "$1" in
        -pes) PES="$2" ;;
        -first_pe) FIRST_PE="$2" ;;
        -local_pes) LOCAL_PES="$2" ;;
        -mode) MODE="$2" ;;
        -qp_count) QP_COUNT="$2" ;;
        -elems) ELEMS="$2" ;;
        -heap_mb) HEAP_MB="$2" ;;
        -first_npu) FIRST_NPU="$2" ;;
        -ipport) IPPORT="$2" ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
    shift 2
done

check_range() {
    local option="$1" value="$2" min="$3" max="$4"
    if [[ ! "$value" =~ ^[0-9]{1,10}$ ]] || (( 10#$value < min || 10#$value > max )); then
        echo "$option requires a decimal integer in [$min, $max]." >&2
        exit 1
    fi
}

LOCAL_PES=${LOCAL_PES:-$PES}
check_range -pes "$PES" 2 16384
check_range -first_pe "$FIRST_PE" 0 "$(( 10#$PES - 1 ))"
check_range -local_pes "$LOCAL_PES" 1 "$(( 10#$PES - 10#$FIRST_PE ))"
check_range -first_npu "$FIRST_NPU" 0 "$(( 2147483647 - 10#$LOCAL_PES + 1 ))"
check_range -qp_count "$QP_COUNT" 1 56
check_range -elems "$ELEMS" "$(( 2 * 10#$QP_COUNT ))" 268435456
check_range -heap_mb "$HEAP_MB" 1 4096
case "$MODE" in
    warp|block|all) ;;
    *) echo "-mode requires warp, block, or all." >&2; exit 1 ;;
esac

if [[ -z "$IPPORT" ]] && (( 10#$LOCAL_PES < 10#$PES )); then
    echo "Specify -ipport when launching a subset of PEs." >&2
    exit 1
fi
IPPORT=${IPPORT:-tcp://127.0.0.1:8999}
case "$IPPORT" in
    tcp://*|tcp6://*) ;;
    \[*\]:*) IPPORT="tcp6://$IPPORT" ;;
    *) IPPORT="tcp://$IPPORT" ;;
esac
SESSION_ID=${IPPORT#*://}
if (( ${#IPPORT} >= 64 )); then
    echo "-ipport exceeds the bootstrap address length limit." >&2
    exit 1
fi
if [[ "$IPPORT" =~ ^tcp://[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+:([0-9]+)$ ||
      "$IPPORT" =~ ^tcp6://\[[0-9a-fA-F:.]+\]:([0-9]+)$ ]]; then
    check_range -ipport "${BASH_REMATCH[1]}" 1025 65535
else
    echo "-ipport requires an IPv4 or bracketed IPv6 address with a port." >&2
    exit 1
fi
export SHMEM_UID_SESSION_ID="$SESSION_ID"
export LD_LIBRARY_PATH="$PROJECT_ROOT/build/lib${ASCEND_HOME_PATH:+:${ASCEND_HOME_PATH}/lib64}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

BIN="$PROJECT_ROOT/build/bin/simt_udma_qp_demo"
if [[ ! -x "$BIN" ]]; then
    echo "Executable not found: $BIN" >&2
    echo "Build with: bash scripts/build.sh -examples -enable_simt -soc_type Ascend950" >&2
    exit 1
fi

pids=()
cleanup() {
    if (( ${#pids[@]} > 0 )); then
        kill "${pids[@]}" 2>/dev/null
        wait "${pids[@]}" 2>/dev/null
    fi
    exit 1
}
trap cleanup INT TERM

for (( local_pe = 0; local_pe < 10#$LOCAL_PES; ++local_pe )); do
    pe=$(( 10#$FIRST_PE + local_pe ))
    device=$(( 10#$FIRST_NPU + local_pe ))
    echo "Launching PE $pe/$PES on logical NPU $device (bootstrap: $IPPORT)"
    "$BIN" -pes "$PES" -pe "$pe" -mode "$MODE" -qp_count "$QP_COUNT" \
        -elems "$ELEMS" -heap_mb "$HEAP_MB" -first_pe "$FIRST_PE" -first_npu "$FIRST_NPU" -ipport "$IPPORT" &
    pids+=("$!")
done

ret=0
for index in "${!pids[@]}"; do
    wait "${pids[index]}" || ret=$?
    # Keep cleanup from signalling PEs that have already exited.
    unset 'pids[index]'
done

exit "$ret"
