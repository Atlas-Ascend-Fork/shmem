#!/bin/bash
#
#---------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#---------------------------------------------------------------------------------------------------------

CURRENT_DIR=$(pwd)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_ROOT=$(dirname $(dirname "$SCRIPT_DIR"))

# 默认测试类型为put
TEST_TYPE="put"
TEST_TYPE_PROVIDED="0"
# 默认数据类型为float
DATA_TYPE="float"
DATA_TYPE_PROVIDED="0"
# 默认核数范围
MIN_BLOCK_SIZE="32"
MAX_BLOCK_SIZE="32"
BLOCK_LIST=""
BLOCK_SIZE_PROVIDED="0"
# 默认幂数范围
MIN_EXPONENT="3"
MAX_EXPONENT="20"
# 默认循环次数
LOOP_COUNT="1000"
# 默认UB size(KB)
UB_SIZE="16"
QP_NUM="2"
# 默认SHMEM内存类型: hbm/dram，仅shmem模式使用
MEMORY_TYPE="hbm"
# 批量提交粒度（仅 BW 路径）：0=普通 NBI 全异步(默认)，1=每次后 quiet，>1=每批 defer/submit 后 quiet
BATCH="0"
# 默认运行模式: ascendc/mte/udma/simt/all (all表示全跑)
MODE="all"
# 分析模式: none/plot/md (none表示都不生成, plot表示只生成图, md表示同时生成图和md), 默认none
ANALYSE_MODE="none"
# 默认RANK配置
PE_SIZE="2"
IPPORT="tcp://127.0.0.1:8760"
GNPU_NUM="2"
FIRST_NPU="0"
FIRST_PE="0"

function usage() {
    echo "Usage: bash $0 [options]"
    echo "Options:"
    echo "  -h|--help                 Show this help message"
    echo "  -t|--test-type <type>      设置测试类型 (put|get|ub2gm_local|ub2gm_remote|gm2ub_local|gm2ub_remote|all)"
    echo "  -d|--datatype <type>      设置数据类型 (float|int8|int16|int32|int64|uint8|uint16|uint32|uint64|char|all)"
    echo "  -b|--block-size <size>          设置核数（UDMA、RDMA 中核数等于 QP 数）"
    echo "  --block-range <min> <max>       设置连续核数范围（UDMA/RDMA 当前不做范围扫描）"
    echo "  --block-list <b1,b2,...>        设置离散核数列表（ascendc/mte/simt_rma_perftest/simt_rma_ub2gm_perftest），如 2,4,6,8"
    echo "  --qp <count>                    设置SDMA QP/AIV数量，范围1到72，默认2"
    echo "  -e|--exponent <exponent>        设置数据量的幂数"
    echo "  --exponent-range <min> <max>    设置数据量的幂数范围"
    echo "  --loop-count <count>            设置循环次数"
    echo "  --ub-size <size>                设置UB size(KB), 默认16"
    echo "  --memory-type <hbm|dram>        设置SHMEM内存类型, 默认hbm"
    echo "  --batch <N>                     BW 路径批量控制；具体 defer/submit/quiet 语义以各子示例 README 为准"
    echo "  -pes <size>                     设置PE大小"
    echo "  -ipport <ip:port>               设置IP端口"
    echo "  -gnpus <num>                   设置NPU数量"
    echo "  -fnpu <id>                     设置首个NPU ID"
    echo "  -fpe <id>                      设置首个PE ID"
    echo "  -m|--mode <ascendc|mte|udma|simt|all>    设置运行模式 (ascendc=只跑ascendc, mte=只跑mte, udma=只跑udma, simt=只跑simt, all=全跑), 默认all"
    echo "  -a|--analyse <none|plot|md>    设置分析模式 (none=不生成, plot=只生成图, md=同时生成图和md), 默认none"
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 1
            ;;
        -t|--test-type)
            if [ -n "$2" ]; then
                TEST_TYPE="$2"
                TEST_TYPE_PROVIDED="1"
                shift 2
            else
                echo "Error: -t|--test-type requires a value."
                exit 1
            fi
            ;;
        -d|--datatype)
            if [ -n "$2" ]; then
                DATA_TYPE="$2"
                DATA_TYPE_PROVIDED="1"
                shift 2
            else
                echo "Error: -d|--datatype requires a value."
                exit 1
            fi
            ;;
        -b|--block-size)
            if [ -n "$2" ]; then
                MIN_BLOCK_SIZE="$2"
                MAX_BLOCK_SIZE="$2"
                BLOCK_LIST=""
                BLOCK_SIZE_PROVIDED="1"
                shift 2
            else
                echo "Error: -b|--block-size requires a value."
                exit 1
            fi
            ;;
        --qp)
            if [ -n "$2" ]; then
                QP_NUM="$2"
                shift 2
            else
                echo "Error: --qp requires a value."
                exit 1
            fi
            ;;
        --block-range)
            if [ -n "$2" ] && [ -n "$3" ]; then
                MIN_BLOCK_SIZE="$2"
                MAX_BLOCK_SIZE="$3"
                BLOCK_LIST=""
                BLOCK_SIZE_PROVIDED="1"
                shift 3
            else
                echo "Error: --block-range requires two values."
                exit 1
            fi
            ;;
        --block-list)
            if [ -n "$2" ]; then
                BLOCK_LIST="$2"
                shift 2
            else
                echo "Error: --block-list requires a value."
                exit 1
            fi
            ;;
        -e|--exponent)
            if [ -n "$2" ]; then
                MIN_EXPONENT="$2"
                MAX_EXPONENT="$2"
                shift 2
            else
                echo "Error: -e|--exponent requires a value."
                exit 1
            fi
            ;;
        --exponent-range)
            if [ -n "$2" ] && [ -n "$3" ]; then
                MIN_EXPONENT="$2"
                MAX_EXPONENT="$3"
                shift 3
            else
                echo "Error: --exponent-range requires two values."
                exit 1
            fi
            ;;
        --loop-count)
            if [ -n "$2" ]; then
                LOOP_COUNT="$2"
                shift 2
            else
                echo "Error: --loop-count requires a value."
                exit 1
            fi
            ;;
        --ub-size)
            if [ -n "$2" ]; then
                UB_SIZE="$2"
                shift 2
            else
                echo "Error: --ub-size requires a value."
                exit 1
            fi
            ;;
        --memory-type)
            if [ -n "$2" ]; then
                MEMORY_TYPE="$2"
                shift 2
            else
                echo "Error: --memory-type requires a value."
                exit 1
            fi
            ;;
        --batch)
            if [ -n "$2" ]; then
                BATCH="$2"
                shift 2
            else
                echo "Error: --batch requires a value."
                exit 1
            fi
            ;;
        -pes)
            if [ -n "$2" ]; then
                PE_SIZE="$2"
                shift 2
            else
                echo "Error: -pes requires a value."
                exit 1
            fi
            ;;
        -ipport)
            if [ -n "$2" ]; then
                IPPORT="$2"
                shift 2
            else
                echo "Error: -ipport requires a value."
                exit 1
            fi
            ;;
        -gnpus)
            if [ -n "$2" ]; then
                GNPU_NUM="$2"
                shift 2
            else
                echo "Error: -gnpus requires a value."
                exit 1
            fi
            ;;
        -fnpu)
            if [ -n "$2" ]; then
                FIRST_NPU="$2"
                shift 2
            else
                echo "Error: -fnpu requires a value."
                exit 1
            fi
            ;;
        -fpe)
            if [ -n "$2" ]; then
                FIRST_PE="$2"
                shift 2
            else
                echo "Error: -fpe requires a value."
                exit 1
            fi
            ;;
        -m|--mode)
            if [ -n "$2" ]; then
                MODE="$2"
                shift 2
            else
                echo "Error: -m|--mode requires a value."
                exit 1
            fi
            ;;
        -a|--analyse)
            if [ -n "$2" ]; then
                ANALYSE_MODE="$2"
                shift 2
            else
                echo "Error: -a|--analyse requires a value."
                exit 1
            fi
            ;;
        *)
            echo "Error: Unknown option $1"
            usage
            exit 1
            ;;
    esac
done

VALID_MEMORY_TYPES="hbm dram"
if [[ ! " $VALID_MEMORY_TYPES " =~ " $MEMORY_TYPE " ]]; then
    echo "错误: SHMEM内存类型必须是 'hbm' 或 'dram'"
    exit 1
fi

if [ -n "$BLOCK_LIST" ] && [[ "$MODE" == "udma" || "$MODE" == "all" ]]; then
    echo "WARN: --block-list takes effect for ascendc/mte/simt_rma_perftest; UDMA uses one block per QP via -b/--block-size."
fi

echo "=============================================="
echo "example/shmem_perftest"
echo "=============================================="
echo "测试类型: $TEST_TYPE"
echo "数据类型: $DATA_TYPE"
if [ -n "$BLOCK_LIST" ]; then
    echo "核数列表: $BLOCK_LIST"
else
    echo "核数范围: $MIN_BLOCK_SIZE-$MAX_BLOCK_SIZE"
fi
echo "幂数范围: $MIN_EXPONENT-$MAX_EXPONENT"
echo "循环次数: $LOOP_COUNT"
echo "UB size(KB): $UB_SIZE"
echo "SHMEM内存类型: $MEMORY_TYPE"
echo "运行模式: $MODE"
echo "PE_SIZE: $PE_SIZE, GNPU_NUM: $GNPU_NUM"
echo "FIRST_NPU: $FIRST_NPU, FIRST_PE: $FIRST_PE"
echo "=============================================="

DEVICE1=$FIRST_NPU
DEVICE2=$((FIRST_NPU + 1))

# 清理之前的output
echo -e "\n========== Cleaning previous outputs =========="
if [[ "$MODE" == "ascendc" || "$MODE" == "all" ]]; then
    rm -rf "${SCRIPT_DIR}/ascendc_perftest/output"
    echo "Cleaned: ${SCRIPT_DIR}/ascendc_perftest/output"
fi
if [[ "$MODE" == "mte" || "$MODE" == "all" ]]; then
    rm -rf "${SCRIPT_DIR}/mte_perftest/output"
    echo "Cleaned: ${SCRIPT_DIR}/mte_perftest/output"
fi
if [[ "$MODE" == "sdma" || "$MODE" == "all" ]]; then
    rm -rf "${SCRIPT_DIR}/sdma_perftest/output"
    echo "Cleaned: ${SCRIPT_DIR}/sdma_perftest/output"
fi
if [[ "$MODE" == "udma" || "$MODE" == "all" ]]; then
    rm -rf "${SCRIPT_DIR}/udma_perftest/output"
    echo "Cleaned: ${SCRIPT_DIR}/udma_perftest/output"
fi
if [[ "$MODE" == "simt" || "$MODE" == "all" ]]; then
    rm -rf "${SCRIPT_DIR}/simt_rma_perftest/output"
    echo "Cleaned: ${SCRIPT_DIR}/simt_rma_perftest/output"
    rm -rf "${SCRIPT_DIR}/simt_rma_ub2gm_perftest/output"
    echo "Cleaned: ${SCRIPT_DIR}/simt_rma_ub2gm_perftest/output"
fi

# 清理外层output目录
rm -rf "${SCRIPT_DIR}/output"
echo "Cleaned: ${SCRIPT_DIR}/output"

if [[ "$MODE" == "ascendc" || "$MODE" == "all" ]]; then
    ASCENDC_VALID_TT="put get ub2gm_local ub2gm_remote gm2ub_local gm2ub_remote all"
    if [[ ! " $ASCENDC_VALID_TT " =~ " $TEST_TYPE " ]]; then
        echo "WARN: ascendc_perftest does not support -t $TEST_TYPE (supports: $ASCENDC_VALID_TT). Skipping ascendc_perftest."
    else
        echo -e "\n========== Running ascendc_perftest =========="
        if [ -n "$BLOCK_LIST" ]; then
            echo "Command: bash ${SCRIPT_DIR}/ascendc_perftest/run.sh -t \"$TEST_TYPE\" -d \"$DATA_TYPE\" --block-list \"$BLOCK_LIST\" --exponent-range \"$MIN_EXPONENT\" \"$MAX_EXPONENT\" --loop-count \"$LOOP_COUNT\" --device1 \"$DEVICE1\" --device2 \"$DEVICE2\" --ub-size \"$UB_SIZE\""
            bash "${SCRIPT_DIR}/ascendc_perftest/run.sh" -t "$TEST_TYPE" -d "$DATA_TYPE" --block-list "$BLOCK_LIST" --exponent-range "$MIN_EXPONENT" "$MAX_EXPONENT" --loop-count "$LOOP_COUNT" --device1 "$DEVICE1" --device2 "$DEVICE2" --ub-size "$UB_SIZE"
        else
            echo "Command: bash ${SCRIPT_DIR}/ascendc_perftest/run.sh -t \"$TEST_TYPE\" -d \"$DATA_TYPE\" --block-range \"$MIN_BLOCK_SIZE\" \"$MAX_BLOCK_SIZE\" --exponent-range \"$MIN_EXPONENT\" \"$MAX_EXPONENT\" --loop-count \"$LOOP_COUNT\" --device1 \"$DEVICE1\" --device2 \"$DEVICE2\" --ub-size \"$UB_SIZE\""
            bash "${SCRIPT_DIR}/ascendc_perftest/run.sh" -t "$TEST_TYPE" -d "$DATA_TYPE" --block-range "$MIN_BLOCK_SIZE" "$MAX_BLOCK_SIZE" --exponent-range "$MIN_EXPONENT" "$MAX_EXPONENT" --loop-count "$LOOP_COUNT" --device1 "$DEVICE1" --device2 "$DEVICE2" --ub-size "$UB_SIZE"
        fi
    fi
fi

if [[ "$MODE" == "mte" || "$MODE" == "all" ]]; then
    MTE_VALID_TT="put bi_put get bi_get all"
    if [[ ! " $MTE_VALID_TT " =~ " $TEST_TYPE " ]]; then
        echo "WARN: mte_perftest does not support -t $TEST_TYPE (supports: $MTE_VALID_TT). Skipping mte_perftest."
    else
        echo -e "\n========== Running mte_perftest =========="
        if [ -n "$BLOCK_LIST" ]; then
            echo "Command: bash ${SCRIPT_DIR}/mte_perftest/run.sh -t \"$TEST_TYPE\" -d \"$DATA_TYPE\" --block-list \"$BLOCK_LIST\" --exponent-range \"$MIN_EXPONENT\" \"$MAX_EXPONENT\" --loop-count \"$LOOP_COUNT\" -pes \"$PE_SIZE\" -ipport \"$IPPORT\" -gnpus \"$GNPU_NUM\" -fnpu \"$FIRST_NPU\" -fpe \"$FIRST_PE\" --ub-size \"$UB_SIZE\" --memory-type \"$MEMORY_TYPE\""
            bash "${SCRIPT_DIR}/mte_perftest/run.sh" -t "$TEST_TYPE" -d "$DATA_TYPE" --block-list "$BLOCK_LIST" --exponent-range "$MIN_EXPONENT" "$MAX_EXPONENT" --loop-count "$LOOP_COUNT" -pes "$PE_SIZE" -ipport "$IPPORT" -gnpus "$GNPU_NUM" -fnpu "$FIRST_NPU" -fpe "$FIRST_PE" --ub-size "$UB_SIZE" --memory-type "$MEMORY_TYPE"
        else
            echo "Command: bash ${SCRIPT_DIR}/mte_perftest/run.sh -t \"$TEST_TYPE\" -d \"$DATA_TYPE\" --block-range \"$MIN_BLOCK_SIZE\" \"$MAX_BLOCK_SIZE\" --exponent-range \"$MIN_EXPONENT\" \"$MAX_EXPONENT\" --loop-count \"$LOOP_COUNT\" -pes \"$PE_SIZE\" -ipport \"$IPPORT\" -gnpus \"$GNPU_NUM\" -fnpu \"$FIRST_NPU\" -fpe \"$FIRST_PE\" --ub-size \"$UB_SIZE\" --memory-type \"$MEMORY_TYPE\""
            bash "${SCRIPT_DIR}/mte_perftest/run.sh" -t "$TEST_TYPE" -d "$DATA_TYPE" --block-range "$MIN_BLOCK_SIZE" "$MAX_BLOCK_SIZE" --exponent-range "$MIN_EXPONENT" "$MAX_EXPONENT" --loop-count "$LOOP_COUNT" -pes "$PE_SIZE" -ipport "$IPPORT" -gnpus "$GNPU_NUM" -fnpu "$FIRST_NPU" -fpe "$FIRST_PE" --ub-size "$UB_SIZE" --memory-type "$MEMORY_TYPE"
        fi
    fi
fi

if [[ "$MODE" == "sdma" || "$MODE" == "all" ]]; then
    SDMA_VALID_TT="put bi_put get bi_get"
    if [[ ! " $SDMA_VALID_TT " =~ " $TEST_TYPE " ]]; then
        echo "WARN: unsupported SDMA test type. Skipping sdma_perftest."
    else
        echo -e "\n========== Running sdma_perftest =========="
        bash "${SCRIPT_DIR}/sdma_perftest/run.sh" -t "$TEST_TYPE" --qp "$QP_NUM" -d "$DATA_TYPE" --exponent-range "$MIN_EXPONENT" "$MAX_EXPONENT" --loop-count "$LOOP_COUNT" -pes "$PE_SIZE" -ipport "$IPPORT" -gnpus "$GNPU_NUM" -fnpu "$FIRST_NPU" -fpe "$FIRST_PE" --ub-size "$UB_SIZE"
    fi
fi

if [[ "$MODE" == "udma" || "$MODE" == "all" ]]; then
    UDMA_VALID_TT="put bi_put get bi_get put_signal put_value put_reduce get_reduce all"
    if [[ ! " $UDMA_VALID_TT " =~ " $TEST_TYPE " ]]; then
        echo "WARN: udma_perftest does not support -t $TEST_TYPE (supports: $UDMA_VALID_TT). Skipping udma_perftest."
    else
        if [[ "$MEMORY_TYPE" != "hbm" ]]; then
            echo "WARN: udma_perftest only operates on HBM symmetric memory; --memory-type=$MEMORY_TYPE is not forwarded to it."
        fi
        UDMA_BLOCK_ARGS=()
        if [[ "$BLOCK_SIZE_PROVIDED" == "1" ]]; then
            if [[ "$MIN_BLOCK_SIZE" != "$MAX_BLOCK_SIZE" ]]; then
                echo "WARN: UDMA does not sweep --block-range; use -b/--block-size N. UDMA will use its default 1 QP."
            else
                UDMA_BLOCK_ARGS=(--block-size "$MIN_BLOCK_SIZE")
            fi
        fi
        echo -e "\n========== Running udma_perftest =========="
        echo "Command: bash ${SCRIPT_DIR}/udma_perftest/run.sh -t \"$TEST_TYPE\" -d \"$DATA_TYPE\" --exponent-range \"$MIN_EXPONENT\" \"$MAX_EXPONENT\" --loop-count \"$LOOP_COUNT\" -pes \"$PE_SIZE\" -ipport \"$IPPORT\" -gnpus \"$GNPU_NUM\" -fnpu \"$FIRST_NPU\" -fpe \"$FIRST_PE\" --ub-size \"$UB_SIZE\" --batch \"$BATCH\" ${UDMA_BLOCK_ARGS[*]}"
        bash "${SCRIPT_DIR}/udma_perftest/run.sh" -t "$TEST_TYPE" -d "$DATA_TYPE" --exponent-range "$MIN_EXPONENT" "$MAX_EXPONENT" --loop-count "$LOOP_COUNT" -pes "$PE_SIZE" -ipport "$IPPORT" -gnpus "$GNPU_NUM" -fnpu "$FIRST_NPU" -fpe "$FIRST_PE" --ub-size "$UB_SIZE" --batch "$BATCH" "${UDMA_BLOCK_ARGS[@]}"
    fi
fi

if [[ "$MODE" == "simt" || "$MODE" == "all" ]]; then
    SIMT_VALID_TT="put get none"
    SIMT_EXEC="${PROJECT_ROOT}/build/bin/simt_rma_perftest"
    if [[ ! -x "$SIMT_EXEC" ]]; then
        if [[ "$MODE" == "simt" ]]; then
            echo "ERROR: simt_rma_perftest binary not found or not executable (${SIMT_EXEC}). Build with SIMT support to run it."
            exit 1
        fi
        echo "WARN: simt_rma_perftest binary not found or not executable (${SIMT_EXEC}). Build with SIMT support to run it. Skipping simt_rma_perftest."
    elif [[ "$TEST_TYPE_PROVIDED" == "1" && "$TEST_TYPE" == "all" ]]; then
        echo "WARN: simt_rma_perftest does not support -t all because OP_TYPE is fixed at compile time. Skipping simt_rma_perftest."
    elif [[ "$TEST_TYPE_PROVIDED" == "1" && ! " $SIMT_VALID_TT " =~ " $TEST_TYPE " ]]; then
        echo "WARN: simt_rma_perftest does not support -t $TEST_TYPE (supports: $SIMT_VALID_TT). Skipping simt_rma_perftest."
    elif [[ "$DATA_TYPE_PROVIDED" == "1" && "$DATA_TYPE" == "all" ]]; then
        echo "WARN: simt_rma_perftest does not support -d all because DATA_SIZE is fixed at compile time. Skipping simt_rma_perftest."
    else
        SIMT_ARGS=()
        if [[ "$TEST_TYPE_PROVIDED" == "1" ]]; then
            SIMT_ARGS+=("-t" "$TEST_TYPE")
        fi
        if [[ "$DATA_TYPE_PROVIDED" == "1" ]]; then
            SIMT_ARGS+=("-d" "$DATA_TYPE")
        fi
        # 核数集合：--block-list（若指定）优先，否则用连续区间。
        if [ -n "$BLOCK_LIST" ]; then
            SIMT_ARGS+=("--block-list" "$BLOCK_LIST")
        else
            SIMT_ARGS+=("--block-range" "$MIN_BLOCK_SIZE" "$MAX_BLOCK_SIZE")
        fi
        echo -e "\n========== Running simt_rma_perftest =========="
        echo "Command: bash ${SCRIPT_DIR}/simt_rma_perftest/run.sh ${SIMT_ARGS[*]} --exponent-range \"$MIN_EXPONENT\" \"$MAX_EXPONENT\" --loop-count \"$LOOP_COUNT\" -pes \"$PE_SIZE\" -ipport \"$IPPORT\" -gnpus \"$GNPU_NUM\" -fnpu \"$FIRST_NPU\" -fpe \"$FIRST_PE\" --ub-size \"$UB_SIZE\""
        bash "${SCRIPT_DIR}/simt_rma_perftest/run.sh" "${SIMT_ARGS[@]}" --exponent-range "$MIN_EXPONENT" "$MAX_EXPONENT" --loop-count "$LOOP_COUNT" -pes "$PE_SIZE" -ipport "$IPPORT" -gnpus "$GNPU_NUM" -fnpu "$FIRST_NPU" -fpe "$FIRST_PE" --ub-size "$UB_SIZE"
    fi
fi

# simt_rma_ub2gm_perftest 与 simt_rma_perftest 同属 SIMT RMA，共用 simt/all 模式一起运行。
# 与 gm2gm 版的两点差异：其 run.sh 不接受 -d/--ub-size（位宽固定 32 bit、UB 大小由编译期
# 常量决定），且单次传输量受 UB 容量限制，指数上界为 16（见其 argparser.h 的 BYTES_IN_EXP_UPPER）。
if [[ "$MODE" == "simt" || "$MODE" == "all" ]]; then
    UB2GM_VALID_TT="put get"
    UB2GM_EXP_UPPER=16
    UB2GM_EXEC="${PROJECT_ROOT}/build/bin/simt_rma_ub2gm_perftest"
    # 指数范围钳位到 [MIN, 16]，下界本身超界则跳过（其余取值范围由其 argparser 自行校验）。
    UB2GM_MAX_EXPONENT="$MAX_EXPONENT"
    if [[ "$MAX_EXPONENT" -gt "$UB2GM_EXP_UPPER" ]]; then
        UB2GM_MAX_EXPONENT="$UB2GM_EXP_UPPER"
    fi
    if [[ ! -x "$UB2GM_EXEC" ]]; then
        if [[ "$MODE" == "simt" ]]; then
            echo "ERROR: simt_rma_ub2gm_perftest binary not found or not executable (${UB2GM_EXEC}). Build with SIMT support to run it."
            exit 1
        fi
        echo "WARN: simt_rma_ub2gm_perftest binary not found or not executable (${UB2GM_EXEC}). Build with SIMT support to run it. Skipping simt_rma_ub2gm_perftest."
    elif [[ "$TEST_TYPE_PROVIDED" == "1" && "$TEST_TYPE" == "all" ]]; then
        echo "WARN: simt_rma_ub2gm_perftest does not support -t all because OP_TYPE is fixed at compile time. Skipping simt_rma_ub2gm_perftest."
    elif [[ "$TEST_TYPE_PROVIDED" == "1" && ! " $UB2GM_VALID_TT " =~ " $TEST_TYPE " ]]; then
        echo "WARN: simt_rma_ub2gm_perftest does not support -t $TEST_TYPE (supports: $UB2GM_VALID_TT). Skipping simt_rma_ub2gm_perftest."
    elif [[ "$DATA_TYPE_PROVIDED" == "1" && "$DATA_TYPE" != "float" && "$DATA_TYPE" != "int32" && "$DATA_TYPE" != "uint32" ]]; then
        echo "WARN: simt_rma_ub2gm_perftest is fixed at DATA_SIZE 32 bits, which -d $DATA_TYPE does not match. Skipping simt_rma_ub2gm_perftest."
    elif [[ "$MIN_EXPONENT" -gt "$UB2GM_EXP_UPPER" ]]; then
        echo "WARN: simt_rma_ub2gm_perftest caps the transfer-size exponent at $UB2GM_EXP_UPPER (UB capacity), below the requested lower bound $MIN_EXPONENT. Skipping simt_rma_ub2gm_perftest."
    else
        if [[ "$MAX_EXPONENT" -gt "$UB2GM_EXP_UPPER" ]]; then
            echo "WARN: simt_rma_ub2gm_perftest caps the transfer-size exponent at $UB2GM_EXP_UPPER (UB capacity); clamping --exponent-range to $MIN_EXPONENT $UB2GM_EXP_UPPER for it."
        fi
        UB2GM_ARGS=()
        if [[ "$TEST_TYPE_PROVIDED" == "1" ]]; then
            UB2GM_ARGS+=("-t" "$TEST_TYPE")
        fi
        # 核数集合：--block-list（若指定）优先，否则用连续区间。
        if [ -n "$BLOCK_LIST" ]; then
            UB2GM_ARGS+=("--block-list" "$BLOCK_LIST")
        else
            UB2GM_ARGS+=("--block-range" "$MIN_BLOCK_SIZE" "$MAX_BLOCK_SIZE")
        fi
        echo -e "\n========== Running simt_rma_ub2gm_perftest =========="
        echo "Command: bash ${SCRIPT_DIR}/simt_rma_ub2gm_perftest/run.sh ${UB2GM_ARGS[*]} --exponent-range \"$MIN_EXPONENT\" \"$UB2GM_MAX_EXPONENT\" --loop-count \"$LOOP_COUNT\" -pes \"$PE_SIZE\" -ipport \"$IPPORT\" -gnpus \"$GNPU_NUM\" -fnpu \"$FIRST_NPU\" -fpe \"$FIRST_PE\""
        bash "${SCRIPT_DIR}/simt_rma_ub2gm_perftest/run.sh" "${UB2GM_ARGS[@]}" --exponent-range "$MIN_EXPONENT" "$UB2GM_MAX_EXPONENT" --loop-count "$LOOP_COUNT" -pes "$PE_SIZE" -ipport "$IPPORT" -gnpus "$GNPU_NUM" -fnpu "$FIRST_NPU" -fpe "$FIRST_PE"
    fi
fi

# 拷贝output到外层output目录
echo -e "\n========== Copying outputs =========="
mkdir -p "${SCRIPT_DIR}/output"

if [[ "$MODE" == "ascendc" || "$MODE" == "all" ]]; then
    if [ -d "${SCRIPT_DIR}/ascendc_perftest/output" ]; then
        mkdir -p "${SCRIPT_DIR}/output/ascendc_perftest"
        cp -r "${SCRIPT_DIR}/ascendc_perftest/output"/* "${SCRIPT_DIR}/output/ascendc_perftest/"
        echo "Copied: ascendc_perftest -> ${SCRIPT_DIR}/output/ascendc_perftest"
    fi
fi

if [[ "$MODE" == "mte" || "$MODE" == "all" ]]; then
    if [ -d "${SCRIPT_DIR}/mte_perftest/output" ]; then
        mkdir -p "${SCRIPT_DIR}/output/mte_perftest"
        cp -r "${SCRIPT_DIR}/mte_perftest/output"/* "${SCRIPT_DIR}/output/mte_perftest/"
        echo "Copied: mte_perftest -> ${SCRIPT_DIR}/output/mte_perftest"
    fi
fi

if [[ "$MODE" == "sdma" || "$MODE" == "all" ]]; then
    if compgen -G "${SCRIPT_DIR}/sdma_perftest/output/*" > /dev/null; then
        mkdir -p "${SCRIPT_DIR}/output/sdma_perftest"
        cp -r "${SCRIPT_DIR}/sdma_perftest/output"/* "${SCRIPT_DIR}/output/sdma_perftest/"
        echo "Copied: sdma_perftest -> ${SCRIPT_DIR}/output/sdma_perftest"
    fi
fi

if [[ "$MODE" == "udma" || "$MODE" == "all" ]]; then
    if [ -d "${SCRIPT_DIR}/udma_perftest/output" ]; then
        mkdir -p "${SCRIPT_DIR}/output/udma_perftest"
        cp -r "${SCRIPT_DIR}/udma_perftest/output"/* "${SCRIPT_DIR}/output/udma_perftest/"
        echo "Copied: udma_perftest -> ${SCRIPT_DIR}/output/udma_perftest"
    fi
fi

if [[ "$MODE" == "simt" || "$MODE" == "all" ]]; then
    if [ -d "${SCRIPT_DIR}/simt_rma_perftest/output" ]; then
        mkdir -p "${SCRIPT_DIR}/output/simt_rma_perftest"
        cp -r "${SCRIPT_DIR}/simt_rma_perftest/output"/* "${SCRIPT_DIR}/output/simt_rma_perftest/"
        echo "Copied: simt_rma_perftest -> ${SCRIPT_DIR}/output/simt_rma_perftest"
    fi
    if [ -d "${SCRIPT_DIR}/simt_rma_ub2gm_perftest/output" ]; then
        mkdir -p "${SCRIPT_DIR}/output/simt_rma_ub2gm_perftest"
        cp -r "${SCRIPT_DIR}/simt_rma_ub2gm_perftest/output"/* "${SCRIPT_DIR}/output/simt_rma_ub2gm_perftest/"
        echo "Copied: simt_rma_ub2gm_perftest -> ${SCRIPT_DIR}/output/simt_rma_ub2gm_perftest"
    fi
fi

echo -e "\n=============================================="
echo "All tests completed!"
echo "Output directory: ${SCRIPT_DIR}/output"
echo "=============================================="

# 运行 perf_data_process.py 分别处理 output 下的子目录
PERF_SCRIPT="${SCRIPT_DIR}/../utils/perf_data_process.py"
if [ -f "${PERF_SCRIPT}" ]; then
    if [ "$ANALYSE_MODE" = "plot" ] || [ "$ANALYSE_MODE" = "md" ]; then
        echo -e "\n========== Generating performance charts =========="
        cmd_args=("-d" "${SCRIPT_DIR}/output")
        if [ "$ANALYSE_MODE" = "md" ]; then
            # md模式，图和md都生成
            true
        else
            # plot模式，只生成图，不生成md
            cmd_args+=("--no-markdown")
        fi
        python3 "${PERF_SCRIPT}" "${cmd_args[@]}"
    fi
fi
