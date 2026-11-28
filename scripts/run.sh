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
readonly CURRENT_DIR=$(pwd)
readonly SCRIPT_DIR=$(dirname $(readlink -f "${BASH_SOURCE[0]}"))
readonly PROJECT_ROOT=$(dirname "$SCRIPT_DIR")
readonly BUILD_PATH="$PROJECT_ROOT/build"
readonly COVERAGE_PATH="$BUILD_PATH/coverage"

lcov_version=$(lcov --version 2>/dev/null)
lcov_not_found=$?

cd ${PROJECT_ROOT}
rm -rf "$COVERAGE_PATH"

set -e
RANK_SIZE="8"
# Bash RANDOM is 15-bit. Combine two samples so concurrent CI jobs are
# less likely to select the same bootstrap port.
RANDOM_VALUE=$(((RANDOM << 15) | RANDOM))
RANDOM_PORT=$((1024 + RANDOM_VALUE % 64512))
IPPORT="tcp://127.0.0.1:${RANDOM_PORT}"
SESSION_ID="127.0.0.1:${RANDOM_PORT}"
GNPU_NUM="8"
FIRST_NPU="0"
FIRST_RANK="0"
if [ -z "${GTEST_FILTER}" ]; then
    TEST_FILTER="*.*"
else
    TEST_FILTER="${GTEST_FILTER}"
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        -ranks)
            if [ -n "$2" ]; then
                if ! [[ "$2" =~ ^[0-9]+$ ]]; then
                    echo "Error: -ranks requires a numeric value."
                    exit 1
                fi
                RANK_SIZE="$2"
                if [ "$GNPU_NUM" -gt "$RANK_SIZE" ]; then
                    GNPU_NUM="$RANK_SIZE"
                    echo "Because GNPU_NUM is greater than RANK_SIZE, GNPU_NUM is assigned the value of RANK_SIZE=${RANK_SIZE}."
                fi
                shift 2
            else
                echo "Error: -ranks requires a value."
                exit 1
            fi
            ;;
        -frank)
            if [ -n "$2" ]; then
                if ! [[ "$2" =~ ^[0-9]+$ ]]; then
                    echo "Error: -frank requires a numeric value."
                    exit 1
                fi
                FIRST_RANK="$2"
                shift 2
            else
                echo "Error: -frank requires a value."
                exit 1
            fi
            ;;
        -ipport)
            if [ -n "$2" ]; then
                if [[ "$2" =~ ^[a-zA-Z0-9/:._-]+$ ]]; then
                    IPPORT="tcp://${2}"
                    SESSION_ID="${2}"
                    shift 2
                else
                    echo "Error: Invalid -ipport format, only alphanumeric and :/_- allowed"
                    exit 1
                fi
            else
                echo "Error: -ipport requires a value."
                exit 1
            fi
            ;;
        -gnpus)
            if [ -n "$2" ]; then
                if ! [[ "$2" =~ ^[0-9]+$ ]]; then
                    echo "Error: -gnpus requires a numeric value."
                    exit 1
                fi
                GNPU_NUM="$2"
                shift 2
            else
                echo "Error: -gnpus requires a value."
                exit 1
            fi
            ;;
        -fnpu)
            if [ -n "$2" ]; then
                if ! [[ "$2" =~ ^[0-9]+$ ]]; then
                    echo "Error: -fnpu requires a numeric value."
                    exit 1
                fi
                FIRST_NPU="$2"
                shift 2
            else
                echo "Error: -fnpu requires a value."
                exit 1
            fi
            ;;
        -test_filter)
            if [ -n "$2" ]; then
                FILTERED_VALUE=$(echo "$2" | sed 's/[;&|]*//g')
                if [ -z "$FILTERED_VALUE" ]; then
                    echo "Invalid test_filter value"
                    exit 1
                fi
                ESCAPED_VALUE=$(printf '%q' "$FILTERED_VALUE")
                TEST_FILTER="*$ESCAPED_VALUE*"
                shift 2
            else
                echo "Error: -test_filter requires a value."
                exit 1
            fi
            ;;
        *)
            echo "Error: Unknown option $1."
            exit 1
            ;;
    esac
done
echo "Using SHMEM bootstrap endpoint: ${IPPORT}"
export SHMEM_UID_SESSION_ID="${SESSION_ID}"
export SMEM_CONF_STORE_TLS_ENABLE=0
export LD_LIBRARY_PATH=${PROJECT_ROOT}/build/lib:${ASCEND_HOME_PATH}/lib64:$LD_LIBRARY_PATH

# HBM 内存泄漏检查: UT 运行前采样基线(采样失败仅警告, 不阻塞 UT)
readonly HBM_STATE_FILE="$BUILD_PATH/hbm_baseline_$$.txt"
bash "$PROJECT_ROOT/tests/unittest/scripts/hbm_leak_check.sh" before "$FIRST_NPU" "$GNPU_NUM" "$HBM_STATE_FILE" || true

# Run unit test
cd "$BUILD_PATH"
UT_RC=0
./bin/aclshmem_unittest "$RANK_SIZE" "$IPPORT" "$GNPU_NUM" "$FIRST_RANK" "$FIRST_NPU"  --gtest_output=xml:test_detail.xml --gtest_filter=${TEST_FILTER} || UT_RC=$?

TOPO_UT_RC=0
TOPO_UT_TARGET="aclshmem_topo_unittest"
if [[ -x "./bin/${TOPO_UT_TARGET}" ]]; then
    "./bin/${TOPO_UT_TARGET}" --gtest_output="xml:${TOPO_UT_TARGET}_detail.xml" --gtest_filter=${TEST_FILTER} || TOPO_UT_RC=$?
fi

# MPI bootstrap UT: 需要 2 个 PE、2 张卡以及可用的 mpiexec
MPI_UT_RC=0
MPI_UT_TARGET="aclshmem_mpi_unittest"
if [[ -x "./bin/${MPI_UT_TARGET}" ]] && command -v mpiexec >/dev/null 2>&1 && [[ "$GNPU_NUM" -ge 2 ]]; then
    # Each case finalizes MPI; a fresh process group is required for the next case.
    if MPI_TEST_LIST=$("./bin/${MPI_UT_TARGET}" --gtest_list_tests --gtest_filter="${TEST_FILTER}"); then
        MPI_TESTS=$(printf '%s\n' "$MPI_TEST_LIST" | awk '
            /^[^[:space:]].*\.$/ { suite = $1; next }
            /^[[:space:]]+[^[:space:]#]/ { if (suite != "") print suite $1 }
        ')
        while IFS= read -r MPI_TEST; do
            [[ -n "$MPI_TEST" ]] || continue
            MPI_REPORT="${MPI_UT_TARGET}_${MPI_TEST//./_}_detail.xml"
            # Only rank 0 writes XML; other ranks must not overwrite its report.
            OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
                SHMEM_UT_FIRST_DEVICE="$FIRST_NPU" \
                mpiexec -n 2 bash -c '
                    rank="${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-0}}"
                    if [[ "$rank" == "0" ]]; then
                        exec "$0" --gtest_output="xml:$1" --gtest_filter="$2"
                    else
                        exec "$0" --gtest_filter="$2"
                    fi
                ' "./bin/${MPI_UT_TARGET}" "$MPI_REPORT" "$MPI_TEST" </dev/null || MPI_UT_RC=$?
        done <<< "$MPI_TESTS"
    else
        MPI_UT_RC=$?
    fi
elif [[ -x "./bin/${MPI_UT_TARGET}" ]]; then
    echo "Skip ${MPI_UT_TARGET}: mpiexec or at least 2 devices is unavailable."
fi

# HBM 内存泄漏检查: UT 运行后再次采样并与基线对比, 检测到泄漏时最终退出码非 0
HBM_RC=0
bash "$PROJECT_ROOT/tests/unittest/scripts/hbm_leak_check.sh" after "$FIRST_NPU" "$GNPU_NUM" "$HBM_STATE_FILE" || HBM_RC=$?

# Collect coverage
if [[ $lcov_not_found -ne 0 ]]; then
    echo "lcov not found, code coverage generation will skipped."
else
    echo "Using $lcov_version"
    if [[ ! $lcov_version =~ ([0-9]+)\.([0-9]+) ]]; then
        echo "Unable to determine lcov version: $lcov_version" >&2
        exit 1
    fi
    lcov_major=$((10#${BASH_REMATCH[1]}))
    lcov_minor=$((10#${BASH_REMATCH[2]}))
    coverage_rc=(--rc lcov_branch_coverage=1)
    capture_errors=()
    remove_errors=()
    if (( lcov_major >= 2 )); then
        coverage_rc=(--rc branch_coverage=1)
        remove_errors=(--ignore-errors unused)
        # Function end-line conflicts changed category in lcov 2.1.
        if (( lcov_major == 2 && lcov_minor == 0 )); then
            capture_errors=(--ignore-errors mismatch)
        else
            capture_errors=(--ignore-errors inconsistent)
        fi
    fi
    mkdir -p "$COVERAGE_PATH"
    cd "$COVERAGE_PATH"
    # GCC/gcov may report conflicting end lines for GoogleTest macro-generated functions.
    # Limit error-category suppression to capture and the optional exclusion pattern.
    lcov -d "$BUILD_PATH" --c --output-file "$COVERAGE_PATH/coverage.info" "${capture_errors[@]}" "${coverage_rc[@]}" --rc lcov_excl_br_line="LCOV_EXCL_BR_LINE|SHM_LOG_*|SHM_ASSERT*|ACLSHMEM_CHECK_RET"
    lcov -e "$COVERAGE_PATH/coverage.info" "*/src/host/*" -o "$COVERAGE_PATH/coverage.info" "${coverage_rc[@]}"
    lcov -r "$COVERAGE_PATH/coverage.info" "*src/host/common/*" -o "$COVERAGE_PATH/coverage.info" "${remove_errors[@]}" "${coverage_rc[@]}"
    genhtml -o "$COVERAGE_PATH/result" "$COVERAGE_PATH/coverage.info" --show-details --legend "${coverage_rc[@]}"
fi

cd ${CURRENT_DIR}
if [ "$UT_RC" -ne 0 ]; then
    exit "$UT_RC"
fi
if [ "$TOPO_UT_RC" -ne 0 ]; then
    exit "$TOPO_UT_RC"
fi
if [ "$MPI_UT_RC" -ne 0 ]; then
    exit "$MPI_UT_RC"
fi
exit "$HBM_RC"
