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
BUILD_DIR=""
SOC_TYPE=""
ENGINE=""
CASE_NAME=""
MSSANITIZER=OFF
RELAY_SUPPORT=OFF
RDMA_BACKEND=""
TARGET=shmem_benchmark

die() { echo "[ERROR] $*" >&2; exit 1; }
usage() {
    cat <<'EOF'
Usage: bash build.sh --soc-type Ascend910B|Ascend950 --case NAME --engine mte|sdma|udma|rdma [options]
  --case NAME                 Select p2p, broadcast, incast, alltoall, atomic
  --engine mte|sdma|udma|rdma  Select one backend
  --enable-mssanitizer        Instrument the device kernel for msSanitizer
  --enable-relay              Build the Ascend950 UDMA relay variant
  --build-dir DIR             Build directory (default: artifacts/build/<case>/<engine>-<variant>)
  --rdma-backend XSCALE|HNS_1825  Required for Ascend950 RDMA
  --target NAME               Benchmark CMake target (default: shmem_benchmark)
Source the CANN environment before running. No install, packaging or tests are run.
EOF
}

while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --enable-mssanitizer) MSSANITIZER=ON; shift ;;
        --enable-relay) RELAY_SUPPORT=ON; shift ;;
        --soc-type|--case|--engine|--build-dir|--rdma-backend|--target)
            [[ $# -ge 2 && -n "$2" ]] || die "$1 requires a value"
            case "$1" in
                --soc-type) SOC_TYPE="$2" ;;
                --case) CASE_NAME="$2" ;;
                --engine) ENGINE="$2" ;;
                --build-dir) BUILD_DIR="$2" ;;
                --rdma-backend) RDMA_BACKEND="$2" ;;
                --target) TARGET="$2" ;;
            esac
            shift 2 ;;
        *) die "Unknown option: $1 (see --help)" ;;
    esac
done

case "$SOC_TYPE" in Ascend910B|Ascend950) ;; *) die "--soc-type must be Ascend910B or Ascend950" ;; esac
[[ -n "$CASE_NAME" && -n "$ENGINE" ]] || die "--case and --engine are required"
case "$ENGINE" in mte|sdma|udma|rdma) ;; *) die "Invalid --engine: $ENGINE" ;; esac
case "$CASE_NAME:$ENGINE" in
    p2p:*|incast:*|broadcast:*|alltoall:*|atomic:mte|atomic:udma|atomic:rdma) ;;
    *) die "Unsupported benchmark pair: $CASE_NAME/$ENGINE" ;;
esac
[[ "$SOC_TYPE" == Ascend950 || ( "$ENGINE" != udma && "$CASE_NAME" != atomic ) ]] ||
    die "UDMA and Atomic require Ascend950"
case "$CASE_NAME:$ENGINE:$SOC_TYPE" in
    incast:sdma:Ascend950|broadcast:sdma:Ascend950|alltoall:sdma:Ascend950)
        die "SDMA Team requires Ascend910B" ;;
esac
if [[ "$RELAY_SUPPORT" == ON ]]; then
    [[ "$SOC_TYPE" == Ascend950 && "$CASE_NAME" == p2p && "$ENGINE" == udma ]] ||
        die "--enable-relay requires the Ascend950 p2p/udma pair"
fi
if [[ -n "$RDMA_BACKEND" ]]; then
    [[ "$ENGINE" == rdma && "$SOC_TYPE" == Ascend950 ]] || die "--rdma-backend applies only to Ascend950 RDMA"
    case "$RDMA_BACKEND" in XSCALE|HNS_1825) ;; *) die "Invalid --rdma-backend: $RDMA_BACKEND" ;; esac
elif [[ "$ENGINE" == rdma && "$SOC_TYPE" == Ascend950 ]]; then
    die "Ascend950 RDMA requires --rdma-backend XSCALE or HNS_1825"
fi
[[ "$CASE_NAME:$ENGINE" != atomic:rdma || "$RDMA_BACKEND" == XSCALE ]] || die "Atomic RDMA requires XSCALE"
variant="${SOC_TYPE}-${RDMA_BACKEND:-default}-${RELAY_SUPPORT}-OFF-${MSSANITIZER}"
: "${BUILD_DIR:=${SCRIPT_DIR}/artifacts/build/${CASE_NAME}/${ENGINE}-${variant}}"

[[ -f "${PROJECT_ROOT}/CMakeLists.txt" ]] || die "Missing repository CMakeLists.txt: $PROJECT_ROOT"
CANN_HOME="${ASCEND_HOME_PATH:-}"
[[ -n "$CANN_HOME" ]] || die "ASCEND_HOME_PATH is unset; source CANN set_env.sh first"
[[ -x "${CANN_HOME}/bin/bisheng" ]] || die "Compiler not found: ${CANN_HOME}/bin/bisheng"
export ASCEND_TOOLKIT_HOME="$CANN_HOME"
export PATH="${CANN_HOME}/bin:${PATH}"
command -v cmake >/dev/null || die "cmake is not available"
mkdir -p "$BUILD_DIR"
BUILD_DIR=$(cd -P "$BUILD_DIR" && pwd -P)
# Share the directory lock used by the Framework while compiling or running a verified binary.
if command -v flock >/dev/null; then
    if [[ ${BENCHMARK_BUILD_LOCK_FD:-} =~ ^[0-9]+$ && /proc/self/fd/${BENCHMARK_BUILD_LOCK_FD} -ef $BUILD_DIR ]]; then
        flock -x "$BENCHMARK_BUILD_LOCK_FD"
    else
        exec {benchmark_lock_fd}<"$BUILD_DIR"
        flock -x "$benchmark_lock_fd"
    fi
fi
if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    for setting in "ACLSHMEM_BENCHMARK_CASE=$CASE_NAME" "ACLSHMEM_BENCHMARK_ENGINE=$ENGINE" "SOC_TYPE=$SOC_TYPE" \
        "ACLSHMEM_RDMA_BACKEND=$RDMA_BACKEND" "ACLSHMEM_RELAY_SUPPORT=$RELAY_SUPPORT" \
        "ACLSHMEM_SIMT_SUPPORT=OFF" "USE_MSSANITIZER=$MSSANITIZER"; do
        key=${setting%%=*}
        cached=$(sed -n "s/^$key:[^=]*=//p" "$BUILD_DIR/CMakeCache.txt")
        [[ "$cached" == "${setting#*=}" ]] || die "Build directory has a different $key; use a new --build-dir"
    done
fi

# Same dependency version and location as scripts/build.sh. Reuse offline copies.
if [[ "$SOC_TYPE" == Ascend950 ]]; then
    JSON_DIR="${PROJECT_ROOT}/3rdparty/json"
    JSON_HEADER="${JSON_DIR}/single_include/nlohmann/json.hpp"
    if [[ ! -f "$JSON_HEADER" ]]; then
        mkdir -p "$PROJECT_ROOT/3rdparty"
        (
            flock -x 9
            [[ ! -f "$JSON_HEADER" ]] || exit 0
            [[ ! -e "$JSON_DIR" && ! -L "$JSON_DIR" ]] || die "Missing $JSON_HEADER; complete the existing JSON dependency (v3.11.3) before retrying"
            command -v git >/dev/null || die "git is required to prepare nlohmann/json v3.11.3"
            staging=$(mktemp -d "$PROJECT_ROOT/3rdparty/.benchmark-json.XXXXXX")
            trap 'rm -rf -- "$staging"' EXIT
            echo "[INFO] Preparing nlohmann/json v3.11.3"
            git clone --branch v3.11.3 --depth 1 https://gitcode.com/GitHub_Trending/js/json.git "$staging" ||
                die "Could not prepare nlohmann/json; for offline builds, provide $JSON_HEADER"
            (cd "$staging" && sha256sum -c "$SCRIPT_DIR/config/json.sha256") || die "Unexpected json.hpp content"
            mv -T "$staging" "$JSON_DIR"
        ) 9<"$PROJECT_ROOT/3rdparty"
    fi
fi

RDMA_SUPPORT=OFF
[[ "$ENGINE" != rdma ]] || RDMA_SUPPORT=ON
# Host and Device sources are declared in the benchmark targets of the main CMake project.
configure=(cmake -S "$PROJECT_ROOT" -B "$BUILD_DIR"
    -DCMAKE_BUILD_TYPE=Release -DUSE_EXAMPLES=ON -DACLSHMEM_BENCHMARK_ONLY=ON
    -DACLSHMEM_PERFTEST_ONLY=OFF -DUSE_UNIT_TEST=OFF -DPYEXPAND_EXAMPLE=OFF
    "-DUSE_MSSANITIZER=${MSSANITIZER}" "-DACLSHMEM_BENCHMARK_CASE=${CASE_NAME}"
    "-DACLSHMEM_BENCHMARK_ENGINE=${ENGINE}" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    -DUSE_CXX11_ABI=ON -DENABLE_CANN_BUILD=OFF
    -DENABLE_ASCENDC_DUMP=OFF "-DSOC_TYPE=${SOC_TYPE}"
    "-DACLSHMEM_RDMA_SUPPORT=${RDMA_SUPPORT}" "-DACLSHMEM_SIMT_SUPPORT=OFF"
    "-DACLSHMEM_RELAY_SUPPORT=${RELAY_SUPPORT}" -DACLSHMEM_MULTI_LINK_SUPPORT=OFF
    -UACLSHMEM_RDMA_BACKEND "-DCMAKE_C_COMPILER=${CANN_HOME}/bin/bisheng"
    "-DCMAKE_CXX_COMPILER=${CANN_HOME}/bin/bisheng")
if [[ -n "$RDMA_BACKEND" ]]; then
    configure+=("-DACLSHMEM_RDMA_BACKEND=${RDMA_BACKEND}")
fi
echo "[INFO] Configuring benchmark: soc=$SOC_TYPE case=$CASE_NAME engine=$ENGINE build=$BUILD_DIR"
"${configure[@]}"
cmake --build "$BUILD_DIR" --target aclshmem_bootstrap_config_store "$TARGET"
