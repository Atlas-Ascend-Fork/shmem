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

set -ex

if [ -f "${WORKSPACE}/.gitcode/scripts/common.sh" ];then
    source ${WORKSPACE}/.gitcode/scripts/common.sh
else
    source ${WORKSPACE}/common.sh
fi
# 检查变更文件是否全部为文档（docs/ 开头 或 .md 结尾）
check_docs_changes ${WORKSPACE}/pr_filelist.txt

# 加载cann 环境变量
ASCEND_SET_ENV=/home/jenkins/Ascend/ascend-toolkit/set_env.sh
source "${ASCEND_SET_ENV}"
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
chown -R root:root "${ASCEND_HOME_PATH}/aarch64-linux/lib64" \
    || echo "[WARN] chown ${ASCEND_HOME_PATH}/aarch64-linux/lib64 failed, UT may fail on hybm load"
chmod -R go-w "${ASCEND_HOME_PATH}/aarch64-linux/lib64" \
    || echo "[WARN] chmod ${ASCEND_HOME_PATH}/aarch64-linux/lib64 failed, UT may fail on hybm load"
unset ASCEND_RT_VISIBLE_DEVICES
# 打印环境信息
env_info

export ACLSHMEM_LOG_TO_STDOUT=1 #开启日志
bash -x scripts/build.sh -uttests
if [ ${task_name} = "UT_part1" ];then
    export GTEST_TOTAL_SHARDS=2
    export GTEST_SHARD_INDEX=0
    bash scripts/run.sh -ranks 2 -ipport 127.0.0.1:$((RANDOM % 60000 + 1024))
else
    export GTEST_TOTAL_SHARDS=2
    export GTEST_SHARD_INDEX=1
    bash scripts/run.sh -ranks 2 -ipport 127.0.0.1:$((RANDOM % 60000 + 1024))
fi
