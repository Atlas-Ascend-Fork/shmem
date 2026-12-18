# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Read the same ACL device attributes as validate_vector_capacity in an isolated process."""
import ctypes
import sys


def read_vector_cores(runtime_id):
    if not 0 <= runtime_id <= 0xffffffff:
        raise ValueError(f"ACL runtime device ID {runtime_id} is outside uint32")
    acl = ctypes.CDLL("libascendcl.so")
    acl.aclInit.argtypes = [ctypes.c_char_p]
    acl.aclFinalize.argtypes = []
    status = acl.aclInit(None)
    if status:
        raise RuntimeError(f"aclInit returned {status}")
    try:
        # aclrtDevAttr::ACL_DEV_ATTR_VECTOR_CORE_NUM and the legacy
        # aclDeviceInfo::ACL_DEVICE_INFO_VECTOR_CORE_NUM have different ABI values.
        for name, attribute in (("aclrtGetDeviceInfo", 201), ("aclGetDeviceCapability", 1)):
            query = getattr(acl, name, None)
            if query is not None:
                query.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
                count = ctypes.c_int64()
                status = query(runtime_id, attribute, ctypes.byref(count))
                if status == 0 and count.value > 0:
                    return name, count.value
        raise RuntimeError(f"no positive ACL Vector Core count for runtime device {runtime_id} (status {status})")
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            status = acl.aclFinalize()
            if status:
                raise RuntimeError(f"aclFinalize returned {status}")
        except (OSError, RuntimeError, AttributeError) as error:
            if not failed:
                raise
            print(f"ACL cleanup also failed: {error}", file=sys.stderr)


if __name__ == "__main__":
    device_id = int(sys.argv[1])
    try:
        api, cores = read_vector_cores(device_id)
    except (AttributeError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
    print(device_id, api, cores)
