# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Query visible devices or the Vector Core count in an isolated ACL process."""
import ctypes
import json
import sys


def _device_ids(acl):
    """Return (logical ID, physical ID) in ACL user-device order."""
    count = ctypes.c_uint32()
    acl.aclrtGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    status = acl.aclrtGetDeviceCount(ctypes.byref(count))
    if status:
        raise RuntimeError(f"aclrtGetDeviceCount returned {status}")

    def read_id(query, user):
        if query is None:
            return None
        query.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
        value = ctypes.c_int32(-1)
        if query(user, ctypes.byref(value)) == 0 and value.value >= 0:
            return value.value
        return None

    logic = (getattr(acl, "aclrtGetLogicDevIdByUserDevId", None) or
             getattr(acl, "rtGetLogicDevIdByUserDevId", None))
    # The deprecated physical-ID API also takes a user ID.
    physical = (getattr(acl, "aclrtGetPhyDevIdByUserDevId", None) or
                getattr(acl, "aclrtGetPhyDevIdByLogicDevId", None))
    return [(read_id(logic, user), read_id(physical, user)) for user in range(count.value)]


def _probe(runtime_id=None):
    if runtime_id is not None and not 0 <= runtime_id <= 0xffffffff:
        raise ValueError(f"ACL runtime device ID {runtime_id} is outside uint32")
    acl = ctypes.CDLL("libascendcl.so")
    acl.aclInit.argtypes = [ctypes.c_char_p]
    acl.aclFinalize.argtypes = []
    status = acl.aclInit(None)
    if status:
        raise RuntimeError(f"aclInit returned {status}")
    try:
        if runtime_id is None:
            return _device_ids(acl)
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
    try:
        if sys.argv[1] == "--device-ids":
            print("ACL_DEVICE_IDS", json.dumps(_probe()))
        else:
            device_id = int(sys.argv[1])
            api, cores = _probe(device_id)
            print(device_id, api, cores)
    except (AttributeError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
