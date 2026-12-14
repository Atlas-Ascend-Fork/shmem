#!/usr/bin/env python
# coding=utf-8
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared runtime utilities: SoC detection and backend selection.

Reuses the same aclrtGetSocName() path as the C++ examples
(see examples/combine/combine_classic/main.cpp) instead of the unreliable
acl.rt.get_device_info Python wrapper.
"""
import ctypes
import logging
import os
from pathlib import Path

_logger = logging.getLogger(__name__)
_INFINIBAND_CLASS = Path("/sys/class/infiniband")
_MAX_RDMA_DEVICES = 256
_rdma_probe = None
_backend_selections = {}


def _read_proc_maps():
    """Read /proc/self/maps lines; returns [] if inaccessible (container/sandbox/non-Linux)."""
    try:
        return Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def detect_soc():
    """Detect the SoC type via aclrtGetSocName (stable C API, no set_device needed).

    Uses RTLD_LOCAL to avoid polluting the global symbol table, since this
    function may be called from shmem-config (standalone, no torch_npu preload).
    """
    try:
        lib = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_LOCAL)
        func = lib.aclrtGetSocName
        func.restype = ctypes.c_char_p
        soc = func()
        if soc:
            soc_str = soc.decode("utf-8")
            soc_lower = soc_str.lower()
            if any(k in soc_lower for k in ("ascend950", "dav-3510", "3510")):
                return "950"
            if any(k in soc_lower for k in ("ascend910", "dav-220", "dav-2201")):
                return "910"
    except Exception as e:
        _logger.debug("aclrtGetSocName SoC detection failed: %s", e)

    return None


def select_backend():
    """Auto-detect backend via aclrtGetSocName, falling back to "910"."""
    soc = detect_soc()
    return soc if soc else "910"


def _detect_configured_provider(drivers):
    provider_names = {
        "libhrn5-rdmav34.so": "hns1825",
        "libxscale_nda.so": "xscale",
    }
    providers = set()
    for path in drivers.split(":"):
        path = path.strip()
        if not path:
            continue
        name = os.path.basename(path).lower()
        stem, marker, version = name.partition(".so.")
        if marker and all(part.isdigit() for part in version.split(".")):
            name = stem + ".so"
        providers.add(provider_names.get(name))
    incomplete = None in providers
    providers.discard(None)
    if len(providers) > 1:
        return "", "mixed"
    if not providers:
        return "", "unrecognized"
    if incomplete:
        return "", "incomplete"
    return providers.pop(), "unique"


def _backend_from_rdma_name(name):
    # Use provider-specific names documented by the RDMA guide and FAQ.
    name = name.lower()
    if name.startswith("hrn5"):
        return "hns1825"
    if name.startswith("xscale"):
        return "xscale"
    return ""


def _detect_sysfs_provider():
    """Read local RDMA device entries without starting external diagnostics."""
    providers = set()
    incomplete = False
    try:
        with os.scandir(_INFINIBAND_CLASS) as devices:
            for index, entry in enumerate(devices):
                if index >= _MAX_RDMA_DEVICES:
                    return "", "sysfs_device_limit"
                try:
                    if not entry.is_dir():
                        incomplete = True
                        continue
                    provider = _backend_from_rdma_name(entry.name)
                    if not provider:
                        driver = (Path(entry.path) / "device" / "driver").resolve(strict=True)
                        provider = _backend_from_rdma_name(driver.name)
                except (OSError, RuntimeError):
                    incomplete = True
                    continue
                if provider:
                    providers.add(provider)
                else:
                    incomplete = True
    except OSError:
        return "", "sysfs_unavailable"

    if len(providers) > 1:
        return "", "sysfs_mixed"
    if incomplete:
        return "", "sysfs_incomplete"
    if not providers:
        return "", "sysfs_no_devices"
    return providers.pop(), "unique"


def _detect_950_rdma_backend():
    """Cache the configured provider or the local sysfs probe for this process."""
    global _rdma_probe
    if _rdma_probe is None:
        drivers = os.environ.get("IBV_EXTEND_DRIVERS")
        if drivers is None:
            provider, status = _detect_sysfs_provider()
            source = "sysfs"
        else:
            provider, status = _detect_configured_provider(drivers)
            source = "IBV_EXTEND_DRIVERS"
        _rdma_probe = (provider, status, source)
    return _rdma_probe


def _get_backend_selection(package_root):
    """Return the process-cached SoC and RDMA backend selection details."""
    root = Path(package_root).resolve()
    cache_key = str(root)
    if cache_key in _backend_selections:
        return _backend_selections[cache_key]

    detected_soc = detect_soc()
    soc = detected_soc or "910"
    if soc != "950":
        selection = {
            "soc": soc,
            "auto_detected_soc": detected_soc or "unknown",
            "package_default": soc,
            "selected_backend": soc,
            "selection_source": "soc_default",
            "probe_status": "not_applicable",
            "backend_dir": str(Path("backends") / soc),
        }
        _backend_selections[cache_key] = selection
        return selection

    backends = root / "backends"
    has_hns1825 = (backends / "950_hns1825").is_dir()
    has_xscale = (backends / "950_xscale").is_dir()
    has_default = (backends / "950").is_dir()

    if has_hns1825 and has_xscale:
        default_backend = "950_hns1825"
    elif has_hns1825:
        default_backend = "950_hns1825"
    elif has_xscale:
        default_backend = "950_xscale"
    elif has_default:
        default_backend = "950"
    else:
        default_backend = "950"

    provider, probe_status, probe_source = _detect_950_rdma_backend()
    provider_dir = "950_" + provider if provider else ""
    if provider_dir and (backends / provider_dir).is_dir():
        selected_backend = provider_dir
        selection_source = probe_source
    else:
        selected_backend = default_backend
        selection_source = "package_default"
        if provider and not (backends / provider_dir).is_dir():
            probe_status = "provider_not_packaged"

    selection = {
        "soc": soc,
        "auto_detected_soc": detected_soc,
        "package_default": default_backend,
        "selected_backend": selected_backend,
        "selection_source": selection_source,
        "probe_status": probe_status,
        "backend_dir": str(Path("backends") / selected_backend),
    }
    _backend_selections[cache_key] = selection
    return selection


def select_backend_dir(package_root):
    """Return the packaged library directory name for the local SoC and NIC."""
    return _get_backend_selection(package_root)["selected_backend"]
