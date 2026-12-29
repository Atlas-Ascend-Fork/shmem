# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Read-only machine inventory. No Schema, Plan, compiler or kernel dependency."""

import datetime
import json
import os
import platform
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from ..common import COMMUNICATION_VARIABLES, map_visible_device_ids

from ..common.project_paths import REPOSITORY_ROOT as PROJECT_ROOT
from ..common.software_version_reader import read_software_version
from .cann_environment_detector import collect_cann_environment


def _probe(argv, *, cwd=None, timeout_s=5, attempts=1):
    """Keep failed probes as evidence, never parse their output as hardware facts."""
    history = []
    for _ in range(attempts):
        result = {"command": argv, "returncode": None, "stdout": "", "stderr": ""}
        try:
            completed = subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                                       encoding="utf-8", errors="replace", timeout=timeout_s, shell=False)
            result.update(returncode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)
        except subprocess.TimeoutExpired as exc:
            # Keep partial output as diagnostics, never as successful inventory.
            def text(value):
                return value.decode('utf-8', errors='replace') if isinstance(value, bytes) else value or ''
            result.update(error=str(exc), stdout=text(exc.stdout), stderr=text(exc.stderr))
        except OSError as exc:
            result['error'] = str(exc)
            history.append(dict(result))
            break  # Missing executables/permissions cannot recover by retrying.
        history.append(dict(result))
        if result['returncode'] is not None:
            break
    if len(history) > 1:
        result['attempts'] = history
    return result


def _read(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _soc_type(model):
    name = re.sub(r"\s+", "", model or "").lower()
    if re.fullmatch(r"(?:(?:ascend)?950[\w.-]*|dav-3510[\w.-]*)", name):
        return "Ascend950"
    if re.fullmatch(r"(?:(?:ascend)?910[\w.-]*|dav-220[\w.-]*)", name):
        return "Ascend910B"  # Existing SHMEM build target covers A2/A3.
    return None


def _device_record(npu, chip, logic, model, bus_id=None, memory=None):
    return {"logical_id": logic, "npu_id": npu, "chip_id": chip, "model": model, "soc_type": _soc_type(model),
            "memory": memory or {}, "bus_id": bus_id, "roce": {"ip": None, "health": None}}


def _parse_devices(output):
    """Read both card/chip rows and separate NPU ID/Name columns from npu-smi."""
    devices, card, model = [], None, None
    separate_columns, pending = False, None
    chip_header = "Chip"
    output = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", output)

    def hbm_memory(cells):
        pairs = re.findall(r"(\d+)\s*/\s*(\d+)", cells[-1])
        return ({"hbm_used_mb": int(pairs[-1][0]), "hbm_total_mb": int(pairs[-1][1])}
                if pairs and "HBM-Usage(MB)" in output else {})

    for line in output.splitlines():
        if re.search(r"Process\s+(?:id|name)", line, re.I):
            break
        if line.lstrip().startswith("+"):
            card, model = None, None
            pending = None
            continue
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        if not cells:
            continue
        if cells[0].startswith("Chip"):
            chip_header = " ".join(cells[0].split())
            continue
        if cells[:3] == ["NPU ID", "Name", "Health"]:
            separate_columns = True
            continue
        if separate_columns:
            if len(cells) >= 3 and re.fullmatch(r"\d+", cells[0]) and cells[1]:
                # This layout reports one NPU ID per row, with no chip ID.
                npu = int(cells[0])
                pending = _device_record(npu, None, None, cells[1])
                devices.append(pending)
            elif len(cells) >= 3 and not cells[0] and not cells[1] and pending is not None:
                pending.update(bus_id=cells[2] or None, memory=hbm_memory(cells))
                pending = None
            continue
        header = re.fullmatch(r"(\d+)\s+(.+)", cells[0])
        health_row = len(cells) > 1 and cells[1].upper() in ("OK", "WARNING", "ALARM", "UNKNOWN", "OFFLINE")
        if header and (re.search(r"[A-Za-z]", header[2]) or header[2] in ("910", "950") or health_row):
            card, model = int(header[1]), header[2]
            continue
        chip = re.fullmatch(r"(\d+)(?:\s+(\d+))?", cells[0])
        if chip and card is not None:
            bus_id = cells[1] if len(cells) > 1 else None
            row = _device_record(card, int(chip[1]), None, model, bus_id, hbm_memory(cells))
            if chip[2] is not None:
                if chip_header == "Chip Phy-ID":
                    row["physical_id"] = int(chip[2])
                elif chip_header in ("Chip Logic-ID", "Chip Logic ID"):
                    row["logical_id"] = int(chip[2])
                else:
                    continue
            elif chip_header != "Chip":
                continue
            devices.append(row)
    return devices


def _acl_device_ids(output, visible, warnings):
    # Runtime diagnostics may also be written to stdout.
    try:
        payload = next(line for line in output.splitlines() if line.startswith("ACL_DEVICE_IDS "))
        ids = json.loads(payload.partition(" ")[2])
        if any(logic is None for logic, _ in ids):
            logical = map_visible_device_ids(visible, list(range(len(ids))))
            warnings.append("acl_device_ids: using device visibility for missing logical IDs")
            return [(logical[i] if logic is None else logic, phy) for i, (logic, phy) in enumerate(ids)]
        return ids
    except (StopIteration, ValueError, TypeError) as exc:
        warnings.append(f"acl_device_ids: invalid Runtime response {exc}")
        return []


def _device_inventory(ids, summary, warnings):
    """Keep ACL user order and attach only unambiguous npu-smi details."""
    counts = Counter(phy for _, phy in ids if phy is not None)
    shared = {phy for phy, count in counts.items() if count > 1}
    if shared:
        warnings.append(f"Multiple ACL logical devices share physical IDs {sorted(shared)}; skipping physical lookup")
        ids = [(logic, None if phy in shared else phy) for logic, phy in ids]

    physical_to_logic = {phy: logic for logic, phy in ids if phy is not None}
    details = {}
    for row in _parse_devices(summary):
        logic = row["logical_id"]
        if logic is None:
            # Multi-chip cards report a distinct Phy-ID for each chip.
            logic = physical_to_logic.get(row.get("physical_id", row["npu_id"]))
        if logic is not None:
            details[logic] = row if logic not in details else None

    devices = []
    for device_id, (logic, phy) in enumerate(ids):
        device = details.get(logic)
        if device is None:
            warnings.append(f"No unique npu-smi row for ACL logical device {logic} (physical {phy})")
            device = _device_record(None, None, logic, None)
        devices.append(dict(device, device_id=device_id, logical_id=logic, physical_id=phy))
    return devices


def _rdma_backend(identity):
    # Match identities used by the repository's preinstall_check.sh/run.sh.
    # A generic hns driver, an env var, or a random vendor ID is not proof of 1825.
    if re.search(r"xscale|\bxsc(?:[_\W]|$)", identity, re.I):
        return "XSCALE"
    if re.search(r"\bhrn\w*|hns[\w.-]*1825|1825[\w.-]*hns", identity, re.I):
        return "HNS_1825"
    return None


def _rdma_devices(output, sysfs):
    result = {}
    for block in re.split(r"(?=^hca_id\s*:)", output, flags=re.M):
        match = re.search(r"^hca_id\s*:\s*(\S+)", block, re.M)
        if match:
            name = match[1]
            result[name] = {"name": name, "backend": _rdma_backend(name),
                            "ports": [{"state": state.strip()} for state in
                                      re.findall(r"^\s*state:\s*(.+)$", block, re.M)]}
    for path in sorted(sysfs.glob("*")):
        entry = result.setdefault(path.name, {"name": path.name, "backend": None, "ports": []})
        device = path / "device"
        driver = (device / "driver").resolve().name if (device / "driver").exists() else None
        entry.update(driver=driver, pci_address=device.resolve().name if device.exists() else None,
                     numa_node=_read(device / "numa_node"),
                     vendor_id=_read(device / "vendor"), device_code=_read(device / "device"),
                     net_devices=sorted(p.name for p in (device / "net").glob("*")))
        entry["backend"] = entry["backend"] or _rdma_backend(path.name + " " + (driver or ""))
        ports = [{"port": port.name, "state": _read(port / "state"),
                  "link_layer": _read(port / "link_layer")} for port in sorted((path / "ports").glob("*"))]
        if ports:
            entry["ports"] = ports
    return list(result.values())


def _topology_groups(path, devices):
    """Keep observed outer PCI/UB groups, never infer affinity from NUMA equality."""
    root = ET.parse(str(path)).getroot()
    if root.tag != "system":
        raise ValueError("virtual topology XML root must be system")
    groups = []

    def visit(node):
        if node.tag in ("pci", "ub"):
            groups.append(node)
        else:
            for child in node:
                visit(child)

    visit(root)
    if not groups:
        raise ValueError("no PCI/UB affinity groups")

    def bdf(value):
        match = re.fullmatch(r"(?:([0-9a-f]{4}):)?([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])", value or "", re.I)
        return ((match[1] or "0000") + ":" + match[2]).lower() if match else None

    records = []
    for index, group in enumerate(groups):
        phy_ids = {
            int(node.get("chipphyid"))
            for node in group.iter("npu")
            if (node.get("chipphyid") or "").isdigit()
        }
        buses = {bdf(node.get("busid")) for node in group.iter("pci")} - {None}
        phy_ids.update(d["physical_id"] for d in devices
                       if d["physical_id"] is not None and bdf(d.get("bus_id")) in buses)
        records.append({"kind": group.tag, "group_index": index, "attributes": dict(group.attrib),
                        "physical_ids": sorted(phy_ids),
                        "nic_names": sorted({node.get("name") for node in group.iter("net") if node.get("name")})})
    return {"source": str(path), "groups": records}


def collect_environment(*, project_root=PROJECT_ROOT, sysfs=Path("/sys/class/infiniband"),
                        topology_path=Path("/var/run/ascend-topologyd/virtualTopology.xml"), device_ids=None):
    """Return facts and diagnostics even when tools or permission are unavailable."""
    probes, warnings = {}, []

    def query(key, argv, cwd=None, **options):
        result = probes[key] = _probe(argv, cwd=cwd, **options)
        if result["returncode"] != 0:
            warnings.append(f"{key}: {result.get('error') or result['stderr'] or 'probe failed'}")
            return ""
        return result["stdout"].strip()

    probe = Path(__file__).with_name("vector_core_probe.py")
    observed = query("acl_device_ids", [sys.executable, str(probe), "--device-ids"], timeout_s=30)
    visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    ids = _acl_device_ids(observed, visible_devices, warnings) if observed else []
    summary = query("npu_smi", ["npu-smi", "info"], timeout_s=30, attempts=2)
    topology = query("topology", ["npu-smi", "info", "-t", "topo"])
    rdma = query("ibv_devinfo", ["ibv_devinfo"])
    devices = _device_inventory(ids, summary, warnings)
    for device in devices:
        runtime_id = device["device_id"]
        device["capabilities"] = {
            name: {"value": None, "status": "unknown", "source": None}
            for name in ("vector_cores", "ub_bytes")}
        if device_ids is not None and runtime_id not in device_ids:
            continue
        key = f"acl_vector_cores_{runtime_id}"
        observed = query(key, [sys.executable, str(probe), str(runtime_id)], timeout_s=30)
        match = re.fullmatch(rf"{runtime_id} (aclrtGetDeviceInfo|aclGetDeviceCapability) ([1-9][0-9]*)", observed)
        if match:
            device["capabilities"]["vector_cores"] = {
                "value": int(match[2]), "status": "observed", "source": f"{key}: {match[1]}(device={runtime_id})"}
        elif probes[key]["returncode"] == 0:
            warnings.append(f"{key}: incomplete ACL response for runtime device {runtime_id}")
        if device["physical_id"] is None:
            continue
        prefix = ["hccn_tool", "-i", str(device["physical_id"])]
        address = query(f"hccn_ip_{device['logical_id']}", prefix + ["-ip", "-g"])
        health = query(f"hccn_health_{device['logical_id']}", prefix + ["-net_health", "-g"])
        match = re.search(r"\b(?:ip(?:addr|_addr(?:ess)?|\s+address)?|address)\s*[:=]\s*(\S+)", address, re.I)
        device["roce"]["ip"] = match[1] if match else None
        match = re.search(r"net health status\s*:\s*(\S+)", health, re.I)
        device["roce"]["health"] = match[1] if match else None
    cann = collect_cann_environment()
    driver_home = Path(os.environ.get("ASCEND_DRIVER_PATH", "/usr/local/Ascend/driver"))
    hdk = read_software_version([driver_home / "version.info"])
    branch = query("shmem_branch", ["git", "--no-optional-locks", "rev-parse", "--abbrev-ref", "HEAD"], project_root)
    commit = query("shmem_commit", ["git", "--no-optional-locks", "rev-parse", "HEAD"], project_root)
    dirty = query(
        "shmem_dirty", ["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=no"], project_root
    )
    if not devices:
        warnings.append("No visible ACL devices found. Check the acl_device_ids probe and ASCEND_RT_VISIBLE_DEVICES.")
    for name, version in (("CANN", cann), ("HDK", hdk)):
        if version["version"] is None:
            warnings.append(f"{name} version unavailable; check its version.info and environment paths.")
    groups = None
    try:
        groups = _topology_groups(topology_path, devices)
    except (OSError, ET.ParseError, ValueError) as exc:
        warnings.append(f"UB grouping/RDMA affinity unavailable from {topology_path}: {exc}")
    rdma_devices = _rdma_devices(rdma, Path(sysfs))
    for nic in rdma_devices:
        if nic["backend"] is None:
            warnings.append(f"RDMA NIC {nic['name']}: backend not recognized.")
        if not any(port["state"] for port in nic["ports"]):
            warnings.append(f"RDMA NIC {nic['name']}: port state unavailable.")
    topo = {"raw": topology or None, "virtual_topology": groups,
            "ub_domains": ([group for group in groups["groups"] if group["kind"] == "ub"] or None) if groups else None,
            "rdma_affinity": (groups["groups"] or None) if groups else None}
    return {"collected_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "host": {"hostname": platform.node(), "system": platform.system(),
                     "release": platform.release(), "machine": platform.machine(),
                     "ascend_rt_visible_devices": visible_devices,
                     "ld_library_path": os.environ.get("LD_LIBRARY_PATH"),
                     "communication_environment": {key: os.environ[key] for key in
                         COMMUNICATION_VARIABLES if key in os.environ}},
            "software": {"cann": cann, "hdk": hdk,
                         "shmem": {"branch": branch or None, "commit": commit or None,
                                   "dirty": bool(dirty) if probes["shmem_dirty"]["returncode"] == 0 else None}},
            "devices": devices, "rdma_devices": rdma_devices,
            "topology": topo,
            "probes": probes, "warnings": warnings}
