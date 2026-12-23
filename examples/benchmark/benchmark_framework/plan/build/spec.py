# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Freeze device selection and compile inputs for a single native worker."""
import logging
import os
from pathlib import Path, PurePosixPath, PureWindowsPath

from ...common import RDMA_BACKENDS, TEAM_SCOPES, file_hash, fingerprint, map_visible_device_ids, require
from ...common.p2p_qp_layout import P2P_EXECUTION_CONTRACT
from ...common.project_paths import CONFIG_ROOT, REPOSITORY_ROOT

BUILD_TARGET = "shmem_benchmark"
LIBRARIES = ("libshmem.so", "libshmem_utils.so", "aclshmem_bootstrap_config_store.so", "libshmem_benchmark_kernel.so")


def resolve_build_environment(config, environment, *, soc_type=None, rdma_backend=None):
    """Resolve selected device facts and compile options from a saved snapshot."""
    devices = resolve_devices(environment, config)
    detected = {device["soc_type"] for device in devices}
    require(None not in detected and "" not in detected,
            "environment: cannot identify the selected NPU platform for compilation")
    require(len(detected) == 1, "environment: selected NPUs require different build platforms")
    actual = detected.pop()
    require(soc_type is None or soc_type == actual,
            f"environment: requested soc_type={soc_type} conflicts with detected {actual}")
    target = {"soc_type": actual, "devices": devices}
    if config["engine"] == "rdma" and actual == "Ascend950":
        candidates = {nic["backend"] for nic in environment["rdma_devices"] if nic["backend"]}
        target["rdma_backend_source"] = "explicit" if rdma_backend is not None else "observed"
        if rdma_backend is None and len(candidates) == 1:
            rdma_backend = next(iter(candidates))
        if candidates and rdma_backend and rdma_backend not in candidates:
            logging.getLogger(__name__).warning("RDMA backend %s not observed; candidates: %s",
                                               rdma_backend, sorted(candidates))
    _validate_target(config, actual, rdma_backend)
    return dict(target, rdma_backend=rdma_backend)


def _build_feature(config):
    return "relay" if config["case_config"].get("algorithm") == "relay" else None


def _validate_target(config, soc, rdma):
    case, engine = config["case"], config["engine"]
    team = case in TEAM_SCOPES
    feature = _build_feature(config)
    require(case in ("p2p", "atomic") or team,
            f"unsupported case={case}: no native suite worker for this request")
    require(soc in ("Ascend910B", "Ascend950"), f"environment: unknown build platform {soc}")
    if engine == "rdma" and soc == "Ascend950":
        require(rdma in RDMA_BACKENDS,
                "environment: Ascend950 RDMA needs a unique backend; specify --rdma-backend XSCALE or HNS_1825")
    else:
        require(rdma is None, "rdma_backend is a compile option only for Ascend950 RDMA")
    if case == "p2p":
        explicit = engine == "sdma" or (engine == "udma" and feature != "relay") or (engine == "rdma" and rdma)
        api = "qp" if explicit else "default"
        require(config["api_variant"] == api, f"api_variant: {soc} {engine} requires {api} for this path")
    if feature == "relay":
        require(soc == "Ascend950", "algorithm=relay requires Ascend950 UDMA")
        return
    if case == "atomic":
        require(soc == "Ascend950", "engine: Atomic requires Ascend950")
        require(engine != "rdma" or rdma == "XSCALE", "Atomic RDMA requires XSCALE")
        return
    require(engine != "udma" or soc == "Ascend950", "engine: direct UDMA requires Ascend950")
    if engine == "sdma" and (team or config["operation"] == "put"):
        require(soc == "Ascend910B", f"operation: SDMA {config['operation'].capitalize()} requires Ascend910B")
    if engine == "rdma":
        queues = config["engine_config"]["qps_per_peer"]
        if soc == "Ascend910B":
            require(config["api_variant"] == "default" and queues == 1,
                    "api_variant: IN_DIE requires default and one QP")
        elif team:
            require(config["api_variant"] == "qp", f"api_variant: {rdma} team requires explicit QP")
        if config["engine_config"]["mode"] == "aggregate":
            require(rdma != "HNS_1825", "engine_config.mode: HNS_1825 has no aggregate API")
            require(rdma != "XSCALE" or config["api_variant"] == "qp",
                    "api_variant: XSCALE aggregate requires explicit QP")


def local_ranks(host, launch):
    require(launch["launcher"] == "local", "Launch currently starts local processes only")
    require(launch.get("bootstrap", "default") == "default", "Launch supports default bootstrap only")
    require(launch.get("control_transport") in (None, "parent_ipc") and launch.get("coordinator_endpoint") is None,
            "Launch has no selectable control_transport/coordinator_endpoint")
    ranks = sorted(launch["rank_map"], key=lambda rank: rank["pe"])
    require(all(rank["host"] in (host.get("hostname"), "localhost", "127.0.0.1", "::1") for rank in ranks),
            "environment: no local snapshot for one or more launch.rank_map hosts")
    ids = [rank["device_id"] for rank in ranks]
    return ranks, map_visible_device_ids(host.get("ascend_rt_visible_devices"), ids)


def resolve_devices(environment, config):
    """Bind local host aliases to physical inventory and freeze per-PE capacity decisions."""
    host = environment["host"]
    ranks, physical_ids = local_ranks(host, config["launch"])
    width = config["resources"]["cores"]
    mapping = "ASCEND_RT_VISIBLE_DEVICES" if host.get("ascend_rt_visible_devices") else "runtime_id"
    inventory = {device["device_id"]: device for device in environment["devices"]}
    devices, unknown = [], []
    for rank, physical in zip(ranks, physical_ids):
        require(physical in inventory,
                f"launch.rank_map: runtime device {rank['device_id']} maps to missing inventory device {physical}")
        device = inventory[physical]
        cores = device.get("capabilities", {}).get("vector_cores", {})
        observed = cores.get("status") == "observed"
        if observed:
            require(width <= cores["value"],
                    f"PE {rank['pe']}, runtime device {rank['device_id']} needs {width} Vector Cores, "
                    f"observed {cores['value']} ({cores['source']})")
        else:
            unknown.append(f"PE {rank['pe']}/device {rank['device_id']} ({cores.get('status', 'unknown')})")
        memory = {k: v for k, v in device.get("memory", {}).items() if k in ("hbm_used_mb", "hbm_total_mb")}
        item = dict(pe=rank["pe"], host=rank["host"], device_id=rank["device_id"], inventory_device_id=physical,
                    mapping_source=mapping, soc_type=device["soc_type"], vector_capacity="observed" if observed else "runtime",
                    memory=memory, capabilities=device.get("capabilities", {}))
        if config["engine"] == "rdma":
            item["roce"] = {key: device.get("roce", {}).get(key) for key in ("ip", "health")}
        devices.append(item)
    if unknown:
        logging.getLogger(__name__).warning("Vector Core capacity requires a runtime check for width %d: %s",
                                            width, ", ".join(unknown))
    return devices


def source_digest(project_root):
    root = Path(project_root)
    direct = ("CMakeLists.txt", "examples/CMakeLists.txt", "examples/benchmark/CMakeLists.txt",
              "examples/benchmark/build.sh", "examples/benchmark/benchmark_framework/common/soc_timer_rates.h")
    inputs = {root / name for name in direct}
    folders = ["src", "include", "cmake", "tools", "examples/utils", "examples/benchmark/suite"]
    third_party = root / "3rdparty"
    if third_party.is_dir():
        folders.extend(p.relative_to(root) for p in third_party.iterdir() if p.is_dir()
                       and p.name != "json" and not p.name.startswith(".benchmark-json."))
    for folder in folders:
        inputs.update(path for path in (root / folder).rglob("*")
                      if (path.suffix.lower() in {".c", ".cc", ".cpp", ".h", ".hpp", ".cmake", ".in", ".def"}
                          or path.name == "CMakeLists.txt") and path.is_file())
    files = [(p.relative_to(root).as_posix(), file_hash(p)) for p in sorted(inputs) if p.is_file()]
    # build.sh fetches this exact v3.11.3 single header on a clean Ascend950 checkout.
    header = "3rdparty/json/single_include/nlohmann/json.hpp"
    path = root / header
    if path.is_file():
        digest = file_hash(path)
    else:
        digest = (CONFIG_ROOT / "json.sha256").read_text(encoding="ascii").splitlines()[-1].split()[0]
    files.append((header, digest))
    return fingerprint(files)


def create_build_spec(config, target, environment, build_dir, *, project_root=REPOSITORY_ROOT):
    """Keep compile identity and output location once; construct argv only for a build."""
    project_root, build_dir = Path(project_root).resolve(), Path(build_dir).resolve()
    feature = _build_feature(config)
    cann = environment["software"].get("cann", {})
    home = cann.get("home")
    worker, engine = config["case"], config["engine"]
    compiler = Path(home) / "bin/bisheng" if home else None
    flags = {k: os.environ.get(k, "") for k in ("CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "CMAKE_PREFIX_PATH")}
    identity = dict(case=worker, backend=engine, compile_environment=flags, soc=target["soc_type"],
                    rdma=target["rdma_backend"], feature=feature,
                    source=source_digest(project_root), cann_home=home,
                    cann_version=cann.get("version"),
                    compiler=file_hash(compiler) if compiler and compiler.is_file() else None)
    if worker == "p2p":
        identity["p2p_execution_contract"] = P2P_EXECUTION_CONTRACT
    directory = build_dir / worker / engine / fingerprint(identity)
    return dict(identity, cwd=str(project_root), binaries={engine: str(directory / "bin" / BUILD_TARGET)})


def build_identity(spec):
    return {k: v for k, v in spec.items() if k not in ("cwd", "binaries")}


def binary_path(spec):
    """Use the recorded host's syntax even when reading Linux evidence on Windows."""
    path = spec["binaries"][spec["backend"]]
    return PurePosixPath(path) if path.startswith("/") else PureWindowsPath(path)


def build_command(spec):
    command = ["bash", str(Path(spec["cwd"]) / "examples/benchmark/build.sh"),
               "--soc-type", spec["soc"], "--case", spec["case"], "--engine", spec["backend"],
               "--build-dir", str(binary_path(spec).parent.parent), "--target", BUILD_TARGET]
    if spec["rdma"]:
        command += ["--rdma-backend", spec["rdma"]]
    if spec["feature"]:
        command += ["--enable-" + spec["feature"]]
    return command
