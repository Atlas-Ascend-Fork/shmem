# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Build a browser view from saved facts, including runs with no performance data."""
from collections import defaultdict
from itertools import islice
from pathlib import Path

from ..common import TEAM_SCOPES, fingerprint, read_json, require, require_format
from ..common.p2p_qp_layout import is_identity_mapping
from ..plan.tasks import sizes
from ..results.metric_registry import catalog
from ..results.statistics import describe
from ..results.result_processor import read_results


def _chart_key(conditions, axis):
    """Exclude only the selected dimension. Preserve nonidentity QP ownership."""
    config = conditions["config"]
    engine, case, res = config["engine_config"], config["case_config"], config["resources"]
    if axis in ("cores", "qps"):
        omit = {"qps_per_peer", "local_qps"} if axis == "qps" else set()
        if "core_qp_map" in engine and is_identity_mapping(engine["core_qp_map"]):
            omit.add("core_qp_map")
        engine = {k: v for k, v in engine.items() if k not in omit}
        if axis == "cores":
            res = {k: v for k, v in res.items() if k != "cores"}
    elif axis == "pe_count" and config["case"] in TEAM_SCOPES:
        # Team uses the complete WORLD. Match shared rank placements separately.
        launch = {k: v for k, v in config["launch"].items() if k not in ("world_size", "rank_map")}
        config = dict(config, launch=launch)
        case = {k: v for k, v in case.items() if k != "participants_list"}
        # Probe descriptions include the physical device ID, even on identical cards.
        profiles = {fingerprint({name: (item.get("value"), item["status"]) for name, item in caps.items()})
                    for _, caps in conditions["devices"]}
        conditions = dict(conditions, devices=sorted(profiles))
    elif axis != "pe_count":
        key = "sizes_bytes" if axis == "size_bytes" else axis
        case = {k: v for k, v in case.items() if k != key}
    c = dict(config, case_config=case, engine_config=engine, resources=res)
    return fingerprint(dict(conditions, config=c))


def _team_pe_series(summaries, runs):
    """Connect runs only when adding PEs preserves the existing PE-to-device mapping."""
    layouts = {}
    for run in runs:
        if run["has_coverage"] and run["plan"]["plan"]["config"]["case"] in TEAM_SCOPES:
            plan = run["plan"]["plan"]
            devices = {d["pe"]: (d["inventory_device_id"], d["capabilities"]) for d in plan["target"]["devices"]}
            layouts[run["run_id"]] = [
                (r, devices[r["pe"]])
                for r in sorted(plan["config"]["launch"]["rank_map"], key=lambda r: r["pe"])
            ]
    groups = defaultdict(list)
    for point in sorted(summaries, key=lambda s: -s["dimensions"]["pe_count"]):
        if point["case"] not in TEAM_SCOPES:
            continue
        layout = layouts[point["run_id"]]
        key = point["chart_keys"]["pe_count"]
        for larger, series in groups[key]:
            if larger[:len(layout)] == layout:
                break
        else:
            series = fingerprint([key, layout])
            groups[key].append((layout, series))
        point["chart_keys"]["pe_count"] = series


def _core_durations(rows):
    """Group full-trial durations by direction and core. Never pool different cores."""
    samples = defaultdict(list)
    for row in rows:
        for rates in row.get("directions", ()):
            for core in rates.get("cores", ()):
                samples[rates["direction_id"], core["core_id"]].append(core["duration_us"])
    return [dict(direction_id=direction, core_id=core, **describe(values))
            for (direction, core), values in samples.items()]


def _summary(artifact, run_id, index, rows):
    plan = artifact["plan"]
    c, env, target = plan["config"], plan["environment"], plan["target"]
    case, engine, res = c["case_config"], c["engine_config"], c["resources"]
    requested = sizes(c)[index]
    size = rows[0]["size_bytes"]
    config = {k: v for k, v in c.items() if k != "case_id"}
    config["launch"] = dict(c["launch"], rank_map=sorted(c["launch"]["rank_map"], key=lambda r: r["pe"]))
    config["measurement"] = {k: v for k, v in c["measurement"].items() if k != "repetitions"}
    if "sizes_bytes" in case:
        config["case_config"] = dict(case, sizes_bytes=[requested])
    timer = rows[0]["ranks"][case.get("root", 0)]
    timing, ex = timer["timing"], timer["execution"]
    if c["case"] in TEAM_SCOPES:
        completion = "team_synchronized"
    elif c["case"] == "atomic":
        completion = ex["completion_policy"]
    else:
        completion = ex["completion_effective"]
    build = plan["build"]
    software = env["software"]
    conditions = dict(config=config, hostname=env["host"].get("hostname"), soc=target["soc_type"], rdma=target["rdma_backend"],
                      products=artifact["build"]["sha256"], source=build["source"], compiler=build["compiler"],
                      flags=build["compile_environment"], suite=software.get("shmem"),
                      cann=build["cann_version"], hdk=software.get("hdk", {}).get("version"),
                      devices=[(d["inventory_device_id"], d["capabilities"]) for d in target["devices"]],
                      communication=env["host"].get("communication_environment"), completion=completion,
                      timing={k: timing[k] for k in ("source", "scope", "sample_scope", "frequency_hz", "frequency_source")})
    dimensions = dict(size_bytes=size, cores=res["cores"], pe_count=c["launch"]["world_size"],
                      qps=engine.get("qps_per_peer", engine.get("local_qps")))
    if "atomic_batch" in case:
        dimensions["atomic_batch"] = case["atomic_batch"]
    stats = {k: describe([r["metrics"][k] for r in rows]) for k in rows[0]["metrics"]}
    # Team archives use the same key for a different rate. Keep it out of the two-direction P2P series.
    if timer["worker"] in TEAM_SCOPES and "diagnostic_gbps" in stats:
        stats["payload_rate_gbps"] = stats.pop("diagnostic_gbps")
        stats["payload_rate_gibps"] = stats.pop("diagnostic_gibps")
    keys = {k: _chart_key(conditions, k) for k in dimensions}
    return dict(run_id=run_id, point_id=index, case=c["case"], case_id=c["case_id"],
                operation=case.get("atomic_operation", c["operation"]), engine=c["engine"],
                algorithm=case.get("algorithm", "direct"), size_bytes=size,
                requested_size_bytes=requested, size_scope=ex.get("size_scope", case.get("size_scope")), completion=completion,
                timing_scope=timing["scope"], sample_scope=timing["sample_scope"], sample_unit="batch_mean",
                samples=len(rows), metric_statistics=stats, core_duration_us=_core_durations(rows),
                correctness=rows[0]["correctness"], dimensions=dimensions,
                condition_key=fingerprint(conditions), chart_keys=keys)


def _open(path, produced):
    manifest = None
    if path.is_dir() and (path/"manifest.json").is_file():
        manifest = read_json(path/"manifest.json")
        require_format(manifest, "run")
        # The inline report is the last output before run_cli publishes the completed manifest.
        if produced is not None and manifest["state"] == "rendering":
            manifest["state"] = "completed"
        path = path/"results"
        if (manifest["state"] in ("failed", "interrupted")
                and (not path.exists() or path.is_dir() and not any(path.iterdir()))):
            return manifest, None
    if produced is None:
        if path.is_dir():
            files = list(path.glob("results.*"))
            require(files, f"missing results file in {path}")
            require(len(files) == 1, f"multiple results files in {path}")
            path = files[0]
        try:
            produced = read_results(path)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"invalid results archive {path}: {exc}") from exc
    if manifest:
        run, data = produced
        require(manifest.get("run_id") == run["launch"].get("run_id")
                and manifest.get("plan_hash") == run["artifact"]["plan_hash"]
                and manifest.get("result_count", len(data["records"])) == len(data["records"])
                and (manifest["state"] != "completed" or all(r["status"] == "pass" for r in data["records"])),
                "Run manifest differs from results")
    return manifest, produced


def _coverage(run_id, index, requested, rows, check):
    non_failures = ("pass", "not_run", "running")
    failed_check = check and check["status"] not in non_failures
    failures = [r for r in rows if r["status"] not in non_failures]
    cause = check if failed_check else failures[0] if failures else None
    if not cause:
        # Launch orders the current task before all pending trials.
        cause = check if check and check["status"] == "running" else next(
            (r for r in rows if r["status"] in ("running", "not_run")), {})
    return dict(run_id=run_id, point_id=index, requested_size_bytes=requested, size_bytes=rows[0]["size_bytes"],
                planned=len(rows), passed=sum(r["status"] == "pass" for r in rows), failed=len(failures),
                running=sum(r["status"] == "running" for r in rows),
                not_run=sum(r["status"] == "not_run" for r in rows), check_failures=int(bool(failed_check)),
                task_id=cause.get("id"), status=cause.get("status", "pass"), reason=cause.get("reason"))


def load_model(paths, *, produced=None):
    runs, records, summaries, coverage = [], [], [], []
    require(len({Path(p).resolve() for p in paths}) == len(paths), "duplicate report input")
    for path in paths:
        manifest, saved = _open(path, produced)
        info = manifest or {}
        outcome = dict(run_state=info.get("state"), failed_stage=info.get("failed_stage"), run_error=info.get("error"))
        if not saved:
            runs.append(dict(manifest=manifest, source=str(path), has_coverage=False))
            coverage.append(dict(run_id=manifest.get("run_id") or str(path), point_id=None, requested_size_bytes=None,
                                 size_bytes=None, planned=None, passed=None, failed=None, running=None, not_run=None,
                                 check_failures=None, task_id=None, status=None, reason=None, **outcome))
            continue
        run, data = saved
        plan, launch = run["artifact"]["plan"], run["launch"]
        config = plan["config"]
        run_id = launch.get("run_id", "preview-" + run["artifact"]["plan_hash"][:12])
        require(all(r.get("run_id") != run_id for r in runs), "duplicate Run identity")
        logs = {k: dict(v, text=v["text"][:16384], truncated=len(v["text"]) > 16384)
                for k, v in islice(run["logs"].items(), 128)}
        runs.append(dict(run_id=run_id, source=str(path), manifest=manifest, plan=run["artifact"], launch=launch,
                         log_preview=dict(total=len(run["logs"]), shown=len(logs), omitted=len(run["logs"]) - len(logs)),
                         logs=logs, checks=data["checks"], counts=data["counts"], has_coverage=True))
        groups = defaultdict(list)
        requested = sizes(config)
        for original in data["records"]:
            row = dict(original)
            index = row["point_id"]
            ok = row["status"] == "pass"
            row.update(run_id=run_id, case_id=config["case_id"], case=config["case"],
                       size_bytes=plan["layout"]["points"][index]["size_bytes"] if plan["layout"] else requested[index],
                       capability="supported" if ok else "unknown", correctness="unknown")
            if ok:
                row["correctness"] = "passed" if index in data["checks"] else "not_requested"
            groups[index].append(row)
            records.append(row)
        for index, rows in groups.items():
            point = _coverage(run_id, index, requested[index], rows, data["checks"].get(index))
            point.update(outcome)
            coverage.append(point)
            passed = [r for r in rows if r["status"] == "pass"]
            if passed:
                summaries.append(_summary(run["artifact"], run_id, index, passed))
    _team_pe_series(summaries, runs)
    return dict(runs=runs, records=records, coverage=coverage, summaries=summaries, metric_catalog=catalog(summaries),
                coverage_scope="计划清单" if all(r["has_coverage"] for r in runs) else "部分运行没有完整计划",
                notes=["性能数据仅供分析参考。实际库版本、计时分辨率和通信路径尚未完整采集。",
                       "最小值和最大值表示观测范围。未观测的 API 计数、完成范围和实际 QP 活性保持未知。"])
