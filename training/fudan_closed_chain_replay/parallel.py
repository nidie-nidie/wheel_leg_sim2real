from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

import numpy as np

from policy_switching.contracts import write_json
from university_reproduction.evaluation.metrics import summarize

from . import run


PARTS, PART_SIZE, TOTAL = 8, 16, 128
MAX_CONCURRENCY = 3
THREADS = {name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}


def identity(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def shard_cases(parent):
    if (parent["engine"] != "mujoco" or parent["video"] or parent.get("is_shard", False)
            or parent["num_envs"] != TOTAL or parent["env_indices"] != list(range(TOTAL))):
        raise ValueError("分组父任务必须为完整0至127来源的MuJoCo量化任务")
    physical = parent["physical_case"]
    if physical["num_envs"] != TOTAL or physical["env_indices"] != parent["env_indices"]:
        raise ValueError("父任务的物理来源索引或数量不一致")
    cases = []
    for index in range(PARTS):
        case = deepcopy(parent)
        indices = list(range(index * PART_SIZE, (index + 1) * PART_SIZE))
        case.update(name=f"{parent['name']}_part_{index:02d}", num_envs=PART_SIZE,
            env_indices=indices, is_shard=True, acceptance_eligible=False,
            parent_case=parent["name"], shard_index=index)
        case["physical_case"].update(num_envs=PART_SIZE, env_indices=indices)
        cases.append(case)
    return cases


def _cleanup(jobs, directory, primary_error):
    failures = []
    for job in jobs:
        process, record = job["process"], None
        try:
            if process.poll() is None:
                record = {"pid": process.pid, "scope": "this_batch_owned_process_tree_only",
                          "complete_result": False}
                if os.name == "nt":
                    command = ["taskkill", "/PID", str(process.pid), "/T", "/F"]
                    killed = subprocess.run(command, capture_output=True, timeout=15,
                        creationflags=subprocess.CREATE_NO_WINDOW)
                    record.update(command=command, termination_return_code=killed.returncode,
                        stdout_bytes_hex=killed.stdout.hex(), stderr_bytes_hex=killed.stderr.hex())
                else:
                    process.terminate()
                record["exit_code"] = process.wait(timeout=15)
                write_json(directory / (job["case"]["name"] + ".interrupted.json"), record)
                if os.name == "nt" and killed.returncode:
                    raise RuntimeError("本批进程树清理命令失败")
        except BaseException as error:
            failures.append({"case": job["case"]["name"], "error": type(error).__name__,
                             "message": str(error), "termination": record, "exit_code": process.poll()})
        finally:
            job["log"].close()
    if failures:
        write_json(directory / "worker_cleanup_failure.json",
                   {"primary_error_preserved": primary_error is not None, "failures": failures})
        if primary_error is None:
            raise RuntimeError("本批进程清理失败，原始产物已保留")


def _workers(directory, document, cases, plan_path, smoke_steps):
    from university_reproduction.evaluation.run import isaac_processes

    if isaac_processes():
        raise RuntimeError("检测到Isaac进程，禁止并发启动MuJoCo")
    jobs, primary_error, results = [], None, []
    try:
        for case in cases:
            run.check_records(document["implementation_records"])
            run.check_records(case["physical_case"]["source_records"])
            job = run.launch(directory, case, smoke_steps=smoke_steps, plan_path=plan_path)
            jobs.append(job)
            print("SHARD_STARTED " + json.dumps({"case": case["name"], "pid": job["process"].pid,
                                                   "environment_indices": case["env_indices"]}), flush=True)
        for job in jobs:
            result = run.finish(job)
            results.append(result)
            print("SHARD_FINISHED " + json.dumps(result), flush=True)
        return results
    except BaseException as error:
        primary_error = error
        raise
    finally:
        _cleanup(jobs, directory, primary_error)


def _source_parameters(parent):
    case = parent["physical_case"]
    run.check_records(case["source_records"])
    initial = run.read(Path(case["source_case"]) / "initial.json")
    readback = run.read(initial["parameters"]["readback_path"])
    parameters, expected = readback["parameters"], initial["parameters"]["parameters_sha256"]
    if identity(parameters) != expected or readback["parameters_sha256"] != expected:
        raise ValueError("完整128来源物理参数摘要不一致")
    return parameters, expected


def _parameter_rows(audit, indices, source, source_sha):
    if (not audit["parameters_unchanged"] or audit["source_parameters_sha256"] != source_sha
            or audit["initial_validation"]["selected_environment_indices"] != indices):
        raise ValueError("分组物理来源参数或初态索引改变")
    readback = run.read(audit["readback_path"])
    rows = readback["parameters"]
    if (len(rows) != PART_SIZE or identity(rows) != audit["parameters_sha256"]
            or readback["parameters_sha256"] != audit["parameters_sha256"]):
        raise ValueError("分组实际读回参数摘要或数量不一致")
    active = [source["joint_names"].index(name)
              for name in ("jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right")]
    for row, original in zip(rows, indices, strict=True):
        for name, expected in (("mass_kg", source["masses_kg"][original]),
                ("com_local_m", np.asarray(source["com_xyzw"])[original, :, :3]),
                ("armature_kg_m2", source["armature_kg_m2"][original])):
            np.testing.assert_allclose(row[name], expected, atol=1e-10, rtol=0.)
        inertia = np.asarray(source["inertias_kg_m2_column_major"])[original].reshape(-1, 3, 3).transpose(0, 2, 1)
        np.testing.assert_allclose(row["inertia_link_kg_m2"], inertia, atol=1e-10, rtol=1e-6)
        caps = np.asarray(source["effort_limits_nm"])[original, active]
        np.testing.assert_allclose(row["ctrlrange"], np.c_[-caps, caps], atol=1e-6, rtol=0.)
        if any(row["damping"]) or any(row["frictionloss"]):
            raise ValueError("分组出现额外原生阻尼或摩擦")
        for index, name in enumerate(source["joint_names"]):
            if bool(row["joint_limited"][index]) != (name in ("jOP", "jGH")):
                raise ValueError("分组关节限位集合不同")
            if name in ("jOP", "jGH"):
                np.testing.assert_allclose(row["joint_range"][index], source["limits_rad"][original][index], atol=1e-10, rtol=0.)
    return rows


def _read_shards(parent, cases, directories):
    if cases != shard_cases(parent) or len(directories) != PARTS:
        raise ValueError("子任务与冻结父任务派生结果不同")
    source, source_sha = _source_parameters(parent)
    rows, seen = [], []
    for case, directory in zip(cases, directories, strict=True):
        run.check_records(case["physical_case"]["source_records"])
        if (directory / "failure.json").exists():
            raise ValueError("分组保留了工具异常，不能合并")
        summary = run.verify_result(directory, case)
        completion = run.read(directory / "completion.json")
        run.check_records([completion["summary"]])
        run.check_records(summary["files"])
        if (completion["summary"] != run.sealed(directory / "summary.json")
                or not completion["completed"] or not completion["tool_completed"]
                or summary["case"] != case or not summary["completed"] or not summary["tool_completed"]
                or summary["smoke_only"] or summary["acceptance_eligible"] or summary["sample_count"] != PART_SIZE
                or summary["accepted"] or summary["accepted_fixed_samples"]):
            raise ValueError("分组合并需要未冒充正式验收的完整16环境结果")
        initial, final = summary["initial_audit"], summary["final_audit"]
        initial_rows = _parameter_rows(initial, case["env_indices"], source, source_sha)
        final_rows = _parameter_rows(final, case["env_indices"], source, source_sha)
        if initial_rows != final_rows or initial["parameters_sha256"] != final["parameters_sha256"]:
            raise ValueError("分组前后物理参数改变")
        results = run.read(directory / "results.json")
        if sorted(row["environment"] for row in results) != list(range(PART_SIZE)):
            raise ValueError("分组本地环境编号缺失或重复")
        for result in results:
            original = case["env_indices"][result["environment"]]
            if (result["source_environment"] != original or result["initial_pose"] != original % 8
                    or not (result["success"] or result["reason"])):
                raise ValueError("分组结果来源或终止状态不一致")
            if result["guard_evidence"]:
                evidence = result["guard_evidence"]
                run.check_records([{key: evidence[key] for key in ("path", "bytes", "sha256")}])
                if evidence.get("mapping_evidence"):
                    run.check_records([evidence["mapping_evidence"]])
        seen.extend(case["env_indices"])
        rows.append({"case": case, "directory": directory, "summary": summary, "results": results,
                     "initial_rows": initial_rows, "final_rows": final_rows})
    if sorted(seen) != list(range(TOTAL)):
        raise ValueError("分组来源必须为0至127各一次")
    return rows, source_sha


def _audit(rows, key, source_sha, output):
    physics, pace, parameters = [None] * TOTAL, [None] * TOTAL, [None] * TOTAL
    records = []
    for row in rows:
        audit, indices = row["summary"][key], row["case"]["env_indices"]
        if len(audit["per_environment_physics_steps"]) != PART_SIZE or len(audit["pace_steps"]) != PART_SIZE:
            raise ValueError("真实分组物理计数数量不符")
        for local, original in enumerate(indices):
            steps, updates = audit["per_environment_physics_steps"][local], audit["pace_steps"][local]
            if type(steps) is not int or steps < 0 or updates != (steps + 4) // 5:
                raise ValueError("真实分组物理/PACE计数不一致")
            physics[original], pace[original] = steps, updates
            parameters[original] = row["initial_rows" if key == "initial_audit" else "final_rows"][local]
        records.append({"case": row["case"]["name"], "environment_indices": indices,
            "parameters_sha256": audit["parameters_sha256"], "readback": run.sealed(audit["readback_path"]),
            "control_steps": audit["control_steps"], "physics_schedule_ticks": audit["physics_steps"],
            "summary": run.sealed(row["directory"] / "summary.json")})
    if any(value is None for value in (*physics, *pace, *parameters)):
        raise ValueError("父级读回未覆盖全部128环境")
    parameter_sha = identity(parameters)
    path = output / f"merged_physical_readback_{key}.json"
    write_json(path, {"parameters": parameters, "parameters_sha256": parameter_sha,
                      "source_parameters_sha256": source_sha, "environment_indices": list(range(TOTAL))})
    return {"schema": "ClosedChainIndependentShardAuditV1", "parameters_unchanged": True,
        "parameters_sha256": parameter_sha, "source_parameters_sha256": source_sha, "readback_path": str(path),
        "shard_parameter_readbacks": records, "per_environment_physics_steps": physics, "pace_steps": pace,
        "actual_mj_step_calls": sum(physics), "actual_pace_compute_calls": sum(pace), "one_global_physics_world": False}


def _merge_arrays(rows, frames, results):
    trace, metadata, fields = {}, {}, None
    padding = np.ones((frames, TOTAL), dtype=bool)
    for row in rows:
        with np.load(row["directory"] / "trajectory.npz", allow_pickle=False) as archive:
            if fields is None:
                fields = set(archive.files)
                if fields & {"padding_mask", "recorded"}:
                    raise ValueError("真实子轨迹不能预先包含父级补齐标记")
            elif set(archive.files) != fields:
                raise ValueError("子轨迹字段集合不同")
            length, indices = row["summary"]["recorded_control_frames"], row["case"]["env_indices"]
            if length < 1 or any(result["elapsed_control_steps"] > length for result in row["results"]):
                raise ValueError("真实分组轨迹短于终止前缀")
            for name in sorted(fields):
                values = archive[name]
                if values.ndim < 2 or values.shape[:2] != (length, PART_SIZE):
                    raise ValueError(f"真实分组轨迹维度不符：{name}")
                signature = (values.dtype, values.shape[2:])
                if name not in trace:
                    metadata[name] = signature
                    if np.issubdtype(values.dtype, np.floating):
                        fill = np.nan
                    elif values.dtype == np.bool_:
                        fill = False
                    elif np.issubdtype(values.dtype, np.signedinteger):
                        fill = -1
                    else:
                        raise ValueError(f"未定义的补齐类型：{name}.{values.dtype}")
                    trace[name] = np.full((frames, TOTAL, *values.shape[2:]), fill, dtype=values.dtype)
                    if name == "phase":
                        trace[name][:] = np.asarray([4 if result["success"] else 5 for result in results])[None]
                elif metadata[name] != signature:
                    raise ValueError(f"分组轨迹类型或尾维不同：{name}")
                trace[name][:length, indices] = values
            padding[:length, indices] = False
    if not fields or "active" not in trace or np.any(trace["active"] & padding):
        raise ValueError("真实轨迹缺失或补齐位置被标为active")
    if "mapping_recorded" in trace and np.any(trace["mapping_recorded"][padding]):
        raise ValueError("补齐位置不能冒充真实映射记录")
    trace.update(padding_mask=padding, recorded=~padding)
    return trace


def merge(parent, cases, directories, output):
    if (output / "summary.json").exists() or (output / "trajectory.npz").exists():
        raise FileExistsError("禁止覆盖已有父级合并结果")
    rows, source_sha = _read_shards(parent, cases, directories)
    frames = max(row["summary"]["recorded_control_frames"] for row in rows)
    results, events, faults = [None] * TOTAL, [], {}
    for row in rows:
        for result in row["results"]:
            original, local = result["source_environment"], result["environment"]
            results[original] = {**result, "environment": original,
                "shard_environment": local, "shard": row["case"]["name"]}
            if result["guard_evidence"]:
                faults[str(original)] = {**result["guard_evidence"], "source_environment": original,
                                        "shard_environment": local, "shard": row["case"]["name"]}
        for event in run.read(row["directory"] / "stage_events.json"):
            local = event["environment"]
            if type(local) is not int or not 0 <= local < PART_SIZE:
                raise ValueError("阶段事件的本地环境编号无效")
            events.append({**event, "environment": row["case"]["env_indices"][local],
                           "shard_environment": local, "shard": row["case"]["name"]})
    if any(result is None for result in results):
        raise ValueError("父级结果缺少初始试次")
    trace = _merge_arrays(rows, frames, results)
    np.savez_compressed(output / "trajectory.npz", **trace)
    write_json(output / "results.json", results)
    write_json(output / "stage_events.json", sorted(events, key=lambda item: (item["frame_id"], item["environment"])))
    initial, initial_fields = {}, None
    for row in rows:
        with np.load(row["directory"] / "initial.npz", allow_pickle=False) as archive:
            if initial_fields is None:
                initial_fields = set(archive.files)
            elif set(archive.files) != initial_fields:
                raise ValueError("分组初态字段不同")
            for name in archive.files:
                values = archive[name]
                if values.ndim < 1 or values.shape[0] != PART_SIZE:
                    raise ValueError("分组初态数量不同")
                if name not in initial:
                    initial[name] = np.empty((TOTAL, *values.shape[1:]), dtype=values.dtype)
                if initial[name].dtype != values.dtype or initial[name].shape[1:] != values.shape[1:]:
                    raise ValueError("分组初态类型或维度不同")
                initial[name][row["case"]["env_indices"]] = values
    np.savez_compressed(output / "initial.npz", **initial)
    first, last = (_audit(rows, key, source_sha, output) for key in ("initial_audit", "final_audit"))
    if first["parameters_sha256"] != last["parameters_sha256"]:
        raise ValueError("父级实际物理参数前后不同")
    write_json(output / "initial.json", {"case": parent, "parameters": first,
        "environment_indices": list(range(TOTAL)), "direct_initial_readback": False,
        "policy_source_is_separate_from_mechanism": True})
    provenance = {"schema": "ClosedChainIndependentShardMergeV1", "completed": True,
        "environment_indices": list(range(TOTAL)), "source_parameters_sha256": source_sha,
        "padding_mask_field": "padding_mask", "recorded_control_frame_field": "recorded",
        "padding_count": int(trace["padding_mask"].sum()), "padding_is_physics_measurement": False,
        "all_original_shard_files_preserved": True,
        "shards": [{"case": row["case"], "environment_indices": row["case"]["env_indices"],
            "recorded_control_frames": row["summary"]["recorded_control_frames"],
            **{name: run.sealed(row["directory"] / filename) for name, filename in
               (("trajectory", "trajectory.npz"), ("initial", "initial.npz"), ("results", "results.json"),
                ("summary", "summary.json"), ("completion", "completion.json"))}} for row in rows]}
    write_json(output / "merge.json", provenance)
    summary = summarize(trace, results, parent["task"])
    summary.update(completed=True, tool_completed=True, smoke_only=False, acceptance_eligible=True,
        case=parent, engine="mujoco", policy_arm=parent["policy_arm"], mechanism="scut",
        world_model=False, training_physics_equivalent=False, hardware_verified=False,
        gate_observations="truth", actor_privileged=False, inference_batch_rows=1,
        initial_audit=first, final_audit=last, video_replay=None,
        actual_control_steps=frames, actual_physics_steps=last["actual_mj_step_calls"],
        physics_step_scope="sum_of_actual_per_environment_mj_step_calls_in_independent_shards",
        case_identity_sha256=identity(parent), first_failure_evidence=faults, merge=provenance)
    summary["files"] = [run.sealed(path) for path in sorted(output.rglob("*")) if path.is_file()]
    write_json(output / "summary.json", summary)
    write_json(output / "completion.json", {"completed": True, "tool_completed": True,
                                            "summary": run.sealed(output / "summary.json")})
    return summary


def run_parent(output, document, parent, concurrency=MAX_CONCURRENCY, smoke_steps=None):
    if type(concurrency) is not int or not 1 <= concurrency <= MAX_CONCURRENCY:
        raise ValueError("本次内存合同仅允许1至3个并发16实例进程")
    if smoke_steps is not None and (type(smoke_steps) is not int or smoke_steps < 1):
        raise ValueError("真实短测控制步必须为正整数")
    run.check_records(document["implementation_records"])
    cases = shard_cases(parent)
    destination = Path(output) / (parent["name"] + ("_smoke" if smoke_steps is not None else ""))
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "case.json", parent)
    shards = destination / "shards"
    shards.mkdir()
    subplan = {"schema": "ClosedChainSixteenEnvironmentShardPlanV1", "parent_case": parent,
        "cases": cases, "implementation_records": document["implementation_records"],
        "shard_count": PARTS, "shard_size": PART_SIZE, "maximum_concurrent_workers": concurrency,
        "thread_environment": THREADS, "source_128_preserved": True, "acceptance_eligible": False,
        "training": False, "smoke_steps": smoke_steps}
    plan_path = destination / "shard_plan.json"
    write_json(plan_path, subplan)
    try:
        if smoke_steps is not None:
            # 短测只创建第一组16实例；不能合并或产生正式128父结果。
            result = _workers(shards, document, cases[:1], plan_path, smoke_steps)[0]
            result.update(case=parent["name"], shard_case=cases[0]["name"],
                          smoke_only=True, acceptance_eligible=False, merged=False)
            write_json(destination / "smoke_result.json", result)
            return result
        for first in range(0, PARTS, concurrency):
            _workers(shards, document, cases[first:first + concurrency], plan_path, None)
            run.check_records(document["implementation_records"])
        merge(parent, cases, [shards / case["name"] for case in cases], destination)
        summary = run.verify_result(destination, parent)
        return {"case": parent["name"], "summary": run.sealed(destination / "summary.json"),
                "completed": True, "accepted": summary["accepted"]}
    except BaseException as error:
        write_json(destination / "pipeline_failure.json", {"case": parent["name"], "completed": False,
            "error": type(error).__name__, "message": str(error), "traceback": traceback.format_exc(),
            "all_original_shard_files_preserved": True})
        raise
