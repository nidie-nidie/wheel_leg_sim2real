from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np

from policy_switching.contracts import write_json
from university_reproduction.evaluation.metrics import summarize

from . import run
from university_reproduction.paths import runtime_path


OUTPUT = run.ROOT / "runs/mujoco_sim2sim_parallel"
PARTS, PART_SIZE = 8, 16
DEFAULT_CONCURRENCY = 3


def plan(output, geometry_root, *, concurrency=DEFAULT_CONCURRENCY):
    if type(concurrency) is not int or not 1 <= concurrency <= PARTS:
        raise ValueError("冻结并发进程数量必须在1至8之间")
    output = Path(output).resolve()
    document = run.plan(output, geometry_root)
    write_json(output / "serial_base_plan.json", document)
    parents = [case for case in document["cases"] if not case["video"]]
    for parent in parents:
        if parent["env_indices"] != list(range(128)) or parent["num_envs"] != 128:
            raise ValueError("并行量化父任务必须完整包含0至127来源")
        parent["execution"] = "eight_independent_sixteen_environment_shards"
        parent["shards"] = [f"{parent['name']}_part_{index:02d}" for index in range(PARTS)]
    shards = []
    for parent in parents:
        for index, name in enumerate(parent["shards"]):
            shard = deepcopy(parent)
            del shard["shards"]
            shard.update(name=name, num_envs=PART_SIZE, is_shard=True,
                parent_case=parent["name"], shard_index=index,
                env_indices=list(range(index * PART_SIZE, (index + 1) * PART_SIZE)))
            shards.append(shard)
    document.update(schema="MuJoCoParallelFourPolicyEvaluationPlanV1",
        parent_case_names=[case["name"] for case in parents],
        video_case_names=[case["name"] for case in document["cases"] if case["video"]],
        shard_count=PARTS, shard_size=PART_SIZE, maximum_concurrent_workers=concurrency,
        thread_environment={name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        serial_base_plan=run.sealed(output / "serial_base_plan.json"),
        padding_semantics="not_measured_nan_float_false_bool_minus_one_integer_terminal_phase")
    document["cases"].extend(shards)
    document["implementation_records"] = run.implementation_records()
    write_json(output / "plan.json", document)
    return document


def case_by_name(document, name):
    matches = [case for case in document["cases"] if case["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"冻结任务名称必须唯一：{name}")
    return matches[0]


def workers(output, document, cases, destinations):
    if not 1 <= len(cases) <= document["maximum_concurrent_workers"] or len(cases) != len(destinations):
        raise ValueError("并行进程数量必须在1至8之间")
    environment = dict(os.environ)
    environment.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    environment.update(document["thread_environment"])
    environment["PYTHONPATH"] = str(run.ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    jobs = []
    primary_error = None
    try:
        for case, destination in zip(cases, destinations, strict=True):
            run.check_records(document["implementation_records"])
            run.check_records(case["source_records"])
            command = [str(runtime_path("mujoco")), "-B", "-m", "mujoco_sim2sim.worker", "--plan", str(output / "plan.json"),
                       "--case", case["name"], "--output", str(destination)]
            log_path = destination.parent / f"{case['name']}.log"
            log = log_path.open("x", encoding="utf-8")
            job = {"case": case, "destination": destination, "log": log,
                   "started_monotonic": time.monotonic(), "command": command}
            jobs.append(job)
            job["process"] = subprocess.Popen(command, cwd=run.ROOT, env=environment,
                stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            write_json(destination.parent / f"{case['name']}.process.json",
                {"pid": job["process"].pid, "command": command, "threads": document["thread_environment"]})
            print(json.dumps({"event": "mujoco_worker_started", "case": case["name"],
                              "pid": job["process"].pid}), flush=True)
        rows = []
        for job in jobs:
            code = job["process"].wait()
            row = {"case": job["case"]["name"], "output": str(job["destination"]), "exit_code": code,
                   "observed_elapsed_wall_s": time.monotonic() - job["started_monotonic"]}
            rows.append(row)
            write_json(job["destination"].parent / f"{job['case']['name']}.exit.json", row)
            print(json.dumps({"event": "mujoco_worker_exited", **row}), flush=True)
        if any(row["exit_code"] != 0 for row in rows):
            write_json(destinations[0].parent / "worker_failure.json", {
                "stopped_before_merge": True, "already_dispatched_workers_preserved": True, "workers": rows})
            raise RuntimeError("MuJoCo分区工具失败，已保留全部已派发进程的原始结果")
        return rows
    except BaseException as error:
        primary_error = error
        raise
    finally:
        cleanup_errors = []
        for job in jobs:
            record = None
            try:
                process = job.get("process")
                if process is not None and process.poll() is None:
                    record = {"terminated_after_parent_interruption": True, "pid": process.pid,
                              "complete_result": False, "scope": "this_batch_owned_process_tree_only"}
                    if os.name == "nt":
                        command = ["taskkill", "/PID", str(process.pid), "/T", "/F"]
                        killed = subprocess.run(command, capture_output=True, timeout=15,
                            creationflags=subprocess.CREATE_NO_WINDOW)
                        record.update(command=command, tree_termination=True, termination_return_code=killed.returncode,
                            stdout=killed.stdout.decode("oem", errors="replace"),
                            stderr=killed.stderr.decode("oem", errors="replace"),
                            stdout_bytes_hex=killed.stdout.hex(), stderr_bytes_hex=killed.stderr.hex())
                    else:
                        process.terminate()
                        record.update(tree_termination=False, termination_return_code=None)
                    record["owned_process_wait_exit_code"] = process.wait(timeout=15)
                    write_json(job["destination"].parent / f"{job['case']['name']}.interrupted.json", record)
                    if os.name == "nt" and killed.returncode != 0:
                        raise RuntimeError(f"本批进程树终止命令失败：PID {process.pid}")
            except BaseException as error:
                if record is not None:
                    record["cleanup_error"] = {"error": type(error).__name__, "message": str(error)}
                    record["owned_process_poll_exit_code"] = process.poll()
                    if isinstance(error, subprocess.TimeoutExpired):
                        record["timeout_stdout_bytes_hex"] = (error.stdout or b"").hex()
                        record["timeout_stderr_bytes_hex"] = (error.stderr or b"").hex()
                    write_json(job["destination"].parent / f"{job['case']['name']}.interrupted.json", record)
                cleanup_errors.append({"case": job["case"]["name"], "error": type(error).__name__,
                                       "message": str(error)})
            finally:
                job["log"].close()
        if cleanup_errors:
            write_json(destinations[0].parent / "worker_cleanup_failure.json",
                {"primary_error_preserved": primary_error is not None, "errors": cleanup_errors})
            if primary_error is None:
                raise RuntimeError("MuJoCo本批进程清理失败，见worker_cleanup_failure.json")


def _read_shards(parent, shard_cases, directories):
    rows, seen = [], []
    expected_source = run.read(Path(parent["source_case"]) / "initial.json")["parameters"]["parameters_sha256"]
    for shard, directory in zip(shard_cases, directories, strict=True):
        run.check_records(shard["source_records"])
        summary = run.read(directory / "summary.json")
        if (summary["case"] != shard or not summary["completed"] or not summary["tool_completed"]
                or summary["smoke_only"] or summary["acceptance_eligible"] or summary["sample_count"] != PART_SIZE
                or summary["accepted"] or summary["accepted_fixed_samples"]):
            raise ValueError("并行合并需要完整且未冒充128验收的16环境结果")
        run.check_records(summary["files"])
        initial, final = summary["initial_audit"], summary["final_audit"]
        if (not initial["parameters_unchanged"] or not final["parameters_unchanged"]
                or initial["parameters_sha256"] != final["parameters_sha256"]
                or initial["source_parameters_sha256"] != expected_source
                or final["source_parameters_sha256"] != expected_source):
            raise ValueError("分区物理参数发生改变或来源不同")
        results = run.read(directory / "results.json")
        if sorted(row["environment"] for row in results) != list(range(PART_SIZE)):
            raise ValueError("分区本地环境编号缺失或重复")
        for row in results:
            original = shard["env_indices"][row["environment"]]
            if (row["source_environment"] != original or row["initial_pose"] != original % 8
                    or not (row["success"] or row["reason"])):
                raise ValueError("分区结果来源编号或终止状态不一致")
            if row["guard_evidence"]:
                evidence = row["guard_evidence"]
                run.check_records([{key: evidence[key] for key in ("path", "bytes", "sha256")}])
        seen.extend(shard["env_indices"])
        rows.append({"case": shard, "directory": directory, "summary": summary, "results": results})
    if len(rows) != PARTS or sorted(seen) != list(range(128)):
        raise ValueError("并行合并必须恰好保留0至127各一条来源")
    return rows, expected_source


def _audit(rows, key, source_sha):
    physics, pace = [None] * 128, [None] * 128
    records = []
    for row in rows:
        audit, indices = row["summary"][key], row["case"]["env_indices"]
        if len(audit["per_environment_physics_steps"]) != PART_SIZE or len(audit["pace_steps"]) != PART_SIZE:
            raise ValueError("分区物理计数缺少环境")
        for local, original in enumerate(indices):
            physics[original] = audit["per_environment_physics_steps"][local]
            pace[original] = audit["pace_steps"][local]
        records.append({"shard": row["case"]["name"], "environment_indices": indices,
            "parameters_sha256": audit["parameters_sha256"], "readback": run.sealed(audit["readback_path"]),
            "control_steps": audit["control_steps"], "physics_schedule_ticks": audit["physics_steps"],
            "summary": run.sealed(row["directory"] / "summary.json")})
    if any(value is None for value in (*physics, *pace)):
        raise ValueError("合并物理计数未覆盖全部环境")
    return {"schema": "MuJoCoIndependentShardAuditV1", "parameters_unchanged": True,
        "source_parameters_sha256": source_sha, "shard_parameter_readbacks": records,
        "per_environment_physics_steps": physics, "pace_steps": pace,
        "actual_mj_step_calls": sum(physics), "actual_pace_compute_calls": sum(pace),
        "one_global_physics_world": False}


def merge(parent, shard_cases, directories, output):
    if (output / "summary.json").exists() or (output / "trajectory.npz").exists():
        raise FileExistsError("完整量化合并禁止覆盖已有产物")
    rows, source_sha = _read_shards(parent, shard_cases, directories)
    frames = max(row["summary"]["recorded_control_frames"] for row in rows)
    results, events, faults = [None] * 128, [], {}
    for row in rows:
        for result in row["results"]:
            original, local = result["source_environment"], result["environment"]
            results[original] = {**result, "environment": original,
                "shard": row["case"]["name"], "shard_environment": local}
            if result["guard_evidence"]:
                faults[str(original)] = {**result["guard_evidence"], "shard": row["case"]["name"],
                                         "shard_environment": local, "source_environment": original}
        for event in run.read(row["directory"] / "stage_events.json"):
            local = event["environment"]
            if type(local) is not int or not 0 <= local < PART_SIZE:
                raise ValueError("阶段事件本地环境编号无效")
            events.append({**event, "environment": row["case"]["env_indices"][local],
                           "shard_environment": local, "shard": row["case"]["name"]})
    if any(result is None for result in results):
        raise ValueError("合并结果未覆盖全部128初始试次")
    trace, padding = {}, np.ones((frames, 128), dtype=bool)
    fields, metadata = None, {}
    for row in rows:
        with np.load(row["directory"] / "trajectory.npz", allow_pickle=False) as archive:
            if fields is None:
                fields = set(archive.files)
            elif set(archive.files) != fields:
                raise ValueError("分区真实轨迹字段集合不同")
            length, indices = row["summary"]["recorded_control_frames"], row["case"]["env_indices"]
            for name in sorted(fields):
                values = archive[name]
                if values.ndim < 2 or values.shape[:2] != (length, PART_SIZE):
                    raise ValueError(f"真实分区轨迹维度不符：{name}")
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
                        raise ValueError(f"未定义轨迹占位类型：{name}.{values.dtype}")
                    trace[name] = np.full((frames, 128, *values.shape[2:]), fill, dtype=values.dtype)
                    if name == "phase":
                        trace[name][:] = np.array([4 if result["success"] else 5 for result in results])[None]
                elif metadata[name] != signature:
                    raise ValueError(f"分区轨迹dtype或状态维度不同：{name}")
                trace[name][:length, indices] = values
            padding[:length, indices] = False
    if not fields or "active" not in trace or np.any(trace["active"] & padding):
        raise ValueError("分区合并存在缺失轨迹或有效占位行")
    for row in rows:
        length = row["summary"]["recorded_control_frames"]
        if any(result["elapsed_control_steps"] > length for result in row["results"]):
            raise ValueError("真实分区长度短于环境终止时间")
    trace["padding_mask"] = padding
    trace["recorded"] = ~padding
    np.savez_compressed(output / "trajectory.npz", **trace)
    write_json(output / "results.json", results)
    write_json(output / "stage_events.json", sorted(events, key=lambda event: (event["frame_id"], event["environment"])))
    initial_arrays = {}
    for row in rows:
        with np.load(row["directory"] / "initial.npz", allow_pickle=False) as archive:
            if initial_arrays and set(initial_arrays) != set(archive.files):
                raise ValueError("分区初态字段集合不同")
            for name in archive.files:
                values = archive[name]
                if values.shape[0] != PART_SIZE:
                    raise ValueError("分区初态环境数量不同")
                if name not in initial_arrays:
                    initial_arrays[name] = np.empty((128, *values.shape[1:]), dtype=values.dtype)
                if initial_arrays[name].dtype != values.dtype or initial_arrays[name].shape[1:] != values.shape[1:]:
                    raise ValueError("分区初态dtype或状态维度不同")
                initial_arrays[name][row["case"]["env_indices"]] = values
    np.savez_compressed(output / "initial.npz", **initial_arrays)
    initial_audit, final_audit = (_audit(rows, key, source_sha) for key in ("initial_audit", "final_audit"))
    write_json(output / "initial.json", {"schema": "MuJoCoMergedPairedInitialV1",
        "source_case": parent["source_case"], "environment_indices": list(range(128)),
        "source_records": parent["source_records"], "parameters": initial_audit,
        "inference_batch_rows": 1, "direct_initial_readback": False})
    provenance = {"schema": "MuJoCoIndependentShardMergeV1", "completed": True,
        "environment_indices": list(range(128)), "source_parameters_sha256": source_sha,
        "padding_mask_field": "padding_mask", "recorded_control_frame_field": "recorded",
        "padding_count": int(padding.sum()),
        "padding_is_physics_measurement": False, "all_original_shard_files_preserved": True,
        "shards": [{"case": row["case"]["name"], "environment_indices": row["case"]["env_indices"],
            "recorded_control_frames": row["summary"]["recorded_control_frames"],
            "trajectory": run.sealed(row["directory"] / "trajectory.npz"),
            "initial": run.sealed(row["directory"] / "initial.npz"),
            "results": run.sealed(row["directory"] / "results.json"),
            "summary": run.sealed(row["directory"] / "summary.json")} for row in rows]}
    write_json(output / "merge.json", provenance)
    summary = summarize(trace, results, parent["task"])
    summary.update(completed=True, tool_completed=True, smoke_only=False, acceptance_eligible=True,
        case=parent, simulator="MuJoCo", world_model=False, actor_privileged=False,
        gate_observations="truth", inference_batch_rows=1, torch_threads=1,
        initial_audit=initial_audit, final_audit=final_audit, continuous_parameters_unchanged=True,
        source_checkpoint_verifications={task: source["model_verification"] for task, source in parent["sources"].items()},
        source_Isaac_checkpoint_verifications=parent["source_Isaac_checkpoint_verifications"],
        source_verification_status={task: source["source_verification"] for task, source in parent["sources"].items()},
        actual_control_steps=frames, actual_physics_steps=final_audit["actual_mj_step_calls"],
        physics_step_scope="sum_of_actual_per_environment_mj_step_calls_in_independent_shards",
        maximum_control_grid_frames=frames, subset_replay=None, video=None, recording=None,
        first_failure_evidence=faults, merge=provenance)
    summary["files"] = [run.sealed(path) for path in sorted(output.rglob("*")) if path.is_file()]
    write_json(output / "summary.json", summary)
    return summary


def execute(output, document):
    output = Path(output).resolve()
    if document["schema"] != "MuJoCoParallelFourPolicyEvaluationPlanV1":
        raise ValueError("并行运行需要明确的并行冻结计划")
    run.check_records(document["implementation_records"])
    aggregate = {"schema": "MuJoCoParallelFourPolicyEvaluationBatchV1", "completed": False, "results": []}
    current = None
    try:
        for name in document["parent_case_names"]:
            current, parent = name, case_by_name(document, name)
            destination = output / name
            destination.mkdir(exist_ok=False)
            write_json(destination / "case.json", parent)
            shard_root = destination / "shards"
            shard_root.mkdir()
            shard_cases = [case_by_name(document, shard) for shard in parent["shards"]]
            directories = [shard_root / shard["name"] for shard in shard_cases]
            concurrency = document["maximum_concurrent_workers"]
            if type(concurrency) is not int or not 1 <= concurrency <= PARTS:
                raise ValueError("冻结并发进程数量无效")
            for first in range(0, PARTS, concurrency):
                workers(output, document, shard_cases[first:first + concurrency], directories[first:first + concurrency])
                run.check_records(document["implementation_records"])
            summary = merge(parent, shard_cases, directories, destination)
            aggregate["results"].append({"case": name, "summary": str(destination / "summary.json"),
                "summary_sha256": run.digest(destination / "summary.json"), "accepted": summary["accepted"]})
            write_json(output / "batch.json", aggregate)
            print(json.dumps({"event": "mujoco_parallel_case_completed", **aggregate["results"][-1]}), flush=True)
        for name in document["video_case_names"]:
            current, case = name, case_by_name(document, name)
            destination = output / name
            workers(output, document, [case], [destination])
            run.check_records(document["implementation_records"])
            summary = run.read(destination / "summary.json")
            if not summary["completed"] or summary["smoke_only"] or not summary["subset_replay"]["passed"]:
                raise ValueError("组合录像缺少完整真实前缀重放核对")
            aggregate["results"].append({"case": name, "summary": str(destination / "summary.json"),
                "summary_sha256": run.digest(destination / "summary.json"), "accepted": summary["accepted"]})
            write_json(output / "batch.json", aggregate)
        aggregate["completed"] = True
        write_json(output / "batch.json", aggregate)
        run.compile_report(output, document, aggregate)
        return aggregate
    except BaseException as error:
        write_json(output / "batch.json", {**aggregate, "completed": False, "failed_case": current})
        write_json(output / "pipeline_failure.json", {"case": current, "error": type(error).__name__,
            "message": str(error), "traceback": traceback.format_exc(), "original_shards_preserved": True})
        raise


def main():
    parser = argparse.ArgumentParser(description="八个独立16环境进程的MuJoCo配对评测")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--geometry-root", type=Path, default=run.GEOMETRY)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, PARTS + 1))
    args = parser.parse_args()
    if args.plan:
        if args.prepare_only:
            parser.error("--plan表示执行已有冻结计划，不能同时要求--prepare-only")
        if args.workers is not None:
            parser.error("已有计划的并发数量已封存，不能通过--workers更改")
        output, document = args.plan.resolve().parent, run.read(args.plan)
    else:
        output = args.output.resolve()
        document = plan(output, args.geometry_root,
                        concurrency=args.workers if args.workers is not None else DEFAULT_CONCURRENCY)
        print(json.dumps({"prepared": True, "cases": len(document["cases"]), "output": str(output)}), flush=True)
    if not args.prepare_only:
        execute(output, document)


if __name__ == "__main__":
    main()
