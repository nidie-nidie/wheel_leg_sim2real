from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import time

from policy_switching.contracts import write_json
from mujoco_sim2sim.run import source_records, implementation_records, sealed, check_records, SOLVER
from university_reproduction.evaluation.sources import prepare_source
from university_reproduction.paths import configured_path, runtime_path


ROOT = Path(__file__).resolve().parents[1]
PHYSICAL = configured_path("paired_isaac_evaluation", "archives/wheel_leg_rl_runs/four_policy_evaluation_20261126_b")
GEOMETRY = configured_path("mujoco_geometry", "outputs/mujoco_geometry_20261126") / "scut"
TASKS = {"walking": "scut_walking_tgs", "recovery": "scut_recovery_tgs", "switch": "scut_switch_tgs"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_result(directory, case, *, smoke=False):
    directory = Path(directory)
    summary = read(directory / "summary.json")
    completion = read(directory / "completion.json")
    if completion["summary"] != sealed(directory / "summary.json"):
        raise ValueError("完成证据没有封存本次summary")
    check_records(summary["files"])
    if (directory / "failure.json").exists() or summary["case"] != case or summary["tool_completed"] is not True:
        raise ValueError("回放完成标记与冻结任务不一致")
    if (completion["completed"] != summary["completed"]
            or completion["tool_completed"] != summary["tool_completed"]
            or summary["smoke_only"] != smoke or summary["completed"] == smoke):
        raise ValueError("回放完成状态与本次运行类型不一致")
    if any(type(value) is not bool for value in (summary["completed"], summary["smoke_only"],
            summary["tool_completed"], completion["completed"], completion["tool_completed"])):
        raise ValueError("回放完成标记必须使用布尔值")
    results = read(directory / "results.json")
    if (len(results) != case["num_envs"]
            or [row["source_environment"] for row in results] != case["env_indices"]
            or [row["environment"] for row in results] != list(range(case["num_envs"]))
            or summary["sample_count"] != case["num_envs"]):
        raise ValueError("回放试次分母或来源顺序不同")
    eligible = not smoke and not case["video"] and not case.get("is_shard", False)
    if summary["acceptance_eligible"] is not eligible or not eligible and (
            summary["accepted"] is not False or summary["accepted_fixed_samples"] is not False):
        raise ValueError("回放验收资格不同")
    return summary


def code_records():
    rows = {item["path"]: item for item in implementation_records()}
    for path in Path(__file__).parent.iterdir():
        if path.suffix in (".py", ".md"):
            row = sealed(path)
            rows[row["path"]] = row
    return sorted(rows.values(), key=lambda row: row["path"])


def plan(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    sources = {arm: {task: prepare_source(arm, task) for task in ("walking", "recovery")}
               for arm in ("fudan", "scut")}
    cases = []
    for engine in ("isaac", "mujoco"):
        for arm in ("fudan", "scut"):
            for task, source_name in TASKS.items():
                directory = PHYSICAL / source_name
                original, summary = read(directory / "case.json"), read(directory / "summary.json")
                if not summary["completed"] or original["num_envs"] != 128 or original["solver"] != "TGS":
                    raise ValueError("完整闭链来源必须为封存TGS128试次")
                selected = ("walking", "recovery") if task == "switch" else (task,)
                physics = {**deepcopy(original), "source_case": str(directory),
                    "source_records": source_records(directory, GEOMETRY),
                    "env_indices": list(range(128)),
                    "geometry_file": str(GEOMETRY / "geometry.npz"),
                    "geometry_identity": str(GEOMETRY / "geometry_identity.json"),
                    "solver": "TGS" if engine == "isaac" else deepcopy(SOLVER)}
                case = {"name": f"{engine}_{arm}_{task}", "engine": engine, "policy_arm": arm,
                    "mechanism": "scut", "task": task, "num_envs": 128,
                    "env_indices": list(range(128)), "sources": {key: sources[arm][key] for key in selected},
                    "physical_case": physics, "video": False}
                cases.append(case)
    for case in cases[:]:
        if case["task"] != "switch":
            continue
        video = deepcopy(case)
        video.update(name=case["name"] + "_video", num_envs=8, env_indices=list(range(8)), video=True,
                     quantitative_case=str(output / case["name"]))
        video["physical_case"].update(num_envs=8, env_indices=list(range(8)), video=False)
        if video["engine"] == "isaac":
            video["physical_case"]["seed"] += 100
        cases.append(video)
    output.mkdir(parents=True)
    document = {"schema": "FudanClosedChainReplayPlanV1", "cases": cases,
                "implementation_records": code_records(), "training": False,
                "checkpoint_selection": "four_frozen_final_1000_update_checkpoints",
                "hardware_verified": False, "policy_and_physics_identity_separate": True}
    write_json(output / "plan.json", document)
    return document


def launch(output, case, *, smoke_steps=None, plan_path=None):
    environment = dict(os.environ)
    environment.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
        OMNI_KIT_ACCEPT_EULA="YES", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    environment.update(NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    suffix = "_smoke" if smoke_steps else ""
    destination = output / (case["name"] + suffix)
    command = [str(runtime_path("physics" if case["engine"] == "isaac" else "mujoco")), "-B", "-m", "fudan_closed_chain_replay.worker",
               "--plan", str(plan_path or output / "plan.json"), "--case", case["name"], "--output", str(destination)]
    if smoke_steps:
        command += ["--smoke-steps", str(smoke_steps)]
    log = (output / (case["name"] + suffix + ".log")).open("x", encoding="utf-8")
    process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    write_json(output / (case["name"] + suffix + ".process.json"), {"pid": process.pid, "command": command})
    return {"case": case, "process": process, "log": log, "destination": destination}


def finish(job):
    code = job["process"].wait()
    job["log"].close()
    failed = (job["destination"] / "failure.json").exists()
    missing = [name for name in ("summary.json", "completion.json")
               if not (job["destination"] / name).is_file()]
    write_json(job["destination"].parent / (job["destination"].name + ".exit.json"),
               {"exit_code": code, "failure_record_exists": failed, "missing_required_files": missing})
    if code or failed or missing:
        detail = read(job["destination"] / "failure.json") if failed else {"missing": missing}
        raise RuntimeError(f"回放工具失败，退出码{code}：{job['destination']}；{detail}")
    summary = verify_result(job["destination"], job["case"], smoke=job["destination"].name.endswith("_smoke"))
    return {"case": job["case"]["name"], "summary": sealed(job["destination"] / "summary.json"),
            "completed": summary["completed"], "accepted": summary["accepted"]}


def report(output, document, batch):
    lines = ["# 完整闭链回放结果", "", "四个冻结策略；完整机构相同；复旦虚拟响应经本车J转置后施力。", "",
             "| 引擎 | 策略/任务 | 流程成功 | 任务能力 | 失败原因 |", "| --- | --- | --- | --- | --- |"]
    rows = []
    for case in document["cases"]:
        directory = output / case["name"]
        if not (directory / "summary.json").exists():
            continue
        summary, results = verify_result(directory, case), read(directory / "results.json")
        reasons = {}
        for item in results:
            if item["reason"]:
                reasons[item["reason"]] = reasons.get(item["reason"], 0) + 1
        row = {"case": case["name"], "num_envs": case["num_envs"],
               "flow_success": sum(item["success"] for item in results),
               "summary": summary, "failure_reasons": reasons}
        rows.append(row)
        if not case["video"]:
            ability = f"{summary['success']['successes']}/{summary['success']['total']}"
            lines.append(f"| {case['engine']} | {case['policy_arm']}/{case['task']} | {row['flow_success']}/128 | {ability} | {reasons} |")
    if batch["completed"] and (len(rows) != len(document["cases"])
            or any(not row["summary"]["completed"] or row["summary"]["smoke_only"] for row in rows)):
        raise ValueError("完整交付缺少冻结量化或录像任务")
    lines += ["", "PACE为provisional；复旦使用映射前虚拟控制器代理，外部转矩路径未实车验证。",
              "Isaac采用TGS与5ms物理步，MuJoCo采用Newton与1ms；两者响应5ms、策略20ms。",
              "初态、参数、控制转换、源训练不等价项及故障现场见每任务文件。"]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "delivery.json", {"completed": batch["completed"], "batch": batch,
               "report": sealed(output / "REPORT.md"), "rows": rows})


def execute_pending(output, document, pending, batch, smoke_steps):
    running = []
    try:
        for case in pending:
            if case["video"] and not (Path(case["quantitative_case"]) / "summary.json").exists():
                raise RuntimeError("待运行录像缺少完整量化来源")
            from university_reproduction.evaluation.run import isaac_processes

            if isaac_processes():
                raise RuntimeError("仍有Isaac进程，不能并发启动")
            check_records(document["implementation_records"])
            print("REPLAY_STARTED " + case["name"], flush=True)
            if case["engine"] == "mujoco" and not case["video"]:
                from .parallel import run_parent

                result = run_parent(output, document, case, concurrency=3, smoke_steps=smoke_steps)
            else:
                job = launch(output, case, smoke_steps=smoke_steps)
                running.append(job)
                result = finish(job)
                running.remove(job)
            batch["results"].append(result)
            write_json(output / "batch.json", batch)
            print("REPLAY_FINISHED " + json.dumps(result), flush=True)
    finally:
        for job in running:
            process = job["process"]
            if process.poll() is None:
                if os.name == "nt":
                    killed = subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
                    write_json(output / (job["case"]["name"] + ".interrupted.json"), {
                        "owned_pid": process.pid, "return_code": killed.returncode,
                        "stdout_hex": killed.stdout.hex(), "stderr_hex": killed.stderr.hex()})
                else:
                    process.terminate()
                process.wait(timeout=30.)
            job["log"].close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--case")
    parser.add_argument("--smoke-steps", type=int)
    args = parser.parse_args()
    document = read(args.output / "plan.json") if args.resume else plan(args.output)
    check_records(document["implementation_records"])
    if args.prepare_only:
        return
    cases = [case for case in document["cases"] if args.case is None or case["name"] == args.case]
    if not cases:
        raise ValueError("没有匹配的冻结回放任务")
    batch = {"completed": False, "results": []}
    pending = []
    for case in cases:
        path = args.output / case["name"] / "summary.json"
        if path.exists() and not args.smoke_steps:
            existing = verify_result(path.parent, case)
            batch["results"].append({"case": case["name"], "summary": sealed(path),
                "completed": True, "accepted": read(path)["accepted"]})
        else:
            pending.append(case)
    execute_pending(args.output, document, pending, batch, args.smoke_steps)
    batch["completed"] = not args.smoke_steps and args.case is None
    write_json(args.output / "batch.json", batch)
    report(args.output, document, batch)


if __name__ == "__main__":
    main()
