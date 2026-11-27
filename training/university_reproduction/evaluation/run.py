from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from policy_switching.contracts import digest, write_json
from .sources import FINAL_SOURCE_EVIDENCE, prepare_source
from university_reproduction.paths import runtime_path, configured_path, settings


ROOT = Path(__file__).resolve().parents[2]
TRAIN = configured_path("monitored_training", "archives/wheel_leg_rl_runs/university_comparison_20261125_scut_tgs_reset_a/train")
OUTPUT = ROOT / "runs/evaluation"
TRAIN_PID = settings().get("monitored_training_pid")
CASES = (("fudan_walking", "fudan", "walking", "PGS", 2026112501),
         ("scut_walking_pgs", "scut", "walking", "PGS", 2026112501),
         ("fudan_recovery", "fudan", "recovery", "PGS", 2026112502),
         ("scut_recovery_tgs", "scut", "recovery", "TGS", 2026112502),
         ("scut_walking_tgs", "scut", "walking", "TGS", 2026112501),
         ("fudan_switch", "fudan", "switch", "PGS", 2026112503),
         ("scut_switch_tgs", "scut", "switch", "TGS", 2026112503))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def code_identity():
    from university_reproduction.recovery.prepare import input_files, source_files

    paths = set((*Path(__file__).parent.glob("*.py"), *Path(__file__).parent.glob("*.md")))
    for relative, expected in source_files().items():
        path = ROOT / relative
        if digest(path) != expected:
            raise ValueError(f"评测实现封存期间来源改变：{path}")
        paths.add(path)
    for record in input_files():
        path = Path(record["path"])
        path = path if path.is_absolute() else ROOT / path
        if digest(path) != record["sha256"]:
            raise ValueError(f"评测输入封存期间来源改变：{path}")
        paths.add(path)
    return [{"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest(path)}
            for path in sorted(paths)]


def assert_identity(records):
    for row in records:
        path = Path(row["path"])
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError(f"冻结评测来源改变：{path}")


def plan(output, *, num_envs=128, case_name=None, videos=True):
    if num_envs < 8 or num_envs % 8:
        raise ValueError("评测数量必须可被八整除且至少八")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    sources = {arm: {task: prepare_source(arm, task) for task in ("walking", "recovery")}
               for arm in ("fudan", "scut")}
    cases = []
    for name, arm, task, solver, seed in CASES:
        if case_name is not None and name != case_name:
            continue
        selected = ("walking", "recovery") if task == "switch" else (task,)
        cases.append({"name": name, "arm": arm, "task": task, "solver": solver,
                      "seed": seed, "num_envs": num_envs,
                      "sources": {key: sources[arm][key] for key in selected},
                      "video": False})
    for case in cases[:]:
        if not videos or case["name"] == "scut_walking_tgs":
            continue
        cases.append({**case, "name": case["name"] + "_video", "video": True,
                      "num_envs": 8, "seed": case["seed"] + 100})
    # 先完成六份真实录像与接口检查，再执行固定128环境的量化会话。
    cases.sort(key=lambda case: not case["video"])
    result = {"schema": "FourPolicyEvaluationPlanV1", "cases": cases,
              "evaluation_implementation": code_identity(), "world_model": False,
              "selection": "four_final_1000_update_checkpoints_only",
              "gate_observations": "truth", "control_dt_s": .02, "physics_dt_s": .005,
              "accepted_rule": "all_initial_fixed_samples_pass_without_reset_or_omitted_segments",
              "video_is_independent_session": True,
              "schedule": [[4., [.35, 0., .20]], [6., [0., 0., .20]],
                           [10., [-.35, 0., .20]], [13., [0., .5, .20]],
                           [16., [0., -.5, .20]], [18., [0., 0., .22]],
                           [20., [0., 0., .18]]],
              "quality": {"height_mae_m": .02, "both_wheel_fraction": .95,
                          "nonwheel_weight_fraction": .05, "stop_xy_rms_m_s": .1,
                          "translation_m": .3, "turn_rad": .2},
              "training_episode_steps": 500, "walking_extension_steps": 1000}
    output.mkdir(parents=True)
    write_json(output / "plan.json", result)
    return result


def isaac_processes():
    import psutil

    found = []
    for process in psutil.process_iter(("pid", "name", "cmdline")):
        if process.info["pid"] == os.getpid():
            continue
        command = " ".join(process.info["cmdline"] or ())
        name = (process.info["name"] or "").lower()
        if "python" in name and any(value in command for value in
                ("university_reproduction.recovery.worker", "university_reproduction.evaluation.worker",
                 "university_reproduction.common.service", "university_reproduction.common.verify_physics",
                 "university_reproduction.common.physics_worker")):
            found.append({"pid": process.info["pid"], "command": command})
        if name in ("isaac-sim.exe", "kit.exe"):
            found.append({"pid": process.info["pid"], "command": command})
    return found


def monitor_training(output):
    if type(TRAIN_PID) is not int or TRAIN_PID <= 0:
        raise ValueError("--wait 需要 runtime.json 明确设置 monitored_training_pid 和 monitored_training")
    import psutil

    last = None
    while True:
        if (TRAIN / "failure.json").exists() and not FINAL_SOURCE_EVIDENCE.exists():
            raise RuntimeError(f"当前华工训练失败：{TRAIN / 'failure.json'}")
        updates = TRAIN / "learner/updates.jsonl"
        if updates.exists():
            raw = updates.read_text(encoding="utf-8")
            # 并发写入时只消费换行终止的完整记录，不修改训练原始文件。
            lines = raw.splitlines()
            if raw and not raw.endswith("\n"):
                lines = lines[:-1]
            if lines:
                row = json.loads(lines[-1])
                checkpoint = int(row["completed_updates"]) // 100
                if checkpoint != last:
                    print(json.dumps({"event": "training_progress", "updates": row["completed_updates"],
                        "excluded": row["losses"]["learning_cumulative_excluded_count"]}), flush=True)
                    last = checkpoint
        completed_path = TRAIN / "completion.json"
        if not completed_path.exists() and FINAL_SOURCE_EVIDENCE.exists():
            completed_path = FINAL_SOURCE_EVIDENCE
        if completed_path.exists() and not psutil.pid_exists(TRAIN_PID):
            record = read(completed_path)
            if not record.get("completed") or record.get("completed_updates") != 1000:
                raise ValueError("华工起身完成记录不满足1000次更新")
            processes = isaac_processes()
            if processes:
                print(json.dumps({"event": "waiting_for_physics_shutdown", "processes": processes}), flush=True)
            else:
                return
        elif not psutil.pid_exists(TRAIN_PID):
            raise RuntimeError("华工训练进程退出，但没有合格完成记录")
        time.sleep(30.)


def execute(output, document):
    environment = dict(os.environ)
    environment.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                       OMNI_KIT_ACCEPT_EULA="YES")
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    aggregate = {"schema": "FourPolicyEvaluationBatchV1", "completed": False, "results": []}
    for case in document["cases"]:
        assert_identity(document["evaluation_implementation"])
        if isaac_processes():
            raise RuntimeError("评测启动前仍有Isaac进程")
        destination = output / case["name"]
        command = [str(runtime_path("physics")), "-B", "-m", "university_reproduction.evaluation.worker",
                   "--headless", "--device", "cuda:0", "--plan", str(output / "plan.json"),
                   "--case", case["name"], "--output", str(destination)]
        if case["video"]:
            command.append("--enable_cameras")
        log_path = output / f"{case['name']}.log"
        print(json.dumps({"event": "evaluation_started", "case": case["name"]}), flush=True)
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with log_path.open("x", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                       stderr=subprocess.STDOUT, creationflags=flags)
            write_json(output / f"{case['name']}.process.json", {"pid": process.pid, "command": command})
            code = process.wait()
        if code:
            write_json(output / "batch.json", {**aggregate, "failed_case": case["name"], "exit_code": code})
            raise RuntimeError(f"评测工具退出{code}：{log_path}")
        result = read(destination / "summary.json")
        if not result.get("completed"):
            raise ValueError("评测进程退出但没有完整结果")
        aggregate["results"].append({"case": case["name"], "summary": str(destination / "summary.json"),
                                     "summary_sha256": digest(destination / "summary.json"),
                                     "accepted": result["accepted"]})
        write_json(output / "batch.json", aggregate)
        print(json.dumps({"event": "evaluation_completed", **aggregate["results"][-1]}), flush=True)
    aggregate["completed"] = True
    write_json(output / "batch.json", aggregate)
    return aggregate


def main():
    parser = argparse.ArgumentParser(description="等待本次训练后顺序评测四份最终模型与连续切换")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--case", choices=tuple(row[0] for row in CASES))
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.wait:
        monitor_training(args.output)
    elif isaac_processes():
        raise RuntimeError("当前物理进程尚未退出")
    document = plan(args.output, num_envs=args.num_envs, case_name=args.case, videos=not args.no_video)
    if not args.prepare_only:
        execute(args.output, document)
        from .report import compile_report

        compile_report(args.output)


if __name__ == "__main__":
    main()
