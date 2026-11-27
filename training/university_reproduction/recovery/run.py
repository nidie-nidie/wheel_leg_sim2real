from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess

from .prepare import ROOT, TASK_VERSION, digest, identity, load_config, prepare, stable_hash, write_json
from university_reproduction.paths import runtime_path




def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def seal(path, root):
    path = Path(path).resolve()
    root = Path(root).resolve()
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": digest(path)}


def verify_files(output, rows):
    root = Path(output).resolve()
    for row in rows:
        relative = Path(row["path"])
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
            raise ValueError("起身报告文件清单包含无效路径")
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError(f"起身报告产物大小或SHA256改变：{path}")


def validate_loop_statistics(config, statistics):
    names = ("loop_isolated_control_transitions", "loop_isolation_resets",
             "loop_failure_task_resets", "learning_invalid_transitions")
    counts = {name: statistics[name] for name in names}
    loop = statistics["failure_counts"]["loop_closure"]
    if any(type(value) is not int or value < 0 for value in (*counts.values(), loop)):
        raise ValueError("闭链隔离与学习样本统计必须为非负整数")
    isolated = counts["loop_isolated_control_transitions"]
    if (isolated != loop or counts["loop_failure_task_resets"] != isolated
            or counts["learning_invalid_transitions"] != isolated
            or counts["loop_isolation_resets"] < isolated):
        raise ValueError("闭链原始失败、隔离、任务重置与排除学习样本数量不对应")
    if not config["physics_contract"]["learning_invalid_on_loop"] and any(counts.values()):
        raise ValueError("原物理合同不能包含闭链隔离或无效学习样本")
    return counts


def execute(config_path, output, mode, *, resume=None, readiness=None):
    config = load_config(config_path)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(runtime_path("physics")), "-B", "-m", "university_reproduction.recovery.worker", "--headless",
               "--config", str(Path(config_path).resolve()), "--output", str(output), "--mode", mode]
    if resume is not None:
        command.extend(("--resume", str(Path(resume).resolve())))
    if mode == "train":
        if readiness is None:
            raise ValueError("正式起身训练必须同时提供完整预检和容量报告")
        validate_readiness(config, *readiness)
        command.extend(("--preflight-report", str(Path(readiness[0]).resolve()),
                        "--capacity-report", str(Path(readiness[1]).resolve())))
    environment = dict(os.environ)
    environment.update(OMNI_KIT_ACCEPT_EULA="YES", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    log_path = output.with_suffix(".log")
    if log_path.exists():
        raise FileExistsError(log_path)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, creationflags=flags)
        write_json(output.with_suffix(".process.json"), {"command": command, "pid": process.pid,
                                                         "mode": mode, "arm": config["arm"]})
        code = process.wait()
    if code != 0:
        raise RuntimeError(f"起身真实验证进程退出{code}，日志：{log_path}")
    result = read(output / "completion.json")
    expected = {"schema": "UniversityRecoveryCompletionV2", "task_version": TASK_VERSION,
                "physics_contract": config["physics_contract"],
                "completed": True, "arm": config["arm"], "identity_sha256": config["identity_sha256"],
                "num_envs": config["num_envs"], "new_updates": config["updates"], "mode": mode,
                "real_transitions": config["num_envs"] * config["updates"] * 24,
                "formal_training_started": mode == "train", "finite_losses": True}
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError("起身实际运行完成记录与请求不一致")
    if result["optimization"]["steps"] != config["updates"] * 40:
        raise ValueError("起身PPO优化次数不一致")
    if result["initial_validation"].get("passed") is not True:
        raise ValueError("起身实际初始化或预检未通过")
    validate_loop_statistics(config, result["physics_statistics"])
    verify_files(output, result["files"])
    return result


def preflight(config_path, output):
    config = load_config(config_path)
    required_updates = max(22, config["legacy"]["ppo"]["save_interval"] + 1)
    if config["run_kind"] != "preflight" or config["num_envs"] < 32 or config["updates"] < required_updates:
        raise ValueError("完整起身预检要求至少32环境并覆盖一次周期存档后的更新")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    first = execute(config_path, output / "fresh", "preflight")
    saved_updates = {row["updates"] for row in first["checkpoints"]}
    if not {config["legacy"]["ppo"]["save_interval"], config["updates"]}.issubset(saved_updates):
        raise ValueError("完整起身预检缺少周期或最终检查点")
    resume_config = deepcopy(config)
    resume_config["updates"] = 1
    resume_path = output / "resume_config.json"
    write_json(resume_path, resume_config)
    source = output / "fresh" / first["checkpoints"][-1]["file"]
    resumed = execute(resume_path, output / "resumed", "resume", resume=source)
    if (resumed["start_updates"] != first["completed_updates"]
            or resumed["completed_updates"] != first["completed_updates"] + 1
            or resumed["initial_model_sha256"] != first["final_model_sha256"]):
        raise ValueError("起身新进程恢复计数或网络参数不连续")
    for result in (first, resumed):
        failures = result["physics_statistics"]["failure_counts"]
        validate_loop_statistics(config, result["physics_statistics"])
        if failures["excess_velocity"]:
            raise ValueError("起身完整预检出现异常速度失败")
    report = {"schema": "UniversityRecoveryPreflightV2", "task_version": TASK_VERSION,
              "physics_contract": deepcopy(config["physics_contract"]), "passed": True,
              "arm": config["arm"], "identity_sha256": config["identity_sha256"],
              "seed": config["seed"], "preflight_num_envs": config["num_envs"],
              "fresh_updates": first["new_updates"], "resume_updates": resumed["new_updates"],
              "source_checkpoint": seal(source, output), "fresh": first, "resumed": resumed,
              "formal_training_started": False, "quality_acceptance": False}
    report["files"] = [seal(output / part / "completion.json", output) for part in ("fresh", "resumed")]
    write_json(output / "preflight.json", report)
    return report


def capacity(config_path, output):
    config = load_config(config_path)
    if config["run_kind"] != "capacity" or config["num_envs"] != 8192 or config["updates"] != 1:
        raise ValueError("起身容量验证必须为8192环境、一次旧PPO更新")
    result = execute(config_path, output, "capacity")
    report = {"schema": "UniversityRecoveryCapacityV2", "task_version": TASK_VERSION,
              "physics_contract": deepcopy(config["physics_contract"]), "passed": True,
              "arm": config["arm"], "identity_sha256": config["identity_sha256"],
              "seed": config["seed"], "num_envs": 8192, "result": result,
              "formal_training_started": False, "quality_acceptance": False}
    report["files"] = [seal(Path(output) / "completion.json", Path(output))]
    write_json(Path(output) / "capacity.json", report)
    return report


def validate_readiness(config, report_path, capacity_path):
    for report_path, schema in ((report_path, "UniversityRecoveryPreflightV2"),
                                 (capacity_path, "UniversityRecoveryCapacityV2")):
        path = Path(report_path).resolve()
        report = read(path)
        if (report.get("schema") != schema or report.get("passed") is not True
                or report.get("task_version") != TASK_VERSION
                or report.get("physics_contract") != config["physics_contract"]
                or report.get("arm") != config["arm"] or report.get("seed") != config["seed"]
                or report.get("identity_sha256") != config["identity_sha256"]
                or report.get("formal_training_started") is not False):
            raise ValueError("起身正式训练缺少同组、同来源的完整预检和容量证据")
        verify_files(path.parent, report["files"])
        parts = (report["fresh"], report["resumed"]) if schema == "UniversityRecoveryPreflightV2" else (report["result"],)
        for index, result in enumerate(parts):
            root = path.parent / (("fresh", "resumed")[index]) if len(parts) == 2 else path.parent
            if read(root / "completion.json") != result:
                raise ValueError("起身准备报告与封存的实际完工记录不同")
            if (result.get("schema") != "UniversityRecoveryCompletionV2"
                    or result.get("task_version") != TASK_VERSION
                    or result.get("physics_contract") != config["physics_contract"]
                    or result.get("identity_sha256") != config["identity_sha256"]):
                raise ValueError("封存的实际完工记录物理合同或版本不同")
            validate_loop_statistics(config, result["physics_statistics"])
            verify_files(root, result["files"])
        if schema == "UniversityRecoveryPreflightV2":
            interval = config["legacy"]["ppo"]["save_interval"]
            saved_updates = {row["updates"] for row in report["fresh"]["checkpoints"]}
            if (report["fresh_updates"] < max(22, interval + 1) or report["resume_updates"] != 1
                    or not {interval, report["fresh_updates"]}.issubset(saved_updates)):
                raise ValueError("起身预检更新或周期存档覆盖不足")
        if schema == "UniversityRecoveryCapacityV2" and (report["num_envs"] != config["num_envs"]
                or report["result"]["real_transitions"] != config["num_envs"] * 24):
            raise ValueError("起身容量证据不覆盖正式环境数量")
    if stable_hash(identity(config)) != config["identity_sha256"]:
        raise ValueError("正式启动前起身身份改变")


def main():
    parser = argparse.ArgumentParser(description="两种机构的旧PPO起身准备与验证")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--capacity", action="store_true")
    mode.add_argument("--train", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--capacity-report", type=Path)
    parser.add_argument("--num-envs", type=int, default=8192)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-interval", type=int, default=25)
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.output, num_envs=args.num_envs, updates=args.updates, seed=args.seed,
                         save_interval=args.save_interval)
    else:
        if args.config is None:
            parser.error("运行必须提供--config")
        if args.preflight:
            result = preflight(args.config, args.output)
        elif args.capacity:
            result = capacity(args.config, args.output)
        else:
            if args.preflight_report is None or args.capacity_report is None:
                parser.error("正式训练必须提供--preflight-report和--capacity-report")
            config = load_config(args.config)
            if config["run_kind"] != "train":
                raise ValueError("正式训练必须使用train配置")
            validate_readiness(config, args.preflight_report, args.capacity_report)
            result = execute(args.config, args.output, "train",
                             readiness=(args.preflight_report, args.capacity_report))
    print(json.dumps({key: result[key] for key in result if key in
          ("schema", "passed", "arm", "formal_training_started", "completed", "new_updates")},
          ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
