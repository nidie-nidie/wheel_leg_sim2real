from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import time

from .prepare import ARMS, DIRECTORY, ROOT, digest, load_config, prepare, write_json


PREFLIGHT_SCHEMA = "UniversityCommonWalkingPreflightV2"
GUARD_CATEGORIES = ("joint_limit", "penetration", "loop_closure", "excess_velocity")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _finite(value):
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(_finite(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def _stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=20)


def execute(config_path, output, *, resume=None):
    from policy_switching.training.config import runtime_paths

    config = load_config(config_path)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有运行目录：{output}")
    output.mkdir(parents=True)
    runtime = runtime_paths()
    if any(not path.is_file() for path in runtime.values()):
        raise FileNotFoundError("本机Isaac或学习器Python环境不存在")
    commands = {"physics": [str(runtime["physics"]), "-B", "-m", "university_reproduction.common.service",
                            "--config", str(Path(config_path).resolve()), "--run-dir", str(output / "physics"), "--headless"],
                "learner": [str(runtime["learner"]), "-B", "-m", "university_reproduction.common.learner",
                            "--config", str(Path(config_path).resolve()), "--run-dir", str(output / "learner")]}
    if resume is not None:
        commands["learner"].extend(("--resume", str(Path(resume).resolve())))
    environment = dict(os.environ)
    environment.update(OMNI_KIT_ACCEPT_EULA="YES", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    physics = learner = None
    with (output / "physics.log").open("w", encoding="utf-8") as physics_log, (output / "learner.log").open("w", encoding="utf-8") as learner_log:
        try:
            physics = subprocess.Popen(commands["physics"], cwd=ROOT, env=environment,
                                       stdout=physics_log, stderr=subprocess.STDOUT, creationflags=flags)
            deadline = time.monotonic() + 900.
            ready = output / "physics/ready.json"
            while not ready.exists():
                if physics.poll() is not None:
                    raise RuntimeError(f"物理服务初始化退出：{physics.returncode}；日志：{output / 'physics.log'}")
                if time.monotonic() >= deadline:
                    raise TimeoutError("真实Isaac物理服务在900秒内未就绪")
                time.sleep(.25)
            metadata = _read(ready)["metadata"]
            if metadata.get("university_arm") != config["arm"]:
                raise ValueError("服务就绪身份与本次实验组不符")
            learner = subprocess.Popen(commands["learner"], cwd=ROOT, env=environment,
                                       stdout=learner_log, stderr=subprocess.STDOUT, creationflags=flags)
            write_json(output / "processes.json", {"commands": commands, "physics_pid": physics.pid,
                                                   "learner_pid": learner.pid, "run_kind": config["run_kind"]})
            learner_code = learner.wait()
            if learner_code != 0:
                raise RuntimeError(f"学习器退出：{learner_code}；日志：{output / 'learner.log'}")
            physics_code = physics.wait(timeout=90)
            if physics_code != 0:
                raise RuntimeError(f"物理服务退出：{physics_code}")
            completion = _read(output / "learner/learner_completion.json")
            if completion["new_completed_updates"] != config["updates"]:
                raise ValueError("真实学习器完成计数与请求不同")
            write_json(output / "execution.json", {"completed": True, "physics_exit_code": physics_code,
                                                   "learner_exit_code": learner_code, "completion": completion})
            return completion
        finally:
            _stop(learner)
            _stop(physics)


def _physical_preflight(config_path, output):
    from policy_switching.training.config import runtime_paths

    output = Path(output)
    output.mkdir(parents=True)
    command = [str(runtime_paths()["physics"]), "-B", "-m", "university_reproduction.common.verify_physics",
               "--config", str(Path(config_path).resolve()), "--output", str(output), "--headless"]
    environment = dict(os.environ)
    environment.update(OMNI_KIT_ACCEPT_EULA="YES", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    process = None
    with (output / "physics.log").open("w", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                       stderr=subprocess.STDOUT, creationflags=flags)
            write_json(output / "process.json", {"command": command, "pid": process.pid})
            if process.wait() != 0:
                raise RuntimeError(f"独立真实物理预检退出：{process.returncode}；日志：{output / 'physics.log'}")
        finally:
            _stop(process)
    return _read(output / "report.json")


def _exploration_guard_summary(rows):
    totals = {name: 0 for name in GUARD_CATEGORIES}
    failures = recovered = 0
    for row in rows:
        counts = {}
        for name in (*GUARD_CATEGORIES, "physical_failure", "recovered_guard"):
            key = f"Physical/{name}_terminations"
            value = row.get(key)
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or value < 0 or value != int(value)):
                raise ValueError(f"真实探索guard计数缺失或无效：{key}")
            counts[name] = int(value)
        if counts["loop_closure"] or counts["excess_velocity"]:
            raise ValueError("随机探索出现闭链或异常速度失效，不能通过训练链路预检")
        union = counts["physical_failure"]
        category_sum = sum(counts[name] for name in GUARD_CATEGORIES)
        if not max(counts[name] for name in GUARD_CATEGORIES) <= union <= category_sum:
            raise ValueError("随机探索guard分类与实际终止并集计数不一致")
        if counts["recovered_guard"] != union:
            raise ValueError("随机探索guard终止没有全部通过真实重置与FK核验")
        failures += union
        recovered += counts["recovered_guard"]
        for name in GUARD_CATEGORIES:
            totals[name] += counts[name]
    return {"physical_failure_terminations": failures,
            "recovered_guard_terminations": recovered,
            "exploration_guard_categories": totals}


def _validate_safe_physics(physical, config):
    expected = {"arm": config["arm"],
                "comparison_identity_sha256": config["comparison_identity_sha256"],
                "actual_physx_run": True, "physical_preflight_passed": True,
                "timeout_path_passed": True, "terminal_before_reset": True,
                "physical_failure_terminations": 0, "formal_training_started": False}
    if (any(physical.get(key) != value for key, value in expected.items())
            or physical.get("continuous_hold_steps", 0) < 500 or physical.get("timeout_samples", 0) < 1):
        raise ValueError("独立安全动作物理与超时路径预检未通过")


def _evidence_file(output, relative, sealed):
    relative = Path(relative)
    path = (output / relative).resolve()
    if output.resolve() not in path.parents or not path.is_file():
        raise ValueError(f"逐次保护恢复证据缺失或路径越界：{relative}")
    if sealed is not None and (relative not in sealed or sealed[relative] != path):
        raise ValueError(f"逐次保护恢复证据未封存：{relative}")
    return path


def _integer_list(values, field):
    if not isinstance(values, list) or any(type(value) is not int or value < 0 for value in values):
        raise ValueError(f"保护恢复日志的非负整数数组无效：{field}")
    return values


def _guard_reset_evidence(output, part, rows, sealed=None):
    output = Path(output).resolve()
    base = Path(part) / "physics"
    resets_path = _evidence_file(output, base / "reset_events.jsonl", sealed)
    resets = [json.loads(line) for line in resets_path.read_text(encoding="utf-8").splitlines()]
    reset_lookup = {}
    for reset in resets:
        if reset.get("schema") != "CommonMechanismResetEventV1" or not _finite(reset):
            raise ValueError("成功重置日志版本或有限性无效")
        ids = _integer_list(reset["environment_ids"], "environment_ids")
        before = _integer_list(reset["generation_before"], "generation_before")
        after = _integer_list(reset["generation_after"], "generation_after")
        sources = _integer_list(reset["source_indices"], "source_indices")
        if (not ids or len(set(ids)) != len(ids) or any(len(v) != len(ids) for v in (before, after, sources))
                or any(g1 != g0 + 1 for g0, g1 in zip(before, after)) or any(value >= 8 for value in sources)):
            raise ValueError("成功重置日志的环境、姿态或代次对应无效")
        control, physics = reset["control_step"], reset["physics_step"]
        if type(control) is not int or control < 0 or type(physics) is not int or physics != control * 4:
            raise ValueError("成功重置没有对应完整控制步边界")
        validation = reset["validation"]
        if (validation.get("strict_passed") is not True or validation.get("environments") != len(ids)
                or validation.get("source_indices") != sources
                or validation.get("physics_advanced") is not False
                or validation.get("source_link_twist_preserved") is not True):
            raise ValueError("成功重置日志缺少实际严格核验来源")
        upper = {"full_body_position_max_error_m": 1e-4, "full_body_angle_max_error_rad": 1e-3,
                 "joint_position_max_error_rad": 1e-4, "joint_velocity_max_error_rad_s": 1e-4,
                 "root_link_velocity_max_error": 1e-4, "maximum_loop_error_m": .005}
        if (any(type(validation.get(name)) not in (int, float)
                or not 0. <= validation[name] <= limit for name, limit in upper.items())
                or type(validation.get("minimum_collision_height_m")) not in (int, float)
                or validation["minimum_collision_height_m"] < -.001):
            raise ValueError("成功重置日志未通过原有FK、速度、闭合或碰撞阈值")
        for env, generation in zip(ids, before):
            key = (control, env, generation)
            if key in reset_lookup:
                raise ValueError("同一环境和代次存在重复成功重置记录")
            reset_lookup[key] = physics
    index_relative = base / "guard_events/index.jsonl"
    index_path = output / index_relative
    events = []
    if index_path.exists():
        index_path = _evidence_file(output, index_relative, sealed)
        events = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines()]
    grouped, event_files = {}, set()
    environment_intervals = 0
    for event in events:
        if event.get("schema") != "CommonMechanismGuardEventIndexV1" or not _finite(event):
            raise ValueError("保护事件索引版本或有限性无效")
        name = event["file"]
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".pt") or name in event_files:
            raise ValueError("保护现场PT文件名无效或重复")
        path = _evidence_file(output, base / "guard_events" / name, sealed)
        if path.stat().st_size != event["bytes"] or digest(path) != event["sha256"]:
            raise ValueError("保护事件索引与实际PT大小或摘要不同")
        event_files.add(name)
        ids = _integer_list(event["environment_ids"], "environment_ids")
        generations = _integer_list(event["reset_generation"], "reset_generation")
        control, physics = event["current_control_step"], event["physics_step"]
        if (not ids or len(set(ids)) != len(ids) or len(generations) != len(ids)
                or type(control) is not int or control < 1 or type(physics) is not int
                or not (control - 1) * 4 < physics <= control * 4):
            raise ValueError("保护事件的环境、代次或真实控制步无效")
        masks = event["failure_masks"]
        if set(masks) != set(GUARD_CATEGORIES):
            raise ValueError("保护事件分类集合无效")
        for category in GUARD_CATEGORIES:
            values = masks[category]
            if (not isinstance(values, list) or len(values) != len(ids)
                    or any(type(value) is not bool for value in values)
                    or sum(values) != event["failure_counts"][category]):
                raise ValueError("保护事件逐环境分类与分类计数不一致")
        for column, (env, generation) in enumerate(zip(ids, generations)):
            key = (control, env, generation)
            categories = {name for name in GUARD_CATEGORIES if masks[name][column]}
            if not categories or key not in reset_lookup or reset_lookup[key] < physics:
                raise ValueError("保护环境缺少同控制步同代次的成功真实重置")
            grouped.setdefault(key, set()).update(categories)
        environment_intervals += len(ids)
    actual_files = {path.name for path in (output / base / "guard_events").glob("*.pt")}
    if actual_files != event_files:
        raise ValueError("保护现场PT与事件索引未一一对应")
    counts = {name: sum(name in categories for categories in grouped.values()) for name in GUARD_CATEGORIES}
    observed = _exploration_guard_summary(rows)
    if (len(grouped) != observed["physical_failure_terminations"]
            or len(grouped) != observed["recovered_guard_terminations"]
            or counts != observed["exploration_guard_categories"]):
        raise ValueError("逐保护环境及真实重置证据与PPO统计不一致")
    return {"schema": "CommonMechanismGuardResetVerificationV1", "stage": part,
            "guard_interval_records": len(events), "guard_environment_intervals": environment_intervals,
            "guard_control_environment_terminations": len(grouped), "matched_guard_reset_terminations": len(grouped),
            "exploration_guard_categories": counts, "successful_reset_records": len(resets),
            "guard_event_sha256_verified": True, "fk_recovery_correspondence_verified": True}


def _verification(output, config, first, resumed, physical):
    first_dir, resumed_dir = output / "initial/learner", output / "resume/learner"
    rows = [json.loads(line) for line in (first_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    resume_rows = [json.loads(line) for line in (resumed_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    updates = config["updates"]
    if len(rows) != updates or len(resume_rows) != 1 or not _finite(rows + resume_rows):
        raise ValueError("真实PPO指标条数或有限性验证失败")
    if any(row["PPO/optimization_steps"] != 40 or row["PPO/rollout_steps"] != 24 for row in rows + resume_rows):
        raise ValueError("每轮真实优化未保持5epoch×8mini-batch和24步采样")
    if any(row["PPO/actor_grad_norm"] <= 0. or row["PPO/critic_grad_norm"] <= 0. for row in rows + resume_rows):
        raise ValueError("真实Actor或Critic梯度为零")
    exploration = _exploration_guard_summary(rows + resume_rows)
    recovery_evidence = {part: _guard_reset_evidence(output, part, metrics)
                         for part, metrics in (("initial", rows), ("resume", resume_rows))}
    timeouts = sum(row["time_truncations"] for row in rows)
    _validate_safe_physics(physical, config)
    initial_meta = _read(first_dir / "simulation_metadata.json")
    resumed_meta = _read(resumed_dir / "simulation_metadata.json")
    identity_keys = ("parameters_sha256", "university_arm", "action_schema", "backend_identity", "comparison_identity_sha256")
    if any(initial_meta.get(key) != resumed_meta.get(key) for key in identity_keys):
        raise ValueError("重建物理服务后的身份不一致")
    if any(initial_meta.get(key) != physical["metadata"].get(key) for key in identity_keys):
        raise ValueError("独立物理预检与PPO服务身份不一致")
    if first["completed_updates"] != updates or resumed["completed_updates"] != updates + 1:
        raise ValueError("严格恢复后的更新计数不同")
    if first["control_steps"] < 500 or first["real_transitions"] != updates * 24 * config["num_envs"]:
        raise ValueError("真实采样计数不足或转移计数不符")
    for directory, result in ((first_dir, first), (resumed_dir, resumed)):
        audit = _read(directory / "physical_audit_final.json")
        if audit["parameters_sha256"] != initial_meta["parameters_sha256"] or audit.get("parameters_unchanged") is not True:
            raise ValueError("最终实际物理参数未通过回读验证")
        deployment = _read(directory / "export_final/deployment.json")
        if deployment["max_absolute_error"] >= 1e-6 or deployment["action_schema"] != initial_meta["action_schema"]:
            raise ValueError("Actor导出精度或动作坐标身份不同")
        validation = deployment["validation_input"]
        if (validation.get("source") != "latest_real_physics_five_frame_history"
                or validation.get("file") != "validation_history.npy"
                or digest(directory / "export_final/validation_history.npy") != validation.get("sha256")):
            raise ValueError("Actor导出核验的真实历史来源或文件摘要不符")
        if digest(result["checkpoint"]) != result["checkpoint_sha256"]:
            raise ValueError("最终检查点文件摘要不符")
    resume_note = _read(resumed_dir / "learner_resume.json")
    if resume_note["previous_completed_updates"] != updates or resume_note["bitwise_trajectory_continuation"] is not False:
        raise ValueError("恢复语义未通过验证")
    return {"schema": PREFLIGHT_SCHEMA, "arm": config["arm"],
            "comparison_identity_sha256": config["comparison_identity_sha256"],
            "physical_preflight_passed": True, "real_ppo_verified": True, "training_started": False,
            "training_chain_passed": True, "untrained_policy_control_quality": "not_accepted",
            "physical_preflight_scope": "independent_safe_action_zero_guard_test",
            "preflight_learning_started": True, "updates": updates, "resumed_updates": 1,
            "control_steps": first["control_steps"], "optimization_steps": (updates + 1) * 40,
            "time_truncations": timeouts, **exploration,
            "guard_reset_verification": recovery_evidence,
            "timeout_path_passed": True, "timeout_validation": "independent_real_physics_boundary_fixture",
            "physical_verification": physical,
            "metadata": initial_meta, "initial_completion": first, "resumed_completion": resumed,
            "files": {str(path.relative_to(output)): digest(path) for directory in
                      (first_dir, resumed_dir, output / "physical", output / "initial/physics", output / "resume/physics")
                      for path in sorted(directory.rglob("*")) if path.is_file()
                      and path.suffix in (".json", ".jsonl", ".pt", ".ts", ".npy")}, "world_model": False}


def preflight(config_path, output):
    config = load_config(config_path)
    if config["run_kind"] != "preflight" or config["updates"] < 22:
        raise ValueError("预检必须采用至少22次更新的独立预检配置")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    physical = _physical_preflight(config_path, output / "physical")
    first = execute(config_path, output / "initial")
    resume_config = deepcopy(config)
    resume_config["updates"] = 1
    resume_path = output / "resume_config.json"
    write_json(resume_path, resume_config)
    resumed = execute(resume_path, output / "resume", resume=first["checkpoint"])
    report = _verification(output, config, first, resumed, physical)
    write_json(output / "preflight.json", report)
    return report


def validate_preflight(path, config):
    report = _read(path)
    expected = {"schema": PREFLIGHT_SCHEMA, "arm": config["arm"],
                "comparison_identity_sha256": config["comparison_identity_sha256"],
                "physical_preflight_passed": True, "real_ppo_verified": True, "training_started": False,
                "training_chain_passed": True, "untrained_policy_control_quality": "not_accepted",
                "physical_preflight_scope": "independent_safe_action_zero_guard_test",
                "timeout_path_passed": True, "world_model": False}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("正式启动所需同组同版本真实预检未通过")
    sealed = {}
    for relative, sha in report["files"].items():
        target = (Path(path).resolve().parent / relative).resolve()
        if Path(path).resolve().parent not in target.parents or digest(target) != sha:
            raise ValueError("预检封存文件发生改变")
        sealed[Path(relative)] = target
    required = [Path("initial/learner/metrics.jsonl"), Path("resume/learner/metrics.jsonl"),
                Path("physical/report.json")]
    if any(relative not in sealed for relative in required):
        raise ValueError("新版预检缺少封存的真实探索统计或独立安全物理报告")
    rows = [json.loads(line) for relative in required[:2]
            for line in sealed[relative].read_text(encoding="utf-8").splitlines()]
    if not rows or not _finite(rows):
        raise ValueError("封存的真实PPO统计为空或包含非有限值")
    exploration = _exploration_guard_summary(rows)
    if any(report.get(key) != value for key, value in exploration.items()):
        raise ValueError("预检报告的探索终止及恢复计数与封存数据不同")
    recovery_evidence = {}
    for part, relative in zip(("initial", "resume"), required[:2]):
        metrics = [json.loads(line) for line in sealed[relative].read_text(encoding="utf-8").splitlines()]
        recovery_evidence[part] = _guard_reset_evidence(Path(path).resolve().parent, part, metrics, sealed)
    if report.get("guard_reset_verification") != recovery_evidence:
        raise ValueError("预检报告的逐保护环境恢复结论与封存原始日志不同")
    physical = _read(sealed[required[2]])
    _validate_safe_physics(physical, config)
    if report.get("physical_verification") != physical:
        raise ValueError("预检内嵌安全物理结论与封存原始报告不同")
    return report


def main():
    parser = argparse.ArgumentParser(description="本车共用学习器的机构比较准备、真实预检与显式训练")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--train", action="store_true")
    parser.add_argument("--arm", choices=tuple(ARMS))
    parser.add_argument("--output", type=Path, default=DIRECTORY / "runs/common_prepared")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--num-envs", type=int, default=8192)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preflight-envs", type=int, default=32)
    parser.add_argument("--preflight-updates", type=int, default=22)
    parser.add_argument("--save-interval", type=int, default=25)
    args = parser.parse_args()
    if args.preflight or args.train:
        if args.config is None:
            parser.error("真实运行必须明确提供已准备的 --config")
        config = load_config(args.config)
        if args.arm is not None and args.arm != config["arm"]:
            parser.error("--arm与配置实验组不同")
        if args.preflight:
            result = preflight(args.config, args.output)
        else:
            if config["run_kind"] != "train" or args.preflight_report is None:
                parser.error("正式训练需要train配置及 --preflight-report")
            validate_preflight(args.preflight_report, config)
            result = execute(args.config, args.output, resume=args.resume)
    else:
        if args.resume is not None or args.config is not None or args.preflight_report is not None:
            parser.error("默认准备模式不接受恢复或运行配置")
        result = prepare(args.output, arm=args.arm, num_envs=args.num_envs, updates=args.updates,
                         seed=args.seed, preflight_envs=args.preflight_envs,
                         preflight_updates=args.preflight_updates, save_interval=args.save_interval)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
