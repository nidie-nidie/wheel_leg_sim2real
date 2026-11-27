from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from university_reproduction.common.prepare import (
    ARMS, DIRECTORY, ROOT, comparison_identity, digest, load_config, make_config, write_json,
)
from university_reproduction.common.run import _guard_reset_evidence, execute


NUM_ENVS = 8192
ROLLOUT_STEPS = 24
OPTIMIZATION_STEPS = 40
GUARDS = ("joint_limit", "penetration", "loop_closure", "excess_velocity")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require_finite_json(value):
    if isinstance(value, dict):
        for item in value.values():
            require_finite_json(item)
    elif isinstance(value, list):
        for item in value:
            require_finite_json(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError("容量验证产物包含非有限数值")


def file_record(path, root):
    path = Path(path).resolve()
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
            "sha256": digest(path)}


def prepare_capacity(arm, output, seed):
    output = Path(output).resolve()
    if output.exists():
        return validate_preparation(arm, output, seed)
    output.mkdir(parents=True)
    config = make_config(arm, num_envs=NUM_ENVS, updates=1, seed=seed, run_kind="preflight",
                         endpoint=f"tcp://127.0.0.1:{5597 + tuple(ARMS).index(arm)}")
    write_json(output / "capacity_config.json", config)
    result = {"schema": "UniversityMechanismCapacityPreparationV1", "arm": arm, "seed": seed,
        "num_envs": NUM_ENVS, "updates": 1, "rollout_steps": ROLLOUT_STEPS,
        "optimization_steps": OPTIMIZATION_STEPS, "expected_real_transitions": NUM_ENVS * ROLLOUT_STEPS,
        "run_kind": "preflight", "formal_training_started": False,
        "preflight_learning_started": False, "reuse_parameters": False,
        "capacity_config": file_record(output / "capacity_config.json", output),
        "source_script": file_record(__file__, ROOT),
        "comparison_identity": comparison_identity(config),
        "run_command": ["-m", "university_reproduction.tools.verify_capacity", "--arm", arm,
                        "--seed", str(seed), "--output", str(output), "--run"]}
    write_json(output / "capacity_preparation.json", result)
    return result


def validate_preparation(arm, output, seed):
    preparation = read_json(output / "capacity_preparation.json")
    config = load_config(output / "capacity_config.json")
    expected = {"arm": arm, "seed": seed, "num_envs": NUM_ENVS, "updates": 1, "run_kind": "preflight"}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("容量验证必须使用指定组的8192环境全新单次预检配置")
    if preparation["source_script"] != file_record(__file__, ROOT):
        raise ValueError("容量验证脚本发生变化，必须重新准备独立输出")
    if (preparation["capacity_config"] != file_record(output / "capacity_config.json", output)
            or preparation["comparison_identity"] != comparison_identity(config)):
        raise ValueError("容量验证配置或共同源码身份发生变化")
    return preparation


def strict_checkpoint(config, learner, metadata, completion):
    import numpy as np
    import torch
    from policy_switching.training.learner import (
        DeploymentActor, SCHEMA, initialize_policy, policy_dependencies, require_finite,
    )

    checkpoint = Path(completion["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(learner) or digest(checkpoint) != completion["checkpoint_sha256"]:
        raise ValueError("容量验证检查点路径或SHA256不同")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (payload["schema_version"] != SCHEMA or payload["config"] != config
            or payload["metadata"] != metadata
            or payload["sources"] != read_json(learner / "learner_sources.json")
            or payload["physics_identity_sha256"] != metadata["parameters_sha256"]
            or payload["pending_rollout_steps"] != 0 or payload["world_model"] is not False
            or payload["replay_saved"] is not False):
        raise ValueError("容量检查点的严格配置、来源、参数或更新边界身份不符")
    for key, value in {"completed_updates": 1, "control_steps": 24, "real_transitions": 196608}.items():
        if payload["counters"][key] != value:
            raise ValueError(f"容量检查点计数不同：{key}")
    require_finite(payload["modules"], "容量检查点模型")
    require_finite(payload["optimizer"], "容量检查点优化器")
    if not payload["optimizer"]["state"]:
        raise ValueError("容量检查点没有真实优化器更新状态")
    policy, _, _ = initialize_policy(torch.device("cpu"), fresh=True, config=config)
    dependencies = policy_dependencies(config)
    critic = dependencies.build_mlp(79, tuple(config["critic_hidden_dims"]), 1)
    exploration = dependencies.ppo.GaussianExploration(config["init_noise_std"], torch.device("cpu"))
    if set(payload["modules"]) != {"policy", "critic", "exploration"}:
        raise ValueError("容量检查点模块集合不同")
    for name, module in (("policy", policy), ("critic", critic), ("exploration", exploration)):
        module.load_state_dict(payload["modules"][name], strict=True)
    deployment = read_json(learner / "export_final/deployment.json")
    history_path = learner / "export_final/validation_history.npy"
    validation = deployment["validation_input"]
    if (validation["source"] != "latest_real_physics_five_frame_history"
            or validation["file"] != history_path.name or validation["sha256"] != digest(history_path)):
        raise ValueError("导出验证历史的真实来源或SHA256不同")
    history = np.load(history_path, allow_pickle=False)
    if history.shape != (64, 125) or history.dtype != np.float32 or not np.isfinite(history).all():
        raise ValueError("8192容量运行必须提供64条真实五帧导出历史")
    actor_path = learner / "export_final/actor.ts"
    if digest(actor_path) != deployment["actor_sha256"] or deployment["max_absolute_error"] != 0.:
        raise ValueError("真实导出文件摘要或零误差验证未通过")
    with torch.inference_mode():
        inputs = torch.from_numpy(history)
        expected = DeploymentActor(policy).eval()(inputs)
        actual = torch.jit.load(str(actor_path), map_location="cpu").eval()(inputs)
        if not torch.isfinite(actual).all():
            raise FloatingPointError("容量导出Actor输出非有限值")
        error = float((actual - expected).abs().amax())
    if error != 0.:
        raise ValueError(f"严格读取检查点与导出Actor的CPU回读误差非零：{error}")
    return {"strict_identity_passed": True, "strict_state_dict_passed": True,
            "model_and_optimizer_finite": True, "export_cpu_max_absolute_error": error,
            "checkpoint_sha256": digest(checkpoint), "actor_sha256": digest(actor_path)}


def audit_capacity(arm, output, seed):
    validate_preparation(arm, output, seed)
    config = load_config(output / "capacity_config.json")
    execution = output / "execution"
    learner = execution / "learner"
    rows = [json.loads(line) for line in (learner / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != 1:
        raise ValueError("容量验证必须恰好完成一次24步rollout和一次PPO更新")
    row = rows[0]
    completion = read_json(learner / "learner_completion.json")
    audit = read_json(learner / "physical_audit_final.json")
    metadata = read_json(learner / "simulation_metadata.json")
    deployment = read_json(learner / "export_final/deployment.json")
    initialization = read_json(learner / "learner_initialization.json")
    for value in (row, completion, audit, metadata, deployment, initialization):
        require_finite_json(value)
    for key, value in {"completed_updates": 1, "control_steps": 24, "real_transitions": 196608}.items():
        if row[key] != value or completion[key] != value:
            raise ValueError(f"容量验证真实采集计数不同：{key}")
    if (completion["new_completed_updates"] != 1 or row["PPO/optimization_steps"] != OPTIMIZATION_STEPS
            or row["PPO/rollout_steps"] != ROLLOUT_STEPS
            or min(row["PPO/actor_grad_norm"], row["PPO/critic_grad_norm"]) <= 0.
            or row["learning_peak_cuda_bytes"] <= 0):
        raise ValueError("容量验证的真实优化、梯度或CUDA峰值无效")
    if (initialization["loaded_parameter_tensors"] != 0
            or initialization["critic_initialized_from_scratch"] is not True
            or initialization["joint_adam_initialized_from_scratch"] is not True
            or (learner / "learner_resume.json").exists()):
        raise ValueError("容量验证必须使用全新网络与优化器")
    for value in (metadata, deployment, read_json(learner / "comparison_learner.json")):
        if (value["university_arm"] != arm
                or value["comparison_identity_sha256"] != config["comparison_identity_sha256"]
                or value["action_schema"] != metadata["action_schema"]
                or value["backend_identity"] != metadata["backend_identity"]):
            raise ValueError("容量验证组、动作或后端严格身份不同")
    if metadata["num_envs"] != NUM_ENVS or metadata["train_world_model"] is not False:
        raise ValueError("容量物理服务数量或算法模式不同")
    guards = {}
    for name in GUARDS:
        value = row[f"Physical/cumulative_{name}_terminations"]
        if type(value) not in (int, float) or value < 0 or value != int(value):
            raise ValueError(f"容量累计guard统计必须为非负整数：{name}")
        guards[name] = int(value)
    if any(guards[name] for name in ("loop_closure", "excess_velocity")):
        raise ValueError(f"8192容量验证发生闭链或异常速度失效：{guards}")
    pairing = _guard_reset_evidence(output, "execution", rows)
    recovered = int(row["Physical/recovered_guard_terminations"])
    if (guards != pairing["exploration_guard_categories"]
            or recovered != pairing["matched_guard_reset_terminations"]):
        raise ValueError("容量运行累计guard、成功恢复计数与逐事件配对证据不同")
    if (audit["parameters_unchanged"] is not True
            or audit["parameters_sha256"] != metadata["parameters_sha256"]
            or audit["control_steps"] != 24 or audit["physics_steps"] != 96
            or audit["inertial_validation"]["passed"] is not True):
        raise ValueError("容量运行实际物理参数回读发生变化")
    readback_path = Path(audit["readback_path"]).resolve()
    if not readback_path.is_relative_to(execution / "physics"):
        raise ValueError("实际物理回读文件超出本次运行目录")
    readback = read_json(readback_path)
    require_finite_json(readback)
    actual_hash = hashlib.sha256(json.dumps(readback["parameters"], sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if actual_hash != metadata["parameters_sha256"] or readback["parameters_sha256"] != actual_hash:
        raise ValueError("实际物理参数内容摘要与创建时不同")
    strict = strict_checkpoint(config, learner, metadata, completion)
    files = [file_record(path, output) for path in sorted(output.rglob("*")) if path.is_file()]
    report = {"schema": "UniversityMechanism8192CapacityV1", "arm": arm, "run_kind": "preflight",
        "formal_training_started": False, "capacity_learning_performed": True,
        "reuse_parameters": False, "capacity_passed": True, "num_envs": NUM_ENVS,
        "completed_updates": 1, "control_steps": 24, "physics_steps": 96,
        "real_transitions": 196608, "optimization_steps": OPTIMIZATION_STEPS,
        "guard_counts": guards, "physical_failure_terminations": row["Physical/physical_failure_terminations"],
        "recovered_guard_terminations": recovered, "guard_reset_verification": pairing,
        "actor_grad_norm": row["PPO/actor_grad_norm"], "critic_grad_norm": row["PPO/critic_grad_norm"],
        "learner_peak_cuda_bytes": row["learning_peak_cuda_bytes"],
        "collection_seconds": row["collection_seconds"], "optimization_seconds": row["optimization_seconds"],
        "export_max_absolute_error": deployment["max_absolute_error"],
        "parameters_unchanged": True, "parameters_sha256": actual_hash,
        "comparison_identity_sha256": config["comparison_identity_sha256"],
        "source_script": file_record(__file__, ROOT), "strict_checkpoint": strict,
        "guard_semantics": "existing_physical_thresholds_and_real_reset_verification_unchanged",
        "formal_training_eligibility": False, "files": files}
    destination = output / "capacity_report.json"
    if destination.exists():
        raise FileExistsError(destination)
    write_json(destination, report)
    return {"report_path": str(destination), "report_sha256": digest(destination),
            **{key: report[key] for key in ("arm", "capacity_passed", "guard_counts", "learner_peak_cuda_bytes",
                                          "formal_training_started", "formal_training_eligibility")}}


def main():
    parser = argparse.ArgumentParser(description="8192环境单次真实rollout/PPO容量验证；默认仅准备")
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="显式启动原物理服务和单次真实PPO更新")
    mode.add_argument("--audit-completed", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = (args.output or DIRECTORY / "runs" / (
        f"common_capacity_{args.arm}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}" )).resolve()
    if args.audit_completed:
        result = audit_capacity(args.arm, output, args.seed)
    else:
        result = prepare_capacity(args.arm, output, args.seed)
        if args.run:
            from policy_switching.training.config import runtime_paths

            execute(output / "capacity_config.json", output / "execution")
            command = [str(runtime_paths()["learner"]), "-B", "-m", "university_reproduction.tools.verify_capacity",
                       "--arm", args.arm, "--seed", str(args.seed), "--output", str(output), "--audit-completed"]
            environment = dict(os.environ)
            environment.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1")
            environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
            inspected = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                text=True, encoding="utf-8", errors="strict",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            audit_log = output / "capacity_audit.log"
            audit_log.write_text(inspected.stdout + inspected.stderr, encoding="utf-8")
            inspected.check_returncode()
            report = output / "capacity_report.json"
            result = {"report_path": str(report), "report_sha256": digest(report),
                      "audit_log": file_record(audit_log, output)}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
