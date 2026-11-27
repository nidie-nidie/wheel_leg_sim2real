from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.metadata
import json
import math
from pathlib import Path
import random
import traceback

import numpy as np
import torch

from .prepare import ROOT, TASK_VERSION, digest, identity, load_config, runtime_dependencies, write_json


def finite_tree(value):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise FloatingPointError("检查点包含非有限Tensor")
    elif isinstance(value, dict):
        for item in value.values():
            finite_tree(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            finite_tree(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError("检查点包含非有限标量")


def model_digest(policy):
    import hashlib

    result = hashlib.sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        result.update(name.encode("utf-8"))
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def save_checkpoint(runner, config, output):
    path = output / f"checkpoint_{runner.completed_updates:06d}.pt"
    if path.exists():
        raise FileExistsError(path)
    state = runner.state_dict()
    finite_tree(state)
    payload = {"schema": "UniversityRecoveryCheckpointV2", "task_version": TASK_VERSION,
               "physics_contract": deepcopy(config["physics_contract"]), "arm": config["arm"],
               "identity_sha256": config["identity_sha256"], "num_envs": config["num_envs"],
               "seed": config["seed"], "runner": state,
               "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                       "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}}
    torch.save(payload, path)
    record = {"schema": "UniversityRecoveryCheckpointRecordV2", "task_version": TASK_VERSION,
              "physics_contract": deepcopy(config["physics_contract"]),
              "file": path.name, "bytes": path.stat().st_size, "sha256": digest(path),
              "updates": runner.completed_updates, "arm": config["arm"],
              "identity_sha256": config["identity_sha256"], "model_sha256": model_digest(runner.policy)}
    write_json(path.with_suffix(".json"), record)
    return record


def read_checkpoint(path, config):
    path = Path(path).resolve()
    record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (record.get("schema") != "UniversityRecoveryCheckpointRecordV2"
            or record.get("task_version") != TASK_VERSION
            or record.get("physics_contract") != config["physics_contract"]
            or record.get("arm") != config["arm"] or record.get("file") != path.name
            or record.get("identity_sha256") != config["identity_sha256"]):
        raise ValueError("起身检查点sidecar版本、任务或物理合同不同")
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError("起身检查点大小或SHA256不符")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (payload.get("schema") != "UniversityRecoveryCheckpointV2"
            or payload.get("task_version") != TASK_VERSION
            or payload.get("physics_contract") != config["physics_contract"]
            or payload.get("arm") != config["arm"]
            or payload.get("identity_sha256") != config["identity_sha256"]
            or payload.get("num_envs") != config["num_envs"] or payload.get("seed") != config["seed"]):
        raise ValueError("禁止跨机构、跨任务或跨参数身份恢复起身模型")
    finite_tree(payload["runner"])
    return payload, record


def export_actor(runner, direct, config, output):
    destination = output / "export"
    destination.mkdir()
    history = direct._get_observations()["policy"].detach().cpu().clone()
    if history.shape != (config["num_envs"], 110) or not torch.isfinite(history).all():
        raise ValueError("导出需要完整真实五帧110维观测")
    history = history[:min(64, len(history))].contiguous()
    actor = deepcopy(runner.policy.actor).cpu().eval()
    with torch.inference_mode():
        source = runner.policy.actor(history.to(runner.device)).cpu()
        cpu = actor(history)
    path = destination / "actor.pt"
    torch.jit.script(actor).save(str(path))
    reloaded = torch.jit.load(str(path), map_location="cpu").eval()
    with torch.inference_mode():
        restored = reloaded(history)
    errors = {"source_cpu_max_abs": float((source - cpu).abs().max()),
              "cpu_reload_max_abs": float((cpu - restored).abs().max())}
    if max(errors.values()) > 1e-6:
        raise ValueError("起身Actor导出回读误差超过1e-6")
    np.save(destination / "history.npy", history.numpy(), allow_pickle=False)
    torch.save(actor.state_dict(), destination / "actor_state_dict.pt")
    deployment = {"schema": "UniversityRecoveryExportV2", "task_version": TASK_VERSION,
                  "physics_contract": deepcopy(config["physics_contract"]), "arm": config["arm"],
                  "identity_sha256": config["identity_sha256"], "input_dim": 110, "output_dim": 6,
                  "actor_hidden_dims": config["legacy"]["ppo"]["policy"]["actor_hidden_dims"],
                  "critic_required": False, "world_model_required": False,
                  "action_contract": direct.backend.action_contract,
                  "observation_contract": config["legacy"]["contract"],
                  "history_source": "real_PhysX_five_frame_history", "validation_samples": len(history),
                  "actor_sha256": digest(path), "history_sha256": digest(destination / "history.npy"),
                  **errors, "hardware_verified": False}
    write_json(destination / "deployment.json", deployment)
    return deployment


def execute(args, config):
    from policy_switching.training.sources import WORKSPACE_PROFILE, use_training_sources

    use_training_sources({"source_profile": WORKSPACE_PROFILE})
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from .guarded_ppo import GuardedRecoveryPPORunner
    from .environment import ComparisonRecoveryEnvironment
    from .verification import verify_initial, verify_live, verify_sealed_files

    output = Path(args.output).resolve()
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    direct = runner = None
    try:
        direct = ComparisonRecoveryEnvironment(config, output / "environment")
        wrapped = RslRlVecEnvWrapper(direct, clip_actions=None)
        live = (verify_initial(direct, output) if args.mode == "train" else
                verify_live(direct, output, exercise_deadline=args.mode == "preflight"))
        runner_config = deepcopy(config["legacy"])
        runner_config.update(num_envs=config["num_envs"], seed=config["seed"], updates=config["updates"],
                             run_dir=str(output / "learner"))
        runner_config["environment"] = {"device": "cuda:0", "run_dir": str(output / "learner")}
        runner = GuardedRecoveryPPORunner(wrapped, runner_config)
        before = model_digest(runner.policy)
        start_updates = 0
        source_record = None
        if args.resume:
            payload, source_record = read_checkpoint(args.resume, config)
            runner.load_state_dict(payload["runner"])
            if model_digest(runner.policy) != source_record["model_sha256"]:
                raise ValueError("恢复Actor/Critic或标准差与源检查点不一致")
            direct.restore_environment_state(payload["runner"]["environment_state"])
            random.setstate(payload["rng"]["python"])
            np.random.set_state(payload["rng"]["numpy"])
            torch.set_rng_state(payload["rng"]["torch"])
            torch.cuda.set_rng_state_all(payload["rng"]["cuda"])
            runner.refresh_observation_after_resume()
            start_updates = runner.completed_updates
            before = model_digest(runner.policy)
        write_json(output / "manifest.json", {"schema": "UniversityRecoveryRunV2", "task_version": TASK_VERSION,
                   "physics_contract": deepcopy(config["physics_contract"]), "config": config,
                   "identity": identity(config), "initial_model_sha256": before,
                   "initialization": "same_identity_resume" if args.resume else "fresh",
                   "source_checkpoint": source_record, "start_updates": start_updates,
                   "runtime": {"torch": torch.__version__, "rsl_rl": importlib.metadata.version("rsl-rl-lib"),
                               "gpu": torch.cuda.get_device_name(0)}, "initial_validation": live})
        optimization = {"steps": 0, "gradient_norm_min": None, "gradient_norm_max": 0.}

        def check_gradients(optimizer, hook_args, hook_kwargs):
            gradients = [parameter.grad for group in optimizer.param_groups for parameter in group["params"]
                         if parameter.grad is not None]
            if not gradients or any(not torch.isfinite(value).all() for value in gradients):
                raise FloatingPointError("旧起身PPO产生非有限梯度或没有梯度")
            norm = float(torch.linalg.vector_norm(torch.stack([value.norm() for value in gradients])))
            optimization["steps"] += 1
            optimization["gradient_norm_min"] = norm if optimization["gradient_norm_min"] is None else min(norm, optimization["gradient_norm_min"])
            optimization["gradient_norm_max"] = max(norm, optimization["gradient_norm_max"])

        hook = runner.algorithm.optimizer.register_step_pre_hook(check_gradients)
        checkpoints = []

        def write_checkpoint(current):
            checkpoints.append(save_checkpoint(current, config, output))

        before_learning = deepcopy(runner.algorithm.learning_totals)
        before_invalid = direct.physics_statistics["learning_invalid_transitions"]
        records = runner.learn(config["updates"], checkpoint_writer=write_checkpoint)
        hook.remove()
        if optimization["steps"] != config["updates"] * 40:
            raise ValueError("真实PPO mini-batch优化计数与原配置不同")
        learning = {name: value - before_learning[name]
                    for name, value in runner.algorithm.learning_totals.items()}
        if (learning["learning_total_count"] != config["num_envs"] * config["updates"] * 24
                or learning["learning_valid_count"] + learning["learning_excluded_count"]
                != learning["learning_total_count"]
                or learning["learning_excluded_count"]
                != direct.physics_statistics["learning_invalid_transitions"] - before_invalid):
            raise ValueError("真实PPO有效样本、排除样本与闭链失败转移数量不同")
        direct.rollout_barrier()
        final_audit = direct.backend.audit()
        exported = export_actor(runner, direct, config, output)
        after = model_digest(runner.policy)
        if before == after:
            raise ValueError("真实PPO更新后网络参数完全未变化")
        result = {"schema": "UniversityRecoveryCompletionV2", "task_version": TASK_VERSION,
                  "physics_contract": deepcopy(config["physics_contract"]), "completed": True, "mode": args.mode,
                  "arm": config["arm"], "identity_sha256": config["identity_sha256"],
                  "num_envs": config["num_envs"], "new_updates": config["updates"],
                  "start_updates": start_updates, "completed_updates": runner.completed_updates,
                  "real_transitions": config["num_envs"] * config["updates"] * 24,
                  "optimization": optimization, "initial_model_sha256": before, "final_model_sha256": after,
                  "checkpoints": checkpoints, "initial_validation": live, "final_audit": final_audit,
                  "physics_statistics": direct.physics_statistics,
                  "learning_statistics": learning,
                  "learning_cumulative_statistics": deepcopy(runner.algorithm.learning_totals),
                  "pose_statistics": direct.last_multi_pose_record,
                  "export": exported, "finite_losses": all(math.isfinite(float(value))
                      for row in records for value in row["losses"].values()),
                  "formal_training_started": args.mode == "train", "quality_acceptance": False}
        write_json(output / "completion.json", result)
        direct.close()
        direct = None
        result["files"] = verify_sealed_files(output)
        write_json(output / "completion.json", result)
        print("RECOVERY_COMPARISON_COMPLETE " + json.dumps({key: result[key] for key in
              ("arm", "new_updates", "completed_updates", "real_transitions", "formal_training_started")}), flush=True)
    finally:
        if runner is not None:
            runner.close()
        if direct is not None:
            direct.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="复用旧起身PPO的真实机构比较")
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("preflight", "capacity", "resume", "train"), required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--capacity-report", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if any(importlib.metadata.version(name) != version for name, version in runtime_dependencies().items()):
        raise ValueError("实际worker依赖版本与冻结运行时不同")
    expected_kind = "preflight" if args.mode == "resume" else args.mode
    if config["run_kind"] != expected_kind or bool(args.resume) != (args.mode == "resume"):
        raise ValueError("起身运行配置与模式或恢复来源不一致")
    if args.mode == "train":
        from .run import validate_readiness

        if args.preflight_report is None or args.capacity_report is None:
            raise ValueError("正式worker必须提供同身份的完整预检和容量证据")
        validate_readiness(config, args.preflight_report, args.capacity_report)
    args.headless = True
    args.device = "cuda:0"
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    launcher = AppLauncher(args)
    try:
        execute(args, config)
    except BaseException as error:
        import omni.kit.app

        traceback.print_exc()
        write_json(args.output / "failure.json", {"error": type(error).__name__, "message": str(error),
                                                 "traceback": traceback.format_exc()})
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
