import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import torch


PROJECT = Path(__file__).resolve().parents[3]
WORKSPACE = PROJECT.parent
sys.path.insert(0, str(PROJECT / "training"))
sys.path.insert(0, str(WORKSPACE / "dreamwaq_supermimic_official/src"))

from recovery.contracts import file_sha256, write_json
from recovery.single_pose_rewards import (
    compute_nonwheel_support_penalty, default_nonwheel_support_penalty_config,
)


def network_digest(policy):
    digest = hashlib.sha256()
    for name, value in sorted(policy.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def independent_penalty(force, weight, height):
    fraction = force / weight
    x = np.clip((height - .10) / .08, 0., 1.)
    gate = x * x * (3. - 2. * x)
    return -.4 * gate * np.clip((fraction - .05) / .95, 0., 1.), fraction, gate


def replay_calculation(source, output):
    directory = source / "diagnostics_20261121/assessment_1500_initial"
    parameters = json.loads((directory / "parameters.json").read_text(encoding="utf-8"))
    weights = np.asarray(parameters["total_mass_kg"], dtype=np.float64) * 9.81
    with np.load(directory / "transitions.npz", allow_pickle=False) as data:
        height = data["com_height_m"].astype(np.float64)
        force = data["nonwheel_support_n"].astype(np.float64)
        valid = data["valid"]
        if height.shape[1] != len(weights) or not valid.all():
            raise ValueError("旧真实回放必须包含16个完整首回合")
        expected, _, gate = independent_penalty(force, weights[None], height)
        actual, _, _ = compute_nonwheel_support_penalty(
            torch.from_numpy(force.ravel()), torch.from_numpy(np.broadcast_to(weights, height.shape).copy().ravel()),
            torch.from_numpy(height.ravel()), control_dt_s=.02, **default_nonwheel_support_penalty_config())
        np.testing.assert_allclose(actual.numpy().reshape(height.shape), expected, atol=1e-12, rtol=1e-12)
        if np.any(gate[0] != 0.) or np.mean(expected[-100:]) >= -.06:
            raise AssertionError("旧真实初态门控或持续撑地惩罚强度不符合设计")
        result = {"source": str(directory), "samples": int(valid.sum()), "training_effect_test": False,
            "initial_penalty_all_zero": True, "all_step_mean_penalty": float(expected.mean()),
            "last_100_step_mean_penalty": float(expected[-100:].mean()),
            "camera_env0_last_100_step_mean_penalty": float(expected[-100:, 0].mean()),
            "minimum_penalty": float(expected.min()), "maximum_penalty": float(expected.max()),
            "maximum_independent_formula_error": float(np.abs(actual.numpy().reshape(height.shape) - expected).max())}
    write_json(output / "replay_calculation.json", result)
    return result


def verify_live(args, config, payload):
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.modules import ActorCritic
    from recovery.single_pose_config import SINGLE_POSE_VERSION, build_single_pose_cfg
    from recovery.single_pose_env import SinglePoseRecoveryEnv

    records = []
    expected_terms = {"upright", "progress", "height", "stable", "torque", "leg_smooth", "wheel_smooth",
                      "time", "success", "failure", "joint_limit_buffer", "nonwheel_support"}

    class VerifiedEnv(SinglePoseRecoveryEnv):
        def _get_rewards(self):
            reward = super()._get_rewards()
            terms = {name: value for name, value in self._reward_terms.items() if name != "potential"}
            if set(terms) != expected_terms:
                raise AssertionError("真实奖励路径没有且仅有12项")
            force = self.contacts.data.net_forces_w[:, self._nonwheel_contact_ids, 2].clamp_min(0.).sum(dim=1)
            height = self._read_state()["height"]
            expected, fraction, gate = independent_penalty(force.cpu().numpy().astype(np.float64),
                self._weight.cpu().numpy().astype(np.float64), height.cpu().numpy().astype(np.float64))
            actual = terms["nonwheel_support"].cpu().numpy()
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
            error = float(np.abs(actual - expected).max())
            total = torch.stack(tuple(terms.values())).sum(0)
            torch.testing.assert_close(reward, total, atol=1e-6, rtol=1e-5)
            records.append({"control_step": len(records) + 1, "height_m": height.cpu().tolist(),
                "nonwheel_force_n": force.cpu().tolist(), "support_fraction": fraction.tolist(),
                "gate": gate.tolist(), "nonwheel_penalty": actual.tolist(),
                "reward_means": {name: float(value.mean()) for name, value in terms.items()},
                "independent_formula_max_error": error})
            return reward

    cfg = build_single_pose_cfg(config)
    legacy = deepcopy(config)
    legacy["schema_version"] = "SinglePoseRecoveryConfigV1"
    try:
        build_single_pose_cfg(legacy)
    except ValueError:
        pass
    else:
        raise AssertionError("V1配置没有被新任务拒绝")
    missing = deepcopy(config)
    del missing["nonwheel_support_penalty"]
    try:
        build_single_pose_cfg(missing)
    except ValueError:
        pass
    else:
        raise AssertionError("缺少非轮惩罚配置未被拒绝")
    direct = VerifiedEnv(cfg)
    try:
        if SINGLE_POSE_VERSION != "single_pose.v2":
            raise AssertionError("实际运行任务版本不正确")
        wrapper = RslRlVecEnvWrapper(direct, clip_actions=None)
        source_state = payload["environment_state"]
        for attribute, key in (("_stiffness", "stiffness"), ("_damping", "damping"),
                               ("_effort_limits", "effort_limits"), ("_friction", "friction")):
            getattr(direct, attribute).copy_(source_state[key][:args.num_envs].to(direct.device))
        direct._apply_parameters()
        direct.set_restored_pose()
        observation = wrapper.get_observations().to(direct.device)
        policy = ActorCritic(observation, {"policy": ["policy"], "critic": ["critic"]}, 6,
                            **config["ppo"]["policy"]).to(direct.device).eval()
        policy.load_state_dict(payload["model_state_dict"], strict=True)
        before = network_digest(policy)
        write_json(args.output / "initial_state.json", direct.readback_state())
        write_json(args.output / "parameters.json", direct.parameter_readback())
        with torch.inference_mode():
            for _ in range(args.steps):
                observation, reward, _, _ = wrapper.step(policy.act_inference(observation))
                if not torch.isfinite(reward).all():
                    raise FloatingPointError("真实验证奖励包含非有限数值")
        after = network_digest(policy)
        if before != after or len(records) != args.steps:
            raise AssertionError("冻结网络摘要或控制步数发生错误")
        if any(records[0]["nonwheel_penalty"]) or np.mean([row["nonwheel_penalty"] for row in records[-32:]]) >= -.06:
            raise AssertionError("真实初态或撑地末段的惩罚不符合设计")
        direct.rollout_barrier()
        metrics = direct.last_rollout_record["means"]
        required = {"reward/nonwheel_support", "nonwheel_support_fraction", "nonwheel_support_penalty_gate"}
        if not required <= set(metrics):
            raise AssertionError("实际JSONL记录缺少非轮惩罚或物理指标")
        result = {"passed": True, "task_version": SINGLE_POSE_VERSION, "num_envs": args.num_envs,
            "control_steps": len(records), "reward_terms": sorted(expected_terms),
            "optimization_calls": 0, "optimizer_created": False, "network_parameters_unchanged": before == after,
            "network_digest_before": before, "network_digest_after": after,
            "actor_weights_source": "explicit_evaluation_only_model_1500_no_optimizer_restore",
            "v1_config_rejected": True, "missing_contact_config_rejected": True,
            "initial_penalty_all_zero": True, "last_32_step_mean_penalty": float(np.mean([row["nonwheel_penalty"] for row in records[-32:]])),
            "maximum_independent_formula_error": max(row["independent_formula_max_error"] for row in records),
            "physics_statistics": direct.physics_statistics, "logged_means": metrics, "quality_acceptance": False}
        write_json(args.output / "live_trace.json", records)
        return result
    finally:
        direct.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=96)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.source_run, args.output = args.source_run.resolve(), args.output.resolve()
    if args.num_envs != 16 or args.steps < 64 or args.steps > 400:
        raise ValueError("本验证使用16环境，64至400控制步")
    source = args.source_run
    checkpoint = source / "training/model_1500.pt"
    index = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    if checkpoint.stat().st_size != index["bytes"] or file_sha256(checkpoint).lower() != index["sha256"].lower():
        raise ValueError("原检查点大小或SHA256不匹配")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    original = json.loads((source / "training_config.json").read_text(encoding="utf-8"))
    if payload["identity"]["config"] != original or payload["completed_updates"] != 1500:
        raise ValueError("原检查点配置或更新身份不匹配")
    protected = [checkpoint, source / "training_config.json", source / "initial_pose.json", source / "deployment.tar.gz",
        source / "diagnostics_20261121/assessment_1500_initial/first_episode.mp4"]
    protected_hashes = {str(path): file_sha256(path) for path in protected}
    args.output.mkdir(parents=True, exist_ok=False)
    config = deepcopy(original)
    config.update(schema_version="SinglePoseRecoveryConfigV2", num_envs=args.num_envs, device=args.device,
        pose_path=str(source / "initial_pose.json"), run_dir=str(args.output / "runtime"),
        asset_path=str(WORKSPACE / "dreamwaq_supermimic_official/assets/limited_mass_robot.usda"),
        nonwheel_support_penalty=default_nonwheel_support_penalty_config())
    config["environment"].update(device=args.device, run_dir=config["run_dir"])
    write_json(args.output / "config_v2.json", config)
    replay = replay_calculation(source, args.output)
    application = AppLauncher(args).app
    try:
        result = verify_live(args, config, payload)
        if any(file_sha256(Path(path)) != digest for path, digest in protected_hashes.items()):
            raise AssertionError("原训练存档文件发生变化")
        sources = [PROJECT / "training/recovery" / name for name in
                   ("single_pose_rewards.py", "single_pose_config.py", "single_pose_env.py", "single_pose_train.py")]
        result.update(replay_calculation=replay, protected_files_unchanged=True, protected_files=protected_hashes,
                      source_sha256={str(path): file_sha256(path) for path in sources})
        write_json(args.output / "verification.json", result)
        print("NONWHEEL_SUPPORT_VERIFIED " + json.dumps({key: result[key] for key in
              ("passed", "control_steps", "num_envs", "network_parameters_unchanged", "last_32_step_mean_penalty")}), flush=True)
    except BaseException as error:
        write_json(args.output / "failure.json", {"passed": False, "exception": str(error), "traceback": traceback.format_exc()})
        raise
    finally:
        application.close(skip_cleanup=True)


if __name__ == "__main__":
    main()
