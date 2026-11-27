from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from .roles import ACTIVE_AXES, ACTIVE_LEGS, ROLE_PAIRS, WHEELS, resolve_roles
from .source_contract import ROOT, source_identity, state_bank, write_json


def static_checks():
    identity = source_identity()
    bank = state_bank()
    joints, bodies = bank["joint_names"], bank["body_names"]
    assert resolve_roles(ACTIVE_AXES, joints, kind="joint") == list(ACTIVE_AXES)
    assert resolve_roles(".*_front1_joint", joints, kind="joint") == list(ROLE_PAIRS["front1"])
    assert resolve_roles(".*_wheel_link", bodies, kind="link") == list(WHEELS)
    assert resolve_roles("gimbal_yaw_link", bodies, kind="link") == []
    assert resolve_roles([".*_front2_link", "gimbal_yaw_link"], bodies, kind="link") == ["jOP", "jGH"]
    rejected = False
    try:
        resolve_roles("unrecognized_joint", joints, kind="joint")
    except ValueError:
        rejected = True
    assert rejected
    for record in bank["records"]:
        assert np.asarray(record["joint_position"]).shape == (26,)
        assert np.asarray(record["body_link_pose_w"]).shape == (27, 7)
        assert np.asarray(record["root_com_position_w"]).shape == (3,)
    directory = Path(__file__).resolve().parent
    for path in directory.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {"static_checks_passed": True, "initial_state_count": len(bank["records"]),
            "actual_axis_order": list(ACTIVE_AXES), "source_identity": identity,
            "isaac_started": False, "optimizer_created": False}


def runtime_checks(env, agent_cfg, output, steps):
    import torch
    from agent_rl.rsl_rl.modules import ActorCriticDreamWaq
    from policy_switching.linkage_comparison.geometry import SinglePoseGeometry

    output = Path(output)
    geometry = SinglePoseGeometry(env.sim.stage, "/World/envs/env_0/Robot", env.robot.body_names,
                                  env.device, loop_joint_type="PhysicsSphericalJoint")
    peaks = {"loop_error_m": 0.0, "maximum_penetration_m": 0.0, "joint_velocity_rad_s": 0.0}

    def monitor(current):
        data = current.robot.data
        values = current.adapter_diagnostics()
        if not all(torch.isfinite(value).all() for value in values.values()):
            write_json(output / "nonfinite_failure.json", {"diagnostics": {key: value.cpu().tolist() for key, value in values.items()}})
            raise FloatingPointError("华工适配真实物理出现非有限值")
        loop = geometry.loop_errors(data.body_link_pos_w, data.body_link_quat_w)
        minimum = geometry.minimum_height(data.body_link_pos_w, data.body_link_quat_w, current.scene.env_origins)
        knee_ids = [current.robot.joint_names.index(name) for name in ("jOP", "jGH")]
        knee = data.joint_pos[:, knee_ids]
        limits = knee.new_tensor([[-92.5, 3.0], [-3.0, 92.5]]) * torch.pi / 180.0
        outside_limits = ((knee < limits[:, 0] - .005) | (knee > limits[:, 1] + .005)).any()
        peaks["loop_error_m"] = max(peaks["loop_error_m"], loop.max().item())
        peaks["maximum_penetration_m"] = max(peaks["maximum_penetration_m"], max(0.0, -minimum.min().item()))
        peaks["joint_velocity_rad_s"] = max(peaks["joint_velocity_rad_s"], data.joint_vel.abs().max().item())
        if loop.max() > .005 or minimum.min() < -.01 or outside_limits:
            write_json(output / "physical_failure.json", {"loop_error_m": loop.cpu().tolist(),
                "minimum_collision_height_m": minimum.cpu().tolist(),
                "knee_angle_rad": knee.cpu().tolist(), "knee_limit_tolerance_rad": .005,
                "diagnostics": {key: value.cpu().tolist() for key, value in values.items()}})
            raise ValueError("华工本车闭合5mm、渗透10mm或真实膝限位物理门槛失败")

    env.adapter_monitor = monitor
    obs, _ = env.reset()
    monitor(env)
    initial = {key: value.detach().cpu().tolist() for key, value in env.adapter_diagnostics().items()}
    write_json(output / "initial_physical_state.json", {"diagnostics": initial,
        "joint_names": env.robot.joint_names, "body_names": env.robot.body_names,
        "reset": env.adapter_reset_audit})
    expected = {"policy": 28, "policy_hist": 140, "critic": 32, "prev_critic": 32, "critic_hist": 32}
    policy_cfg = dict(agent_cfg.policy)
    if policy_cfg.pop("class_name") != "ActorCriticDreamWaq":
        raise ValueError("必须使用华工原版DreamWaQ网络")
    network = ActorCriticDreamWaq(28, 32, 6, 4, 140, 20, **policy_cfg).to(env.device)
    actions = []
    with torch.inference_mode():
        for index in range(steps):
            for key, size in expected.items():
                if obs[key].shape != (env.num_envs, size) or not torch.isfinite(obs[key]).all():
                    raise ValueError(f"真实观测shape或有限性错误：{key} {obs[key].shape}")
            action = network.act_inference(obs)
            critic = network.evaluate(obs)
            if action.shape != (env.num_envs, 6) or not torch.isfinite(action).all() or not torch.isfinite(critic).all():
                raise ValueError("原版DreamWaQ网络前向失败")
            # 物理验证使用零动作保持默认角；网络前向独立检查，不优化、不使用随机网络动作施力。
            obs, reward, terminated, truncated, _ = env.step(torch.zeros_like(action))
            actions.append({"control_step": index + 1, "reward_mean": reward.mean().item(),
                "terminated": int(terminated.sum()), "truncated": int(truncated.sum()),
                "network_action_abs_max": action.abs().max().item()})
    monitor(env)
    report = {"schema": "SCUTV14OurRobotPhysicsForwardV1", "source_task": "Robotics-Wheelbipe-V14-Flat-DreamWaQ-v0",
        "reference_point": env.cfg.adapter_reference_point,
        "steps": steps, "num_envs": env.num_envs, "observations": expected,
        "joint_names": env.robot.joint_names, "body_names": env.robot.body_names,
        "actual_axis_order": [env.robot.joint_names[index] for index in env._actuate_idx],
        "control": "original_V14_actual_axis_IdealPD", "pace_enabled": False,
        "optimizer_created": False, "training_started": False, "peaks": peaks,
        "network_class": f"{type(network).__module__}.{type(network).__name__}",
        "network_source": str(ROOT / "external/scut_wheeled_legged_RL/source/agent_rl"),
        "initial_geometry": initial, "reset": env.adapter_reset_audit,
        "control_steps": actions, "final": {key: value.cpu().tolist() for key, value in env.adapter_diagnostics().items()},
        "training_acceptance": False, "reference_point_review": "pending_link_COM_hip_comparison"}
    write_json(output / "verification.json", report)
    return report


if __name__ == "__main__":
    print(static_checks())
