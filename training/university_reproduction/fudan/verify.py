from __future__ import annotations

import argparse
import ast
import hashlib
import json
import types
from pathlib import Path

import torch

from .contract import JOINT_NAMES
from .policy import EncoderActor, build_actor_critic, export_encoder_actor
from .semantics import (RewardState, observation_and_history, periodic_velocity,
                        privileged_observation, proprioception, reward_terms,
                        rewards, rotate_inverse, serial_torques, soft_position_limits,
                        termination)
from .upstream import BASE, ROOT, ppo_class, task_config, training_config, verify_sources


def original_numeric_methods():
    tree = ast.parse((BASE / "legged_robot.py").read_text(encoding="utf-8"))
    robot = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LeggedRobot")
    methods = [node for node in robot.body if isinstance(node, ast.FunctionDef)
               and (node.name.startswith("_reward_") or node.name in
                    ("_compute_torques", "compute_proprioception_observations", "compute_dof_vel"))]
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(BASE / "legged_robot.py"), "exec"), namespace)
    return namespace


def verify_numeric_from_recording(recording: Path, output: Path):
    sources = verify_sources()
    raw = torch.load(recording, map_location="cpu", weights_only=False)
    inputs, outputs = raw["inputs"], raw["outputs"]
    names = json.loads((ROOT / "policy_switching/artifacts/isaac_all_8/initial_state.json").read_text(encoding="utf-8"))["joint_names"]
    ids = [names.index(name) for name in JOINT_NAMES]
    rows = slice(4, 260, 4)
    q = outputs["q"][rows][:, :, ids].reshape(-1, 6)
    old_q = outputs["q"][slice(3, 259, 4)][:, :, ids].reshape(-1, 6)
    dq = periodic_velocity(q, old_q, 0.005)
    root = outputs["root_link_state_w"][rows].reshape(-1, 13)
    old_root = outputs["root_link_state_w"][slice(0, 256, 4)].reshape(-1, 13)
    base_lin = rotate_inverse(root[:, 3:7], (root[:, :3] - old_root[:, :3]) / 0.02)
    base_ang = rotate_inverse(root[:, 3:7], root[:, 10:13])
    gravity = rotate_inverse(root[:, 3:7], root.new_tensor([0, 0, -1]).expand(len(root), -1))
    n = len(q)
    default = q[:1].expand(n, -1).clone()
    actions = inputs["raw_action"][rows].reshape(-1, 6)
    past = torch.stack((inputs["raw_action"][slice(0, 256, 4)].reshape(-1, 6),
                        inputs["raw_action"][slice(0, 256, 4)].reshape(-1, 6)), dim=-1)
    command = root.new_tensor([0.35, 0.0, 0.2]).expand(n, -1)
    torques = inputs["applied_effort_nm"][rows].reshape(-1, 6)
    contacts = outputs["contact_force_w"][rows].reshape(n, -1, 3)
    limits = soft_position_limits(q.new_tensor([-3, -1.6144296, -100, -3, -0.05235988, -100]),
                                  q.new_tensor([3, 0.05235988, 100, 3, 1.6144296, 100]))
    theta0 = inputs["truth_virtual_position"][rows].reshape(-1, 4)[:, [0, 2]]
    acc = (outputs["dq"][slice(0, 256, 4)][:, :, ids].reshape(-1, 6) - dq) / 0.01
    empty = torch.empty(0, dtype=torch.long)
    state = RewardState(base_lin, base_ang, gravity, command, root[:, 2], theta0,
                        q, dq, acc, torques, actions, past, contacts, empty, limits)
    original = original_numeric_methods()
    scales = task_config()["rewards"]["scales"]
    # 仅向原数值函数提供真实录制量；此对象不实现仿真或反馈生成。
    reference = types.SimpleNamespace(
        base_lin_vel=base_lin, base_ang_vel=base_ang, projected_gravity=gravity,
        commands=command, base_height=root[:, 2], theta0=theta0, dof_pos=q,
        dof_vel=dq, dof_acc=acc, torques=torques, actions=actions, last_actions=past,
        contact_forces=contacts, penalised_contact_indices=empty, dof_pos_limits=limits,
        reward_scales=scales, default_dof_pos=default,
        obs_scales=types.SimpleNamespace(ang_vel=.25, dof_pos=1., dof_vel=.05),
        commands_scale=q.new_tensor([2., .25, 5.]),
        cfg=types.SimpleNamespace(rewards=types.SimpleNamespace(tracking_sigma=.25),
                                  control=types.SimpleNamespace(pos_action_scale=.5, vel_action_scale=10.)))
    reference.last_dof_pos = old_q.clone()
    reference.pi = torch.pi
    reference.sim_params = types.SimpleNamespace(dt=.005)
    reference.cfg.env = types.SimpleNamespace(dof_vel_use_pos_diff=True)
    original["compute_dof_vel"](reference)
    torch.testing.assert_close(dq, reference.dof_vel, atol=0, rtol=0)
    torch.testing.assert_close(reference.last_dof_pos, q, atol=0, rtol=0)
    errors = {}
    for name, value in reward_terms(state).items():
        expected = original["_reward_" + name](reference)
        torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-6)
        errors[name] = float((value - expected).abs().max())
    clean = proprioception(base_ang, gravity, command, q, default, dq, actions)
    torch.testing.assert_close(clean, original["compute_proprioception_observations"](reference), atol=0, rtol=0)
    reference.p_gains = q.new_tensor([20, 20, 0, 20, 20, 0]).expand(n, -1)
    reference.d_gains = q.new_tensor([1, 1, .2, 1, 1, .2]).expand(n, -1)
    reference.torques_scale = torch.ones_like(q)
    reference.torque_limits = q.new_tensor([18, 18, 2.42, 18, 18, 2.42])
    computed = serial_torques(actions, q, dq, default, reference.p_gains,
                               reference.d_gains, reference.torques_scale, reference.torque_limits)
    torch.testing.assert_close(computed, original["_compute_torques"](reference, actions), atol=0, rtol=0)
    total, terms = rewards(state)
    expected_total = sum(torch.clamp(original["_reward_" + key](reference) * scales[key] * .01, -.01, .01)
                         for key in scales)
    torch.testing.assert_close(total, expected_total, atol=1e-7, rtol=1e-6)
    priv = privileged_observation(base_lin, clean, past, acc, root[:, 2], q.new_zeros(n, 77),
                                 torques, q.new_ones(n) * 7, q.new_zeros(n, 3), default,
                                 default, q.new_ones(n), q.new_zeros(n))
    obs, history = observation_and_history(clean, clean.repeat(1, 5), add_noise=False)
    torch.testing.assert_close(history[:, -25:], clean, atol=0, rtol=0)
    sequence = build_actor_critic()
    sequence.eval()
    with torch.no_grad():
        expected_action, expected_latent = sequence.act_inference(obs, history)
        actual_action, actual_latent = EncoderActor(sequence)(obs, history)
    torch.testing.assert_close(actual_action, expected_action, atol=0, rtol=0)
    torch.testing.assert_close(actual_latent, expected_latent, atol=0, rtol=0)
    algorithm = ppo_class()(sequence, **training_config()["algorithm"])
    actor_parameters = {id(p) for group in algorithm.optimizer.param_groups for p in group["params"]}
    encoder_parameters = {id(p) for group in algorithm.extra_optimizer.param_groups for p in group["params"]}
    if actor_parameters & encoder_parameters:
        raise AssertionError("原PPO与encoder优化器参数交集非空")
    output.mkdir(parents=True, exist_ok=True)
    exported = export_encoder_actor(sequence, output / "encoder_actor.ts")
    loaded = torch.jit.load(str(exported))
    with torch.no_grad():
        reloaded_action, reloaded_latent = loaded(obs, history)
    torch.testing.assert_close(reloaded_action, actual_action, atol=0, rtol=0)
    torch.testing.assert_close(reloaded_latent, actual_latent, atol=0, rtol=0)
    done, timeout, count = termination(gravity, contacts, empty, torch.zeros(n, dtype=torch.long),
                                     torch.full((n,), 2001, dtype=torch.long))
    if not timeout.all() or not done.all():
        raise AssertionError("原严格大于回合期限的超时语义不匹配")
    unbounded_limits = soft_position_limits(q.new_tensor([-torch.inf, -1.6144296, -torch.inf,
                                                          -torch.inf, -.05235988, -torch.inf]),
                                            q.new_tensor([torch.inf, .05235988, torch.inf,
                                                          torch.inf, 1.6144296, torch.inf]))
    if torch.isnan(unbounded_limits).any() or not torch.isneginf(unbounded_limits[[0, 2, 3, 5], 0]).all():
        raise AssertionError("无界关节软限位不得生成NaN或额外边界")
    report = {"schema": "fudan-cpu-numeric-verification-v1", "passed": True,
              "upstream_sha256": sources["aggregate_sha256"], "recording_path": str(recording.resolve()),
              "recording_sha256": hashlib.sha256(recording.read_bytes()).hexdigest(),
              "real_recorded_states": n, "reward_max_abs_errors": errors,
              "observation_shape": list(obs.shape), "history_shape": list(history.shape),
              "privileged_shape": list(priv.shape), "actor_shape": list(actual_action.shape),
              "ppo_encoder_parameter_groups_disjoint": True, "optimizer_steps": 0,
              "periodic_velocity_matches_original": True, "unbounded_limits_preserved": True,
              "export_roundtrip_max_error": float((reloaded_action - actual_action).abs().max()),
              "physical_backend_verified": False, "training_started": False}
    (output / "verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recording", type=Path, default=ROOT / "outputs/linkage_trials_20261124/physics_c/standing_hold_initial/A_revolute.pt")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("verification_cpu"))
    args = parser.parse_args()
    print(json.dumps(verify_numeric_from_recording(args.recording, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
