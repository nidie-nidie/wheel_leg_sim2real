from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def evidence(path):
    path = Path(path)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest(path)}


def json_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def plain(value):
    if torch.is_tensor(value):
        return value.tolist()
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    return value


def assert_finite(value):
    if torch.is_tensor(value):
        assert torch.isfinite(value).all()
    elif isinstance(value, dict):
        for item in value.values():
            assert_finite(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            assert_finite(item)
    elif isinstance(value, float):
        assert math.isfinite(value)


def distribution(value):
    x = value.detach().to(torch.float64).flatten()
    assert x.numel() and torch.isfinite(x).all()
    return {"count": x.numel(), "minimum": float(x.min()), "maximum": float(x.max()),
            "mean": float(x.mean()), "rms": float(x.square().mean().sqrt()),
            "abs_p50": float(x.abs().quantile(.5)), "abs_p95": float(x.abs().quantile(.95)),
            "abs_p99": float(x.abs().quantile(.99)), "abs_maximum": float(x.abs().max())}


def correlation(left, right):
    a = left.to(torch.float64).flatten()
    b = right.to(torch.float64).flatten()
    a, b = a - a.mean(), b - b.mean()
    denominator = a.square().sum().sqrt() * b.square().sum().sqrt()
    return float((a * b).sum() / denominator) if denominator > 0 else None


def actor_from_checkpoint(state, policy_config):
    # 只重建冻结的无归一化ELU前馈网络，不创建仿真环境。
    assert policy_config["activation"] == "elu"
    assert policy_config["actor_obs_normalization"] is False
    dims = [110, *policy_config["actor_hidden_dims"], 6]
    layers = []
    for index, (left, right) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(torch.nn.Linear(left, right))
        if index < len(dims) - 2:
            layers.append(torch.nn.ELU())
    actor = torch.nn.Sequential(*layers).eval()
    actor.load_state_dict({key.removeprefix("actor."): value for key, value in state.items()
                           if key.startswith("actor.")}, strict=True)
    return actor


def checkpoint_report(path, manifest, environment_id):
    record = json_file(path.with_suffix(".json"))
    identity = evidence(path)
    assert identity["bytes"] == record["bytes"] and identity["sha256"] == record["sha256"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["schema"] == "UniversityRecoveryCheckpointV1"
    assert payload["identity_sha256"] == manifest["config"]["identity_sha256"]
    runner = payload["runner"]
    assert_finite(runner)
    state = runner["environment_state"]
    assert state["schema"] == "UniversityRecoveryEnvironmentStateV1"
    physical = state["physical_state"]
    history = state["history"]
    assert history.shape == (8192, 110)
    actor = actor_from_checkpoint(runner["model_state_dict"], manifest["config"]["legacy"]["ppo"]["policy"])
    with torch.inference_mode():
        mean = actor(history)
    frames = history.reshape(8192, 5, 22)
    velocity = physical["virtual_joint_velocities"]
    observed_velocity = frames[:, -1, 10:16]
    expected_velocity = (.05 * velocity).clamp(-5., 5.)
    raw_velocity = physical["joint_velocities"]
    raw_joint_names = physical["joint_names"]
    wheel_ids = [raw_joint_names.index(name) for name in ("jwheel_left", "jwheel_right")]
    raw_wheels = raw_velocity[:, wheel_ids]
    sampled_action = state["actions"]
    signs = torch.tensor([1., -1.])
    sampled_targets = 25. * sampled_action[:, 4:] * signs
    mean_targets = 25. * mean[:, 4:] * signs
    env_id = int(environment_id)
    return {"evidence": identity, "updates": runner["completed_updates"],
        "control_steps": state["common_step_counter"], "physics_steps": state["backend_physics_steps"],
        "physics_statistics": state["physics_statistics"], "finite_runner": True,
        "history_actor_reconstruction": {"saved_history_shape": list(history.shape),
            "history_is_actual_saved_actor_input": True,
            "saved_latest_velocity_vs_physical_clipped_max_error": float((observed_velocity - expected_velocity).abs().max()),
            "latest_frame_previous_action_vs_saved_action_max_error": float((frames[:, -1, 16:22] - sampled_action).abs().max()),
            "interpretation": "checkpoint history is the saved real next-observation history; actor mean uses the post-update saved policy; saved actions were sampled before that policy update and are not this mean",
            "history_continuous_across_episode_resets": False,
            "history_raw_speed_above_100_recoverable": False},
        "raw_action": {"all": distribution(sampled_action), "wheels": distribution(sampled_action[:, 4:])},
        "post_update_actor_mean": {"all": distribution(mean), "wheels": distribution(mean[:, 4:]),
            "log_std": plain(runner["model_state_dict"]["log_std"]),
            "std": plain(runner["model_state_dict"]["log_std"].exp())},
        "wheel_sampled_target_rad_s": distribution(sampled_targets),
        "wheel_actor_mean_target_rad_s": distribution(mean_targets),
        "wheel_raw_velocity_rad_s": distribution(raw_wheels),
        "wheel_raw_abs_speed_gt100_fraction": float((raw_wheels.abs() > 100.).float().mean()),
        "wheel_observation_clipped_fraction": float((frames[:, :, 14:16].abs() >= 5.).float().mean()),
        "per_wheel": [{"joint": name,
            "sampled_action": distribution(sampled_action[:, 4 + column]),
            "actor_mean": distribution(mean[:, 4 + column]),
            "target_rad_s": distribution(sampled_targets[:, column]),
            "feedback_rad_s": distribution(raw_wheels[:, column]),
            "sampled_target_feedback_correlation": correlation(sampled_targets[:, column], raw_wheels[:, column]),
            "actor_mean_target_feedback_correlation": correlation(mean_targets[:, column], raw_wheels[:, column])}
            for column, name in enumerate(("jwheel_left", "jwheel_right"))],
        "selected_environment_snapshot": {"environment_id": env_id,
            "raw_action": plain(sampled_action[env_id]), "actor_mean_post_update": plain(mean[env_id]),
            "joint_position": plain(physical["joint_positions"][env_id]),
            "joint_velocity": plain(raw_velocity[env_id]), "joint_names": raw_joint_names,
            "episode_steps": int(physical["episode_steps"][env_id]),
            "reset_generation": int(physical["reset_generation"][env_id]),
            "pose_id": int(physical["pose_ids"][env_id]), "saved_five_frames": plain(frames[env_id])}}


def fault_report(fault):
    assert fault["schema"] == "CommonMechanismFirstGuardFailureV2"
    assert_finite(fault)
    joint_names, body_names = fault["joint_names"], fault["body_names"]
    q, dq = fault["joint_position"][0], fault["joint_velocity"][0]
    body_velocity = fault["body_com_velocity_w"][0]
    linear, angular = body_velocity[:, :3].norm(dim=-1), body_velocity[:, 3:].norm(dim=-1)
    limits = torch.tensor([[-92.5, 3.], [-3., 92.5]]) * (math.pi / 180.)
    knee_ids = [joint_names.index(name) for name in ("jOP", "jGH")]
    knee = q[knee_ids]
    excess = torch.maximum(limits[:, 0] - knee, knee - limits[:, 1]).clamp_min(0.)
    inputs = fault["interval_input"]
    raw, limited, caps = (inputs[name][0] for name in ("raw_effort_nm", "limited_effort_nm", "effort_limits_nm"))
    targets = inputs["targets"][0]
    action = inputs["action"][0]
    relatives = []
    for wheel, parent in (("jwheel_left", "jOP"), ("jwheel_right", "jGH")):
        relative = body_velocity[body_names.index(wheel), 3:] - body_velocity[body_names.index(parent), 3:]
        norm = float(relative.norm())
        relatives.append({"wheel": wheel, "proximal_serial_body": parent,
            "relative_angular_vector_w": plain(relative), "relative_angular_norm_rad_s": norm,
            "joint_speed_rad_s": float(dq[joint_names.index(wheel)]),
            "norm_vs_abs_joint_speed_error_rad_s": abs(norm - abs(float(dq[joint_names.index(wheel)])))})
    return {"schema": fault["schema"], "physics_step": fault["physics_step"],
        "completed_control_steps": fault["control_step"], "current_control_step": fault["control_step"] + 1,
        "substep_in_control": (fault["physics_step"] - 1) % 4 + 1,
        "environment_ids": plain(fault["environment_ids"]), "all_saved_values_finite": True,
        "guard_recomputed": {"body_linear_gt50": bool(linear.max() > 50.),
            "body_angular_gt200": bool(angular.max() > 200.), "joint_speed_gt1000": bool(dq.abs().max() > 1000.),
            "joint_limit_outside_5mrad_tolerance": bool((excess > .005).any()),
            "penetration_below_minus_1cm": bool(fault["minimum_collision_height_m"][0] < -.01),
            "loop_constraints_count": fault["loop_errors_m"].shape[-1]},
        "body_table": [{"body": name, "linear_speed_m_s": float(linear[index]),
            "angular_speed_rad_s": float(angular[index]), "velocity_w": plain(body_velocity[index]),
            "contact_force_w_n": plain(fault["contact_forces_w"][0, index]),
            "minimum_collider_height_m": float(fault["collider_minimum_heights_m"][0, index])}
            for index, name in enumerate(body_names)],
        "joint_table": [{"joint": name, "position_rad": float(q[index]), "velocity_rad_s": float(dq[index])}
            for index, name in enumerate(joint_names)],
        "relative_wheel_angular_consistency": relatives,
        "knee_limit_excess_rad": plain(excess), "raw_action": plain(action),
        "actual_axis_names": fault["actual_axis_names"], "targets": plain(targets),
        "pace_response_effort_nm": plain(inputs["pace_response_effort_nm"][0]),
        "additional_friction_effort_nm": plain(inputs["friction_effort_nm"][0]),
        "raw_effort_nm": plain(raw), "limited_effort_nm": plain(limited), "effort_limits_nm": plain(caps),
        "saturation_axes": [name for name, saturated in zip(fault["actual_axis_names"], (limited.abs() >= caps - 1e-5).tolist()) if saturated],
        "clamp_max_error_nm": float((limited - raw.clamp(-caps, caps)).abs().max()),
        "physx_submission_max_error_nm": float((inputs["physx_actuation_effort_nm"][0] - limited).abs().max()),
        "pace_steps_since_prime": plain(fault["pace_steps"]),
        "reset_generation": plain(fault["reset_generation"]), "pose_bank_index": plain(fault["bank_indices"]),
        "current_target_vs_knee_limits": {name: {"target_rad": float(targets[fault["actual_axis_names"].index(name)]),
            "minimum_rad": float(limits[column, 0]), "maximum_rad": float(limits[column, 1])}
            for column, name in enumerate(("jOP", "jGH"))},
        "before_state_saved": "before" in fault,
        "preceding_fields_are_before_state": False,
        "preceding_field_source": "backend.step copies current interval action/targets before calling _guard; V2 first-failure fields are post-step feedback, not prior feedback"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    assert not output.exists(), "诊断报告不能覆盖既有证据"
    manifest_path = run / "manifest.json"
    manifest = json_file(manifest_path)
    assert manifest["config"]["arm"] == "fudan" and manifest["config"]["num_envs"] == 8192
    fault_path = run / "environment/physics/first_excess_velocity_failure.pt"
    fault = torch.load(fault_path, map_location="cpu", weights_only=False)
    core = fault_report(fault)
    environment_id = int(fault["environment_ids"][0])
    checkpoints = [checkpoint_report(path, manifest, environment_id) for path in sorted(run.glob("checkpoint_*.pt"))]
    model_path = ROOT / "outputs/pace_audit_20261124/fitted_model/mit_velocity_model.json"
    model = json_file(model_path)
    sources = []
    for relative, expected in manifest["identity"]["implementation"].items():
        source = ROOT / relative
        actual = digest(source)
        sources.append({"path": relative, "frozen_sha256": expected, "actual_sha256": actual, "matched": actual == expected})
    assert all(item["matched"] for item in sources)
    updates_path = run / "learner/updates.jsonl"
    updates = [json.loads(line) for line in updates_path.read_text(encoding="utf-8").splitlines() if line]
    assert_finite(updates)
    metrics_path = run / "environment/single_pose_metrics.jsonl"
    metrics = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line]
    assert_finite(metrics)
    event_path = run / f"environment/physics/guard_events/physics_{fault['physics_step']:012d}.pt"
    report = {"schema": "IndependentRecoveryVelocityFaultAnalysisV1", "read_only_cpu_analysis": True,
        "run": str(run), "identity_sha256": manifest["config"]["identity_sha256"],
        "evidence": [evidence(manifest_path), evidence(fault_path), evidence(model_path),
            evidence(updates_path), evidence(metrics_path)], "production_source_hashes": sources,
        "fault": core, "checkpoint_timeline": checkpoints,
        "completed_update_records": len(updates), "last_completed_update": updates[-1],
        "last_metrics_record": metrics[-1],
        "pace_model": {"schema": model["schema"], "maturity": model["model_maturity"],
            "formal_quality_passed": model["formal_quality_passed"],
            "wheels": [{key: channel[key] for key in ("actual_joint", "source_mode", "response", "fit_range", "validation_range")}
                       for channel in model["channels"][4:]]},
        "missing_evidence": {"requested_guard_event_exists": event_path.exists(),
            "guard_index_exists": (event_path.parent / "index.jsonl").exists(),
            "reset_event_files": [str(path) for path in run.rglob("*reset*events*")],
            "interval_before_feedback": False, "interval_delayed_target": False,
            "interval_previous_arx_torque_state": False},
        "confirmed": ["The direct stop condition was right-wheel body angular norm >200 rad/s; no linear-speed or joint-speed threshold was crossed.",
            "All saved fault tensors are finite. Right-wheel relative angular speed agrees with raw wheel joint speed; base angular velocity is much smaller.",
            "The current right wheel was not contacting the plane in the saved sensor row. No current penetration or knee-limit guard failed; Fudan has zero loop constraints.",
            "Raw actor actions have no unified clip, wheel target is 25*action with right sign reversal, and there is no physical wheel-speed command boundary in this path.",
            "Recovery joint-velocity input clips at +/-5 after scale .05, so magnitudes >=100 rad/s are indistinguishable by that channel.",
            "Current wheel target, feedback and torque are far beyond the PACE fit ranges; the model remains provisional.",
            "The first-failure file is post-trigger evidence only. Formal training disables per-guard before/after records."],
        "not_established": ["No saved immediately preceding feedback exists, so this record cannot measure wheel acceleration, classify a one-step numerical impulse, or prove a continuous smooth wheel-speed buildup.",
            "Current target below current feedback with positive response torque does not alone prove a control-sign bug: LK uses delayed target and a persistent torque ARX state; exact pre-step inputs/state are absent.",
            "Snapshots at different checkpoints span episode resets and policy updates; they are not one continuous env523 trajectory.",
            "No real motor response at these extrapolated targets/speeds/torques has been verified."]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(plain(report), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": evidence(output), "source_count": len(sources),
        "checkpoint_updates": [item["updates"] for item in checkpoints],
        "fault_guard": core["guard_recomputed"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
