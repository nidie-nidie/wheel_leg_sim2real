import hashlib
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch


ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(root, expected_update):
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    assert sha(report["checkpoint"]) == report["checkpoint_sha256"]
    checkpoint = torch.load(report["checkpoint"], map_location="cpu", weights_only=False)
    assert checkpoint["counters"]["completed_updates"] == expected_update
    assert checkpoint["pending_rollout_steps"] == 0 and not checkpoint["world_model"]
    assert len(checkpoint["modules"]["policy"]) == 20
    assert all(torch.isfinite(value).all() for value in checkpoint["modules"]["policy"].values())
    metadata = json.loads((root / "actual_metadata.json").read_text(encoding="utf-8"))
    source = json.loads(Path(report["physical_readback_source"]).read_text(encoding="utf-8"))["parameters"]
    initial_physics = json.loads(Path(report["initial_parameter_audit"]["readback_path"]).read_text(encoding="utf-8"))
    final_physics = json.loads(Path(report["final_parameter_audit"]["readback_path"]).read_text(encoding="utf-8"))
    for physics in (initial_physics, final_physics):
        calculated = hashlib.sha256(json.dumps(physics["parameters"], sort_keys=True,
            ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
        assert calculated == physics["parameters_sha256"]
    assert initial_physics["parameters_sha256"] == final_physics["parameters_sha256"]
    actual = final_physics["parameters"]
    np.testing.assert_allclose(actual["inertias_kg_m2"], source["inertias_kg_m2"][:1], atol=1e-9, rtol=1e-5)
    np.testing.assert_allclose(np.array(actual["local_com_xyzw"])[..., :3],
        np.array(source["local_com_xyzw"][:1])[..., :3], atol=1e-7, rtol=0.)
    for key in ("masses_kg", "native_stiffness", "native_damping", "armature", "native_effort_limits",
                "software_stiffness", "software_damping", "software_effort_limits", "material_properties", "limits", "reference"):
        np.testing.assert_allclose(np.asarray(actual[key], float), np.asarray(source[key][:1], float), atol=1e-6, rtol=0.)
    assert actual["joint_names"] == source["joint_names"] and actual["body_names"] == source["body_names"]
    with np.load(root / "trajectory.npz", allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    assert report["completed_updates"] == expected_update
    assert report["complete"] and report["completed_requested_schedule"]
    assert len(data["time_s"]) == 1201
    assert all(np.isfinite(value).all() for value in data.values())
    assert np.all(np.diff(data["native_physics_step"]) == 4)
    assert not data["terminated"].any() and not data["truncated"].any()
    diagnostics = [json.loads(line) for line in (root / "diagnostics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(diagnostics) == 1200
    assert [row["metrics"]["control_steps"] for row in diagnostics] == list(range(1, 1201))
    assert [row["metrics"]["physics_steps"] for row in diagnostics] == list(range(4, 4801, 4))
    assert all(row["metrics"]["physical_failure_terminations"] == 0
               and row["metrics"]["posture_terminations"] == 0 for row in diagnostics)

    # 所有统计读取每个真实控制周期结束时的快照；接触力代表末个5ms测量窗。
    command = data["command"][1:, 0]
    height = data["height_m"][1:, 0]
    velocity = data["linear_velocity_control_m_s"][1:, 0]
    angular = data["angular_velocity_control_rad_s"][1:, 0]
    tilt = data["tilt_deg"][1:, 0]
    force = np.maximum(data["contact_force_w"][1:, 0, :, 2], 0.)
    bodies = source["body_names"]
    wheels = [bodies.index("jwheel_left"), bodies.index("jwheel_right")]
    other = [index for index in range(len(bodies)) if index not in wheels]
    weight = float(np.asarray(source["masses_kg"])[0].sum() * 9.81)
    nonwheel = force[:, other].sum(axis=1) / weight
    base_support = force[:, bodies.index("base_link")] / weight
    both_wheels = np.all(force[:, wheels] >= 1., axis=1)
    any_wheel = np.any(force[:, wheels] >= 1., axis=1)
    history = data["actor_input_history"]
    history_error = float(np.abs(history[2:, :, :100] - history[1:-1, :, 25:]).max())
    assert history_error == 0.
    assert sha(root / "trajectory.npz") == report["trajectory_sha256"]
    assert sha(root / "video.mp4") == report["video_sha256"]
    assert sha(report["actor_path"]) == report["actor_sha256"]

    def metrics(start, end):
        selected = slice(start, end)
        tail = slice(max(start, end - 50), end)
        return {"control_steps": end - start,
            "command_mean_vx_yaw_height": command[selected].mean(axis=0).tolist(),
            "actual_mean_vx_yaw_height": [float(velocity[selected, 0].mean()),
                float(angular[selected, 2].mean()), float(height[selected].mean())],
            "tail_1s_mean_vx_yaw_height": [float(velocity[tail, 0].mean()),
                float(angular[tail, 2].mean()), float(height[tail].mean())],
            "vx_rmse_m_s": float(np.sqrt(np.mean((velocity[selected, 0] - command[selected, 0]) ** 2))),
            "yaw_rate_rmse_rad_s": float(np.sqrt(np.mean((angular[selected, 2] - command[selected, 1]) ** 2))),
            "height_rmse_cm": float(100. * np.sqrt(np.mean((height[selected] - command[selected, 2]) ** 2))),
            "height_min_mean_max_cm": (100. * np.array([height[selected].min(),
                height[selected].mean(), height[selected].max()])).tolist(),
            "tilt_mean_max_deg": [float(tilt[selected].mean()), float(tilt[selected].max())],
            "both_wheels_at_least_1N_fraction": float(both_wheels[selected].mean()),
            "any_wheel_at_least_1N_fraction": float(any_wheel[selected].mean()),
            "nonwheel_vertical_support_weight_fraction_mean_p95_max": [float(nonwheel[selected].mean()),
                float(np.quantile(nonwheel[selected], .95)), float(nonwheel[selected].max())],
            "base_vertical_support_weight_fraction_mean": float(base_support[selected].mean())}

    intervals = (("stand", 0, 200), ("forward", 200, 400), ("stop", 400, 500),
        ("backward", 500, 700), ("positive_yaw", 700, 850), ("negative_yaw", 850, 1000),
        ("height_22cm", 1000, 1100), ("height_18cm", 1100, 1200))
    segments = {name: metrics(start, end) for name, start, end in intervals}
    torch.set_num_threads(2)
    actor = torch.jit.load(report["actor_path"], map_location="cpu").eval()
    with torch.inference_mode():
        prediction = actor(torch.from_numpy(history[1:, 0].copy())).numpy()
    actor_error = float(np.abs(prediction - data["action"][1:, 0]).max())
    caps = np.asarray(source["native_effort_limits"])[0]
    torque_over = float(np.maximum(np.abs(data["applied_torque_nm"][1:, 0]) - caps, 0.).max())
    joints = source["joint_names"]
    bound_over = {}
    for name, lower, upper in (("jOP", -92.5, 3.), ("jGH", -3., 92.5)):
        q = np.degrees(data["joint_position_rad"][1:, 0, joints.index(name)])
        bound_over[name] = {"minimum_deg": float(q.min()), "maximum_deg": float(q.max()),
            "maximum_excess_deg": float(np.maximum(np.maximum(lower - q, q - upper), 0.).max())}
    decoder = imageio_ffmpeg.read_frames(str(root / "video.mp4"))
    video = next(decoder)
    decoder.close()
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(root / "video.mp4"))
    assert video["codec"] == "h264" and video["fps"] == 25. and video["size"] == (1280, 480)
    assert frames == report["video_frame_count"] == len(data["video_frame_time_s"]) == 601
    assert abs(seconds - report["video_encoded_duration_s"]) < 1e-6
    result = {"schema": "CommonWalkingIndependentNumericAuditV2", "final_acceptance": False,
        "script_sha256": sha(__file__), "report_sha256": sha(root / "report.json"),
        "trajectory_sha256": sha(root / "trajectory.npz"), "checkpoint_sha256": report["checkpoint_sha256"],
        "diagnostics_sha256": sha(root / "diagnostics.jsonl"),
        "source_env_id": 0, "source_weight_n": weight, "control_steps": 1200, "physics_steps": 4800,
        "actual_physics_identity_sha256": final_physics["parameters_sha256"],
        "actual_physical_parameters_unchanged_during_recording": True,
        "actual_physical_parameters_match_training_source_row_with_source_validator_tolerance": True,
        "duration_s": float(data["time_s"][-1]), "all_recorded_values_finite": True,
        "native_step_increment": 4, "maximum_time_error_s": float(np.abs(data["time_s"] - np.arange(1201) * .02).max()),
        "terminated": False, "truncated": False, "termination_reasons": report["termination_reasons"],
        "history_shift_max_error": history_error, "actor_cpu_replay_max_action_error": actor_error,
        "maximum_motor_capability_excess_nm": torque_over, "joint_limits": bound_over,
        "maximum_loop_error_control_snapshot_mm": float(data["loop_error_m"].max() * 1000.),
        "minimum_collider_height_control_snapshot_mm": float(data["collision_minimum_height_m"].min() * 1000.),
        "maximum_loop_error_all_physics_substeps_mm": max(row["metrics"]["maximum_loop_error_m"] for row in diagnostics) * 1000.,
        "minimum_collider_height_all_physics_substeps_mm": min(row["metrics"]["minimum_collision_height_m"] for row in diagnostics) * 1000.,
        "physical_failure_terminations": 0, "posture_terminations": 0,
        "contact_statistics_semantics": "20ms control snapshots; contact forces from final 5ms physics window; positive world-z; floor-only contacts; no inference about all intervening contact windows",
        "overall": metrics(0, 1200), "segments": segments,
        "video": {"codec": video["codec"], "width": 1280, "height": 480, "fps": video["fps"],
            "decoded_frame_count": frames, "encoded_duration_s": seconds},
        "limitations": ["one fixed environment and initial pose", "deterministic mean policy",
            "diagnostic disables training 500-control-step timeout", "no visual assessment or aggregate training acceptance"]}
    return result, data, initial_physics["parameters"]


def main():
    baseline_root = ROOT.parent / "common_walking_update400_video_20261122_c"
    current, new_data, new_physics = audit(ROOT, 1000)
    baseline, old_data, old_physics = audit(baseline_root, 400)
    assert np.array_equal(new_data["command"], old_data["command"])
    initial_errors = {}
    for key in ("root_link_state_w", "root_com_state_w", "joint_position_rad",
                "joint_velocity_rad_s", "body_link_pose_w", "body_com_velocity_w"):
        delta = float(np.abs(new_data[key][0] - old_data[key][0]).max())
        initial_errors[key] = delta
        np.testing.assert_allclose(new_data[key][0], old_data[key][0], atol=1e-6, rtol=0.)
    for key in ("masses_kg", "native_stiffness", "native_damping", "armature",
                "native_effort_limits", "software_stiffness", "software_damping",
                "software_effort_limits", "material_properties", "limits", "reference"):
        np.testing.assert_allclose(np.asarray(new_physics[key], float),
            np.asarray(old_physics[key], float), atol=1e-6, rtol=0.)
    np.testing.assert_allclose(new_physics["inertias_kg_m2"], old_physics["inertias_kg_m2"],
        atol=1e-9, rtol=1e-5)
    np.testing.assert_allclose(np.array(new_physics["local_com_xyzw"])[..., :3],
        np.array(old_physics["local_com_xyzw"])[..., :3], atol=1e-7, rtol=0.)
    assert new_physics["joint_names"] == old_physics["joint_names"]
    assert new_physics["body_names"] == old_physics["body_names"]
    assert new_physics["solver"] == old_physics["solver"]
    new_geometry = json.loads((ROOT / "cooked_geometry.json").read_text(encoding="utf-8"))
    old_geometry = json.loads((baseline_root / "cooked_geometry.json").read_text(encoding="utf-8"))
    assert new_geometry["canonical_geometry_identity_sha256"] == old_geometry["canonical_geometry_identity_sha256"]
    assert new_geometry["maximum_vertex_error_m"] <= 1e-10 and old_geometry["maximum_vertex_error_m"] <= 1e-10

    def summary(value):
        return {key: value[key] for key in ("actual_mean_vx_yaw_height", "tail_1s_mean_vx_yaw_height",
            "vx_rmse_m_s", "yaw_rate_rmse_rad_s", "height_rmse_cm", "height_min_mean_max_cm",
            "tilt_mean_max_deg", "both_wheels_at_least_1N_fraction",
            "nonwheel_vertical_support_weight_fraction_mean_p95_max",
            "base_vertical_support_weight_fraction_mean")}

    def comparison(old, new):
        return {"update400": summary(old), "update1000": summary(new),
            "change_1000_minus_400": {
                "vx_rmse_m_s": new["vx_rmse_m_s"] - old["vx_rmse_m_s"],
                "yaw_rate_rmse_rad_s": new["yaw_rate_rmse_rad_s"] - old["yaw_rate_rmse_rad_s"],
                "height_rmse_cm": new["height_rmse_cm"] - old["height_rmse_cm"],
                "mean_com_height_cm": new["height_min_mean_max_cm"][1] - old["height_min_mean_max_cm"][1],
                "mean_nonwheel_vertical_support_weight_fraction":
                    new["nonwheel_vertical_support_weight_fraction_mean_p95_max"][0]
                    - old["nonwheel_vertical_support_weight_fraction_mean_p95_max"][0]}}

    current.update(completed_updates=1000, baseline_completed_updates=400,
        baseline_directory=str(baseline_root), baseline_report_sha256=sha(baseline_root / "report.json"),
        baseline_trajectory_sha256=sha(baseline_root / "trajectory.npz"),
        baseline_checkpoint_sha256=baseline["checkpoint_sha256"],
        identical_recorded_command_sequence=True,
        equivalent_actual_physical_parameters_between_recordings=True,
        equivalent_solver_and_actual_cooked_geometry_between_recordings=True,
        initial_state_maximum_absolute_errors=initial_errors,
        overall_comparison_with_400=comparison(baseline["overall"], current["overall"]),
        segment_comparison_with_400={name: comparison(baseline["segments"][name], value)
            for name, value in current["segments"].items()})
    destination = ROOT / "independent_numeric_audit.json"
    destination.write_text(json.dumps(current, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(destination), "overall_comparison": current["overall_comparison_with_400"],
        "initial_state_maximum_absolute_errors": initial_errors, "video": current["video"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
