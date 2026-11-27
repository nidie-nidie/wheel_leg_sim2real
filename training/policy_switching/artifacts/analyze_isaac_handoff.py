from pathlib import Path
import hashlib
import json

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "artifacts/isaac_all_8"
WALKER = ROOT.parent / "dreamwaq_supermimic_official/runs/pace_serial_walking_8192_seed42_1000it_5070ti_20261120"
REFERENCE = np.array([.33367157, -.37150037, .33367112, .37148619], dtype=np.float32)
JOINTS = ("jIO", "jOP", "jAG", "jGH", "jwheel_left", "jwheel_right")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rotate_inverse(q, v):
    xyz = -q[..., 1:]
    cross = 2 * np.cross(xyz, v)
    return v + q[..., :1] * cross + np.cross(xyz, cross)


def control_vector(v):
    return np.stack((-v[..., 1], v[..., 0], v[..., 2]), axis=-1)


def longest_run(flags):
    best = current = 0
    for value in flags:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def vector_summary(value):
    return {"mean": np.mean(value, axis=0).tolist(), "minimum": np.min(value, axis=0).tolist(),
            "maximum": np.max(value, axis=0).tolist()}


def inspect_inputs(data, initial):
    indices = [initial["joint_names"].index(name) for name in JOINTS]
    count = len(initial["previous_action"])
    r_history = w_history = None
    errors = {"walking_history_max_abs_error": 0., "recovery_history_max_abs_error": 0.,
              "previous_action_max_abs_error": float(np.max(np.abs(data["previous_action"] - data["action"])))}
    for step in range(len(data["phase"])):
        state = initial if step == 0 else {key: data[key][step - 1] for key in initial if key in data}
        qroot = np.asarray(state["root_link_pose_w"])[..., 3:7]
        gyro = control_vector(rotate_inverse(qroot, np.asarray(state["root_angular_velocity_w"]))).astype(np.float32)
        gravity = control_vector(rotate_inverse(qroot, np.broadcast_to([0., 0., -1.], (count, 3)))).astype(np.float32)
        q = np.asarray(state["joint_position"])[:, indices].astype(np.float32)
        dq = (np.asarray(state["joint_velocity"])[:, indices] * [1, 1, 1, 1, 1, -1]).astype(np.float32)
        previous = np.asarray(state["previous_action"], dtype=np.float32)
        core = (np.clip(gyro * .25, -5., 5.), np.clip(gravity, -1., 1.))
        leg = np.clip(q[:, :4] - REFERENCE, -1.5, 1.5)
        velocity = np.clip(dq * .05, -5., 5.)
        command = data["command"][step].astype(np.float32).copy()
        command[:, 0] /= 1.5
        command[:, 2] = (command[:, 2] - .2) / .04
        command = np.clip(command, -1., 1.)
        r = np.concatenate((*core, leg, velocity, previous), axis=-1)
        w = np.concatenate((*core, command, leg, velocity, previous), axis=-1)
        r_history = np.repeat(r[:, None], 5, axis=1) if r_history is None else np.concatenate((r_history[:, 1:], r[:, None]), axis=1)
        w_history = np.repeat(w[:, None], 5, axis=1) if w_history is None else np.concatenate((w_history[:, 1:], w[:, None]), axis=1)
        errors["walking_history_max_abs_error"] = max(errors["walking_history_max_abs_error"], float(np.max(np.abs(w_history.reshape(count, 125) - data["walking_input"][step]))))
        errors["recovery_history_max_abs_error"] = max(errors["recovery_history_max_abs_error"], float(np.max(np.abs(r_history.reshape(count, 110) - data["recovery_input"][step]))))
    assert errors["walking_history_max_abs_error"] < 1e-5, errors
    assert errors["recovery_history_max_abs_error"] < 1e-5, errors
    assert errors["previous_action_max_abs_error"] < 1e-6, errors
    return errors


def inspect_switch(data, parameters):
    count = data["phase"].shape[1]
    velocity = control_vector(rotate_inverse(data["root_link_pose_w"][..., 3:7], data["root_com_velocity_w"]))
    omega = control_vector(rotate_inverse(data["root_link_pose_w"][..., 3:7], data["root_angular_velocity_w"]))
    result = []
    for env in range(count):
        stand = np.flatnonzero(data["phase"][:, env] == 2)
        assert len(stand)
        command = data["command"][stand, env]
        np.testing.assert_allclose(command, np.tile([0., 0., .2], (len(stand), 1)), atol=1e-8, rtol=0)
        tail = stand[-100:]
        mask = data["ready"][stand, env]
        speed_ok = data["xy_speed"][stand, env] <= .1
        other_ok = ((np.abs(data["height"][stand, env] - .2) <= .02)
                    & (data["tilt"][stand, env] <= np.deg2rad(10.))
                    & (data["angular_speed"][stand, env] <= .5)
                    & data["wheel_support"][stand, env]
                    & (data["nonwheel_support_n"][stand, env] <= .05 * 9.81 * data["total_mass_kg"][stand, env]))
        result.append({"environment": env, "stand_frames": len(stand), "first_frame": int(stand[0] + 1),
                       "last_frame": int(stand[-1] + 1), "entered_walk": bool((data["phase"][:, env] == 3).any()),
                       "longest_ready_run": longest_run(mask), "speed_pass_fraction": float(speed_ok.mean()),
                       "other_five_conditions_fraction": float(other_ok.mean()),
                       "tail_samples": len(tail), "tail_height_m": vector_summary(data["height"][tail, env]),
                       "tail_tilt_deg": vector_summary(np.rad2deg(data["tilt"][tail, env])),
                       "tail_speed_m_s": vector_summary(data["xy_speed"][tail, env]),
                       "tail_control_velocity_m_s": vector_summary(velocity[tail, env]),
                       "tail_control_angular_velocity_rad_s": vector_summary(omega[tail, env]),
                       "tail_nonwheel_support_n": vector_summary(data["nonwheel_support_n"][tail, env]),
                       "tail_wheel_support_fraction": float(data["wheel_support"][tail, env].mean()),
                       "tail_raw_action": vector_summary(data["action"][tail, env]),
                       "first_50_control_velocity_m_s": np.mean(velocity[stand[:50], env], axis=0).tolist(),
                       "last_50_control_velocity_m_s": np.mean(velocity[stand[-50:], env], axis=0).tolist(),
                       "total_mass_kg": parameters["total_mass_kg"][env],
                       "base_com_offset_local_usd_m": parameters["inertial_parameters"]["base_com_sampled_offsets_m"][env]})
    return result


def inspect_source_video():
    data = np.load(WALKER / "video_20261121/trajectory.npz", allow_pickle=False)
    meta = read_json(WALKER / "video_20261121/metadata_actual.json")
    state = data["current_state"]
    velocity = control_vector(rotate_inverse(state[..., 3:7], state[..., 33:36]))
    commands = data["command"]
    episodes = data["episode_id"]
    zero = np.all(np.abs(commands[..., :2]) < 1e-8, axis=-1)
    results = []
    for env in range(state.shape[1]):
        stable_zero = np.zeros(len(state), dtype=bool)
        age = 0
        runs = []
        for step in range(len(state)):
            uninterrupted = step == 0 or episodes[step, env] == episodes[step - 1, env]
            if zero[step, env]:
                age = age + 1 if uninterrupted else 1
            else:
                age = 0
            stable_zero[step] = age > 25
            if age and (step == len(state) - 1 or not zero[step + 1, env] or episodes[step + 1, env] != episodes[step, env]):
                runs.append(age)
        selected = np.flatnonzero(stable_zero)
        speed = np.linalg.norm(state[selected, env, 33:35], axis=-1)
        results.append({"environment": env, "zero_command_run_lengths": runs, "zero_after_25_steps_samples": len(selected),
                        "zero_after_25_steps_speed_m_s": vector_summary(speed) if len(selected) else None,
                        "zero_after_25_steps_control_velocity_m_s": vector_summary(velocity[selected, env]) if len(selected) else None,
                        "zero_after_25_steps_speed_pass_fraction": float(np.mean(speed <= .1)) if len(selected) else None,
                        "zero_height_commands_m": np.unique(commands[zero[:, env], env, 2]).tolist(),
                        "q_reference_rad": meta["physics"]["randomization"]["environment_leg_reference"][env]})
    return results


def physical_differences(parameters):
    task = read_json(WALKER / "task.json")
    config = read_json(WALKER / "resolved_config.json")
    actual = parameters["inertial_parameters"]
    names = actual["body_names"]
    mass = np.array([task["physics"]["asset_readback"]["body_masses_env0"][name] for name in names])
    nominal = np.asarray(actual["nominal_masses_kg"])
    return {"source_heading_control": config.get("heading_control"), "source_policy_update": config["policy_update"],
            "source_walker_uses_world_model": config["train_world_model"],
            "source_normalization": task["normalization"],
            "source_leg_reference_rad": task["physics"]["control_mapping"]["leg_reference_rad"],
            "combined_reference_rad": REFERENCE.astype(float).tolist(),
            "source_reference_randomization": task["physics"]["randomization"]["profile"]["leg_reference_offset_range_rad"],
            "nominal_mass_identity_max_abs_kg": float(np.max(np.abs(mass - nominal))),
            "source_root_local_com_m": task["root_com_offset"],
            "combined_nominal_root_local_com_m": actual["nominal_local_com_pose_xyzw"][0][:3],
            "source_total_mass_kg": float(mass.sum()), "combined_total_mass_kg": parameters["total_mass_kg"],
            "source_mass_com_randomization": "无质量或COM随机化配置；标称实体质量固定",
            "combined_mass_com_randomization": parameters["inertial_randomization"],
            "combined_base_com_offsets_local_usd_m": actual["base_com_sampled_offsets_m"],
            "source_implicit_passive_damping_nm_s_rad": task["physics"]["actuators"]["passive_joints"]["damping"][0],
            "combined_all_native_damping_zero": parameters["native_damping_all_zero"],
            "source_solver": task["physics"]["solver"], "combined_solver": parameters["solver_readback"],
            "source_pace_model_sha256": task["physics"]["pace_response"]["model_sha256"],
            "combined_pace_model_sha256": parameters["pace_model_sha256"],
            "source_colliders": task["physics"]["baseline701_profile"],
            "combined_enabled_contact_bodies": parameters["contact_manifest"]["enabled_body_names"],
            "combined_software_kp": parameters["software_stiffness"], "combined_software_kd": parameters["software_damping"],
            "combined_friction": parameters["friction"]}


def main():
    data = np.load(CASE / "transitions.npz", allow_pickle=False)
    initial = read_json(CASE / "initial_state.json")
    parameters = read_json(CASE / "parameters.json")
    result = {"schema": "ReadOnlyHandoffDriftAnalysisV1", "simulation_started_by_analysis": False,
              "source_sha256": {"switch_transitions": sha256(CASE / "transitions.npz"),
                                "source_walking_video_transitions": sha256(WALKER / "video_20261121/trajectory.npz"),
                                "switch_parameters": sha256(CASE / "parameters.json")},
              "input_contract_reconstruction": inspect_inputs(data, initial),
              "combined_zero_command": inspect_switch(data, parameters),
              "original_walker_zero_command": inspect_source_video(),
              "physical_configuration": physical_differences(parameters)}
    result["association"] = {"environment_count": len(result["combined_zero_command"]),
        "pearson_forward_com_offset_vs_tail_forward_speed": float(np.corrcoef(
            [-row["base_com_offset_local_usd_m"][1] for row in result["combined_zero_command"]],
            [row["tail_control_velocity_m_s"]["mean"][0] for row in result["combined_zero_command"]])[0, 1]),
        "causality_established": False,
        "reason": "八个环境同时具有质量、质心、增益、摩擦和起身来源姿态差异，尚无单变量对照"}
    output = ROOT / "artifacts/isaac_handoff_drift_analysis.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "inputs": result["input_contract_reconstruction"],
                      "combined": [{"env": x["environment"], "walk": x["entered_walk"], "speed": x["tail_speed_m_s"]["mean"],
                                    "velocity": x["tail_control_velocity_m_s"]["mean"], "com_offset": x["base_com_offset_local_usd_m"]}
                                   for x in result["combined_zero_command"]],
                      "source": [{"env": x["environment"], "speed": x["zero_after_25_steps_speed_m_s"]["mean"],
                                  "velocity": x["zero_after_25_steps_control_velocity_m_s"]["mean"],
                                  "pass_fraction": x["zero_after_25_steps_speed_pass_fraction"]}
                                 for x in result["original_walker_zero_command"]]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
