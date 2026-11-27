from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
EPS = torch.finfo(torch.float32).eps


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def evidence(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def sealed(row, root):
    path = Path(row["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("轨迹封存记录越出指定trace目录")
    if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
        raise ValueError("轨迹封存大小/SHA256不一致：" + str(path))
    return path


def plain(value):
    if torch.is_tensor(value):
        return plain(value.tolist())
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_value": repr(value)}
    return value


def stats(value):
    x = value.detach().to(torch.float64).flatten()
    finite = x[torch.isfinite(x)]
    if not finite.numel():
        return {"count": x.numel(), "finite_count": 0}
    return {"count": x.numel(), "finite_count": finite.numel(), "minimum": float(finite.min()),
            "maximum": float(finite.max()), "mean": float(finite.mean()),
            "abs_p50": float(finite.abs().quantile(.5)), "abs_p95": float(finite.abs().quantile(.95)),
            "abs_p99": float(finite.abs().quantile(.99)), "abs_maximum": float(finite.abs().max())}


def check(actual, expected, scale=None, factor=16., floor=2e-6):
    if actual.shape != expected.shape:
        raise ValueError(f"核验形状不同：{actual.shape}/{expected.shape}")
    difference = (actual.double() - expected.double()).abs()
    magnitude = expected.abs() if scale is None else scale
    tolerance = floor + factor * EPS * magnitude.double()
    valid = torch.isfinite(difference) & (difference <= tolerance)
    return {"elements": difference.numel(), "passed": bool(valid.all()),
            "mismatched": int((~valid).sum()), "absolute_error": stats(difference),
            "maximum_allowed_tolerance": float(tolerance.max()) if tolerance.numel() else 0.,
            "tolerance_definition": {"absolute_floor": floor, "float32_epsilon_factor": factor,
                "scale": "sum of absolute arithmetic terms where provided; otherwise absolute expected value"}}


def load_parameters(run):
    metadata_path = run / "environment/service_metadata.json"
    metadata = read(metadata_path)
    candidates = sorted((run / "environment/physics").glob("physical_readback_[0-9]*.json"))
    if not candidates:
        raise FileNotFoundError("新run缺少真实physical_readback；不借用其他run的惯量")
    path = candidates[0]
    record = read(path)
    parameters = record["parameters"]
    actual_sha = hashlib.sha256(json.dumps(parameters, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if actual_sha != record["parameters_sha256"] or actual_sha != metadata["parameters_sha256"]:
        raise ValueError("真实参数内容摘要与服务身份不一致")
    return parameters, metadata, [evidence(metadata_path), evidence(path)]


def axes(layout, metadata):
    joints, active = layout["joint_names"], layout["actual_axis_names"]
    indices = [joints.index(name) for name in active]
    if indices != layout["actual_axis_indices"] or active != metadata["action_contract"]["axis_names"]:
        raise ValueError("trace实际轴名称/索引与真实控制合同不同")
    binding = metadata["action_contract"]["pace_binding"]
    channels = {row["actual_joint"]: row for row in metadata["backend"]["pace_contract"]["channels"]}
    return indices, [channels[binding[name]] for name in active]


def verify_frozen_contract(layout, metadata, model):
    _, channels = axes(layout, metadata)
    by_name = {row["actual_joint"]: row for row in model["channels"]}
    if any(row != by_name[row["actual_joint"]] for row in channels):
        raise ValueError("服务记录的PACE通道内容与已冻结模型不同")
    dt = layout["physics_dt_s"]
    if dt != metadata["backend"]["pace_contract"]["physics_dt_s"] or dt != .005:
        raise ValueError("PACE与真实物理步长不一致")
    response = [row["response"] for row in channels]
    recorded = layout["pace_coefficients"]
    expected = {key: torch.tensor([row[field] for row in response[4:]], dtype=torch.float32)
                for key, field in (("wheel_a", "runtime_a"), ("wheel_b", "runtime_b_nm_s_per_rad"),
                                   ("wheel_c", "runtime_c_nm"))}
    counts = [row["delay_s"] / dt for row in response]
    expected["delay_steps"] = torch.tensor([math.floor(value) for value in counts], dtype=torch.int64)
    expected["alpha"] = torch.tensor([value - math.floor(value) for value in counts], dtype=torch.float32)
    expected["delay_s"] = torch.tensor([row["delay_s"] for row in response], dtype=torch.float64)
    for key, value in expected.items():
        if not torch.equal(torch.tensor(recorded[key], dtype=value.dtype), value):
            raise ValueError("观察器PACE系数与冻结模型不同：" + key)
    if layout["pace_history_shape"] != [max(math.floor(value) for value in counts) + 2,
                                       layout["environments"], 6]:
        raise ValueError("PACE真实历史缓冲尺寸不同")
    return {"passed": True, "float32_runtime_coefficients_exact": True,
            "delay_counts_from_model_and_actual_dt": True,
            "model_maturity": model["model_maturity"], "formal_quality_passed": model["formal_quality_passed"]}


def quantize(target):
    result = torch.empty_like(target)
    position = target[..., :4].float().clamp(-12.5, 12.5)
    code = torch.trunc((position + 12.5) * 65535. / 25.)
    result[..., :4] = code * 25. / 65535. - 12.5
    speed_code = torch.trunc(((target[..., 4:].float() * 57.295780181884766) * 100.)
                             .double().clamp(-2147483648., 2147483647.))
    result[..., 4:] = (speed_code * (math.pi / 18000.)).float()
    return result


def normalize(block, environment_ids):
    values = block["values"]
    if block["schema"] == "RecoveryAccelerationFocusBlockV1":
        values = {name: value[:, None] for name, value in values.items()}
    elif block["schema"] != "RecoveryAccelerationTerminalWindowV1":
        raise ValueError("未知连续轨迹版本")
    clock = block["clock"]
    time_count = len(clock["physics_step"])
    if time_count != block["substeps"]:
        raise ValueError("时钟和声明子步数不同")
    if any(value.shape[:2] != (time_count, len(environment_ids)) for value in values.values()):
        raise ValueError("轨迹values必须为[时间,环境,...]")
    if any(len(value) != time_count for value in clock.values()):
        raise ValueError("轨迹各时钟长度不同")
    if time_count > 1 and not torch.equal(clock["physics_step"][1:] - clock["physics_step"][:-1],
                                         torch.ones(time_count - 1, dtype=torch.int64)):
        raise ValueError("轨迹物理子步存在缺口、重复或重排")
    return {"environment_ids": environment_ids, "values": values, "clock": clock}


def verify_equations(series, layout, parameters, metadata):
    values, clock = series["values"], series["clock"]
    ids = torch.tensor(series["environment_ids"], dtype=torch.long)
    active_ids, channels = axes(layout, metadata)
    active_ids = torch.tensor(active_ids, dtype=torch.long)
    q = values["pre_joint_position"].index_select(-1, active_ids)
    dq = values["pre_joint_velocity"].index_select(-1, active_ids)
    target = values["target"]
    count, environments = target.shape[:2]
    coefficients = layout["pace_coefficients"]
    a, b, c = [torch.tensor(coefficients[key], dtype=torch.float32) for key in ("wheel_a", "wheel_b", "wheel_c")]
    history = values["pace_target_history_before"].reshape(count * environments, -1, 6).clone()
    history_length = history.shape[1]
    pointer = clock["pace_pointer_after"][:, None].expand(-1, environments).reshape(-1)
    before_pointer = clock["pace_pointer_before"]
    pointer_check = bool(torch.equal((before_pointer + 1) % history_length, clock["pace_pointer_after"]))
    rows = torch.arange(len(history))
    history[rows, pointer] = values["quantized_target"].reshape(-1, 6)
    delays = torch.tensor(coefficients["delay_steps"], dtype=torch.long)
    alpha = torch.tensor(coefficients["alpha"], dtype=torch.float32)
    recent = (pointer[:, None] - delays[None]) % history_length
    older = (recent - 1) % history_length
    column = torch.arange(6)[None]
    recent_value = history[rows[:, None], recent, column]
    older_value = history[rows[:, None], older, column]
    delayed = ((1. - alpha) * recent_value + alpha * older_value).reshape(count, environments, 6)
    delayed_scale = ((1. - alpha).abs() * recent_value.abs() + alpha.abs() * older_value.abs()).reshape_as(delayed)
    old = values["arx_old_state_nm"]
    arx = a * old + b * (values["delayed_target"][..., 4:] - dq[..., 4:]) + c
    arx_scale = (a * old).abs() + (b * (values["delayed_target"][..., 4:] - dq[..., 4:])).abs() + c.abs()
    kp = torch.tensor([row["controller"]["kp_nm_per_rad"] for row in channels[:4]])
    kd = torch.tensor([row["controller"]["kd_nm_s_per_rad"] for row in channels[:4]])
    zero_dq = torch.tensor([row["controller"]["quantized_zero_velocity_rad_s"] for row in channels[:4]])
    ff = torch.tensor([row["controller"]["quantized_zero_feedforward_nm"] for row in channels[:4]])
    gain = torch.tensor([row["response"]["gain"] for row in channels[:4]])
    bias = torch.tensor([row["response"]["bias_nm"] for row in channels[:4]])
    position_term = kp * (values["delayed_target"][..., :4] - q[..., :4])
    velocity_term = kd * (zero_dq - dq[..., :4])
    dm = gain * (position_term + velocity_term + ff) + bias
    dm_scale = gain.abs() * (position_term.abs() + velocity_term.abs() + ff.abs()) + bias.abs()
    dry = torch.tensor(parameters["dry_friction_nm"])[ids]
    viscous = torch.tensor(parameters["viscous_friction_nm_s_per_rad"])[ids]
    friction = dry * torch.tanh(dq / .05) + viscous * dq
    raw = values["pace_response_effort_nm"] - values["friction_effort_nm"]
    limited = raw.clamp(-values["effort_limits_nm"], values["effort_limits_nm"])
    physical_caps = torch.tensor(parameters["effort_limits_nm"])[ids].index_select(-1, active_ids)
    action_contract = metadata["action_contract"]
    expected_target = values["action"].clone()
    expected_target[..., :4] = torch.tensor(action_contract["action_reference_rad"]) + action_contract["leg_action_scale_rad"] * expected_target[..., :4]
    expected_target[..., 4:] = action_contract["wheel_action_scale_rad_s"] * expected_target[..., 4:] * torch.tensor(action_contract["wheel_signs"])
    decoded = quantize(target)
    quantization_scale = decoded.abs().clone()
    # 位置解码包含减去12.5；误差尺度必须保留减法前两个操作数，接近零时不能只用最终角度。
    quantization_scale[..., :4] = (decoded[..., :4] + 12.5).abs() + 12.5
    results = {
        "pointer_advance": {"passed": pointer_check},
        "quantization": check(values["quantized_target"], decoded, quantization_scale, factor=2., floor=1e-7),
        "delay_interpolation": check(values["delayed_target"], delayed, delayed_scale, factor=8.),
        "wheel_arx_recurrence": check(values["arx_new_state_nm"], arx, arx_scale),
        "wheel_response_equals_new_arx": check(values["pace_response_effort_nm"][..., 4:], values["arx_new_state_nm"], factor=0., floor=0.),
        "dm_internal_mit_affine": check(values["pace_response_effort_nm"][..., :4], dm, dm_scale),
        "additional_friction": check(values["friction_effort_nm"], friction, dry.abs() + (viscous * dq).abs()),
        "response_minus_friction": check(values["raw_effort_nm"], raw),
        "capability_limit": check(values["limited_effort_nm"], limited, factor=0., floor=0.),
        "physx_submission": check(values["physx_actuation_effort_nm"], values["limited_effort_nm"], factor=0., floor=1e-5),
        "capability_vs_real_readback": check(values["effort_limits_nm"], physical_caps[None].expand_as(values["effort_limits_nm"]), factor=0., floor=1e-5),
        "action_target_definition": check(target, expected_target),
        "pace_step_advance": {"passed": bool(torch.equal(values["pace_steps_after"], values["pace_steps_before"] + 1))},
    }
    if count > 1:
        same = (values["reset_generation"][1:] == values["reset_generation"][:-1])
        results["same_reset_adjacent_arx_continuity"] = check(values["arx_old_state_nm"][1:][same], values["arx_new_state_nm"][:-1][same], factor=0., floor=0.)
        results["same_reset_adjacent_velocity_continuity"] = check(values["pre_joint_velocity"][1:][same], values["post_joint_velocity"][:-1][same], factor=0., floor=1e-5)
        results["same_reset_adjacent_history_continuity"] = check(values["pace_target_history_before"][1:][same], history.reshape(count, environments, history_length, 6)[:-1][same], factor=0., floor=0.)
    return {"checks": results, "all_equations_passed": all(row["passed"] for row in results.values()),
        "roundoff_basis": "CPU repeats frozen float32 operation order; tolerance bounds arithmetic roundoff with epsilon and absolute operand terms. This is software consistency, not physical model accuracy.",
        "active_order": layout["actual_axis_names"], "raw_joint_order": layout["joint_names"],
        "raw_to_active_indices": active_ids.tolist()}


def physical_rows(parameters, ids):
    output = []
    for env in ids:
        wheels = []
        for name in ("jwheel_left", "jwheel_right"):
            body = parameters["body_names"].index(name)
            joint = parameters["joint_names"].index(name)
            wheels.append({"wheel": name, "mass_kg": parameters["masses_kg"][env][body],
                "inertia_kg_m2_column_major": parameters["inertias_kg_m2_column_major"][env][body],
                "com_xyzw": parameters["com_xyzw"][env][body],
                "armature_kg_m2": parameters["armature_kg_m2"][env][joint],
                "actual_effort_limit_nm": parameters["effort_limits_nm"][env][joint]})
        output.append({"environment_id": env, "wheels": wheels})
    return {"source": "this run real PhysX readback; no guessed scalar inertia", "rows": output,
        "scalar_tau_over_I_used": False,
        "reason": "complete moving mechanism, contact and inertia frame require full dynamics; raw inertia matrix alone does not establish a joint scalar effective inertia"}


def row_record(series, layout, metadata, row, environment, wheel):
    values, clock = series["values"], series["clock"]
    name = ("jwheel_left", "jwheel_right")[wheel]
    joint = layout["joint_names"].index(name)
    body = layout["body_names"].index(name)
    selected_body = layout["selected_body_names"].index(name)
    base = layout["selected_body_names"].index("base_link")
    action = values["action"][row, environment, 4 + wheel]
    valid = bool(values["actor_distribution_valid"][row, environment])
    mean = values["actor_mean"][row, environment, 4 + wheel] if valid else None
    std = values["actor_std"][row, environment, 4 + wheel] if valid else None
    noise = action - mean if valid else None
    contract = metadata["action_contract"]
    target_scale = contract["wheel_action_scale_rad_s"] * contract["wheel_signs"][wheel]
    return {"physics_step": int(clock["physics_step"][row]), "control_step": int(clock["current_control_step"][row]),
        "substep": int(clock["substep"][row]), "environment_id": series["environment_ids"][environment],
        "wheel": name, "reset_generation": int(values["reset_generation"][row, environment]),
        "pace_step_before": int(values["pace_steps_before"][row, environment]),
        "pre_velocity_rad_s": float(values["pre_joint_velocity"][row, environment, joint]),
        "post_velocity_rad_s": float(values["post_joint_velocity"][row, environment, joint]),
        "delta_velocity_rad_s": float(values["post_joint_velocity"][row, environment, joint] - values["pre_joint_velocity"][row, environment, joint]),
        "target_rad_s": float(values["target"][row, environment, 4 + wheel]),
        "delayed_target_rad_s": float(values["delayed_target"][row, environment, 4 + wheel]),
        "arx_old_torque_nm": float(values["arx_old_state_nm"][row, environment, wheel]),
        "arx_new_torque_nm": float(values["arx_new_state_nm"][row, environment, wheel]),
        "limited_torque_nm": float(values["limited_effort_nm"][row, environment, 4 + wheel]),
        "pre_normal_force_n": float(values["pre_contact_force_z_n"][row, environment, body]),
        "post_normal_force_n": float(values["post_contact_force_z_n"][row, environment, body]),
        "post_wheel_body_angular_norm_rad_s": float(values["post_body_com_velocity_w"][row, environment, selected_body, 3:].norm()),
        "post_base_body_angular_norm_rad_s": float(values["post_body_com_velocity_w"][row, environment, base, 3:].norm()),
        "raw_action": float(action), "actor_distribution_available": valid,
        "actor_mean": None if mean is None else float(mean), "actor_std": None if std is None else float(std),
        "sample_minus_mean": None if noise is None else float(noise),
        "sample_standardized_residual": float(noise / std) if valid and std > 0 else None,
        "target_mean_component_rad_s": None if mean is None else float(target_scale * mean),
        "target_sampling_component_rad_s": None if noise is None else float(target_scale * noise)}


def dynamics_report(series, layout, metadata):
    values, clock = series["values"], series["clock"]
    dt = layout["physics_dt_s"]
    reports, windows = [], []
    _, channels = axes(layout, metadata)
    control_first = torch.ones(len(clock["physics_step"]), dtype=torch.bool)
    control_first[1:] = clock["current_control_step"][1:] != clock["current_control_step"][:-1]
    for environment, env_id in enumerate(series["environment_ids"]):
        for wheel, name in enumerate(("jwheel_left", "jwheel_right")):
            joint = layout["joint_names"].index(name)
            pre = values["pre_joint_velocity"][:, environment, joint]
            post = values["post_joint_velocity"][:, environment, joint]
            delta = post - pre
            peak = int(post.abs().argmax())
            start = max(0, peak - int(round(2. / dt)) + 1)
            generation = values["reset_generation"][:, environment]
            same_episode_start = peak
            while same_episode_start > start and generation[same_episode_start - 1] == generation[peak]:
                same_episode_start -= 1
            segment = slice(same_episode_start, peak + 1)
            signed_increase = post[segment].abs() - pre[segment].abs()
            absolute_increments = delta[segment].abs()
            impulse_index = int(absolute_increments.argmax()) + same_episode_start
            total_variation = float(absolute_increments.sum())
            torque = values["limited_effort_nm"][:, environment, 4 + wheel]
            work_proxy = torque[segment] * (pre[segment] + post[segment]) * .5 * dt
            valid = values["actor_distribution_valid"][:, environment] & control_first
            action = values["action"][:, environment, 4 + wheel]
            mean = values["actor_mean"][:, environment, 4 + wheel]
            std = values["actor_std"][:, environment, 4 + wheel]
            fit = channels[4 + wheel]["fit_range"]
            coverage = {}
            for key, signal in (("command_velocity_rad_s", values["target"][:, environment, 4 + wheel]),
                                ("feedback_velocity_rad_s", pre),
                                ("telemetry_nm", values["pace_response_effort_nm"][:, environment, 4 + wheel])):
                bounds = fit[key]
                out = (signal < bounds["minimum"]) | (signal > bounds["maximum"])
                coverage[key] = {"fit_range": bounds, "outside_fraction": float(out.float().mean()),
                    "signal": stats(signal), "interpretation": "telemetry_nm is an uncalibrated fit proxy, not independently measured shaft torque" if key == "telemetry_nm" else "measured identification coverage"}
            rows = [row_record(series, layout, metadata, index, environment, wheel) for index in range(start, peak + 1)]
            windows.append({"environment_id": env_id, "wheel": name, "peak_physics_step": int(clock["physics_step"][peak]),
                "available_pre_peak_duration_s": len(rows) * dt, "rows": rows})
            reports.append({"environment_id": env_id, "wheel": name,
                "peak": row_record(series, layout, metadata, peak, environment, wheel),
                "largest_same_episode_substep_change": row_record(series, layout, metadata, impulse_index, environment, wheel),
                "same_episode_pre_peak": {"substeps": peak - same_episode_start + 1,
                    "duration_s": (peak - same_episode_start + 1) * dt,
                    "start_velocity_rad_s": float(pre[same_episode_start]), "peak_velocity_rad_s": float(post[peak]),
                    "abs_speed_increasing_substeps": int((signed_increase > 0).sum()),
                    "maximum_abs_single_substep_delta_rad_s": float(absolute_increments.max()),
                    "sum_abs_substep_delta_rad_s": total_variation,
                    "largest_step_fraction_of_total_variation": float(absolute_increments.max()) / total_variation if total_variation else None,
                    "positive_actuator_work_proxy_fraction": float((work_proxy > 0).float().mean()),
                    "actuator_work_proxy_j": float(work_proxy.sum()),
                    "interpretation": "reported increments distinguish sustained rise from a dominant single interval; sampled net contact force and actuator work do not prove solver causality"},
                "all_recorded_substep_acceleration_rad_s2": stats(delta / dt),
                "actor_control_samples": {"count": int(valid.sum()), "sample": stats(action[valid]),
                    "mean": stats(mean[valid]), "std": stats(std[valid]), "sample_minus_mean": stats((action - mean)[valid]),
                    "z_residual": stats(((action - mean) / std.clamp_min(1e-30))[valid & (std > 0)]),
                    "scope": "first available substep of each control; no extra policy sampling and no counterfactual causal claim"},
                "pace_coverage": coverage})
    return reports, windows


def legacy_report(path, original_run):
    fault = torch.load(path, map_location="cpu", weights_only=False)
    if fault["schema"] != "CommonMechanismFirstGuardFailureV2":
        raise ValueError("旧故障必须为真实FirstGuardFailureV2")
    inputs = fault["interval_input"]
    raw = inputs["pace_response_effort_nm"] - inputs["friction_effort_nm"]
    caps = inputs["effort_limits_nm"]
    limited = raw.clamp(-caps, caps)
    parameters, metadata, sources = load_parameters(original_run)
    rows = []
    for index, environment in enumerate(fault["environment_ids"].tolist()):
        angular = fault["body_com_velocity_w"][index, :, 3:].norm(dim=-1)
        wheel_rows = []
        for name in ("jwheel_left", "jwheel_right"):
            joint = fault["joint_names"].index(name)
            active = fault["actual_axis_names"].index(name)
            body = fault["body_names"].index(name)
            wheel_rows.append({"wheel": name, "post_velocity_rad_s": float(fault["joint_velocity"][index, joint]),
                "post_body_angular_norm_rad_s": float(angular[body]),
                "target_rad_s": float(inputs["targets"][index, active]),
                "pace_response_nm": float(inputs["pace_response_effort_nm"][index, active]),
                "limited_effort_nm": float(inputs["limited_effort_nm"][index, active]),
                "post_contact_force_w_n": fault["contact_forces_w"][index, body].tolist()})
        rows.append({"environment_id": environment, "wheels": wheel_rows})
    return {"schema": "AccelerationLegacyEvidenceCompatibilityV1", "mode": "legacy_post_state_only",
        "evidence": [evidence(path), *sources], "fault_schema": fault["schema"],
        "physics_step": fault["physics_step"], "before_feedback_available": False,
        "rows": rows, "software_checks": {"response_minus_recorded_friction": check(inputs["raw_effort_nm"], raw),
            "capability_clamp": check(inputs["limited_effort_nm"], limited, factor=0., floor=0.),
            "physx_submission": check(inputs["physx_actuation_effort_nm"], inputs["limited_effort_nm"], factor=0., floor=1e-5)},
        "actual_physical_parameters": physical_rows(parameters, fault["environment_ids"].tolist()),
        "unavailable_checks": ["ARX recurrence needs old torque state and pre-step feedback",
            "delay interpolation needs target history and pointers", "quantization needs recorded quantized target",
            "friction equation needs pre-step feedback; post-step velocity cannot substitute",
            "acceleration and sampling contribution need continuous pre/post states and actor distribution"],
        "acceptance_run": False}


def compare_failure(run, original_run, series, layout):
    path = run / "environment/physics/first_excess_velocity_failure.pt"
    if not path.exists():
        return {"failure_tensor_present": False, "original_failure_is_continuous_replay": False}, []
    fault = torch.load(path, map_location="cpu", weights_only=False)
    if fault["schema"] != "CommonMechanismFirstGuardFailureV2":
        raise ValueError("真实故障张量版本不同")
    if any(list(fault[key]) != layout[layout_key] for key, layout_key in
           (("joint_names", "joint_names"), ("actual_axis_names", "actual_axis_names"), ("body_names", "body_names"))):
        raise ValueError("真实故障与窗口轴顺序不同")
    clock, values = series["clock"], series["values"]
    matches = (clock["physics_step"] == fault["physics_step"]).nonzero().flatten()
    if len(matches) != 1:
        raise ValueError("末端窗口未恰好包含故障物理步")
    row = int(matches[0])
    ids = [series["environment_ids"].index(value) for value in fault["environment_ids"].tolist()]
    ids = torch.tensor(ids, dtype=torch.long)
    selected = torch.tensor([fault["body_names"].index(name) for name in layout["selected_body_names"]])
    results = {}
    for trace_name, fault_name in (("post_joint_position", "joint_position"),
                                   ("post_joint_velocity", "joint_velocity")):
        results[trace_name] = check(values[trace_name][row, ids], fault[fault_name], factor=0., floor=0.)
    results["post_body_com_velocity_w"] = check(values["post_body_com_velocity_w"][row, ids],
                                               fault["body_com_velocity_w"].index_select(1, selected), factor=0., floor=0.)
    results["post_contact_force_z_n"] = check(values["post_contact_force_z_n"][row, ids],
                                              fault["contact_forces_w"][..., 2], factor=0., floor=0.)
    inputs = fault["interval_input"]
    for name in ("action", "pace_response_effort_nm", "friction_effort_nm", "raw_effort_nm",
                 "limited_effort_nm", "physx_actuation_effort_nm", "effort_limits_nm"):
        results[name] = check(values[name][row, ids], inputs[name], factor=0., floor=0.)
    results["target"] = check(values["target"][row, ids], inputs["targets"], factor=0., floor=0.)
    sources = [evidence(path)]
    previous = original_run / "environment/physics/first_excess_velocity_failure.pt"
    comparison = {"available": previous.exists(), "entire_trajectory_equality_proven": False}
    if previous.exists():
        original = torch.load(previous, map_location="cpu", weights_only=False)
        sources.append(evidence(previous))
        comparison.update({"same_physics_step": original["physics_step"] == fault["physics_step"],
            "same_environment_ids": torch.equal(original["environment_ids"], fault["environment_ids"]),
            "fault_file_bytes_sha_equal": digest(previous) == digest(path),
            "interpretation": "a matching saved endpoint does not prove equality of every earlier state"})
    return {"failure_tensor_present": True, "physics_step": fault["physics_step"],
            "environment_ids": fault["environment_ids"].tolist(), "checks": results,
            "all_saved_endpoint_fields_equal": all(item["passed"] for item in results.values()),
            "original_failure_comparison": comparison}, sources


def provenance_report(run, original_run, completion, focus_series, terminal_series):
    count = completion["recorded_physics_substeps"]
    calls = completion["original_call_counts"]
    focus_clock = focus_series["clock"]
    if (len(focus_clock["physics_step"]) != count or int(focus_clock["physics_step"][0]) != 1
            or int(focus_clock["physics_step"][-1]) != count):
        raise ValueError("完整focus与观察器声明的子步范围不同")
    if (terminal_series is None or int(terminal_series["clock"]["physics_step"][-1]) != count
            or len(terminal_series["clock"]["physics_step"]) != min(count, 400)):
        raise ValueError("terminal与完整focus终点或400子步窗口不同")
    reset_path = run / "acceleration_trace/reset_events.jsonl"
    resets = [json.loads(line) for line in reset_path.read_text(encoding="utf-8").splitlines()]
    reset_passed = all(row["strict_passed"] is True
        and all(after == before + 1 for before, after in zip(row["generation_before"], row["generation_after"]))
        and all(value == 0 for value in row["pace_steps_after"])
        and all(value == [0., 0.] for value in row["arx_state_after_nm"]) for row in resets)
    count_checks = {"compute_equals_substeps": calls["compute"] == count,
        "guard_equals_substeps": calls["guard"] == count,
        "act_equals_reached_controls": calls["act"] == int(focus_clock["current_control_step"][-1]),
        "reset_calls_equal_events": calls["reset"] == len(resets),
        "reset_records_strict_and_clear_arx": reset_passed,
        "pending_slot_is_clear": completion["pending_incomplete_slot"] is None}
    rng = completion["observer_rng_checks"]
    rng_passed = all(row["unchanged"] is True and row["before"] == row["after"] for row in rng.values())
    checkpoint_rows, sources = [], [evidence(reset_path)]
    for record_path in sorted(run.glob("checkpoint_*.json")):
        record = read(record_path)
        path = record_path.with_suffix(".pt")
        current_evidence = evidence(path)
        if current_evidence["bytes"] != record["bytes"] or current_evidence["sha256"] != record["sha256"]:
            raise ValueError("诊断检查点大小/SHA不同")
        original_record_path = original_run / record_path.name
        original_record = read(original_record_path)
        original_path = original_record_path.with_suffix(".pt")
        original_evidence = evidence(original_path)
        if original_evidence["bytes"] != original_record["bytes"] or original_evidence["sha256"] != original_record["sha256"]:
            raise ValueError("原始检查点大小/SHA不同")
        current = torch.load(path, map_location="cpu", weights_only=False)
        original = torch.load(original_path, map_location="cpu", weights_only=False)
        digests = []
        for payload, sidecar in ((current, record), (original, original_record)):
            if (payload["schema"] != "UniversityRecoveryCheckpointV1"
                    or payload["runner"]["completed_updates"] != sidecar["updates"]
                    or payload["identity_sha256"] != sidecar["identity_sha256"]):
                raise ValueError("检查点payload身份与封存记录不同")
            digestor = hashlib.sha256()
            for key, value in sorted(payload["runner"]["model_state_dict"].items()):
                if not torch.isfinite(value).all():
                    raise ValueError("检查点模型包含非有限值")
                digestor.update(key.encode("utf-8"))
                digestor.update(value.detach().contiguous().numpy().tobytes())
            actual = digestor.hexdigest()
            if actual != sidecar["model_sha256"]:
                raise ValueError("检查点模型真实tensor摘要与sidecar不同")
            digests.append(actual)
        checkpoint_rows.append({"updates": record["updates"], "diagnostic_model_sha256": digests[0],
            "original_model_sha256": digests[1], "model_tensors_byte_equal": digests[0] == digests[1],
            "entire_checkpoint_file_sha_equal": current_evidence["sha256"] == original_evidence["sha256"]})
        sources.extend([evidence(record_path), current_evidence, evidence(original_record_path), original_evidence])
    if not checkpoint_rows:
        raise ValueError("没有已封存的真实检查点供比较")
    return {"observer_call_counts": calls, "call_count_checks": count_checks,
        "all_count_checks_passed": all(count_checks.values()), "rng_first_hook_checks": rng,
        "all_recorded_rng_checks_passed": rng_passed,
        "rng_scope": "first observed execution of each hook and construction; no claim of a digest after every call",
        "focus_block_count": len(completion["focus_blocks"]), "focus_substeps": count,
        "reset_events": len(resets), "checkpoint_models": checkpoint_rows,
        "all_saved_checkpoint_models_match_original": all(row["model_tensors_byte_equal"] for row in checkpoint_rows),
        "full_continuous_original_trajectory_available": False}, sources


def trace_report(run, closed_focus_blocks=None):
    trace = run / "acceleration_trace"
    completion_path = trace / "observer_completion.json"
    if closed_focus_blocks is None:
        completion = read(completion_path)
        if completion["schema"] != "RecoveryAccelerationObserverCompletionV1":
            raise ValueError("观察器完工版本不同")
        sources = [evidence(completion_path)]
        for row in completion["files"]:
            sources.append(evidence(sealed(row, trace)))
    else:
        if closed_focus_blocks <= 0:
            raise ValueError("只读前缀块数量必须大于零")
        rows = [evidence(trace / "focus" / f"block_{index:06d}.pt") for index in range(closed_focus_blocks)]
        completion = {"focus_blocks": rows, "terminal_window": None,
                      "recorded_physics_substeps": None, "outcome": "closed_focus_prefix_only"}
        sources = [evidence(trace / "layout.json")]
    layout = read(trace / "layout.json")
    if layout["schema"] != "RecoveryAccelerationTraceLayoutV1" or layout["window_substeps"] != 400:
        raise ValueError("缓冲布局/窗口合同不同")
    parameters, metadata, parameter_sources = load_parameters(run)
    sources.extend(parameter_sources)
    model_path = ROOT / metadata["backend"]["pace_contract"]["model_path"]
    if digest(model_path) != metadata["backend"]["pace_contract"]["model_sha256"]:
        raise ValueError("PACE模型内容与本次真实服务声明不同")
    frozen_contract = verify_frozen_contract(layout, metadata, read(model_path))
    sources.append(evidence(model_path))
    focus = []
    for row in completion["focus_blocks"]:
        path = sealed(row, trace)
        block = torch.load(path, map_location="cpu", weights_only=False)
        sealed(row, trace)
        if block["environment_id"] != layout["focus_environment"]:
            raise ValueError("focus块环境身份不同")
        focus.append(block)
        sources.append(evidence(path))
    analyses, windows = [], []
    focus_series, terminal_series = None, None
    if focus:
        merged = {"schema": "RecoveryAccelerationFocusBlockV1", "substeps": sum(row["substeps"] for row in focus),
            "clock": {key: torch.cat([row["clock"][key] for row in focus]) for key in focus[0]["clock"]},
            "values": {key: torch.cat([row["values"][key] for row in focus]) for key in focus[0]["values"]}}
        series = normalize(merged, [layout["focus_environment"]])
        focus_series = series
        equations = verify_equations(series, layout, parameters, metadata)
        dynamics, selected = dynamics_report(series, layout, metadata)
        analyses.append({"scope": "focus_complete_recording" if closed_focus_blocks is None else "focus_closed_prefix",
                         "substeps": merged["substeps"], "equations": equations, "dynamics": dynamics})
        windows.extend(selected)
    if completion["terminal_window"] is not None:
        path = sealed(completion["terminal_window"], trace)
        block = torch.load(path, map_location="cpu", weights_only=False)
        sealed(completion["terminal_window"], trace)
        series = normalize(block, block["environment_ids"])
        terminal_series = series
        equations = verify_equations(series, layout, parameters, metadata)
        dynamics, selected = dynamics_report(series, layout, metadata)
        analyses.append({"scope": "terminal_window", "substeps": block["substeps"], "equations": equations, "dynamics": dynamics})
        windows.extend(selected)
        sources.append(evidence(path))
        selected_ids = block["environment_ids"]
    else:
        selected_ids = [layout["focus_environment"]] if focus else []
    if not analyses:
        raise ValueError("没有已封存的真实子步记录，不能进行连续轨迹分析")
    actual_manifest = read(run / "manifest.json")
    diagnostic = read(run / "diagnostic_manifest.json")
    original_run = Path(diagnostic["source_run"])
    original_metadata = read(original_run / "environment/service_metadata.json")
    sources.extend(evidence(path) for path in (run / "manifest.json", run / "diagnostic_manifest.json",
                                              original_run / "environment/service_metadata.json"))
    initial_comparison = {"source_run": str(original_run),
        "initial_model_sha256_equal": actual_manifest["initial_model_sha256"] == diagnostic["source_initial_model_sha256"],
        "physical_parameters_sha256_equal": metadata["parameters_sha256"] == original_metadata["parameters_sha256"],
        "identity_sha256_equal": actual_manifest["config"]["identity_sha256"] == diagnostic["identity_sha256"],
        "exact_trajectory_reproduction_proven": False,
        "reason": "initial identities alone do not prove full PhysX/PPO trajectory equality"}
    failure = {"not_read_in_prefix_mode": True}
    provenance = {"not_read_in_prefix_mode": True}
    if closed_focus_blocks is None:
        if focus_series is None:
            raise ValueError("完整记录缺少focus轨迹")
        failure, failure_sources = compare_failure(run, original_run, series, layout)
        sources.extend(failure_sources)
        provenance, provenance_sources = provenance_report(run, original_run, completion, focus_series, terminal_series)
        sources.extend(provenance_sources)
    return {"schema": "RecoveryAccelerationContinuousAnalysisV1",
        "mode": "sealed_continuous_trace" if closed_focus_blocks is None else "closed_focus_prefix",
        "run": str(run), "acceptance_run": False, "evidence": [evidence(__file__), *sources],
        "scope": "complete_observer_sealed_files" if closed_focus_blocks is None else "independent_snapshot_of_explicit_closed_prefix_files_only",
        "frozen_pace_contract": frozen_contract,
        "real_failure_tensor_comparison": failure,
        "run_provenance_and_checkpoint_comparison": provenance,
        "initial_comparison": initial_comparison, "observer_outcome": completion["outcome"],
        "source_recorded_substeps": completion["recorded_physics_substeps"],
        "analyzed_focus_substeps": 0 if not focus else merged["substeps"], "analyses": analyses,
        "actual_physical_parameters": physical_rows(parameters, selected_ids),
        "all_software_equations_passed": all(item["equations"]["all_equations_passed"] for item in analyses),
        "limitations": ["Normal contact force is sampled net world-Z force; zero does not exclude all friction or constraint impulses.",
            "tau/I is not used to diagnose a coupled moving mechanism.",
            "Action minus recorded policy mean separates Gaussian sampling algebraically, not through a counterfactual replay.",
            "A large one-step delta or model-range violation does not by itself prove a solver or Jacobian error.",
            "PACE remains provisional; algebraic replay success is not real-output torque validation."]}, windows


def markdown(report):
    lines = ["# 连续加速轨迹独立分析", "", f"模式：`{report['mode']}`。本报告仅用于诊断，不作策略或PACE正式验收。", ""]
    if report["mode"] == "legacy_post_state_only":
        lines.extend(["旧故障只保存物理步后的状态。可核对保存的力矩计算和PhysX提交；缺少计算前速度及PACE状态，不能判定加速持续时间或单步突变。", ""])
        for row in report["rows"]:
            for wheel in row["wheels"]:
                lines.append(f"- env{row['environment_id']} {wheel['wheel']}：轮速 {wheel['post_velocity_rad_s']:.6f} rad/s，刚体角速度 {wheel['post_body_angular_norm_rad_s']:.6f} rad/s，目标 {wheel['target_rad_s']:.6f} rad/s。")
    else:
        coverage = (f"观察器封存子步：{report['source_recorded_substeps']}" if report['source_recorded_substeps'] is not None
                    else f"只读关闭前缀：{report['analyzed_focus_substeps']}子步，完整运行尚未封存")
        lines.extend([f"{coverage}；软件方程核验全部通过：{report['all_software_equations_passed']}。", "",
            "输入力矩和控制目标按actual_axis_names排列；物理速度按joint_names排列，已显式重排。", ""])
        provenance = report["run_provenance_and_checkpoint_comparison"]
        if "observer_call_counts" in provenance:
            counts = provenance["observer_call_counts"]
            lines.extend([f"原方法调用：act {counts['act']}，compute/guard各{counts['compute']}，reset {counts['reset']}；事件/时钟核验：{provenance['all_count_checks_passed']}。",
                f"观察器首次执行的随机数摘要均保持：{provenance['all_recorded_rng_checks_passed']}。25至200更新的{len(provenance['checkpoint_models'])}份检查点模型与原训练完全相同：{provenance['all_saved_checkpoint_models_match_original']}。", ""])
        failure = report["real_failure_tensor_comparison"]
        if failure.get("failure_tensor_present"):
            lines.extend([f"末端窗口与真实故障的全部保存字段逐项相同：{failure['all_saved_endpoint_fields_equal']}；原故障文件SHA相同：{failure['original_failure_comparison'].get('fault_file_bytes_sha_equal')}。", ""])
        for analysis in report["analyses"]:
            lines.extend([f"## {analysis['scope']}", ""])
            for row in analysis["dynamics"]:
                peak, segment = row["peak"], row["same_episode_pre_peak"]
                lines.append(f"- env{row['environment_id']} {row['wheel']}：峰值 {peak['post_velocity_rad_s']:.6f} rad/s（physics {peak['physics_step']}）；同回合峰前覆盖 {segment['duration_s']:.3f}s，{segment['abs_speed_increasing_substeps']}/{segment['substeps']} 子步绝对速度增加，最大单步变化 {segment['maximum_abs_single_substep_delta_rad_s']:.6f} rad/s。")
                lines.append(f"  峰值子步：{peak['pre_velocity_rad_s']:.6f}→{peak['post_velocity_rad_s']:.6f} rad/s，延迟目标{peak['delayed_target_rad_s']:.6f} rad/s，ARX状态{peak['arx_old_torque_nm']:.6f}→{peak['arx_new_torque_nm']:.6f} Nm，最终施力{peak['limited_torque_nm']:.6f} Nm；接触Z力{peak['pre_normal_force_n']:.6f}→{peak['post_normal_force_n']:.6f} N。")
                if peak["actor_distribution_available"]:
                    residual = peak['sample_standardized_residual']
                    z_text = "不可计算" if residual is None else f"{residual:.3f}"
                    lines.append(f"  峰值对应目标 {peak['target_rad_s']:.6f} = 策略均值分量 {peak['target_mean_component_rad_s']:.6f} + 采样残差分量 {peak['target_sampling_component_rad_s']:.6f} rad/s；z={z_text}。")
                coverage = row["pace_coverage"]
                lines.append(f"  记录范围内目标/反馈超出PACE拟合范围的比例：{coverage['command_velocity_rad_s']['outside_fraction']:.2%}/{coverage['feedback_velocity_rad_s']['outside_fraction']:.2%}；该递推只确认软件计算一致，超覆盖响应仍属外推。")
        lines.extend(["", "完整峰前窗口保存在 peak_windows.json，可逐步核对重置代次、旧/新ARX状态、目标、实际转矩与接触。", "",
            "这些统计展示持续加速与单步变化的相对规模。判断碰撞或求解器原因仍需结合连续状态；不根据单一差值下结论。"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="仅CPU核验已封存5ms加速轨迹，或读取真实旧FirstGuardFailureV2")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trace-run", type=Path)
    mode.add_argument("--legacy-fault", type=Path)
    parser.add_argument("--original-run", type=Path, help="旧故障模式必须指定其真实run以读取本次物理参数")
    parser.add_argument("--closed-focus-blocks", type=int,
                        help="仅核验明确已关闭的前N块，不读取运行中ring/日志、不声明完整运行封存")
    parser.add_argument("--output", type=Path, required=True, help="不存在的新分析目录")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.legacy_fault is not None:
        if args.closed_focus_blocks is not None:
            parser.error("--closed-focus-blocks仅用于--trace-run")
        if args.original_run is None:
            parser.error("--legacy-fault要求--original-run")
        report, windows = legacy_report(args.legacy_fault.resolve(), args.original_run.resolve()), None
    else:
        report, windows = trace_report(args.trace_run.resolve(), args.closed_focus_blocks)
    args.output.mkdir(parents=True)
    path = args.output / "analysis.json"
    path.write_text(json.dumps(plain(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report_path = args.output / "REPORT.md"
    report_path.write_text(markdown(report), encoding="utf-8")
    outputs = [evidence(path), evidence(report_path)]
    if windows is not None:
        path = args.output / "peak_windows.json"
        path.write_text(json.dumps(plain(windows), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        outputs.append(evidence(path))
    print(json.dumps({"completed": True, "cpu_only": True, "mode": report["mode"], "outputs": outputs}, ensure_ascii=False))


if __name__ == "__main__":
    main()
