from __future__ import annotations

import numpy as np


CONTROL_DT_S = .02
RECOVERY, TRANSFER, WALK_STAND, WALK, DONE, FAILED = range(6)
WALK_SCHEDULE = ((4., (.35, 0., .20)), (6., (0., 0., .20)),
                 (10., (-.35, 0., .20)), (13., (0., .5, .20)),
                 (16., (0., -.5, .20)), (18., (0., 0., .22)), (20., (0., 0., .18)))
_SCALARS = ("height_m", "tilt_rad", "heading_rad", "nonwheel_weight_fraction")
_VECTORS = ("linear_velocity", "world_linear_velocity", "angular_velocity", "root_position_w", "command")
_PHASE_NAMES = ("RECOVERY", "TRANSFER", "WALK_STAND", "WALK", "DONE", "FAILED")


def _validate(trace, results, task):
    if task not in ("walking", "recovery", "switch"):
        raise ValueError("评测任务必须为walking、recovery或switch")
    if not isinstance(trace, dict) or not isinstance(results, list) or not results:
        raise ValueError("评测需要控制轨迹字典及非空逐环境结果列表")
    required = set(_SCALARS + _VECTORS + ("wheel_support", "phase", "active", "step"))
    if not required.issubset(trace):
        raise ValueError(f"控制轨迹缺少字段：{sorted(required - trace.keys())}")
    arrays = {name: np.asarray(trace[name]) for name in required}
    active = arrays["active"]
    if active.ndim != 2 or active.dtype != np.bool_ or not all(active.shape):
        raise ValueError("active必须为非空[控制帧,环境]布尔数组")
    frames, count = active.shape
    for name, array in arrays.items():
        expected = (frames, count, 3) if name in _VECTORS else (frames, count)
        if name == "wheel_support":
            expected = (frames, count, 2)
        if array.shape != expected:
            raise ValueError(f"控制轨迹{name}形状不符：{array.shape}，应为{expected}")
        if name in ("phase", "step"):
            if not np.issubdtype(array.dtype, np.integer):
                raise ValueError(f"控制轨迹{name}必须使用整数")
        elif name in ("active", "wheel_support"):
            if array.dtype != np.bool_:
                raise ValueError(f"控制轨迹{name}必须使用布尔值")
        elif not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array[active]).all():
            raise ValueError(f"控制轨迹{name}的有效行必须使用有限浮点数")
    if ((arrays["phase"] < RECOVERY) | (arrays["phase"] > FAILED)).any():
        raise ValueError("控制阶段编号无效")
    if (arrays["step"][active] < 1).any():
        raise ValueError("阶段控制步必须从1开始")
    if (arrays["nonwheel_weight_fraction"][active] < 0.).any():
        raise ValueError("非轮向上承重比例不能为负数")
    if len(results) != count:
        raise ValueError("逐环境结果数量与控制轨迹不符")
    ordered = [None] * count
    for row in results:
        if not isinstance(row, dict):
            raise ValueError("逐环境结果必须使用字典")
        for key in ("environment", "initial_pose", "reason", "success", "walk_steps",
                    "recovery_steps", "first_failure_control_step"):
            if key not in row:
                raise ValueError(f"逐环境结果缺少{key}")
        environment, pose = row["environment"], row["initial_pose"]
        if (type(environment) is not int or not 0 <= environment < count
                or ordered[environment] is not None or type(pose) is not int or not 0 <= pose < 8):
            raise ValueError("环境编号必须唯一完整，初始姿态编号必须在0至7之间")
        if type(row["success"]) is not bool or not isinstance(row["reason"], str):
            raise ValueError("控制器success或reason类型无效")
        for key in ("walk_steps", "recovery_steps"):
            if type(row[key]) is not int or row[key] < 0:
                raise ValueError(f"{key}必须为非负整数")
        failure = row["first_failure_control_step"]
        if failure is not None and (type(failure) is not int or not 1 <= failure <= frames):
            raise ValueError("首次失败控制步必须为会话内从1开始的整数或null")
        if row["success"] and (row["reason"] or failure is not None):
            raise ValueError("控制器成功结果不能同时包含失败原因或失败控制步")
        valid_rows = np.flatnonzero(active[:, environment])
        if len(valid_rows) and not np.array_equal(valid_rows, np.arange(valid_rows[-1] + 1)):
            raise ValueError("真实有效轨迹必须保持首次失败或完成之前的连续前缀")
        if failure is not None and (valid_rows >= failure).any():
            raise ValueError("首次失败之后仍存在有效控制记录")
        for phase in (RECOVERY, TRANSFER, WALK_STAND, WALK):
            selected = valid_rows[arrays["phase"][valid_rows, environment] == phase]
            if len(selected) and not np.array_equal(arrays["step"][selected, environment],
                                                   np.arange(1, len(selected) + 1)):
                raise ValueError("同一控制阶段的真实有效步必须从1连续递增")
        ordered[environment] = dict(row)
    return arrays, ordered


def _rate(passed):
    values = np.asarray(passed, dtype=np.bool_)
    count, successes = int(values.size), int(values.sum())
    if not count:
        return {"successes": 0, "total": 0, "rate": None, "wilson_95": [None, None]}
    fraction = successes / count
    z = 1.959963984540054
    denominator = 1. + z * z / count
    center = (fraction + z * z / (2. * count)) / denominator
    radius = z * np.sqrt(fraction * (1. - fraction) / count + z * z / (4. * count * count)) / denominator
    return {"successes": successes, "total": count, "rate": fraction,
            "wilson_95": [max(0., float(center - radius)), min(1., float(center + radius))]}


def _mean(values):
    return float(np.mean(values, dtype=np.float64)) if np.size(values) else None


def _rms(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(values * values))) if values.size else None


def _longest(conditions, steps):
    longest = current = 0
    first_step = None
    previous = None
    for condition, step in zip(conditions, steps, strict=True):
        current = current + 1 if condition and (previous is None or step == previous + 1) else int(condition)
        longest = max(current, longest)
        if current >= 50 and first_step is None:
            first_step = int(step)
        previous = step
    return longest, first_step


def _ready(trace, environment, rows):
    return ((np.abs(trace["height_m"][rows, environment] - .2) <= .02)
        & (trace["tilt_rad"][rows, environment] <= np.deg2rad(10.))
        & (np.linalg.norm(trace["world_linear_velocity"][rows, environment, :2], axis=-1) <= .1)
        & (np.linalg.norm(trace["angular_velocity"][rows, environment], axis=-1) <= .5)
        & trace["wheel_support"][rows, environment].all(axis=-1)
        & (trace["nonwheel_weight_fraction"][rows, environment] <= .05))


def _recovery(trace, environment):
    selected = trace["active"][:, environment] & (trace["phase"][:, environment] == RECOVERY)
    rows = np.flatnonzero(selected)
    steps = trace["step"][rows, environment]
    longest, first = _longest(_ready(trace, environment, rows) & (steps < 400), steps)
    return {"valid_control_steps": len(rows), "longest_ready_hold_steps": longest,
            "first_success_step": first, "first_success_time_s": None if first is None else first * CONTROL_DT_S,
            "physical_success": bool(longest >= 50)}


def _handoff(trace, environment, *, require_transfer):
    phase = trace["phase"][:, environment]
    active = trace["active"][:, environment]
    rows = np.flatnonzero(active & ((phase == TRANSFER) | (phase == WALK_STAND)))
    outside = ((trace["height_m"][rows, environment] < .12)
        | (trace["height_m"][rows, environment] > .32)
        | (trace["tilt_rad"][rows, environment] > np.deg2rad(20.)))
    longest_bad, _ = _longest(outside, np.arange(len(rows)))
    stand = np.flatnonzero(active & (phase == WALK_STAND))
    stand_steps = trace["step"][stand, environment]
    longest_ready, _ = _longest(_ready(trace, environment, stand) & (stand_steps <= 250), stand_steps)
    transfer_count = int(np.count_nonzero(active & (phase == TRANSFER)))
    passed = longest_bad < 10 and longest_ready >= 100 and (not require_transfer or transfer_count == 25)
    return {"passed": bool(passed), "transfer_valid_steps": transfer_count,
            "stand_valid_steps": len(stand), "longest_ready_hold_steps": longest_ready,
            "maximum_continuous_bad_steps": longest_bad}


def _segment(trace, environment, start, end, command, failure_step):
    steps = trace["step"][:, environment]
    selected = ((trace["phase"][:, environment] == WALK) & (steps > start) & (steps <= end))
    rows = np.flatnonzero(selected & trace["active"][:, environment])
    complete = np.array_equal(steps[rows], np.arange(start + 1, end + 1))
    steady_start = start + (end - start) // 2
    steady = rows[steps[rows] > steady_start]
    position = trace["root_position_w"][rows, environment]
    heading = np.unwrap(trace["heading_rad"][rows, environment].astype(np.float64))
    displacement = yaw = None
    if len(rows) >= 2:
        forward = np.array((np.cos(heading[0]), np.sin(heading[0])))
        displacement = float((position[-1, :2] - position[0, :2]) @ forward)
        yaw = float(heading[-1] - heading[0])
    velocity = trace["linear_velocity"][steady, environment]
    actual_command = trace["command"][steady, environment]
    height_error = _mean(np.abs(trace["height_m"][steady, environment] - command[2]))
    support = _mean(trace["wheel_support"][steady, environment].all(axis=-1))
    nonwheel = _mean(trace["nonwheel_weight_fraction"][steady, environment])
    stopped = command[0] == 0. and command[1] == 0.
    stopped_speed = _rms(np.linalg.norm(trace["world_linear_velocity"][steady, environment, :2], axis=-1)) if stopped else None
    failure_inside = bool(failure_step is not None and selected[failure_step - 1])
    checks = {"height_passed": height_error is not None and height_error <= .02,
        "wheel_support_passed": support is not None and support >= .95,
        "nonwheel_support_passed": nonwheel is not None and nonwheel <= .05,
        "stopped_speed_passed": not stopped or (stopped_speed is not None and stopped_speed <= .1),
        "direction_passed": bool(command[0] == 0. or (displacement is not None and np.sign(command[0]) * displacement > .3)),
        "turning_passed": bool(command[1] == 0. or (yaw is not None and np.sign(command[1]) * yaw > .2))}
    tilt = trace["tilt_rad"][steady, environment]
    return {"start_step": start, "end_step": end, "start_s": start * CONTROL_DT_S,
        "end_s": end * CONTROL_DT_S, "command": list(command),
        "expected_control_steps": end - start, "valid_control_steps": len(rows),
        "expected_steady_steps": end - steady_start, "valid_steady_steps": len(steady),
        "coverage_fraction": len(rows) / (end - start), "complete": bool(complete),
        "first_failure_in_segment": failure_inside,
        "steady_height_error_mae_m": height_error,
        "vx_rmse_m_s": _rms(velocity[:, 0] - actual_command[:, 0]),
        "yaw_rate_rmse_rad_s": _rms(trace["angular_velocity"][steady, environment, 2] - actual_command[:, 1]),
        "tilt_mean_rad": _mean(tilt), "tilt_p95_rad": float(np.percentile(tilt, 95.)) if tilt.size else None,
        "both_wheels_support_fraction": support, "nonwheel_weight_fraction_mean": nonwheel,
        "stopped_xy_speed_rms_m_s": stopped_speed,
        "forward_displacement_m": displacement, "yaw_change_rad": yaw,
        **checks, "passed": bool(complete and not failure_inside and all(checks.values()))}


def _walking(trace, environment, failure_step):
    segments = []
    start = 0
    for end_s, command in WALK_SCHEDULE:
        end = round(end_s / CONTROL_DT_S)
        segments.append(_segment(trace, environment, start, end, command, failure_step))
        start = end
    rows = np.flatnonzero(trace["active"][:, environment] & (trace["phase"][:, environment] == WALK))
    steps = trace["step"][rows, environment]
    bad = ((trace["height_m"][rows, environment] < .1)
           | (trace["tilt_rad"][rows, environment] > np.deg2rad(45.)))
    maximum_bad, _ = _longest(bad, steps)
    prefix = [segment for segment in segments if segment["end_step"] <= 500]
    prefix_rows = rows[steps <= 500]
    return {"valid_control_steps": len(rows), "expected_control_steps": 1000,
        "maximum_continuous_bad_steps": maximum_bad, "segments": segments,
        "passed": bool(maximum_bad < 10 and all(segment["passed"] for segment in segments)),
        "evaluation_schedule_prefix": {"label": "evaluation_schedule_prefix", "walk_control_steps": 500,
            "valid_control_steps": len(prefix_rows), "time_s": 10., "segments": prefix,
            "equivalent_to_training_episode": False,
            "training_episode_control_steps": 500, "training_initial_standing_steps": 100,
            "passed": bool(len(prefix_rows) == 500 and all(segment["passed"] for segment in prefix))},
        "extension": {"label": "continuous_20_second_walking_extension", "time_s": 20.,
            "walk_control_steps": 1000, "equivalent_to_training_episode": False,
            "complete": bool(len(rows) == 1000)}}


def summarize(trace, results, task):
    arrays, ordered = _validate(trace, results, task)
    cases = []
    for environment, result in enumerate(ordered):
        recovery = _recovery(arrays, environment)
        handoff = _handoff(arrays, environment, require_transfer=task == "switch")
        walking = _walking(arrays, environment, result["first_failure_control_step"])
        if task == "recovery":
            capability = recovery["physical_success"]
        else:
            capability = walking["passed"] and handoff["passed"]
            if task == "switch":
                capability = capability and recovery["physical_success"]
        passed = bool(capability and result["success"] and not result["reason"])
        phase_counts = {name: int(np.count_nonzero(arrays["active"][:, environment]
            & (arrays["phase"][:, environment] == phase))) for phase, name in enumerate(_PHASE_NAMES)}
        cases.append({**result, "controller_success": result["success"], "passed": passed,
            "valid_control_steps": int(arrays["active"][:, environment].sum()),
            "phase_valid_steps": phase_counts, "recovery": recovery, "handoff": handoff,
            "walking": walking, "recovery_time_s": result["recovery_steps"] * CONTROL_DT_S,
            "walking_time_s": result["walk_steps"] * CONTROL_DT_S})
    rates = _rate([case["passed"] for case in cases])
    by_pose = {str(pose): _rate([case["passed"] for case in cases if case["initial_pose"] == pose])
               for pose in range(8)}
    fixed_coverage = len(cases) == 128 and all(row["total"] == 16 for row in by_pose.values())
    accepted = bool(fixed_coverage and rates["successes"] == 128)
    reason_counts = {}
    for case in cases:
        if case["reason"]:
            reason_counts[case["reason"]] = reason_counts.get(case["reason"], 0) + 1
    recovered = [case["recovery"]["physical_success"] for case in cases]
    entered = [case["phase_valid_steps"]["WALK"] > 0 for case in cases]
    return {"schema": "UniversityEvaluationMetricsV1", "task": task,
        "completed": all(case["controller_success"] or bool(case["reason"]) for case in cases),
        "sample_count": len(cases), "recorded_control_frames": arrays["active"].shape[0],
        "expected_fixed_samples": 128, "fixed_sample_coverage": fixed_coverage,
        "accepted_fixed_samples": accepted, "accepted": accepted,
        "success": rates, "by_initial_pose": by_pose, "failure_reason_counts": reason_counts,
        "recovery_success": _rate(recovered), "entered_walking": _rate(entered),
        "walking_after_recovery": _rate([entered[i] for i in range(len(cases)) if recovered[i]]),
        "end_to_end_given_walking": _rate([cases[i]["passed"] for i in range(len(cases)) if entered[i]]),
        "cases": cases}
