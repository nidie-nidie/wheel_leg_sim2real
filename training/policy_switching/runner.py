from pathlib import Path
import argparse
import json
import time

import numpy as np

from .contracts import DT, write_json
from .controller import Controller, Phase, SCHEDULE
from .policies import PolicyPair, WALKING_PROFILES
from .observations import rotate_inverse


def arguments(parser=None, app_arguments=None):
    parser = parser or argparse.ArgumentParser(description="同一物理机器人先起身，再切换PACE行走策略")
    parser.add_argument("--poses", type=int, nargs="+", default=[0])
    parser.add_argument("--sources", type=int, nargs="+")
    parser.add_argument("--initialize-only", action="store_true")
    parser.add_argument("--max-steps", type=int, default=1700)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--switch-observations", choices=("truth", "imu-encoders"), default="truth",
                        help="切换判定使用物理真值或IMU与编码器估计")
    parser.add_argument("--walking-profile", choices=WALKING_PROFILES, default="common_nonwheel60",
                        help="组合行走策略，默认使用共同物理第1000次更新模型")
    parser.add_argument("--motor-transmission", choices=("none", "chassis_mapped_ideal", "chassis_mapped_legacy_pace"),
                        default="none", help="传动模式；mapped模式使用实际底盘电机和编码器换算")
    # AppLauncher预解析已有参数，必填输出目录在其参数注册完成后添加。
    if app_arguments is not None:
        app_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def snapshot_json(snapshot):
    return {"frame_id": snapshot.frame_id, "physics_step": json_value(snapshot.physics_step),
            "time_s": json_value(snapshot.time_s), "joint_names": snapshot.joint_names,
            "body_names": snapshot.body_names, **json_value(snapshot.arrays())}


def tracking_statistics(arrays, count, body_names):
    from .kinematics import virtual_leg_angle

    q = arrays["root_link_pose_w"][..., 3:7]
    body_velocity = rotate_inverse(q, arrays["root_com_velocity_w"])
    body_omega = rotate_inverse(q, arrays["root_angular_velocity_w"])
    forward_velocity = -body_velocity[..., 1]
    command = arrays["command"]
    phi = virtual_leg_angle(arrays, body_names)
    symmetry = np.arctan2(np.sin(phi[..., 0] - phi[..., 1]), np.cos(phi[..., 0] - phi[..., 1]))
    results = []
    for env in range(count):
        walking = arrays["phase"][:, env] == Phase.WALK
        moving = walking & (np.abs(command[:, env, 0]) > 1e-8)
        turning = walking & (np.abs(command[:, env, 1]) > 1e-8)
        stopped = walking & ~moving & ~turning
        def rmse(error, mask):
            return float(np.sqrt(np.mean(error[mask] ** 2))) if mask.any() else None
        results.append({"environment": env, "moving_samples": int(moving.sum()), "turning_samples": int(turning.sum()),
            "stopped_samples": int(stopped.sum()), "forward_velocity_rmse_m_s": rmse(forward_velocity[:, env] - command[:, env, 0], moving),
            "yaw_rate_rmse_rad_s": rmse(body_omega[:, env, 2] - command[:, env, 1], turning),
            "stopped_xy_speed_rmse_m_s": rmse(arrays["xy_speed"][:, env], stopped),
            "support_symmetry_saturation_scope": "all_recorded_control_cycles",
            "motor_saturation_weighting": "equal_control_cycles",
            "both_wheels_support_fraction": float(arrays["wheel_support"][:, env].mean()),
            "nonwheel_support_mean_n": float(arrays["nonwheel_support_n"][:, env].mean()),
            "virtual_leg_phi0_difference_rms_deg": float(np.rad2deg(np.sqrt(np.mean(symmetry[:, env] ** 2)))),
            "motor_saturation_fraction": arrays["motor_saturation_fraction"][:, env].mean(axis=0).tolist()})
    return results


def motor_saturation(diagnostics, count):
    if "motor_saturation" in diagnostics:
        return np.asarray(diagnostics["motor_saturation"], dtype=float).mean(axis=1)
    return np.asarray([np.mean([row["effort_saturated"] for row in diagnostics["substeps"][env]], axis=0)
                       for env in range(count)])


def walking_checks(arrays, count):
    results = []
    for env in range(count):
        rows = np.flatnonzero(arrays["phase"][:, env] == Phase.WALK)
        entry = {"environment": env, "control_steps": len(rows), "segments": [], "passed": False}
        if len(rows) < 1000:
            results.append(entry)
            continue
        start = 0
        for end_s, command in SCHEDULE:
            end = round(end_s / DT)
            indices = rows[start:end]
            position = arrays["root_com_position_w"][indices, env]
            q = arrays["root_link_pose_w"][indices, env, 3:7]
            # ControlFrameV1的前向是USD局部-y。
            heading = np.unwrap(np.arctan2(-(1 - 2 * (q[:, 1] ** 2 + q[:, 3] ** 2)),
                                           -2 * (q[:, 2] * q[:, 1] - q[:, 0] * q[:, 3])))
            forward = np.array([np.cos(heading[0]), np.sin(heading[0])])
            displacement = float((position[-1, :2] - position[0, :2]) @ forward)
            yaw = float(heading[-1] - heading[0])
            steady = indices[len(indices) // 2:]
            height_error = float(np.abs(position[len(position) // 2:, 2]
                - arrays["origin_w"][steady, env, 2] - command[2]).mean())
            masses = arrays["total_mass_kg"][steady, env]
            if not np.isfinite(masses).all() or np.any(masses <= 0):
                raise ValueError("行走验收需要逐样本正的有限实际总质量")
            support_fraction = float(arrays["wheel_support"][steady, env].mean())
            nonwheel_fraction = float((arrays["nonwheel_support_n"][steady, env] / (masses * 9.81)).mean())
            stopped = command[0] == 0 and command[1] == 0
            stopped_speed = float(np.sqrt(np.mean(arrays["xy_speed"][steady, env] ** 2))) if stopped else None
            direction_ok = command[0] == 0 or np.sign(command[0]) * displacement > .3
            turn_ok = command[1] == 0 or np.sign(command[1]) * yaw > .2
            checks = {"direction_passed": bool(direction_ok), "turning_passed": bool(turn_ok),
                "height_passed": height_error <= .02, "wheel_support_passed": support_fraction >= .95,
                "nonwheel_support_passed": nonwheel_fraction <= .05,
                "stopped_speed_passed": not stopped or stopped_speed <= .1}
            entry["segments"].append({"start_s": start * DT, "end_s": end_s, "command": command,
                "forward_displacement_m": displacement, "yaw_change_rad": yaw,
                "steady_height_error_m": height_error, "both_wheels_support_fraction": support_fraction,
                "nonwheel_weight_fraction_mean": nonwheel_fraction, "stopped_xy_speed_rms_m_s": stopped_speed,
                **checks, "passed": all(checks.values())})
            start = end
        entry["passed"] = all(segment["passed"] for segment in entry["segments"])
        results.append(entry)
    return results


def execute(backend, args, policies, controller=None):
    sensor_mode = getattr(args, "switch_observations", "truth") == "imu-encoders"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", {"schema_version": "RecoveryWalkingSwitchV1", "policies": policies.identity,
        "pose_ids": args.poses, "source_environment_ids": args.sources or args.poses,
        "schedule": SCHEDULE, "control_dt_s": DT, "initialize_only": args.initialize_only,
        "switch_observations": getattr(args, "switch_observations", "truth"),
        "motor_transmission": getattr(args, "motor_transmission", "none"),
        "execution_mode": getattr(controller, "execution_mode", "recovery_then_walking")})
    before = backend.initialize()
    write_json(output / "initial_state.json", snapshot_json(before))
    write_json(output / "parameters.json", json_value(backend.parameter_report))
    print("INITIALIZATION_PASSED", flush=True)
    if args.initialize_only:
        write_json(output / "verification.json", {"initialization_passed": True, "policy_execution_tested": False,
                                                  "accepted": False})
        return
    histories = None
    history_factory = getattr(backend, "make_observation_histories", None)
    if history_factory is not None:
        histories = history_factory()
    if sensor_mode:
        from .sensor_controller import SensorController

        if controller is not None and not isinstance(controller, SensorController):
            raise ValueError("IMU编码器模式不能使用其他测量来源的外部控制器")
        transform_factory = getattr(backend, "make_sensor_encoder_transform", None)
        encoder_transform = transform_factory() if transform_factory is not None else None
        controller = controller if controller is not None else SensorController(
            policies, len(args.poses), histories=histories, encoder_transform=encoder_transform)
        write_json(output / "estimator_identity.json", controller.estimator.identity)
    controller = controller if controller is not None else Controller(policies, len(args.poses), histories=histories)
    rows, phase_events = [], []
    writer = None
    if args.record:
        import imageio.v2 as imageio
        writer = imageio.get_writer(str(output / "video.mp4"), fps=25, macro_block_size=2)
        writer.append_data(backend.render())
    started = time.monotonic()
    try:
        with (output / "events.jsonl").open("w", encoding="utf-8") as events_stream, (output / "substeps.jsonl").open("w", encoding="utf-8") as diagnostics_stream:
            for step in range(args.max_steps):
                inputs = controller.observe(before)
                decision = controller.act(inputs)
                after, diagnostics = backend.step(decision.action)
                transition = controller.commit(before, decision, after, diagnostics)
                row = {**after.arrays(), "phase": decision.phase, "phase_after": transition["phase_after"],
                       "command": decision.command, "action": decision.action, "recovery_action": decision.recovery,
                       "walking_action": decision.walking, "transfer_weight": decision.weight,
                       "recovery_input": inputs.recovery, "walking_input": inputs.walking,
                       "time_s": np.broadcast_to(np.asarray(after.time_s), (len(args.poses),)).copy(),
                       "physics_step": np.broadcast_to(np.asarray(after.physics_step), (len(args.poses),)).copy(),
                       "motor_saturation_fraction": motor_saturation(diagnostics, len(args.poses)),
                       **transition["measurements"]}
                if getattr(args, "switch_observations", "truth") == "imu-encoders":
                    row.update({"estimated_" + name: value for name, value in transition["control_measurements"].items()})
                rows.append(row)
                # 完整子步记录包含实际力矩、PACE目标队列和故障锁存。
                diagnostics_stream.write(json.dumps({"frame_id": after.frame_id, **json_value(diagnostics)}, ensure_ascii=False, allow_nan=False) + "\n")
                for event in transition["events"]:
                    phase_events.append(event)
                    events_stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                    events_stream.flush()
                    print(json.dumps(event, ensure_ascii=False), flush=True)
                if transition["events"]:
                    write_json(output / f"parameter_readback_frame_{after.frame_id}.json", json_value(backend.audit_parameters()))
                if writer is not None and step % 2 == 1:
                    writer.append_data(backend.render())
                before = after
                if hasattr(backend, "sync_viewer") and not backend.sync_viewer():
                    print("VIEWER_CLOSED", flush=True)
                    break
                if getattr(args, "viewer", False):
                    remaining = (step + 1) * DT - (time.monotonic() - started)
                    if remaining > 0:
                        time.sleep(remaining)
                if step % 100 == 0:
                    print(f"CONTROL_STEP {step + 1}, PHASE {controller.phase.tolist()}, WALL {time.monotonic() - started:.1f}s", flush=True)
                if (controller.phase == Phase.FAILED).any() or (controller.phase == Phase.DONE).all():
                    break
    finally:
        if writer is not None:
            writer.close()
        if rows:
            np.savez_compressed(output / "transitions.npz", **{key: np.stack([row[key] for row in rows]) for key in rows[0]})
        write_json(output / "last_state.json", snapshot_json(before))
    arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]} if rows else {}
    walking = walking_checks(arrays, len(args.poses)) if rows else []
    summaries = []
    for env, pose in enumerate(args.poses):
        entered = {event["to"] for event in phase_events if event["environment"] == env}
        summaries.append({"environment": env, "pose_id": pose, "source_environment_id": (args.sources or args.poses)[env],
            "phase": Phase(controller.phase[env]).name, "failure_reason": controller.failure_reasons[env],
            "recovery_passed": "TRANSFER" in entered, "handoff_passed": "WALK" in entered,
            "walking_passed": bool(controller.phase[env] == Phase.DONE and walking[env]["passed"])})
    passed = all(case["walking_passed"] for case in summaries)
    sensor_audit = None
    if rows and getattr(args, "switch_observations", "truth") == "imu-encoders":
        from .sensor_audit import assess

        sensor_audit = assess(arrays, json.loads((output / "initial_state.json").read_text(encoding="utf-8")), phase_events)
        write_json(output / "sensor_audit.json", sensor_audit)
        passed = passed and sensor_audit["event_audit"]["passed"]
    summary = {"initialization_passed": True, "cases": summaries, "actual_attempts": len(summaries),
        "switch_observations": getattr(args, "switch_observations", "truth"),
        "sensor_event_audit_passed": sensor_audit["event_audit"]["passed"] if sensor_audit is not None else None,
        "execution_mode": getattr(controller, "execution_mode", "recovery_then_walking"),
        "control_steps": len(rows), "wall_s": time.monotonic() - started, "walking_checks": walking,
        "continuous_physics_verified": not any(reason and reason not in ("recovery_timeout", "walking_stand_timeout", "handoff_posture_lost", "walking_fall")
                                               for reason in controller.failure_reasons),
        "tracking_statistics": tracking_statistics(arrays, len(args.poses), before.body_names) if rows else [],
        "accepted_fixed_samples": passed,
        "all_eight_poses_verified": passed and sorted(args.poses) == list(range(8)), "accepted": passed and sorted(args.poses) == list(range(8))}
    write_json(output / "summary.json", summary)
    write_json(output / "verification.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def validate_args(args):
    if not 1 <= len(args.poses) <= 8 or len(set(args.poses)) != len(args.poses) or any(pose not in range(8) for pose in args.poses):
        raise ValueError("姿态编号必须为0至7，且不重复")
    if args.sources is not None and len(args.sources) != len(args.poses):
        raise ValueError("来源环境数量必须与姿态数量相同")
    if args.max_steps <= 0:
        raise ValueError("控制步数必须为正数")
