from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import traceback

import numpy as np
import torch
from isaaclab.app import AppLauncher

from policy_switching.contracts import ROOT, digest, write_json


def configurations(output, count):
    from supermimic_isaac.mit_velocity_response import MODEL_SHA256

    walking = json.loads((ROOT / "policy_switching/training/common_walking_mapped_pace_4096_1000_20261124.json").read_text(encoding="utf-8"))
    walking.update(num_envs=count, seed=42341, motor_transmission="chassis_mit_velocity",
                   mapped_response_profile="actual_mit_velocity_20261124", pace_model_sha256=MODEL_SHA256,
                   mapped_gate=str(output / "mit_preflight.json"))
    walking.pop("mapped_gate_sha256", None)
    from .sources import load_training_physics_source

    recovery, _ = load_training_physics_source(walking)
    recovery.update(num_envs=count, seed=42343, device=walking["device"],
                    source_profile=walking["source_profile"],
                    run_dir=str(output / "recovery_physics"), motor_transmission=walking["motor_transmission"],
                    mapped_geometry_sha256=walking["mapped_geometry_sha256"],
                    mapped_gate=walking["mapped_gate"], pace_model_sha256=MODEL_SHA256)
    recovery["environment"].update(device=walking["device"], run_dir=recovery["run_dir"])
    recovery.pop("mapped_gate_sha256", None)
    return walking, recovery


def force_readback(robot, controller):
    from policy_switching.motor_transmission.control import MOTOR_JOINTS

    ids = [robot.joint_names.index(name) for name in MOTOR_JOINTS]
    full = robot.root_physx_view.get_dof_actuation_forces()
    expected = torch.zeros_like(full)
    expected[:, ids] = controller.last_motor_effort.to(expected)
    torch.testing.assert_close(full, expected, atol=1e-5, rtol=0)
    return float((full - expected).abs().amax())


def finish_task(task, config, records, controller, robot, physical, output):
    from .mit_gate import config_digest

    parameters = controller.validate_physical_parameters(robot)
    from recovery.actuation_identity import build_actuation_identity

    identity = build_actuation_identity(controller)
    write_json(output / f"{task}_actuation_identity.json", identity)
    trace = controller.trace_records
    torch.save({"schema_version": "ActualMitVelocitySubstepTraceV1", "physics_dt_s": .005,
                "actual_axis_order": ["jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right"],
                "contract": controller.response_contract(), "records": trace}, output / f"{task}_substeps.pt")
    inverse_error = max(float(row["inverse_residual_rad"].abs().max()) for row in trace)
    torch.save(parameters, output / f"{task}_motor_parameters.pt")
    return {"config_sha256": config_digest(config), "num_envs": config["num_envs"],
            "control_steps": len(records), "finite": True,
            "maximum_inverse_error_rad": inverse_error,
            "actual_axis_force_verified": all(row["force_error_nm"] <= 1e-5 for row in records),
            "parameters_verified": True, "substep_count": len(trace),
            "geometry_sha256": controller.geometry.identity["model_sha256"],
            "model_sha256": controller.response_contract()["model_sha256"],
            "target_projection_count": int(sum(int(row["target_projection_rad"].ne(0).any(-1).sum()) for row in trace)),
            "records": records, **physical}


def walking_task(config, output, steps, initial_leg_action):
    from .environment import CommonWalkingEnvironment

    environment = CommonWalkingEnvironment(config, output / "walking_physics")
    try:
        environment.reset()
        controller = environment._mapped_controller
        controller.trace_records = []
        generator = torch.Generator(device=environment.device).manual_seed(config["seed"] + 17)
        records = []
        for step in range(steps):
            action = torch.empty((environment.count, 6), device=environment.device).uniform_(-.15, .15, generator=generator)
            if step == 0 and initial_leg_action is not None:
                action[:, :4] = initial_leg_action
            packet = environment.step(action.cpu().numpy().astype(np.float32))
            for substep in controller.trace_records[-4:]:
                torch.testing.assert_close(substep["action"], action.cpu(), atol=0., rtol=0.)
            if not np.isfinite(packet["reward"]).all() or not np.isfinite(packet["observation"]["frame"]).all():
                raise FloatingPointError("行走物理验证出现非有限值")
            metrics = packet["metrics"]
            records.append({"step": step + 1,
                "force_error_nm": force_readback(environment.direct.robot, controller),
                "maximum_loop_error_m": float(metrics["maximum_loop_error_m"]),
                "minimum_collision_height_m": float(metrics["minimum_collision_height_m"]),
                "physical_failures": int(metrics["physical_failure_terminations"])})
        environment.audit()
        physical = {"physical_failure_terminations": sum(row["physical_failures"] for row in records),
                    "maximum_loop_error_m": max(row["maximum_loop_error_m"] for row in records),
                    "maximum_ground_penetration_m": max(0., -min(row["minimum_collision_height_m"] for row in records))}
        result = finish_task("walking", config, records, controller, environment.direct.robot, physical, output)
        return result, environment.metadata()
    finally:
        environment.close()


def recovery_task(config, output, steps, initial_leg_action):
    from recovery.randomized_multi_pose_env import build_randomized_multi_pose_cfg, RandomizedMultiPoseRecoveryEnv

    # 门禁生成入口只构造物理，不调用训练器；运行配置在实例化前恢复为待验证的新控制合同。
    construction = deepcopy(config)
    construction["motor_transmission"] = "none"
    cfg = build_randomized_multi_pose_cfg(construction)
    cfg.config = deepcopy(config)
    environment = RandomizedMultiPoseRecoveryEnv(cfg)
    try:
        environment.reset()
        controller = environment._mapped_controller
        controller.trace_records = []
        generator = torch.Generator(device=environment.device).manual_seed(config["seed"] + 17)
        records = []
        for step in range(steps):
            action = torch.empty((environment.num_envs, 6), device=environment.device).uniform_(-.15, .15, generator=generator)
            if step == 0 and initial_leg_action is not None:
                action[:, :4] = initial_leg_action
            observations, reward, terminated, truncated, _ = environment.step(action)
            for substep in controller.trace_records[-4:]:
                torch.testing.assert_close(substep["action"], action.cpu(), atol=0., rtol=0.)
            if not torch.isfinite(reward).all() or any(not torch.isfinite(value).all() for value in observations.values()):
                raise FloatingPointError("起身物理验证出现非有限值")
            records.append({"step": step + 1, "force_error_nm": force_readback(environment.robot, controller),
                            "terminated": int(terminated.sum()), "truncated": int(truncated.sum())})
        statistics = environment.physics_statistics
        physical = {key: statistics[key] for key in ("maximum_loop_error_m", "maximum_ground_penetration_m")}
        physical["physical_failure_terminations"] = sum(value for key, value in statistics["failure_counts"].items() if key != "timeout")
        result = finish_task("recovery", config, records, controller, environment.robot, physical, output)
        result["physics_statistics"] = statistics
        environment.parameter_readback()
        environment.validate_inertial_parameters()
        return result
    finally:
        environment.close()


def main():
    parser = argparse.ArgumentParser(description="实际MIT与PACE轮速度控制物理验证")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("walking", "recovery"), required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--initial-leg-action", type=float)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.steps < 32 or args.num_envs < 8 or args.num_envs % 8:
        raise ValueError("物理验证至少32控制步、8个环境且环境数可被8整除")
    if args.initial_leg_action is not None and not np.isfinite(args.initial_leg_action):
        raise ValueError("压力测试动作必须有限")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    launcher = AppLauncher(args)
    try:
        from .sources import use_training_sources

        use_training_sources({"source_profile": "workspace_pace_20261124"})
        from .mit_gate import implementation_identity

        walking, recovery = configurations(output, args.num_envs)
        write_json(output / "walking_config.json", walking)
        write_json(output / "recovery_config.json", recovery)
        gate_path = output / "mit_preflight.json"
        report = {"schema_version": "ActualMitVelocityPreflightV1", "controller_version": walking["mapped_response_profile"],
                  "motor_transmission": walking["motor_transmission"], "model_sha256": walking["pace_model_sha256"],
                  "geometry_sha256": walking["mapped_geometry_sha256"], "implementation_sha256": implementation_identity(),
                  "tasks": {}, "accepted": False}
        if gate_path.exists():
            previous = json.loads(gate_path.read_text(encoding="utf-8"))
            if any(previous[key] != report[key] for key in ("model_sha256", "geometry_sha256", "implementation_sha256")):
                raise ValueError("已有门禁与当前源码或模型不同，请使用新的输出目录")
            report.update(previous)
        if args.task == "walking":
            result, metadata = walking_task(walking, output, args.steps, args.initial_leg_action)
            report["metadata"] = metadata
        else:
            result = recovery_task(recovery, output, args.steps, args.initial_leg_action)
        result["excitation"] = {"uniform_action_range": [-.15, .15], "initial_leg_action": args.initial_leg_action,
                                "seed_offset": 17}
        report["tasks"][args.task] = result
        if result["geometry_sha256"] != report["geometry_sha256"] or result["model_sha256"] != report["model_sha256"]:
            raise ValueError("物理实例实际读取的几何或模型与门禁不同")
        report["accepted"] = bool(report["tasks"]) and all(
            row["finite"] and row["parameters_verified"] and row["actual_axis_force_verified"]
            and row["physical_failure_terminations"] == 0 and row["maximum_loop_error_m"] <= .005
            and row["maximum_ground_penetration_m"] <= .01 and row["maximum_inverse_error_rad"] <= 1e-5
            for row in report["tasks"].values())
        write_json(gate_path, report)
        print(json.dumps({"task": args.task, "accepted": report["accepted"],
                          **{key: result[key] for key in ("control_steps", "num_envs", "maximum_loop_error_m",
                              "maximum_ground_penetration_m", "maximum_inverse_error_rad", "physical_failure_terminations")}}, ensure_ascii=False), flush=True)
        if not report["accepted"]:
            raise RuntimeError("实际MIT与轮速度物理验证未通过")
        if args.task == "walking":
            from .config import load_config

            loaded = load_config(output / "walking_config.json")
            if loaded != walking:
                raise ValueError("正式行走入口读取的完整配置发生变化")
        else:
            from recovery.randomized_multi_pose_env import build_randomized_multi_pose_cfg

            formal_cfg = build_randomized_multi_pose_cfg(recovery)
            if formal_cfg.config != recovery:
                raise ValueError("正式起身入口读取的完整配置发生变化")
        write_json(output / f"{args.task}_formal_config_verification.json",
                   {"accepted": True, "task": args.task, "training_started": False,
                    "implementation_sha256": implementation_identity()})
    except Exception:
        write_json(output / f"{args.task}_failure.json", {"traceback": traceback.format_exc()})
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
