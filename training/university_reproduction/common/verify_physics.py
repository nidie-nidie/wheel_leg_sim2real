from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback

import numpy as np
import torch
import tensordict


def invalidate(robot):
    for value in vars(robot.data).values():
        if hasattr(value, "timestamp"):
            value.timestamp = -1.


@torch.inference_mode()
def verify(environment):
    from wheelleg_dreamwaq.schemas.frames import (
        quat_rotate_wxyz, transform_control_vector_to_usd,
    )

    backend = environment.backend
    initial = environment.reset()["observation"]
    assert initial["frame"].shape == (environment.count, 25)
    assert initial["critic"].shape == (environment.count, 79)
    ids = torch.arange(environment.count, device=environment.device)
    root_velocity = backend.robot.data.root_link_state_w[:, 7:13].clone()
    quaternion = backend.robot.data.root_link_quat_w.clone()
    axis_errors = []
    # 直接写入真实PhysX根速度，检查三个方向的观测变换；测试结束恢复初态。
    for axis in range(3):
        expected = root_velocity.new_zeros((environment.count, 3))
        expected[:, axis] = .1
        world = quat_rotate_wxyz(quaternion, transform_control_vector_to_usd(expected))
        backend.robot.write_root_link_velocity_to_sim(torch.cat((world, torch.zeros_like(world)), -1), env_ids=ids)
        invalidate(backend.robot)
        actual = backend.state()["linear_velocity"]
        error = float((actual - expected).abs().max())
        if error > 1e-5:
            raise ValueError(f"真实PhysX速度方向与共同观测不一致：axis={axis},error={error}")
        axis_errors.append(error)
    backend.robot.write_root_link_velocity_to_sim(root_velocity, env_ids=ids)
    invalidate(backend.robot)
    environment._reset(ids, initial=True)
    maximum_loop = 0.
    minimum_height = float("inf")
    physical_failures = 0
    done_count = 0
    for _ in range(512):
        packet = environment.step(np.zeros((environment.count, 6), dtype=np.float32))
        metrics = packet["metrics"]
        physical_failures += metrics["physical_failure_terminations"]
        done_count += int((packet["terminated"] | packet["truncated"]).sum())
        maximum_loop = max(maximum_loop, metrics["maximum_loop_error_m"])
        minimum_height = min(minimum_height, metrics["minimum_collision_height_m"])
        for observation in (packet["terminal"], packet["observation"]):
            assert all(np.isfinite(value).all() for value in observation.values())
    # 单独把回合计数置于真实500步边界前，实际执行下一物理步，验证超时分支。
    # 这属于时序边界测试；上面的512步另外证明持续物理运行。
    environment._reset(ids, initial=True)
    environment.episode_step.fill_(499)
    boundary = environment.step(np.zeros((environment.count, 6), dtype=np.float32))
    physical_failures += boundary["metrics"]["physical_failure_terminations"]
    maximum_loop = max(maximum_loop, boundary["metrics"]["maximum_loop_error_m"])
    minimum_height = min(minimum_height, boundary["metrics"]["minimum_collision_height_m"])
    timeout = boundary["truncated"] & ~boundary["terminated"]
    if not timeout.any():
        raise ValueError("真实超时边界测试没有产生可bootstrap的truncated样本")
    terminal = boundary["terminal"]["critic"]
    following = boundary["observation"]["critic"]
    if not np.all(terminal[timeout, -7] == 0.) or not np.all(following[timeout, -7] == 1.):
        raise ValueError("超时terminal与重置后的回合时间特征错误")
    audit = environment.audit()
    if physical_failures:
        raise ValueError(f"零动作持续物理验证发生{physical_failures}次物理失效")
    return {
        "schema": "CommonMechanismPhysicsVerificationV1", "university_arm": environment.config["university_arm"],
        "actual_physx_run": True, "physical_preflight_passed": True, "control_steps": 513,
        "continuous_hold_steps": 512, "num_envs": environment.count,
        "physical_failure_terminations": physical_failures, "episode_resets": done_count,
        "continuous_hold_scope": "512_control_steps_with_real_task_termination_and_reset",
        "maximum_loop_error_m": maximum_loop, "minimum_collision_height_m": minimum_height,
        "control_frame_axis_errors_m_s": axis_errors, "velocity_transform_count": 1,
        "timeout_path_passed": True, "timeout_boundary_fixture": "episode_counter_499_then_real_physics_step",
        "timeout_samples": int(timeout.sum()), "terminal_before_reset": True,
        "parameters_sha256": audit["parameters_sha256"], "audit": audit,
        "metadata": environment.metadata(), "formal_training_started": False,
        "arm": environment.config["university_arm"],
        "comparison_identity_sha256": environment.config["comparison_identity_sha256"],
    }


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from .prepare import load_config

    config = load_config(args.config)
    args.device = config["device"]
    launcher = AppLauncher(args)
    environment = None
    try:
        from policy_switching.contracts import write_json
        from .environment import ComparisonWalkingEnvironment

        environment = ComparisonWalkingEnvironment(config, args.output / "physics_runtime")
        report = verify(environment)
        write_json(args.output / "report.json", report)
        print(json.dumps({key: value for key, value in report.items() if key not in ("metadata", "audit")}, ensure_ascii=False))
    except BaseException as error:
        from .prepare import write_json

        traceback.print_exc()
        write_json(args.output / "failure.json", {"exception": type(error).__name__,
            "message": str(error), "traceback": traceback.format_exc()})
        raise
    finally:
        if environment is not None:
            environment.close()
        launcher.app.close()


if __name__ == "__main__":
    main()
