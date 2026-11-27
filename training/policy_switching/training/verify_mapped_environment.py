from __future__ import annotations

import argparse
import faulthandler
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from isaaclab.app import AppLauncher

from policy_switching.contracts import write_json


def main():
    parser = argparse.ArgumentParser(description="验证复旦式实际电机轴传动训练服务")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.steps <= 0:
        raise ValueError("验证步数必须为正数")
    config = json.loads(args.config.resolve().read_text(encoding="utf-8"))
    config["motor_transmission"] = "chassis_mapped_legacy_pace"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    launcher = AppLauncher(args)
    environment = None
    try:
        from .environment import CommonWalkingEnvironment

        print("MAPPED_PREFLIGHT_BEFORE_ENV", flush=True)
        faulthandler.dump_traceback_later(30, repeat=True)
        environment = CommonWalkingEnvironment(config, output / "physics")
        faulthandler.cancel_dump_traceback_later()
        print("MAPPED_PREFLIGHT_AFTER_ENV", flush=True)
        reset = environment.reset()
        frame = reset["observation"]["frame"]
        if frame.shape != (config["num_envs"], 25) or not np.isfinite(frame).all():
            raise ValueError("mapped初始观测无效")
        generator = torch.Generator(device=environment.device).manual_seed(int(config["seed"]) + 17)
        power_residual_max = 0.0
        loop_max = 0.0
        finite = True
        records = []
        for step in range(args.steps):
            action = torch.empty((environment.count, 6), device=environment.device).uniform_(-.15, .15, generator=generator)
            packet = environment.step(action.cpu().numpy().astype(np.float32))
            if not np.isfinite(packet["reward"]).all() or not np.isfinite(packet["observation"]["frame"]).all():
                finite = False
            if environment._mapped_controller is None:
                raise RuntimeError("mapped控制器没有创建")
            motor_ids = [environment.joint_names.index(name) for name in ("jIO", "jIJ", "jAG", "jAB")]
            motor_velocity = environment.direct.robot.data.joint_vel[:, motor_ids]
            virtual_velocity = torch.bmm(
                environment._mapped_controller.last_jacobian,
                motor_velocity.unsqueeze(-1),
            ).squeeze(-1)
            virtual_power = (environment._mapped_controller.last_virtual_effort[:, :4] * virtual_velocity).sum(-1)
            mapped_power = (environment._mapped_controller.last_unclipped_motor_effort[:, :4] * motor_velocity).sum(-1)
            residual = (mapped_power - virtual_power).abs().amax()
            power_residual_max = max(power_residual_max, float(residual))
            loop_max = max(loop_max, float(packet["metrics"]["maximum_loop_error_m"]))
            records.append({"step": step + 1, "power_residual_max_w": float(residual),
                            "maximum_loop_error_m": float(packet["metrics"]["maximum_loop_error_m"]),
                            "motor_saturation_fraction": float(packet["metrics"]["motor_saturation_fraction"]),
                            "physical_failures": int(packet["metrics"]["physical_failure_terminations"])})
        report = {
            "schema_version": "MappedEnvironmentPreflightV1",
            "motor_transmission": config["motor_transmission"],
            "num_envs": config["num_envs"],
            "control_steps": args.steps,
            "finite": finite,
            "maximum_virtual_work_residual_w": power_residual_max,
            "maximum_loop_error_m": loop_max,
            "physical_failure_terminations": int(sum(row["physical_failures"] for row in records)),
            "records": records,
            "metadata": environment.metadata(),
            "accepted": finite and power_residual_max <= 1e-3 and loop_max <= .005,
        }
        write_json(output / "mapped_preflight.json", report)
        print(json.dumps({key: report[key] for key in ("accepted", "finite", "maximum_virtual_work_residual_w",
                                                        "maximum_loop_error_m", "physical_failure_terminations")}, ensure_ascii=False), flush=True)
        if not report["accepted"]:
            raise RuntimeError("mapped物理短验证未通过")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if environment is not None:
            environment.close()
        launcher.app.close()


if __name__ == "__main__":
    main()
