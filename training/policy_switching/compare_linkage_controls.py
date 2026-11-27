from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback

import numpy as np
import torch
from isaaclab.app import AppLauncher

from policy_switching.contracts import ROOT, REFERENCE, digest, write_json


def save_segment(output, traces, summary):
    paths = {}
    for label, groups in traces.items():
        payload = {"schema_version": "LinkageComparisonSubstepsV1", "condition": label,
            "physics_dt_s": .005, "control_dt_s": .02, "quaternion_order": "wxyz",
            "inputs": {key: torch.stack([row[key] for row in groups["inputs"]]) for key in groups["inputs"][0]},
            "outputs": {key: torch.stack([row[key] for row in groups["outputs"]]) for key in groups["outputs"][0]}}
        path = output / f"{label}.pt"
        torch.save(payload, path)
        paths[label] = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}
    write_json(output / "summary.json", {**summary, "traces": paths})


def run(args, app):
    from policy_switching.training.sources import use_training_sources

    use_training_sources({"source_profile": "workspace_pace_20261124"})
    from policy_switching.linkage_comparison.isaac_environment import ComparisonEnvironment, CONDITIONS

    output = args.output.resolve()
    if (output / "summary.json").exists() or (output / "manifest.json").exists():
        raise ValueError("诊断输出目录已有实验身份，请指定新目录")
    output.mkdir(parents=True, exist_ok=True)
    asset_manifest = ROOT / "outputs/linkage_trials_20261124/assets/manifest.json"
    assets = json.loads(asset_manifest.read_text(encoding="utf-8"))
    for record in assets["source_layers"]:
        if digest(Path(record["path"])) != record["sha256"]:
            raise ValueError("USD引用来源层与静态审计摘要不同")
    for variant in assets["variants"].values():
        if digest(Path(variant["asset_path"])) != variant["sha256"]:
            raise ValueError("USD副本与静态审计摘要不同")
    files = [Path(__file__)]
    files += sorted((ROOT / "policy_switching/linkage_comparison").glob("*.py"))
    identity = {str(path.relative_to(ROOT)): digest(path) for path in files}
    manifest = {"schema_version": "LinkageControlComparisonV1", "asset_manifest": str(asset_manifest),
        "asset_manifest_sha256": digest(asset_manifest), "source_sha256": identity,
        "training_started": False, "hardware_started": False, "actuator_response": "ideal_diagnostic",
        "device": args.device, "num_envs_per_condition": 8, "conditions": list(CONDITIONS),
        "initial_families": ["standing", "fallen"], "seed": 20261124,
        "requested_control_steps_per_segment": args.control_steps,
        "control_dt_s": .02, "physics_dt_s": .005}
    write_json(output / "manifest.json", manifest)
    environment = ComparisonEnvironment(assets, output, args.device)
    manifest["transmission_geometry"] = environment.transmission.identity
    manifest["motor_work_integration"] = "left_endpoint_applied_motor_torque_times_pre_step_velocity_dt"
    write_json(output / "manifest.json", manifest)
    segments = []
    action_arrays = {}
    try:
        for family in ("standing", "fallen"):
            for scenario, amplitude in (("hold_initial", 0.), ("sine_002rad", .02), ("sine_007rad", .07)):
                reset = environment.reset(family)
                initial = {label: environment.state(label) for label in CONDITIONS}
                for label, state in initial.items():
                    if state["loop_error_m"].amax() > .005 or state["minimum_collision_height_m"].amin() < -.01:
                        raise ValueError(f"{family}/{label}初态未通过闭合或碰撞检查")
                segment_dir = output / f"{family}_{scenario}"
                segment_dir.mkdir()
                base_target = environment.initial_virtual.clone()
                times = torch.arange(args.control_steps, device=args.device) * .02
                signs = times.new_tensor([1., -1., 1., -1.])
                signal = amplitude * torch.sin(2. * torch.pi * .5 * times[:, None]) * signs
                requests = base_target[None] + signal[:, None]
                actions = torch.zeros((args.control_steps, 8, 6), device=args.device)
                actions[..., :4] = (requests - requests.new_tensor(REFERENCE)) / .35
                action_arrays[f"{family}_{scenario}"] = actions.cpu().numpy()
                traces = {label: {"inputs": [], "outputs": []} for label in CONDITIONS}
                failed = False
                for control_step in range(args.control_steps):
                    if not app.is_running():
                        raise RuntimeError("Isaac应用在诊断结束前停止")
                    for substep in range(4):
                        try:
                            command, states = environment.step(requests[control_step], actions.new_zeros((8, 2)))
                        except Exception:
                            raw = {label: {"q": robot.data.joint_pos.detach().cpu(),
                                "dq": robot.data.joint_vel.detach().cpu(),
                                "root_link_state_w": robot.data.root_link_state_w.detach().cpu(),
                                "body_link_position_w": robot.data.body_link_pos_w.detach().cpu(),
                                "body_link_quaternion_wxyz": robot.data.body_link_quat_w.detach().cpu()}
                                for label, robot in environment.robots.items()}
                            torch.save({"traces": traces, "raw_failure_state": raw,
                                "virtual_request": requests[control_step].cpu(), "control_step": control_step,
                                "physics_substep": substep}, segment_dir / "exception_prefix.pt")
                            write_json(segment_dir / "failure.json", {"reason": "exception", "family": family,
                                "scenario": scenario, "control_step": control_step, "physics_substep": substep,
                                "common_prefix_substeps": len(traces[CONDITIONS[0]]["inputs"]),
                                "traceback": traceback.format_exc(), "physical_diagnostic_passed": False})
                            raise
                        for label in CONDITIONS:
                            command[label]["raw_action"] = actions[control_step].cpu().clone()
                            command[label]["time_s"] = torch.tensor((control_step * 4 + substep) * .005)
                            command[label]["control_step"] = torch.tensor(control_step)
                            command[label]["physics_substep"] = torch.tensor(substep)
                            traces[label]["inputs"].append(command[label])
                            traces[label]["outputs"].append(states[label])
                            failed |= any(value.any().item() for key, value in states[label].items() if key.startswith("failure_"))
                        if failed:
                            break
                    if failed:
                        break
                segment = {"family": family, "scenario": scenario, "reset_verification": reset,
                    "completed_physics_steps": len(traces[CONDITIONS[0]]["inputs"]),
                    "requested_physics_steps": args.control_steps * 4,
                    "paired_segment_complete": not failed, "stop_reason": "physical_failure" if failed else "completed",
                    "conditions": {}}
                for label, trace in traces.items():
                    rows, ins = trace["outputs"], trace["inputs"]
                    q = torch.stack([row["q"] for row in rows])
                    qv = torch.stack([row["virtual_position"] for row in ins])
                    truth = torch.stack([row["truth_virtual_position"] for row in ins])
                    error = torch.atan2(torch.sin(qv - truth), torch.cos(qv - truth))
                    segment["conditions"][label] = {
                        "maximum_loop_error_m": max(float(row["loop_error_m"].amax()) for row in rows),
                        "maximum_ground_penetration_m": max(0., -min(float(row["minimum_collision_height_m"].amin()) for row in rows)),
                        "maximum_axis_angle_deg": max(float(row["axis_angle_rad"].amax()) * 180. / np.pi for row in rows),
                        "maximum_anchor_lateral_difference_m": max(float(row["anchor_lateral_difference_m"].abs().amax()) for row in rows),
                        "maximum_fk_truth_error_rad": float(error.abs().amax()),
                        "maximum_joint_speed_rad_s": max(float(row["dq"].abs().amax()) for row in rows),
                        "maximum_force_readback_error_nm": max(float(row["force_readback_error_nm"].amax()) for row in ins),
                        "maximum_virtual_work_residual_w": max(float(row["virtual_work_residual_w"].abs().amax()) for row in ins),
                        "motor_saturation_fraction": float(torch.stack([row["saturation"] for row in ins]).float().mean()),
                        "motor_work_j": (torch.stack([row["applied_power_w"] for row in ins]).sum(0) * .005).tolist(),
                        "failure_env_ids": {key.removeprefix("failure_"): torch.where(torch.stack([row[key] for row in rows]).any(0))[0].tolist()
                            for key in rows[0] if key.startswith("failure_")},
                        "finite": bool(torch.isfinite(q).all()),
                    }
                save_segment(segment_dir, traces, segment)
                segments.append(segment)
                print(json.dumps({"family": family, "scenario": scenario, "completed_physics_steps": segment["completed_physics_steps"],
                    "stop_reason": segment["stop_reason"], "conditions": segment["conditions"]}, ensure_ascii=False), flush=True)
                write_json(output / "summary.json", {**manifest, "segments": segments,
                    "all_segments_executed": len(segments) == 6,
                    "validation_budget_complete": args.control_steps == 512 and len(segments) == 6,
                    "physical_diagnostic_passed": False, "final_identity_verified": False,
                    "policy_acceptance": False, "sim2real_verified": False})
                np.savez_compressed(output / "actions.npz", **action_arrays)
    except Exception:
        write_json(output / "execution_failure.json", {"traceback": traceback.format_exc(),
            "physical_diagnostic_passed": False, "completed_segments": len(segments)})
        raise
    finally:
        environment.close()
    if identity != {str(path.relative_to(ROOT)): digest(path) for path in files}:
        raise ValueError("诊断运行期间源码发生变化")
    for record in assets["source_layers"]:
        if digest(Path(record["path"])) != record["sha256"]:
            raise ValueError("诊断运行期间USD引用来源层发生变化")
    geometry = environment.transmission.identity
    if digest(Path(geometry["model_path"])) != geometry["model_sha256"]:
        raise ValueError("诊断运行期间传动MJCF发生变化")
    write_json(output / "summary.json", {**manifest, "segments": segments,
        "all_segments_executed": len(segments) == 6,
        "validation_budget_complete": args.control_steps == 512 and len(segments) == 6,
        "physical_diagnostic_passed": args.control_steps == 512 and len(segments) == 6
            and all(row["paired_segment_complete"] for row in segments),
        "final_identity_verified": True, "policy_acceptance": False, "sim2real_verified": False})


def main():
    parser = argparse.ArgumentParser(description="两种腿部控制与两种闭合关节的真实Isaac物理对照")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control-steps", type=int, default=512)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.control_steps < 32:
        raise ValueError("每段至少32个控制步")
    launcher = AppLauncher(args)
    try:
        run(args, launcher.app)
    except Exception:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "failure.json", {"traceback": traceback.format_exc(),
            "physical_diagnostic_passed": False, "training_started": False})
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
