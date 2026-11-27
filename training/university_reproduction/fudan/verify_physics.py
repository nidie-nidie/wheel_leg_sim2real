from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from isaaclab.app import AppLauncher


def run(args):
    from .contract import load_hardware
    from .isaac_backend import IsaacSerialBackend
    from .serial_environment import SerialEnvironment
    from .train import implementation_identity
    from .upstream import verify_sources

    output = args.output.resolve()
    if output.exists():
        raise ValueError("预检输出目录必须全新")
    output.mkdir(parents=True)
    root = Path(__file__).resolve().parents[2]
    hardware = load_hardware(Path(__file__).with_name("hardware.json"))
    paths = list(Path(__file__).parent.glob("*.py")) + [Path(__file__).with_name("hardware.json")]
    manifest = json.loads((root / "university_reproduction/asset_manifest.json").read_text(encoding="utf-8"))
    paths += [Path(row["path"]) for row in manifest["source_layers"]]
    paths += [Path(row["asset_path"]) for row in manifest["variants"].values()]
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    backend = IsaacSerialBackend(root / "university_reproduction/fudan/assets/training_serial.usdc",
                                 hardware, args.num_envs, args.device)
    try:
        env = SerialEnvironment(backend, hardware, seed=20261124, randomization=True, add_noise=True)
        obs, history = env.reset()
        records = []
        for index in range(args.steps):
            actions = torch.zeros(args.num_envs, 6, device=backend.device)
            actions[:, (0, 1, 3, 4)] = .02 * torch.sin(actions.new_tensor(index * .01 * 2 * torch.pi))
            obs, privileged, reward, done, info, history = env.step(actions)
            if obs.shape != (args.num_envs, 25) or privileged.shape != (args.num_envs, 141) or history.shape != (args.num_envs, 125):
                raise ValueError("真实复旦任务观测尺寸错误")
            if not all(torch.isfinite(value).all() for value in (obs, privileged, reward, history)):
                raise FloatingPointError("任务前向出现非有限值")
            records.append({"q": backend.q.cpu().clone(), "dq": backend.dq.cpu().clone(),
                            "torques": env.torques.cpu().clone(), "root_pos_w": backend.root_pos_w.cpu().clone(),
                            "reward": reward.cpu().clone(), "done": done.cpu().clone()})
        torch.save(records, output / "transitions.pt")
        properties = {"masses": backend.robot.root_physx_view.get_masses().tolist(),
                      "coms": backend.robot.root_physx_view.get_coms().tolist(),
                      "inertias": backend.robot.root_physx_view.get_inertias().tolist(),
                      "materials": backend.robot.root_physx_view.get_material_properties().tolist()}
        after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        if before != after:
            raise ValueError("预检期间源码或资产身份改变")
        report = {"schema": "fudan-own-real-preflight-v1", "device": torch.cuda.get_device_name(),
                  "source_identity": before, "hardware_identity": hardware.identity(),
                  "asset_sha256": hardware.serial_asset_sha256, "num_envs": args.num_envs,
                  "policy_steps": args.steps, "physics_dt_s": .005, "policy_dt_s": .01,
                  "joint_names": backend.joint_names, "body_names": backend.body_names,
                  "force_submission_max_error_nm": backend.last_force_readback_error_nm,
                  "contact_feedback_fresh": backend.contact_feedback_fresh, "properties": properties,
                  "backend_step_and_task_forward_passed": True,
                  "physical_preflight_passed": False, "training_started": False, "policy_acceptance": False,
                  "hardware_contract_sha256": hardware.identity(),
                  "asset_manifest_sha256": hashlib.sha256((root / "university_reproduction/asset_manifest.json").read_bytes()).hexdigest(),
                  "upstream_sha256": verify_sources()["aggregate_sha256"],
                  "implementation_sha256": implementation_identity(),
                  "unresolved": ["CAD根link与COM参考点的任务解释", "Gym recomputeInertia与显式惯量的后端差异"],
                  "trace": {"path": str(output / "transitions.pt"),
                            "sha256": hashlib.sha256((output / "transitions.pt").read_bytes()).hexdigest()}}
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({key: report[key] for key in ("backend_step_and_task_forward_passed", "physical_preflight_passed", "device", "num_envs", "policy_steps", "force_submission_max_error_nm")}), flush=True)
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description="复旦独立串联资产与原任务语义真实预检，不运行优化器")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=64)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    launcher = AppLauncher(args)
    try:
        with torch.inference_mode():
            run(args)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
