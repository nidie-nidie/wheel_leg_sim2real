from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .contract import frozen_contract, load_hardware
from .upstream import runner_class, training_config, verify_sources


def implementation_identity():
    directory = Path(__file__).resolve().parent
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(directory.glob("*.py"))}
    return files


def verify_asset_manifest(path, asset):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("static_verification_passed") is not True or manifest.get("source_layers_unchanged") is not True:
        raise ValueError("独立资产清单未通过静态验证或来源保护")
    variant = manifest["variants"]["fudan_training_serial"]
    if (Path(variant["asset_path"]).resolve() != asset.resolve()
            or variant["sha256"] != hashlib.sha256(asset.read_bytes()).hexdigest()
            or variant["enabled_rigid_body_count"] != 7 or variant["enabled_tree_dof_count"] != 6
            or variant["enabled_closure_count"] != 0):
        raise ValueError("七体串联资产身份或结构不匹配")
    for source in manifest["source_layers"]:
        if hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError("原USD来源层身份改变")
    return manifest


def validate_preflight(path, asset, hardware, asset_manifest):
    verify_asset_manifest(asset_manifest, asset)
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"physical_preflight_passed": True, "training_started": False,
                "asset_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
                "hardware_contract_sha256": hardware.identity(),
                "asset_manifest_sha256": hashlib.sha256(Path(asset_manifest).read_bytes()).hexdigest(),
                "upstream_sha256": verify_sources()["aggregate_sha256"],
                "implementation_sha256": implementation_identity()}
    for key, value in required.items():
        if report.get(key) != value:
            raise ValueError(f"真实预检身份或结果不匹配: {key}")
    if not hardware.coordinate_verified_in_simulation:
        raise ValueError("本车坐标与初态必须完成实际仿真验证")
    return report


def main():
    parser = argparse.ArgumentParser(description="复旦独立串联训练入口")
    parser.add_argument("--asset", type=Path, default=Path(__file__).with_name("assets") / "training_serial.usdc")
    parser.add_argument("--hardware-contract", type=Path)
    parser.add_argument("--physical-preflight", type=Path)
    parser.add_argument("--asset-manifest", type=Path, default=Path(__file__).resolve().parents[1] / "asset_manifest.json")
    parser.add_argument("--num-envs", type=int, default=8192)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("runs") / "fudan_serial")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    verify_sources()
    hardware = load_hardware(args.hardware_contract) if args.hardware_contract else None
    if not args.train:
        print(json.dumps({"source_identity_verified": True, "serial_asset_exists": args.asset.is_file(),
                          "hardware_contract_provided": hardware is not None,
                          "physical_preflight_provided": args.physical_preflight is not None,
                          "training_started": False}, indent=2))
        return
    if hardware is None or args.physical_preflight is None or args.iterations is None or args.iterations < 1:
        raise ValueError("开始学习需要硬件合同、真实预检报告和明确的iteration数量")
    validate_preflight(args.physical_preflight, args.asset, hardware, args.asset_manifest)
    if args.output.exists():
        raise FileExistsError("新训练输出目录已存在，拒绝覆盖或静默恢复")
    args.output.mkdir(parents=True)
    (args.output / "contract.json").write_text(json.dumps(frozen_contract(hardware), ensure_ascii=False, indent=2), encoding="utf-8")
    # App必须先启动，之后才可导入Isaac Lab物理模块。
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, device=args.device)
    import torch
    from .isaac_backend import IsaacSerialBackend
    from .serial_environment import SerialEnvironment
    torch.manual_seed(args.seed)
    backend = IsaacSerialBackend(args.asset, hardware, args.num_envs, args.device)
    environment = SerialEnvironment(backend, hardware, seed=args.seed)
    cfg = training_config()
    cfg["seed"] = args.seed
    runner = runner_class()(environment, cfg, log_dir=str(args.output), device=args.device)
    (args.output / "runtime_state.json").write_text(json.dumps(
        {"training_started": True, "completed": False, "requested_iterations": args.iterations}), encoding="utf-8")
    runner.learn(args.iterations, init_at_random_ep_len=True)
    (args.output / "runtime_state.json").write_text(json.dumps(
        {"training_started": True, "completed": True, "requested_iterations": args.iterations}), encoding="utf-8")
    launcher.app.close()


if __name__ == "__main__":
    main()
