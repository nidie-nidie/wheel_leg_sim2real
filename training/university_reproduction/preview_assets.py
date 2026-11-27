from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from isaaclab.app import AppLauncher


def run(args):
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sensors import Camera, CameraCfg
    from PIL import Image
    from pxr import UsdGeom
    from policy_switching.standalone_state import _source_state

    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output.exists():
        raise ValueError("图片输出目录必须全新")
    output.mkdir(parents=True)
    manifest = json.loads((root / "university_reproduction/asset_manifest.json").read_text(encoding="utf-8"))
    seed_path = root / "policy_switching/artifacts/isaac_all_8/initial_state.json"
    initial = json.loads(seed_path.read_text(encoding="utf-8"))
    source, identity = _source_state((0,), initial["joint_names"], initial["body_names"])
    q = dict(zip(initial["joint_names"], source["joint_position"][0]))
    pose = source["root_link_pose_w"][0].copy()
    pose[:3] -= source["origin_w"][0]
    pose[3:] /= np.linalg.norm(pose[3:])
    assets = {"original": {"asset_path": manifest["source"], "sha256": manifest["source_layers"][0]["sha256"]},
              **manifest["variants"]}
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.005, device=args.device, render_interval=1))
    sim_utils.GroundPlaneCfg(color=(.32, .34, .37)).func("/World/Ground", sim_utils.GroundPlaneCfg(color=(.32, .34, .37)))
    sim_utils.DomeLightCfg(intensity=650., color=(.9, .93, 1.)).func(
        "/World/Dome", sim_utils.DomeLightCfg(intensity=650., color=(.9, .93, 1.)))
    light = sim_utils.DistantLightCfg(intensity=800., color=(1., .94, .85))
    light.func("/World/Light", light, translation=(0., 0., 4.), orientation=(.92388, .38268, 0., 0.))
    robots, cameras = {}, {}
    for index, (name, asset) in enumerate(assets.items()):
        if hashlib.sha256(Path(asset["asset_path"]).read_bytes()).hexdigest() != asset["sha256"]:
            raise ValueError("预览资产摘要不匹配")
        prim = f"/World/{name}"
        UsdGeom.Xform.Define(sim.stage, prim)
        # init_state按实际关节名设置，保证四份资产使用相同来源构型。
        names = ("jIO", "jOP", "jwheel_left", "jAG", "jGH", "jwheel_right") if name == "fudan_training_serial" else tuple(initial["joint_names"])
        cfg = ArticulationCfg(
            prim_path=prim + "/Robot", spawn=sim_utils.UsdFileCfg(
                usd_path=asset["asset_path"], rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False, solver_position_iteration_count=96,
                    solver_velocity_iteration_count=4)),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(pose[:3] + np.array([index * 4., 0., 0.])), rot=tuple(pose[3:]),
                joint_pos={joint: float(q[joint]) for joint in names}, joint_vel={".*": 0.}),
            actuators={"zero": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0., damping=0.,
                                                 effort_limit_sim=18., velocity_limit_sim=1000.)})
        robots[name] = Articulation(cfg)
        cameras[name] = Camera(CameraCfg(prim_path=prim + "/Camera", width=1024, height=768,
            data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24., horizontal_aperture=26.,
                                                              clipping_range=(.01, 100.))))
    sim.reset()
    for index, name in enumerate(assets):
        robot, camera = robots[name], cameras[name]
        robot.write_root_pose_to_sim(robot.data.default_root_state[:, :7])
        robot.write_root_link_velocity_to_sim(torch.zeros(1, 6, device=args.device))
        robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
        robot.update(.005)
        com = source["root_com_position_w"][0] - source["origin_w"][0] + np.array([index * 4., 0., .04])
        target = torch.tensor(com, device=args.device, dtype=torch.float32)[None]
        eye = target + target.new_tensor([.60, -.78, .45])
        camera.set_world_poses_from_view(eye, target)
    for _ in range(12):
        sim.render()
    records = {}
    for name, camera in cameras.items():
        camera.update(.005, force_recompute=True)
        rgb = camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
        if rgb.dtype != np.uint8 or float(rgb.std()) < 2.:
            raise ValueError("渲染图像无有效画面")
        path = output / f"{name}.png"
        Image.fromarray(rgb).save(path)
        records[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "asset": assets[name], "joint_names": robots[name].joint_names,
                         "body_names": robots[name].body_names}
    report = {"schema": "university-usd-render-v1", "device": torch.cuda.get_device_name(),
              "source_pose": identity, "images": records, "physics_steps": 0,
              "render_only": True, "training_started": False}
    (output / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"images": {name: row["path"] for name, row in records.items()}}, ensure_ascii=False), flush=True)
    sim.clear_all_callbacks()
    sim.clear_instance()


def main():
    parser = argparse.ArgumentParser(description="原USD与两所大学独立USD副本的真实RTX渲染")
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.enable_cameras:
        raise ValueError("预览必须启用真实相机")
    launcher = AppLauncher(args)
    try:
        with torch.inference_mode():
            run(args)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
