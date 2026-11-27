from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .contract import HardwareContract, JOINT_NAMES


ROOT = Path(__file__).resolve().parents[2]


def prepare():
    manifest_path = ROOT / "university_reproduction/asset_manifest.json"
    assets = json.loads(manifest_path.read_text(encoding="utf-8"))
    row = assets["variants"]["fudan_training_serial"]
    if hashlib.sha256(Path(row["asset_path"]).read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("串联资产摘要改变")
    source = ROOT / "policy_switching/artifacts/isaac_all_8"
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    initial = json.loads((source / "initial_state.json").read_text(encoding="utf-8"))
    column = manifest["source_environment_ids"].index(0)
    order = [initial["joint_names"].index(name) for name in JOINT_NAMES]
    with np.load(source / "transitions.npz", allow_pickle=False) as states:
        rows = np.flatnonzero((states["phase"][:, column] == 0) & (states["phase_after"][:, column] == 1))
        if len(rows) != 1 or not bool(states["ready"][rows[0], column]):
            raise ValueError("来源必须恰有一次真实就绪边界")
        frame = int(rows[0])
        q = states["joint_position"][frame, column, order].astype(float)
        root = states["root_link_pose_w"][frame, column].astype(float).copy()
        root[:3] -= states["origin_w"][frame, column]
        root[3:] /= np.linalg.norm(root[3:])
    kp, kd = 19.902319902319903, .5995115995115995
    hardware = HardwareContract(
        schema="fudan-own-serial-hardware-v1", joint_names=JOINT_NAMES,
        default_q_rad=tuple(q), stiffness_nm_rad=(kp, kp, 0., kp, kp, 0.),
        damping_nm_s_rad=(kd,) * 6, effort_limit_nm=(18., 18., 2.42, 18., 18., 2.42),
        lower_limit_rad=(-math.inf, math.radians(-92.5), -math.inf, -math.inf, math.radians(-3.), -math.inf),
        upper_limit_rad=(math.inf, math.radians(3.), math.inf, math.inf, math.radians(92.5), math.inf),
        initial_root_position_m=tuple(root[:3]), initial_root_quaternion_wxyz=tuple(root[3:]),
        serial_asset_sha256=row["sha256"], geometry_identity=assets["source_layers"][0]["sha256"],
        coordinate_verified_in_simulation=False, hardware_calibration_verified=False)
    hardware.validate()
    target = Path(__file__).with_name("hardware.json")
    target.write_text(json.dumps(hardware.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    identity = {
        "schema": "fudan-own-hardware-preparation-v1", "hardware_path": str(target),
        "hardware_identity": hardware.identity(), "real_source_environment_id": 0,
        "real_source_transition_row": frame,
        "sources": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            manifest_path, source / "manifest.json", source / "initial_state.json", source / "transitions.npz")},
        "unbounded_joint_limit_json": None,
        "gain_adaptation": "本车名义MIT增益及轮速度反馈阻尼，替换复旦原20/1与轮0.2；本轮Ideal无PACE动态。",
        "hardware_capability_measured": False, "training_started": False,
    }
    Path(__file__).with_name("hardware_sources.json").write_text(
        json.dumps(identity, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"hardware": str(target), "identity": hardware.identity(), "default_q_rad": q.tolist()}, indent=2))


if __name__ == "__main__":
    prepare()
