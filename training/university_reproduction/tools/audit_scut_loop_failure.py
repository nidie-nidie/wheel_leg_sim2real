from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch


def evidence(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def run(run_dir, output):
    run_dir = Path(run_dir).resolve()
    physics = run_dir / "environment/physics"
    fault_path = physics / "first_loop_closure_failure.pt"
    readback_path = physics / "physical_readback_00000000.json"
    initialization_path = physics / "recovery_backend_initialization.json"
    manifest_path = run_dir / "manifest.json"
    fault = torch.load(fault_path, map_location="cpu", weights_only=False)
    readback = json.loads(readback_path.read_text(encoding="utf-8"))
    parameters = readback["parameters"]
    initialization = json.loads(initialization_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ids = fault["environment_ids"].tolist()
    if len(ids) != 1 or fault["failure"] != "loop_closure":
        raise ValueError("本审计要求单个真实闭链故障环境")
    env_id = ids[0]
    names = fault["body_names"]
    if tuple(names) != tuple(parameters["body_names"]):
        raise ValueError("真实张量和参数回读的刚体顺序不同")
    position = fault["body_link_position_w"][0].double().numpy()
    wxyz = fault["body_link_quaternion_wxyz"][0].double().numpy()
    rotation = Rotation.from_quat(wxyz[:, [1, 2, 3, 0]]).as_matrix()
    loops = []
    for index, loop in enumerate(parameters["geometry"]["loops"]):
        anchors = []
        for side in loop["sides"]:
            body_id = names.index(side["body_name"])
            anchors.append(position[body_id] + rotation[body_id] @ side["local_position_m"])
        residual = anchors[0] - anchors[1]
        measured = float(np.linalg.norm(residual))
        original = float(fault["loop_errors_m"][0, index])
        if abs(measured - original) > 2e-7:
            raise ValueError("独立SciPy旋转与生产几何闭合误差不同")
        loops.append({"path": loop["path"], "sides": loop["sides"],
                      "anchors_w_m": [value.tolist() for value in anchors],
                      "residual_w_m": residual.tolist(), "error_m": measured,
                      "recorded_error_m": original, "absolute_difference_m": abs(measured-original)})
    masses = np.asarray(parameters["masses_kg"][env_id], dtype=np.float64)
    inertia = np.asarray(parameters["inertias_kg_m2_column_major"][env_id], dtype=np.float64)
    inertia = inertia.reshape(-1, 3, 3).swapaxes(-1, -2)
    symmetric = .5 * (inertia + inertia.swapaxes(-1, -2))
    eigenvalues = np.linalg.eigvalsh(symmetric)
    if not np.isfinite(eigenvalues).all() or (eigenvalues <= 0).any():
        raise ValueError("实际惯量存在无效特征值")
    rows = []
    for index, name in enumerate(names):
        rows.append({"body": name, "mass_kg": float(masses[index]),
                     "inertia_kg_m2": inertia[index].tolist(),
                     "principal_inertia_kg_m2": eigenvalues[index].tolist(),
                     "principal_condition_ratio": float(eigenvalues[index, 2] / eigenvalues[index, 0]),
                     "gyration_radii_m": np.sqrt(eigenvalues[index] / masses[index]).tolist(),
                     "com_xyzw": parameters["com_xyzw"][env_id][index]})
    contacts = fault["contact_forces_w"][0].double().numpy()
    summaries = {}
    for key in ("standing_construction_validation", "recovery_pose_validation"):
        summaries[key] = {name: value for name, value in initialization[key].items()
                          if name != "source_indices"}
    scalar_keys = ("physics_step", "control_step", "reset_generation", "bank_indices", "pace_steps",
                   "maximum_body_linear_speed_m_s", "maximum_body_angular_speed_rad_s",
                   "maximum_joint_speed_rad_s", "maximum_knee_limit_excess_rad",
                   "minimum_collision_height_m", "effort_nm", "unclipped_effort_nm", "preceding_targets")
    summary = {key: fault[key].tolist() if isinstance(fault[key], torch.Tensor) else fault[key]
               for key in scalar_keys}
    if not manifest["initialization"]:
        raise ValueError("运行初始化身份缺失")
    result = {"schema": "IndependentScutLoopFailureAuditV1", "scope": "CPU_read_only_no_simulation",
              "source_evidence": [evidence(path) for path in
                                  (fault_path, readback_path, initialization_path, manifest_path, __file__)],
              "environment_id": env_id, "fault": summary, "independent_loops": loops,
              "initial_validation": summaries, "solver": parameters["solver"],
              "actual_parameters_sha256": readback["parameters_sha256"],
              "actual_body_properties": rows, "total_mass_kg": float(masses.sum()),
              "dummy_mass_kg": float(sum(masses[i] for i,n in enumerate(names) if "dummy" in n)),
              "joint_names": parameters["joint_names"],
              "joint_armature_kg_m2": parameters["armature_kg_m2"][env_id],
              "nonzero_contact_forces": [{"body": names[i], "force_w_n": value.tolist()}
                                         for i,value in enumerate(contacts) if np.linalg.norm(value) > 1e-5],
              "summed_contact_force_w_n": contacts.sum(0).tolist(),
              "joint_positions_rad": dict(zip(fault["joint_names"], fault["joint_position"][0].tolist())),
              "joint_velocities_rad_s": dict(zip(fault["joint_names"], fault["joint_velocity"][0].tolist())),
              "limitations": ["原证据只有故障后状态，没有完整接触史和求解器约束冲量",
                              "惯量条件比只是参数特征，不能证明误差由惯量导致",
                              "初态全环境验证不能代替故障前逐子步验证"]}
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"output": evidence(output), "loop_errors_m": [row["error_m"] for row in loops],
            "total_mass_kg": result["total_mass_kg"], "dummy_mass_kg": result["dummy_mass_kg"],
            "jKN": rows[names.index("jKN")], "jOP": rows[names.index("jOP")],
            "dummy": next(row for row in rows if "dummy" in row["body"])}


def main():
    parser = argparse.ArgumentParser(description="独立复算真实SCUT闭链故障及实际惯量，不创建仿真")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.run_dir, args.output), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
