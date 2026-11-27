from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .contracts import ROOT, write_json
from .motor_transmission.geometry import MotorTransmission


GEOMETRY = ROOT / "policy_switching/artifacts/switch_common_nonwheel60_mujoco_all8_20261123_a/models/environment_00/model.xml"
MOTOR_JOINTS = ("jIO", "jIJ", "jAG", "jAB")
VIRTUAL_JOINTS = ("jIO", "jOP", "jAG", "jGH")
ACTUATOR_NAMES = tuple("motor_" + name for name in (
    "jIO", "jOP", "jAG", "jGH", "jwheel_left", "jwheel_right"))


def _addresses(model, names):
    import mujoco

    result = []
    for name in names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"MJCF缺少关节：{name}")
        result.append((int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id])))
    return result


def _actuator_ids(model):
    import mujoco

    result = []
    for name in ACTUATOR_NAMES:
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if actuator_id < 0:
            raise ValueError(f"MJCF缺少执行器：{name}")
        result.append(int(actuator_id))
    return result


def _make_state(model, no_contact):
    import mujoco

    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0
    if no_contact:
        model.geom_contype[:] = 0
        model.geom_conaffinity[:] = 0
    mujoco.mj_forward(model, data)
    return data


def _run_case(path, no_contact, armature_mode, force_mode, virtual_torque):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(path))
    if armature_mode == "zero":
        model.dof_armature[:] = 0
    elif armature_mode != "source":
        raise ValueError(f"未知armature模式：{armature_mode}")
    data = _make_state(model, no_contact)
    motor_addresses = _addresses(model, MOTOR_JOINTS)
    virtual_addresses = _addresses(model, VIRTUAL_JOINTS)
    actuator_ids = _actuator_ids(model)
    motor_q = np.asarray([data.qpos[qpos] for qpos, _ in motor_addresses], dtype=float)[None, :4]
    geometry = MotorTransmission.from_mjcf(path)
    mapped_torque = geometry.map_torque(motor_q, np.asarray(virtual_torque, dtype=float)[None])[0]
    data.ctrl[:] = 0
    if force_mode == "direct":
        data.ctrl[actuator_ids[:4]] = virtual_torque
    elif force_mode == "mapped":
        data.ctrl[actuator_ids[:4:2]] = mapped_torque[[0, 2]]
        data.ctrl[[actuator_ids[1], actuator_ids[3]]] = mapped_torque[[1, 3]]
    else:
        raise ValueError(f"未知施力模式：{force_mode}")
    mujoco.mj_forward(model, data)
    qacc = data.qacc.copy()
    qvel_before = data.qvel.copy()
    actuator = data.qfrc_actuator.copy()
    constraint = data.qfrc_constraint.copy()
    equality = np.zeros(0, dtype=float)
    if data.nefc:
        equality = data.efc_pos[data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY].copy()
    mujoco.mj_step(model, data)
    motor_qacc = [float(data.qacc[dof]) for _, dof in motor_addresses]
    virtual_qacc = [float(data.qacc[dof]) for _, dof in virtual_addresses]
    return {
        "force_mode": force_mode,
        "no_contact": no_contact,
        "armature_mode": armature_mode,
        "virtual_torque_nm": np.asarray(virtual_torque).tolist(),
        "mapped_torque_nm": mapped_torque.tolist(),
        "qacc_max_abs_rad_s2": float(np.max(np.abs(qacc))),
        "qvel_before_max_abs_rad_s": float(np.max(np.abs(qvel_before))),
        "motor_qacc_rad_s2": motor_qacc,
        "virtual_qacc_rad_s2": virtual_qacc,
        "qfrc_actuator_max_abs_nm": float(np.max(np.abs(actuator))),
        "qfrc_constraint_max_abs_nm": float(np.max(np.abs(constraint))),
        "equality_residual_max": float(np.max(np.abs(equality))) if equality.size else 0.,
    }


def _pairwise(cases):
    groups = {}
    for row in cases:
        key = (row["no_contact"], row["armature_mode"], tuple(row["virtual_torque_nm"]))
        groups.setdefault(key, {})[row["force_mode"]] = row
    result = []
    for key, values in groups.items():
        direct, mapped = values["direct"], values["mapped"]
        result.append({
            "no_contact": key[0],
            "armature_mode": key[1],
            "virtual_torque_nm": list(key[2]),
            "motor_qacc_max_abs_diff_rad_s2": float(np.max(np.abs(
                np.asarray(direct["motor_qacc_rad_s2"]) - np.asarray(mapped["motor_qacc_rad_s2"])))),
            "virtual_qacc_max_abs_diff_rad_s2": float(np.max(np.abs(
                np.asarray(direct["virtual_qacc_rad_s2"]) - np.asarray(mapped["virtual_qacc_rad_s2"])))),
            "constraint_force_difference_max_abs_nm": float(abs(
                direct["qfrc_constraint_max_abs_nm"] - mapped["qfrc_constraint_max_abs_nm"])),
            "equality_residual_max": max(direct["equality_residual_max"], mapped["equality_residual_max"]),
        })
    return result


def run(output, geometry_path):
    path = Path(geometry_path).resolve()
    geometry = MotorTransmission.from_mjcf(path)
    q0 = geometry.forward(np.zeros((1, 4)))[0][0]
    torques = (
        np.array([.2, -.1, .15, -.12], dtype=float),
        np.array([.2, 0., 0., 0.], dtype=float),
        np.array([0., -.1, 0., 0.], dtype=float),
        np.array([0., 0., .15, 0.], dtype=float),
        np.array([0., 0., 0., -.12], dtype=float),
    )
    cases = []
    for no_contact in (False, True):
        for armature_mode in ("source", "zero"):
            for virtual_torque in torques:
                for force_mode in ("direct", "mapped"):
                    cases.append(_run_case(path, no_contact, armature_mode, force_mode, virtual_torque))
    result = {
        "schema_version": "TransmissionDynamicsRootCauseV1",
        "geometry_model": str(path),
        "geometry_model_sha256": geometry.identity["model_sha256"],
        "zero_motor_virtual_q_rad": q0.tolist(),
        "cases": cases,
        "pairwise": _pairwise(cases),
        "interpretation": {
            "purpose": "区分冗余闭链施力基线、armature坐标和约束反力差异",
            "formal_training_gate": False,
            "current_pace_model_used": False,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "report.json", result)
    print(json.dumps({"report": str(output / "report.json"), "pairwise": result["pairwise"]},
                     ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description="诊断闭链传动动力学差异")
    parser.add_argument("--geometry", type=Path, default=GEOMETRY)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "policy_switching/artifacts/motor_transmission_root_cause_20261123")
    args = parser.parse_args()
    run(args.output, args.geometry)


if __name__ == "__main__":
    main()
