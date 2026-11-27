from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np

from .contracts import ROOT, write_json
from .motor_transmission.control import MODES


GEOMETRY = ROOT / "policy_switching/artifacts/switch_common_nonwheel60_mujoco_all8_20261123_a/models/environment_00/model.xml"


def _same_state_equivalence(output):
    import mujoco
    from .motor_transmission.mujoco_backend import MujocoTransmissionBackend

    backends = []
    try:
        for mode in MODES[:2]:
            backend = MujocoTransmissionBackend(output / ("equivalence_" + mode), control_mode=mode,
                geometry_mjcf_path=GEOMETRY, pose_ids=(0,), source_env_ids=(0,))
            backend.initialize()
            backends.append(backend)
        direct, mapped = backends
        model_a, data_a, map_a = direct.models[0], direct.data[0], direct.maps[0]
        model_b, data_b, map_b = mapped.models[0], mapped.data[0], mapped.maps[0]
        data_b.qpos[:] = data_a.qpos
        data_b.qvel[:] = data_a.qvel
        mujoco.mj_forward(model_a, data_a)
        mujoco.mj_forward(model_b, data_b)
        virtual_torque = np.array([[.2, -.1, .15, -.12]], dtype=float)
        wheel_torque = np.array([[.03, -.04]], dtype=float)
        motor_q = data_b.qpos[map_b["qadr"]][[mapped.joint_names.index(name)
            for name in ("jIO", "jIJ", "jAG", "jAB")]][None]
        motor_torque = mapped.geometry.map_torque(motor_q, virtual_torque)[0]
        data_a.ctrl.fill(0.)
        data_b.ctrl.fill(0.)
        data_a.ctrl[map_a["motors"]] = np.r_[virtual_torque[0], wheel_torque[0]]
        data_b.ctrl[map_b["motors"]] = np.r_[motor_torque, wheel_torque[0]]
        mujoco.mj_forward(model_a, data_a)
        mujoco.mj_forward(model_b, data_b)
        mujoco.mj_step(model_a, data_a)
        mujoco.mj_step(model_b, data_b)
        qvel_error = float(np.max(np.abs(data_a.qvel - data_b.qvel)))
        qacc_error = float(np.max(np.abs(data_a.qacc - data_b.qacc)))
        return {"same_initial_state": True, "prescribed_virtual_torque_nm": virtual_torque[0].tolist(),
            "mapped_motor_torque_nm": motor_torque.tolist(), "qvel_max_abs_error_rad_s": qvel_error,
            "qacc_max_abs_error_rad_s2": qacc_error, "threshold_qvel_rad_s": 1e-8,
            "threshold_qacc_rad_s2": 1e-6, "passed": qvel_error <= 1e-8 and qacc_error <= 1e-6,
            "interpretation": "same prescribed virtual torque; no independent PD or feedback update"}
    finally:
        for backend in backends:
            backend.close()


def run_mujoco(output, max_steps):
    from .motor_transmission.mujoco_backend import MujocoTransmissionBackend

    output.mkdir(parents=True, exist_ok=True)
    modes = {}
    for mode in MODES:
        backend = MujocoTransmissionBackend(output / mode, control_mode=mode,
            geometry_mjcf_path=GEOMETRY, pose_ids=(0,), source_env_ids=(0,))
        try:
            initial = backend.initialize()
            records = []
            actions = (np.zeros((1, 6)), np.array([[.1, -.1, .08, -.08, .05, -.05]]))
            for index in range(max_steps):
                snapshot, diagnostic = backend.step(actions[index % len(actions)])
                records.append({"step": index + 1,
                    "loop_error_max_m": float(snapshot.loop_error_m.max()),
                    "minimum_collision_height_m": float(snapshot.minimum_collision_height_m.min()),
                    "failure_reasons": diagnostic["failure_reasons"],
                    "last_motor_torque_nm": diagnostic["substeps"][0][-1]["motor_torque_nm"]})
            modes[mode] = {"initial_loop_error_max_m": float(initial.loop_error_m.max()),
                "initial_minimum_collision_height_m": float(initial.minimum_collision_height_m.min()),
                "steps": records, "failed": any(row["failure_reasons"] != [""] for row in records)}
        finally:
            backend.close()
    equivalence = _same_state_equivalence(output)
    result = {"schema_version": "MotorTransmissionDynamicsVerificationV1", "backend": "mujoco",
        "geometry_model": str(GEOMETRY), "control_modes": modes,
        "physical_equivalence": equivalence,
        "geometric_verification_required": "see motor_transmission/verify_geometry.py",
        "physical_dynamics_verified": bool(equivalence["passed"]),
        "final_policy_acceptance": False}
    write_json(output / "report.json", result)
    print(json.dumps({"report": str(output / "report.json"),
        "physical_dynamics_verified": result["physical_dynamics_verified"],
        "physical_equivalence": result["physical_equivalence"]}, ensure_ascii=False, indent=2))
    return result


def main():
    from .bootstrap import use_frozen_sources

    use_frozen_sources()
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--backend", choices=("mujoco", "isaac"), default="mujoco")
    selected, _ = bootstrap.parse_known_args()
    parser = argparse.ArgumentParser(description="验证传动转换，不训练策略")
    parser.add_argument("--backend", choices=("mujoco", "isaac"), default=selected.backend)
    parser.add_argument("--output", type=Path, default=ROOT / "policy_switching/artifacts/motor_transmission_dynamics_20261123")
    parser.add_argument("--max-steps", type=int, default=4)
    if selected.backend == "isaac":
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.max_steps < 1:
        raise ValueError("--max-steps必须为正")
    if args.backend == "mujoco":
        run_mujoco(args.output, args.max_steps)
        return
    launcher = AppLauncher(args)
    try:
        from .motor_transmission.isaac_backend import IsaacTransmissionBackend
        backend = IsaacTransmissionBackend(args.output, device=args.device,
            pose_ids=(0,), source_env_ids=(0,), render=False, control_mode="chassis_mapped_ideal",
            geometry_mjcf_path=GEOMETRY)
        try:
            initial = backend.initialize()
            records = []
            for index in range(args.max_steps):
                snapshot, diagnostics = backend.step(np.zeros((1, 6), dtype=float))
                records.append({"step": index + 1, "loop_error_max_m": float(snapshot.loop_error_m.max()),
                    "minimum_collision_height_m": float(snapshot.minimum_collision_height_m.min()),
                    "failure_reasons": diagnostics["failure_reasons"],
                    "physx_actuation_readback": diagnostics["physx_actuation_readback"]})
            write_json(args.output / "report.json", {"schema_version": "MotorTransmissionDynamicsVerificationV1",
                "backend": "isaac", "initial_loop_error_max_m": float(initial.loop_error_m.max()),
                "records": records, "physical_dynamics_verified": False, "final_policy_acceptance": False})
        finally:
            backend.close()
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
