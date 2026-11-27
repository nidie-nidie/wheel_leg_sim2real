from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .contracts import ROOT, write_json
from .motor_transmission.control import MODES, TransmissionController
from .motor_transmission.geometry import MotorTransmission, MOTOR_JOINTS


RECORDING = ROOT / "policy_switching/artifacts/switch_common_nonwheel60_mujoco_all8_20261123_a"
GEOMETRY = RECORDING / "models/environment_00/model.xml"


def _stats(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    absolute = np.abs(values)
    return {"count": int(values.size), "p50": float(np.percentile(absolute, 50)),
        "p95": float(np.percentile(absolute, 95)), "p99": float(np.percentile(absolute, 99)),
        "maximum": float(np.max(absolute)), "mean": float(np.mean(absolute))}


def main():
    parser = argparse.ArgumentParser(description="统计历史策略在实际底盘电机映射下的需求")
    parser.add_argument("--recording", type=Path, default=RECORDING)
    parser.add_argument("--output", type=Path, default=ROOT / "policy_switching/artifacts/pace_demand_coverage_20261123.json")
    args = parser.parse_args()
    from .backends.mujoco import MujocoBackend

    initial = json.loads((args.recording / "initial_state.json").read_text(encoding="utf-8"))
    with np.load(args.recording / "transitions.npz", allow_pickle=False) as source:
        positions = source["joint_position"]
        velocities = source["joint_velocity"]
        actions = source["action"]
        phase = source["phase"]
    count = positions.shape[1]
    backend = MujocoBackend(args.output.parent / "_pace_demand_model", pose_ids=tuple(range(count)),
        source_env_ids=tuple(range(count)))
    geometry = MotorTransmission.from_mjcf(GEOMETRY)
    q = positions.reshape(-1, positions.shape[-1])
    dq = velocities.reshape(-1, velocities.shape[-1])
    action = actions.reshape(-1, actions.shape[-1])
    # transitions are flattened frame-major: env0..envN-1 for each frame.
    params = {name: np.tile(backend.parameters[name], (positions.shape[0], 1))
              for name in ("stiffness", "damping", "effort_limits")}
    controller = TransmissionController(geometry, params["stiffness"], params["damping"],
        params["effort_limits"], MODES[1])
    applied, audit = controller.compute(action, q, dq, tuple(initial["joint_names"]))
    mapped = np.asarray(audit["unclipped_motor_effort_nm"])
    saturation = np.asarray(audit["motor_saturation"])
    motor_ids = [initial["joint_names"].index(name) for name in MOTOR_JOINTS]
    qmotor = q[:, motor_ids]
    dqmotor = dq[:, motor_ids]
    groups = {}
    for index, name in enumerate(MOTOR_JOINTS):
        groups[name] = {"angle_rad": _stats(qmotor[:, index]), "velocity_rad_s": _stats(dqmotor[:, index]),
            "unclipped_mapped_torque_nm": _stats(mapped[:, index]),
            "applied_mapped_torque_nm": _stats(applied[:, index]),
            "saturation_fraction": float(np.mean(saturation[:, index])),
            "cap_nm": float(np.max(params["effort_limits"][:, index]))}
    phases = {}
    for value in np.unique(phase):
        mask = np.repeat(phase.reshape(-1) == value, 1)
        # phase is [time, env], matching flattened row-major order.
        mask = (phase == value).reshape(-1)
        phases[str(int(value))] = {name: _stats(mapped[mask, index]) for index, name in enumerate(MOTOR_JOINTS)}
    result = {"schema_version": "PaceDemandCoverageV1", "source_recording": str(args.recording),
        "source_recording_is_real_motor_demand": False,
        "interpretation": "historical virtual-policy actions replayed through current geometry; collect real motor data before fitting",
        "frames": int(positions.shape[0]), "environments": int(count), "joint_names": list(initial["joint_names"]),
        "motor_joint_names": list(MOTOR_JOINTS), "groups": groups, "by_phase": phases,
        "mapped_motor_torque_is_training_demand_estimate": True, "pace_fit_quality": "not_evaluated"}
    write_json(args.output, result)
    print(json.dumps({"output": str(args.output), "frames": result["frames"], "groups": groups}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
