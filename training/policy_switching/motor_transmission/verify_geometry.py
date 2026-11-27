from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .geometry import MOTOR_JOINTS, VIRTUAL_JOINTS, MotorTransmission, TransmissionGeometryError, _circle


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "policy_switching/artifacts"
DEFAULT_MODEL = ARTIFACTS / "switch_common_nonwheel60_mujoco_all8_20261123_a/models/environment_00/model.xml"
DEFAULT_RECORDINGS = (
    ARTIFACTS / "switch_common_nonwheel60_isaac_all8_20261123_a",
    ARTIFACTS / "switch_common_nonwheel60_mujoco_all8_20261123_a",
)


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _distribution(value):
    array = np.asarray(value, dtype=np.float64)
    if not array.size:
        return {"count": 0, "rmse": None, "mean": None, "p95_abs": None, "maximum_abs": None}
    if not np.isfinite(array).all():
        raise ValueError("参与统计的数值含非有限值")
    return {"count": int(array.size), "rmse": float(np.sqrt(np.mean(array**2))),
        "mean": float(np.mean(array)), "minimum": float(np.min(array)),
        "p95_abs": float(np.percentile(np.abs(array), 95)), "maximum_abs": float(np.max(np.abs(array)))}


def _evaluate_all(transmission, motor_q):
    # 所有失败位置保留在原始数组；不通过筛选轨迹改善误差报告。
    count = len(motor_q)
    virtual = np.full((count, 4), np.nan)
    jacobian = np.full((count, 4, 4), np.nan)
    valid = np.ones(count, dtype=bool)
    reasons = np.full(count, "", dtype="U160")
    while valid.any():
        indices = np.flatnonzero(valid)
        try:
            values, derivatives = transmission.forward(motor_q[indices])
        except TransmissionGeometryError as error:
            failed = indices[np.asarray(error.sample_indices)]
            if not failed.size:
                raise
            valid[failed] = False
            reasons[failed] = error.reason
        else:
            virtual[indices] = values
            jacobian[indices] = derivatives
            break
    return virtual, jacobian, valid, reasons


def _finite_difference(transmission, motor_q):
    motor_q = np.asarray(motor_q, dtype=np.float64)
    _, analytic = transmission.forward(motor_q)
    numeric = np.empty_like(analytic)
    step = 1e-6
    for column in range(4):
        delta = np.zeros_like(motor_q)
        delta[:, column] = step
        plus, _ = transmission.forward(motor_q + delta)
        minus, _ = transmission.forward(motor_q - delta)
        difference = np.arctan2(np.sin(plus - minus), np.cos(plus - minus))
        numeric[:, :, column] = difference / (2. * step)
    error = analytic - numeric
    return {"sample_count": len(motor_q), "step_rad": step,
        "maximum_absolute_error": float(np.max(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))), "threshold": 1e-5,
        "passed": bool(np.max(np.abs(error)) <= 1e-5)}


def _virtual_work(transmission, motor_q, motor_dq):
    # 预先固定的有限虚拟力矩，只检验虚功数学恒等式，不作为动态试验。
    torque = np.tile([.17, -.23, -.19, .11], (len(motor_q), 1))
    motor_torque = transmission.map_torque(motor_q, torque)
    virtual_velocity = transmission.velocity(motor_q, motor_dq)
    motor_power = np.einsum("ni,ni->n", motor_torque, motor_dq)
    virtual_power = np.einsum("ni,ni->n", torque, virtual_velocity)
    scale = np.maximum(1., np.maximum(np.abs(motor_power), np.abs(virtual_power)))
    residual = (motor_power - virtual_power) / scale
    return {"sample_count": len(motor_q), "virtual_torque_nm": torque[0].tolist(),
        "normalized_residual": _distribution(residual), "threshold": 1e-10,
        "passed": bool(np.max(np.abs(residual)) <= 1e-10),
        "physical_dynamics_verified": False}


def _error_peaks(angle_error, velocity_error, motor_q, motor_dq, true_q, true_dq,
                 predicted_q, predicted_dq, shape, phases, times, loops):
    """记录实际记录中的最大换算误差位置，便于回查原始帧和环境。"""
    result = {"angle": {}, "velocity": {}}
    names = list(VIRTUAL_JOINTS)
    frame_count, environment_count = shape

    def one(values, joint, actual, predicted, unit):
        finite = np.isfinite(values[:, joint])
        if not finite.any():
            return {"joint": names[joint], "unit": unit, "available": False}
        candidates = np.flatnonzero(finite)
        row = int(candidates[np.argmax(np.abs(values[candidates, joint]))])
        frame, environment = np.unravel_index(row, shape)
        return {"joint": names[joint], "unit": unit, "available": True,
            "row_index": row, "frame": int(frame), "environment": int(environment),
            "phase": int(phases[frame, environment]), "time_s": float(times[frame, environment]),
            "loop_error_m": loops[frame, environment].tolist(),
            "absolute_error": float(abs(values[row, joint])), "signed_error": float(values[row, joint]),
            "motor_q_rad": motor_q[row].tolist(), "motor_dq_rad_s": motor_dq[row].tolist(),
            "actual": float(actual[row, joint]), "predicted": float(predicted[row, joint])}

    for joint in range(4):
        result["angle"][names[joint]] = one(angle_error, joint, true_q, predicted_q, "rad")
        result["velocity"][names[joint]] = one(velocity_error, joint, true_dq, predicted_dq, "rad_s")
    return result


def _circle_failure_probes(transmission):
    # 使用实际辨识半径构造几何边界输入；这些输入不冒充真实传感器记录。
    vectors = transmission.legs[0].vectors
    radius_a, radius_b = np.linalg.norm(vectors["JM"]), np.linalg.norm(vectors["ML"])
    derivative = np.zeros((1, 2, 2))
    results = []
    for label, distance in (("external_tangent", radius_a + radius_b),
                            ("internal_tangent", abs(radius_a - radius_b)),
                            ("unreachable_external", radius_a + radius_b + .001),
                            ("unreachable_internal", abs(radius_a - radius_b) * .5),
                            ("coincident_centers", 0.)):
        a, b = np.zeros((1, 2)), np.array([[distance, 0.]])
        try:
            _circle(a, derivative, radius_a, b, derivative, radius_b, 1., "boundary_probe")
        except TransmissionGeometryError as error:
            results.append({"case": label, "rejected": True, "reason": error.reason})
        else:
            results.append({"case": label, "rejected": False, "reason": None})
    return {"source": "mathematical_boundary_probes_using_actual_link_radii",
        "sensor_recording": False, "cases": results,
        "passed": all(row["rejected"] for row in results)}


def verify_recording(transmission, directory, output):
    directory = Path(directory).resolve()
    initial_path, recording_path = directory / "initial_state.json", directory / "transitions.npz"
    initial = json.loads(initial_path.read_text(encoding="utf-8"))
    names = initial["joint_names"]
    motor_indices = [names.index(name) for name in MOTOR_JOINTS]
    virtual_indices = [names.index(name) for name in VIRTUAL_JOINTS]
    with np.load(recording_path, allow_pickle=False) as source:
        q, dq = source["joint_position"], source["joint_velocity"]
        loops = source["loop_error_m"]
        phases = source["phase"]
        times = source["time_s"]
    if q.ndim != 3 or dq.shape != q.shape or q.shape[1] != 8 or loops.shape[:2] != q.shape[:2]:
        raise ValueError("独立记录必须包含完整8姿态的具名关节和闭链序列")
    shape = q.shape[:2]
    motor_q = q[..., motor_indices].reshape(-1, 4)
    motor_dq = dq[..., motor_indices].reshape(-1, 4)
    true_q = q[..., virtual_indices].reshape(-1, 4)
    true_dq = dq[..., virtual_indices].reshape(-1, 4)
    predicted_q, jacobian, valid, reasons = _evaluate_all(transmission, motor_q)
    predicted_dq = np.einsum("nij,nj->ni", jacobian, motor_dq)
    angle_error = np.arctan2(np.sin(predicted_q - true_q), np.cos(predicted_q - true_q))
    velocity_error = predicted_dq - true_dq
    counts = Counter(reasons[~valid].tolist())
    detail_path = output / (directory.name + "_arrays.npz")
    np.savez_compressed(detail_path, motor_q=motor_q.reshape(*shape, 4),
        motor_dq=motor_dq.reshape(*shape, 4), true_virtual_q=true_q.reshape(*shape, 4),
        true_virtual_dq=true_dq.reshape(*shape, 4), predicted_virtual_q=predicted_q.reshape(*shape, 4),
        predicted_virtual_dq=predicted_dq.reshape(*shape, 4), jacobian=jacobian.reshape(*shape, 4, 4),
        angle_error_rad=angle_error.reshape(*shape, 4), velocity_error_rad_s=velocity_error.reshape(*shape, 4),
        geometry_valid=valid.reshape(shape), geometry_failure_reason=reasons.reshape(shape),
        phase=phases, time_s=times, loop_error_m=loops)

    def group(mask):
        requested = int(np.sum(mask))
        admitted = mask & valid
        return {"total_samples": requested, "evaluated_samples": int(np.sum(admitted)),
            "geometry_failure_samples": int(np.sum(mask & ~valid)),
            "all_requested_samples_evaluated": bool(np.all(valid[mask])),
            "angle_error_rad": {name: _distribution(angle_error[admitted, index])
                for index, name in enumerate(VIRTUAL_JOINTS)},
            "velocity_error_rad_s": {name: _distribution(velocity_error[admitted, index])
                for index, name in enumerate(VIRTUAL_JOINTS)},
            "maximum_loop_error_m": float(np.max(loops.reshape(-1, loops.shape[-1])[mask]))}

    valid_q, valid_dq = motor_q[valid], motor_dq[valid]
    diagnostics = transmission.diagnostics(valid_q) if valid.any() else {}
    selected = np.linspace(0, len(valid_q) - 1, min(1024, len(valid_q)), dtype=int)
    report = {"recording": str(directory), "initial_sha256": _digest(initial_path),
        "transitions_sha256": _digest(recording_path), "frames": shape[0], "environments": shape[1],
        "geometry_failure_counts": dict(counts), "overall": group(np.ones(len(motor_q), dtype=bool)),
        "per_source": [dict(source_id=source, **group(np.tile(np.arange(shape[1]) == source, shape[0])))
            for source in range(shape[1])], "per_phase": {str(phase): group(phases.reshape(-1) == phase)
            for phase in np.unique(phases)}, "raw_result_path": str(detail_path),
        "raw_result_sha256": _digest(detail_path), "failed_sample_indices": np.flatnonzero(~valid).tolist(),
        "error_peaks": _error_peaks(angle_error, velocity_error, motor_q, motor_dq, true_q, true_dq,
            predicted_q, predicted_dq, shape, phases, times, loops),
        "diagnostics": {key: _distribution(value) for key, value in diagnostics.items()
            if key in ("intersection_height_m", "minimum_singular_value", "condition_number")}}
    if valid.any():
        report["finite_difference"] = _finite_difference(transmission, valid_q[selected])
        report["virtual_work"] = _virtual_work(transmission, valid_q, valid_dq)
    else:
        report.update(finite_difference={"passed": False}, virtual_work={"passed": False})
    report["mathematical_checks_passed"] = bool(valid.all() and report["finite_difference"]["passed"]
        and report["virtual_work"]["passed"])
    report["physical_dynamics_verified"] = False
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--recordings", type=Path, nargs="+", default=DEFAULT_RECORDINGS)
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "motor_transmission_20261123_geometry")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    transmission = MotorTransmission.from_mjcf(args.model)
    report = {"schema_version": "MotorTransmissionGeometryVerificationV1", "geometry": transmission.identity,
        "boundary_probes": _circle_failure_probes(transmission),
        "recordings": [verify_recording(transmission, path, args.output) for path in args.recordings],
        "physical_dynamics_verified": False, "final_policy_acceptance": False}
    report["mathematical_checks_passed"] = bool(report["boundary_probes"]["passed"]
        and all(row["mathematical_checks_passed"] for row in report["recordings"]))
    path = args.output / "geometry_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"report": str(path), "mathematical_checks_passed": report["mathematical_checks_passed"],
        "recordings": [{"name": row["recording"], "samples": row["overall"]["total_samples"],
                        "geometry_failures": row["geometry_failure_counts"],
                        "finite_difference": row["finite_difference"]} for row in report["recordings"]]},
        ensure_ascii=False, indent=2, allow_nan=False))
    if not report["mathematical_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
