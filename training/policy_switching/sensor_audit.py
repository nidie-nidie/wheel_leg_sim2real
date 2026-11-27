from pathlib import Path
import argparse
import json

import numpy as np

from .contracts import JOINTS, write_json
from .controller import Phase
from .observations import rotate_inverse
from .sensor_estimation import ImuEncoderEstimator, SensorReadings


def errors(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {"samples": 0, "rmse": None, "p95_absolute": None, "max_absolute": None, "mean": None}
    return {"samples": int(values.size), "rmse": float(np.sqrt(np.mean(values ** 2))),
            "p95_absolute": float(np.percentile(np.abs(values), 95)),
            "max_absolute": float(np.max(np.abs(values))), "mean": float(values.mean())}


def event_audit(arrays, events, count):
    entries = []
    for event in events:
        required = 50 if event["from"] == "RECOVERY" and event["to"] == "TRANSFER" else 100 if event["from"] == "WALK_STAND" and event["to"] == "WALK" else 0
        if not required:
            continue
        row, env = event["frame_id"] - 1, event["environment"]
        start = row - required + 1
        old_phase = Phase[event["from"]]
        mask = arrays["ready"][max(0, start):row + 1, env]
        phase_match = np.all(arrays["phase"][max(0, start):row + 1, env] == old_phase)
        passed = start >= 0 and len(mask) == required and bool(mask.all()) and bool(phase_match)
        entries.append({"environment": env, "frame_id": event["frame_id"], "transition": event["from"] + "->" + event["to"],
                        "required_true_ready_steps": required, "true_ready_steps": int(mask.sum()),
                        "true_ready_at_event": bool(arrays["ready"][row, env]), "passed": bool(passed)})
    return {"events": entries, "required_events": count * 2,
            "passed": len(entries) == count * 2 and all(row["passed"] for row in entries)}


def assess(arrays, initial, events):
    estimator = ImuEncoderEstimator()
    steps, count = arrays["joint_position"].shape[:2]
    ids = [initial["joint_names"].index(name) for name in JOINTS]
    quaternion = arrays["root_link_pose_w"][..., 3:7].reshape(-1, 4)
    readings = SensorReadings(JOINTS, arrays["joint_position"][..., ids].reshape(-1, 6),
        arrays["joint_velocity"][..., ids].reshape(-1, 6),
        rotate_inverse(quaternion, np.broadcast_to([0., 0., -1.], (steps * count, 3))),
        rotate_inverse(quaternion, arrays["root_angular_velocity_w"].reshape(-1, 3)))
    flat = estimator.estimate(readings)
    estimate = {key: value.reshape(steps, count, *value.shape[1:]) for key, value in flat.items()}
    true_height = arrays["root_com_position_w"][..., 2] - arrays["origin_w"][..., 2]
    nominal_height = (arrays["root_link_pose_w"][..., 2] - arrays["origin_w"][..., 2]
                      + ((-readings.gravity_direction_base) @ estimator.com).reshape(steps, count))
    actual_velocity = arrays["root_com_velocity_w"]
    true_speed = np.linalg.norm(actual_velocity[..., :2], axis=-1)
    error = estimate["height"] - true_height
    supported = arrays["wheel_support"]
    ready = estimate["ready"]
    result = {"estimator": estimator.identity, "samples": steps * count,
              "height_all_m": errors(error), "height_true_both_wheels_m": errors(error[supported]),
              "height_without_true_both_wheels_m": errors(error[~supported]),
              "height_against_nominal_com_true_both_wheels_m": errors((estimate["height"] - nominal_height)[supported]),
              "speed_true_both_wheels_m_s": errors((estimate["xy_speed"] - true_speed)[supported]),
              "estimated_ready_samples": int(ready.sum()),
              "estimated_ready_but_true_not_ready_samples": int((ready & ~arrays["ready"]).sum()),
              "estimated_ready_without_true_both_wheels_samples": int((ready & ~supported).sum()),
              "estimated_ready_with_true_nonwheel_weight_above_5percent": int((ready & (arrays["nonwheel_support_n"] > .05 * arrays["total_mass_kg"] * 9.81)).sum()),
              "event_audit": event_audit(arrays, events, count), "per_environment": []}
    wheel_errors = []
    for side, chain in enumerate(estimator.geometry["chains"]):
        wheel = chain["joints"][-1]
        body = initial["body_names"].index(wheel["name"])
        pose = arrays["body_link_pose_w"][..., body, :].reshape(-1, 7)
        conjugate = pose[:, 3:7].copy()
        conjugate[:, 1:] *= -1
        point_world = pose[:, :3] + rotate_inverse(conjugate, np.broadcast_to(wheel["position_child"], (steps * count, 3)))
        point_base = rotate_inverse(quaternion, point_world - arrays["root_link_pose_w"][..., :3].reshape(-1, 3))
        difference = np.linalg.norm(point_base - flat["wheel_centers_base"][:, side], axis=-1)
        wheel_errors.append(errors(difference))
    result["wheel_axis_forward_kinematics_position_m"] = wheel_errors
    for env in range(count):
        mask = supported[:, env]
        result["per_environment"].append({"environment": env,
            "height_true_both_wheels_m": errors(error[mask, env]),
            "speed_true_both_wheels_m_s": errors((estimate["xy_speed"][:, env] - true_speed[:, env])[mask]),
            "estimated_ready_samples": int(ready[:, env].sum()),
            "estimated_ready_but_true_not_ready_samples": int((ready[:, env] & ~arrays["ready"][:, env]).sum())})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    for directory in args.directories:
        with np.load(directory / "transitions.npz", allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        initial = json.loads((directory / "initial_state.json").read_text(encoding="utf-8"))
        events = [json.loads(line) for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines() if line]
        result = assess(arrays, initial, events)
        write_json(directory / "sensor_audit.json", result)
        print(json.dumps({"directory": str(directory), **{key: result[key] for key in (
            "height_true_both_wheels_m", "height_against_nominal_com_true_both_wheels_m",
            "speed_true_both_wheels_m_s", "event_audit")}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
