import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def distribution(value):
    return {"samples": int(value.size), "rms": float(np.sqrt(np.mean(value ** 2))),
            "p95_absolute": float(np.percentile(np.abs(value), 95)),
            "max_absolute": float(np.abs(value).max()), "mean": float(value.mean())}


def review(directory, baseline):
    with np.load(directory / "transitions.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    initial = json.loads((directory / "initial_state.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines() if line]
    old_summary = json.loads((baseline / "summary.json").read_text(encoding="utf-8"))
    bodies = initial["body_names"]
    wheels = [bodies.index(name) for name in ("jwheel_left", "jwheel_right")]
    height = arrays["root_com_position_w"][..., 2] - arrays["origin_w"][..., 2]
    q = arrays["root_link_pose_w"][..., 3:7]
    tilt = np.arccos(np.clip(1. - 2. * (q[..., 1] ** 2 + q[..., 2] ** 2), -1., 1.))
    speed = np.linalg.norm(arrays["root_com_velocity_w"][..., :2], axis=-1)
    omega = np.linalg.norm(arrays["root_angular_velocity_w"], axis=-1)
    upward = np.maximum(arrays["contact_force_w"][..., 2], 0.)
    both_wheels = np.all(upward[..., wheels] >= 1., axis=-1)
    nonwheel = upward.sum(axis=-1) - upward[..., wheels].sum(axis=-1)
    nonwheel_fraction = nonwheel / (9.81 * arrays["total_mass_kg"])
    conditions = {"com_height_20plusminus2cm": np.abs(height - .2) <= .02,
                  "tilt_le_10deg": tilt <= np.deg2rad(10.), "xy_speed_le_0.1": speed <= .1,
                  "angular_speed_le_0.5": omega <= .5, "both_wheels_ge_1n": both_wheels,
                  "nonwheel_weight_le_5percent": nonwheel_fraction <= .05}
    ready = np.logical_and.reduce(list(conditions.values()))
    if not np.array_equal(ready, arrays["ready"]):
        raise ValueError("独立真实ready复算与记录不一致")
    event_reviews = []
    for event in events:
        required = 50 if event["from"] == "RECOVERY" and event["to"] == "TRANSFER" else 100 if event["from"] == "WALK_STAND" and event["to"] == "WALK" else 0
        if not required:
            continue
        env, end = event["environment"], event["frame_id"] - 1
        start = end - required + 1
        misses = []
        for row in range(start, end + 1):
            if ready[row, env]:
                continue
            misses.append({"frame_id": row + 1, "time_s": float(arrays["time_s"][row, env]),
                           "failed_conditions": [name for name, mask in conditions.items() if not mask[row, env]],
                           "true_height_m": float(height[row, env]), "true_tilt_deg": float(np.rad2deg(tilt[row, env])),
                           "true_xy_speed_m_s": float(speed[row, env]), "true_angular_speed_rad_s": float(omega[row, env]),
                           "true_wheel_upward_force_n": upward[row, env, wheels].tolist(),
                           "true_nonwheel_weight_fraction": float(nonwheel_fraction[row, env]),
                           "estimated_height_m": float(arrays["estimated_height"][row, env]),
                           "estimated_xy_speed_m_s": float(arrays["estimated_xy_speed"][row, env]),
                           "estimated_ready": bool(arrays["estimated_ready"][row, env])})
        consecutive = 0
        cursor = end
        while cursor >= 0 and ready[cursor, env]:
            consecutive += 1
            cursor -= 1
        old_event = next(e for e in [json.loads(line) for line in (baseline / "events.jsonl").read_text(encoding="utf-8").splitlines() if line]
                         if e["environment"] == env and e["from"] == event["from"] and e["to"] == event["to"])
        event_reviews.append({"environment": env, "transition": event["from"] + "->" + event["to"],
                              "frame_id": event["frame_id"], "time_s": float(arrays["time_s"][end, env]),
                              "required_continuous_true_steps": required, "continuous_true_ready_steps_at_event": consecutive,
                              "true_ready_at_event": bool(ready[end, env]),
                              "true_height_at_event_m": float(height[end, env]),
                              "true_xy_speed_at_event_m_s": float(speed[end, env]),
                              "true_both_wheels_at_event": bool(both_wheels[end, env]),
                              "true_nonwheel_fraction_at_event": float(nonwheel_fraction[end, env]),
                              "baseline_event_frame": old_event["frame_id"],
                              "delta_vs_baseline_event_steps": event["frame_id"] - old_event["frame_id"],
                              "continuous_requirement_passed": len(misses) == 0,
                              "missing_ready_frames": misses})
    error = arrays["estimated_height"] - height
    false_ready = arrays["estimated_ready"] & ~ready
    fail_counts = {name: int((false_ready & ~mask).sum()) for name, mask in conditions.items()}
    phase_fail_counts = {}
    for phase_id, phase_name in enumerate(("RECOVERY", "TRANSFER", "WALK_STAND", "WALK", "DONE", "FAILED")):
        selected = false_ready & (arrays["phase"] == phase_id)
        phase_fail_counts[phase_name] = {"false_ready_samples": int(selected.sum()),
                                        "conditions": {name: int((selected & ~mask).sum()) for name, mask in conditions.items()}}
    failed_segments = []
    for new_case, old_case in zip(summary["walking_checks"], old_summary["walking_checks"], strict=True):
        for segment_index, (new, old) in enumerate(zip(new_case["segments"], old_case["segments"], strict=True)):
            if new["passed"] and old["passed"]:
                continue
            failed_segments.append({"environment": new_case["environment"], "segment_index": segment_index,
                                    "start_s": new["start_s"], "end_s": new["end_s"],
                                    "new_stopped_xy_speed_rms_m_s": new["stopped_xy_speed_rms_m_s"],
                                    "old_stopped_xy_speed_rms_m_s": old["stopped_xy_speed_rms_m_s"],
                                    "new_passed": new["passed"], "old_passed": old["passed"],
                                    "new_steady_height_error_m": new["steady_height_error_m"],
                                    "new_both_wheels_support_fraction": new["both_wheels_support_fraction"],
                                    "new_nonwheel_weight_fraction_mean": new["nonwheel_weight_fraction_mean"]})
    result = {"source_directory": str(directory.resolve()), "baseline_directory": str(baseline.resolve()),
              "sources": {name: digest(directory / name) for name in ("transitions.npz", "events.jsonl", "initial_state.json", "summary.json")},
              "events": event_reviews, "events_true_ready_at_event": sum(e["true_ready_at_event"] for e in event_reviews),
              "events_continuous_requirement_passed": sum(e["continuous_requirement_passed"] for e in event_reviews),
              "height_error_all_m": distribution(error), "height_error_both_wheel_support_m": distribution(error[both_wheels]),
              "false_estimated_ready_samples": int(false_ready.sum()), "false_estimated_ready_conditions": fail_counts,
              "false_estimated_ready_by_phase": phase_fail_counts,
              "failed_segment_comparison": failed_segments,
              "stage_done_count": sum(case["phase"] == "DONE" for case in summary["cases"]),
              "walking_quality_pass_count": sum(case["walking_passed"] for case in summary["cases"]),
              "accepted": summary["accepted"], "sensor_event_audit_passed": summary["sensor_event_audit_passed"]}
    (directory / "independent_sensor_event_review.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in ("sources", "events")}, ensure_ascii=False))
    for event in event_reviews:
        if not event["continuous_requirement_passed"]:
            print(json.dumps(event, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    review(args.directory, args.baseline)
