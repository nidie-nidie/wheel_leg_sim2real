import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation

from policy_switching.audit_results import check_parameter_readback, checkpoint_effort, source_ids
from policy_switching.contracts import digest, write_json


ACTOR_SHA = "271753c1364ae7ab26ce8b8abd5f8671926ccc6cf0d23601ecac46eae87d4691"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def review(path):
    manifest = read_json(path / "manifest.json")
    summary = read_json(path / "summary.json")
    initial = read_json(path / "initial_state.json")
    parameters = read_json(path / "parameters.json")
    audit = read_json(path / "physical_contract_audit.json")
    with np.load(path / "transitions.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    for name in ("walking", "walking_checkpoint", "recovery"):
        identity = manifest["policies"][name]
        assert digest(identity["path"]) == identity["sha256"]
        assert Path(identity["path"]).stat().st_size == identity["bytes"]
    assert manifest["policies"]["walking"]["sha256"] == ACTOR_SHA
    assert manifest["pose_ids"] == manifest["source_environment_ids"]
    count = len(manifest["pose_ids"])
    assert all(np.isfinite(arrays[name]).all() for name in
               ("root_link_pose_w", "joint_position", "joint_velocity", "action"))
    np.testing.assert_allclose(arrays["previous_action"], arrays["action"], atol=1e-6)
    wheels = [initial["body_names"].index(name) for name in ("jwheel_left", "jwheel_right")]
    cases = []
    for env in range(count):
        phases = arrays["phase"][:, env]
        assert np.all(np.diff(phases) >= 0)
        assert arrays["phase_after"][-1, env] == 4
        assert np.allclose(np.diff(arrays["time_s"][:, env]), .02, atol=1e-7)
        transfer = np.flatnonzero(phases == 1)
        assert len(transfer) == 25
        weights = arrays["transfer_weight"][transfer, env, None]
        np.testing.assert_allclose(weights[:, 0], np.arange(1, 26) / 25)
        expected_action = ((1 - weights) * arrays["recovery_action"][transfer, env]
                           + weights * arrays["walking_action"][transfer, env])
        np.testing.assert_allclose(arrays["action"][transfer, env], expected_action, atol=1e-6)
        walking = np.flatnonzero(phases == 3)
        assert len(walking) == 1000 and np.all(np.diff(walking) == 1)
        segments, start = [], 0
        for index, (end_s, command) in enumerate(manifest["schedule"]):
            end = round(end_s / .02)
            rows = walking[start:end]
            steady = rows[len(rows) // 2:]
            position = arrays["root_com_position_w"][rows, env]
            quaternion = arrays["root_link_pose_w"][rows, env, 3:7]
            forward = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]]).apply([0., -1., 0.])
            heading = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
            displacement = float((position[-1, :2] - position[0, :2]) @ forward[0, :2]
                                 / np.linalg.norm(forward[0, :2]))
            yaw = float(heading[-1] - heading[0])
            height = float(np.mean(np.abs(arrays["root_com_position_w"][steady, env, 2]
                                         - arrays["origin_w"][steady, env, 2] - command[2])))
            force = np.maximum(arrays["contact_force_w"][steady, env, :, 2], 0.)
            support = float(np.mean(np.all(force[:, wheels] >= 1., axis=1)))
            nonwheel = float(np.mean((force.sum(axis=1) - force[:, wheels].sum(axis=1))
                                    / (arrays["total_mass_kg"][steady, env] * 9.81)))
            stopped = command[0] == 0 and command[1] == 0
            velocity = arrays["root_com_velocity_w"][steady, env, :2]
            speed = float(np.sqrt(np.mean(np.sum(velocity ** 2, axis=1)))) if stopped else None
            checks = {"direction_passed": command[0] == 0 or np.sign(command[0]) * displacement > .3,
                      "turning_passed": command[1] == 0 or np.sign(command[1]) * yaw > .2,
                      "height_passed": height <= .02, "wheel_support_passed": support >= .95,
                      "nonwheel_support_passed": nonwheel <= .05,
                      "stopped_speed_passed": not stopped or speed <= .1}
            values = {"forward_displacement_m": displacement, "yaw_change_rad": yaw,
                      "steady_height_error_m": height, "both_wheels_support_fraction": support,
                      "nonwheel_weight_fraction_mean": nonwheel}
            saved = summary["walking_checks"][env]["segments"][index]
            for name, value in values.items():
                np.testing.assert_allclose(value, saved[name], atol=2e-6, rtol=1e-5)
            if stopped:
                np.testing.assert_allclose(speed, saved["stopped_xy_speed_rms_m_s"], atol=2e-6)
            assert all(bool(value) == saved[name] for name, value in checks.items())
            passed = all(checks.values())
            assert passed == saved["passed"]
            segments.append({"segment": index + 1, **values, "stopped_xy_speed_rms_m_s": speed,
                             **{name: bool(value) for name, value in checks.items()}, "passed": passed})
            start = end
        cases.append({"pose_id": manifest["pose_ids"][env],
                      "source_environment_id": manifest["source_environment_ids"][env],
                      "phase_control_steps": {str(value): int(np.sum(phases == value))
                                              for value in np.unique(phases)},
                      "segments": segments, "passed": all(s["passed"] for s in segments)})
        assert cases[-1]["passed"] == summary["cases"][env]["walking_passed"]

    ids = source_ids(parameters["joint_limit_and_effort_contract"])
    assert list(ids) == manifest["source_environment_ids"]
    caps, source = checkpoint_effort(ids)
    limits = check_parameter_readback(parameters, parameters["backend"], caps,
                                     ids,
                                     tuple(parameters["joint_limit_and_effort_contract"]["joint_names"]))
    for readback in audit["limits_and_effort_unchanged_readbacks"]:
        file = Path(readback["path"])
        assert digest(file) == readback["sha256"]
        actual = check_parameter_readback(read_json(file), parameters["backend"], caps,
                                         ids,
                                         tuple(parameters["joint_limit_and_effort_contract"]["joint_names"]))
        np.testing.assert_array_equal(actual, limits)
    largest, samples = np.zeros_like(caps), np.zeros(count, dtype=int)
    step = 0
    with (path / "substeps.jsonl").open(encoding="utf-8") as stream:
        for step, line in enumerate(stream, 1):
            row = json.loads(line)
            assert row["frame_id"] == step
            if "reset_counts_unchanged" in row:
                assert row["reset_counts_unchanged"] is True
                assert row["physics_state_written_after_initialization"] is False
            if "source_effort_limits_nm" in row:
                np.testing.assert_allclose(row["source_effort_limits_nm"], caps)
            for env in range(count):
                torque = (np.asarray(row["applied_motor_torque_nm"][env]) if "applied_motor_torque_nm" in row
                          else np.asarray([s["motor_torque_nm"] for s in row["substeps"][env]]))
                assert torque.ndim == 2 and torque.shape[1] == 6 and np.isfinite(torque).all()
                largest[env] = np.maximum(largest[env], np.abs(torque).max(axis=0))
                samples[env] += len(torque)
                assert arrays["physics_step"][step - 1, env] == samples[env]
    assert step == len(arrays["phase"]) == audit["transition_rows_verified"]
    assert np.all(largest <= caps + 1e-5)
    np.testing.assert_allclose(largest, audit["largest_actual_motor_torque_nm"])
    np.testing.assert_array_equal(samples, audit["physics_samples_per_environment"])
    for key, file in (("source_parameters_sha256", "parameters.json"),
                      ("transitions_sha256", "transitions.npz"), ("substeps_sha256", "substeps.jsonl")):
        assert digest(path / file) == audit[key]
    assert audit["limit_and_effort_contract_passed"]
    reader = imageio.get_reader(str(path / "video.mp4"))
    metadata = reader.get_meta_data()
    frames = sum(1 for frame in reader)
    reader.close()
    assert frames == 1 + step // 2
    report = {"source": str(path), "scope": "fixed_pose_ids_paired_with_corresponding_source_environment_rows",
              "actor_sha256": ACTOR_SHA, "control_steps": step, "cases": cases,
              "physical_audit_independently_verified": True, "source_checkpoint_sha256": source["sha256"],
              "parameter_readbacks_verified": audit["parameter_readbacks_verified"],
              "maximum_actual_motor_excess_nm": float(np.maximum(largest - caps, 0.).max()),
              "physics_samples_per_environment": samples.tolist(), "video_decoded_frames": frames,
              "video_size": metadata["size"], "video_fps": metadata["fps"],
              "video_duration_s": metadata["duration"], "video_codec": metadata["codec"],
              "fixed_sample_passed_count": sum(c["passed"] for c in cases),
              "accepted": summary["accepted"]}
    write_json(path / "independent_review_20261123.json", report)
    print(json.dumps({key: report[key] for key in ("source", "fixed_sample_passed_count", "control_steps",
                     "parameter_readbacks_verified", "maximum_actual_motor_excess_nm", "video_decoded_frames", "accepted")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    for selected in parser.parse_args().paths:
        review(selected)
