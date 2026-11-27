import argparse
import ctypes as ct
import json
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dreamwaq_supermimic_official/src"))
from policy_switching.training.mapped_control import TorchTransmissionGeometry
from policy_switching.sensor_estimation import ImuEncoderEstimator, SensorReadings
from policy_switching.contracts import JOINTS
from supermimic_isaac.mit_velocity_response import MitVelocityResponse
from university_reproduction.evaluation.observations import Observations
from export_bundle import file_record, read_json, verify_record, write_json


TRAJECTORY = Path("R:/wheel_leg_rl_runs/fudan_closed_chain_replay_20261126_c/mujoco_fudan_switch/trajectory.npz")
GEOMETRY = ROOT / "policy_switching/artifacts/switch_common_nonwheel60_mujoco_all8_20261123_a/models/environment_00/model.xml"
FLOATS = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


def floats(value):
    return np.ascontiguousarray(value, dtype=np.float32)


def compare(actual, expected, tolerance, unit):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Comparison shape or finite check failed")
    error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    index = np.unravel_index(int(error.argmax()), error.shape)
    return {"max_absolute_error": float(error.max()), "mean_absolute_error": float(error.mean()),
            "maximum_index": list(map(int, index)), "actual_at_maximum": float(actual[index]),
            "expected_at_maximum": float(expected[index]), "atol": tolerance, "rtol": 0.0,
            "unit": unit, "passed": bool(np.all(error <= tolerance)), "elements": error.size}


def configure_library(path):
    dll = ct.CDLL(str(path))
    dll.numeric_geometry.argtypes = [FLOATS, FLOATS]
    dll.numeric_geometry.restype = ct.c_int
    dll.numeric_response_size.restype = ct.c_size_t
    dll.numeric_prime.argtypes = [ct.c_void_p, FLOATS]
    dll.numeric_prime.restype = ct.c_int
    dll.numeric_response.argtypes = [ct.c_void_p, FLOATS, FLOATS, FLOATS, FLOATS]
    dll.numeric_response.restype = ct.c_int
    dll.numeric_observation_size.restype = ct.c_size_t
    dll.numeric_observation_init.argtypes = [ct.c_void_p, FLOATS]
    dll.numeric_observation_init.restype = ct.c_int
    dll.numeric_observation.argtypes = [ct.c_void_p, ct.c_uint32, FLOATS, FLOATS, FLOATS, FLOATS, FLOATS, ct.c_void_p, FLOATS]
    dll.numeric_observation.restype = ct.c_int
    dll.numeric_estimate.argtypes = [ct.c_void_p, ct.c_size_t, FLOATS, FLOATS, FLOATS, FLOATS, FLOATS]
    dll.numeric_estimate.restype = ct.c_int
    return dll


def checked(code, label):
    if code:
        raise RuntimeError(label + " returned H723Result=" + str(code))


def quaternion_matrix(node):
    q = np.fromstring(node.get("quat", "1 0 0 0"), sep=" ")
    w, x, y, z = q / np.linalg.norm(q)
    return np.asarray([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                       [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                       [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def source_estimator():
    xml = ET.parse(GEOMETRY).getroot()
    names = ("base_link", "jIO", "jOP", "jwheel_left", "jAG", "jGH", "jwheel_right")
    bodies = {name: xml.find(".//body[@name='" + name + "']") for name in names}
    reference = read_json(ROOT / "university_reproduction/common/reference_geometry.json")
    com = reference["source_body_mass_properties"]["/wheel_leg_urdf4/base_link"]["center_of_mass_m"]
    colliders = {}
    for name, body in bodies.items():
        geometries = [row for row in body.findall("geom") if row.get("group") == "3"]
        if len(geometries) != 1:
            raise ValueError("Current XML collider ambiguity " + name)
        geometry = geometries[0]
        mesh = xml.find("asset/mesh[@name='" + geometry.get("mesh") + "']")
        points = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
        colliders[name] = points @ quaternion_matrix(geometry).T + np.fromstring(geometry.get("pos", "0 0 0"), sep=" ")
    chains = []
    for sequence in (("jIO", "jOP", "jwheel_left"), ("jAG", "jGH", "jwheel_right")):
        joints = []
        for name in sequence:
            body = bodies[name]
            joint = body.find("joint")
            position = np.fromstring(joint.get("pos", "0 0 0"), sep=" ")
            if np.any(position):
                raise ValueError("Independent current-XML adapter requires zero child joint offset")
            joints.append({"name": name, "position_parent": np.fromstring(body.get("pos", "0 0 0"), sep=" ").tolist(),
                           "rotation_parent": quaternion_matrix(body).tolist(), "position_child": [0., 0., 0.],
                           "rotation_child": np.eye(3).tolist(), "axis": np.fromstring(joint.get("axis"), sep=" ").tolist()})
        axis = np.asarray(joints[-1]["axis"])
        vertices = colliders[sequence[-1]]
        axial = vertices @ axis
        radial = np.linalg.norm(vertices - axial[:, None] * axis, axis=1)
        chains.append({"joints": joints, "wheel_axial_radial_m": np.unique(np.c_[axial, radial], axis=0).tolist()})
    estimator = object.__new__(ImuEncoderEstimator)
    estimator.geometry = {"chains": chains, "known_colliders": [{"body_name": name, "vertices": colliders[name].tolist()} for name in ("base_link", "jIO", "jOP", "jAG", "jGH")]}
    estimator.com = np.asarray(com)
    return estimator


def check(args):
    args.output.mkdir(parents=True, exist_ok=False)
    manifest_path = args.build_manifest or args.library.parent / "build_manifest.json"
    manifest = read_json(manifest_path)
    if manifest["schema"] != "H723NumericBuildV1" or manifest["completed"] is not True:
        raise ValueError("Successful numeric build SHA manifest required")
    if Path(verify_record(manifest["library"])["path"]).resolve() != args.library.resolve():
        raise ValueError("Numeric build manifest belongs to a different library")
    expected = {path.resolve() for path in (ROOT / "sim2real_h723/include").rglob("*.h")}
    expected.update(ROOT / ("sim2real_h723/src/" + name + ".c") for name in
                    ("h723_geometry", "h723_response", "h723_observation", "h723_controller", "h723_estimator", "h723_health"))
    expected.update(ROOT / ("sim2real_h723/" + name) for name in ("tests/test_numeric.c", "tests/numeric_ffi.c", "tools/build_numeric.ps1"))
    verified = {Path(verify_record(record)["path"]).resolve() for record in manifest["inputs"]}
    if not expected.issubset(verified) or any(command["exit_code"] for command in manifest["commands"]):
        raise ValueError("Numeric build manifest omits production inputs or has failed commands")
    for record in manifest["toolchain"].values():
        verify_record(record)
    for command in manifest["commands"]:
        verify_record(command["log"])
    dll = configure_library(args.library)
    trajectory = np.load(args.trajectory, allow_pickle=False)
    steps = args.control_steps
    if not (trajectory["mapping_recorded"][:steps, 0].all() and trajectory["recorded"][:steps, 0].all() and not trajectory["padding_mask"][:steps, 0].any()):
        raise ValueError("Requested continuous real mapping prefix is not fully recorded")
    q = floats(trajectory["mapping_motor_position"][:steps, 0].reshape(-1, 6))
    dq = floats(trajectory["mapping_motor_velocity"][:steps, 0].reshape(-1, 6))
    targets = floats(np.repeat(trajectory["applied_targets"][:steps, 0], 4, axis=0))
    geometry = TorchTransmissionGeometry(device="cpu")
    virtual, jacobians = [], []
    c_geometry = []
    for position in q:
        value, derivative = geometry.forward(torch.from_numpy(position[None, :4].copy()))
        virtual.append(value.numpy()[0])
        jacobians.append(derivative.numpy()[0])
        result = np.empty(20, dtype=np.float32)
        checked(dll.numeric_geometry(floats(position[:4]), result), "geometry")
        c_geometry.append(result)
    virtual, jacobians, c_geometry = np.asarray(virtual), np.asarray(jacobians), np.asarray(c_geometry)
    virtual_q = q.copy()
    virtual_q[:, :4] = virtual
    virtual_dq = dq.copy()
    virtual_dq[:, :4] = np.einsum("nij,nj->ni", jacobians, dq[:, :4])
    report = {"schema": "H723NumericProductionComparisonV1", "inputs": {"trajectory": file_record(args.trajectory),
              "library": file_record(args.library), "geometry": file_record(GEOMETRY),
              "sensor_geometry": file_record(args.blob), "build_manifest": file_record(manifest_path),
              "check_implementation": file_record(Path(__file__))}, "real_environment": 0, "control_steps": steps,
              "response_steps": len(q), "response_dt_s": .005, "policy_dt_s": .02,
              "geometry_tolerance_source": "fudan_closed_chain_replay/geometry.py runtime_readback_comparison atol=1e-5",
              "checks": {}, "hardware_verified": False, "original_recording_response_state_assumed_identical": False,
              "response_comparison": "fresh C and original production Python instances primed once from the same first real virtual state; same real command and feedback stream"}
    report["checks"]["geometry_virtual_position"] = compare(c_geometry[:, :4], virtual, 1e-5, "rad")
    report["checks"]["geometry_jacobian"] = compare(c_geometry[:, 4:].reshape(-1, 4, 4), jacobians, 1e-5, "rad_per_rad")
    response = MitVelocityResponse(1, device="cpu")
    response.prime(torch.from_numpy(virtual_q[:1].copy()))
    c_state = ct.create_string_buffer(dll.numeric_response_size())
    checked(dll.numeric_prime(c_state, floats(virtual_q[0])), "response prime")
    c_response, source_response = [], []
    for target, position, velocity in zip(targets, virtual_q, virtual_dq):
        result = np.empty(18, dtype=np.float32)
        checked(dll.numeric_response(c_state, target, position, velocity, result), "response")
        effort = response.compute(torch.from_numpy(target[None].copy()), torch.from_numpy(position[None].copy()), torch.from_numpy(velocity[None].copy()))
        c_response.append(result)
        source_response.append(np.concatenate([response.last_quantized_targets.numpy()[0], response.last_delayed_targets.numpy()[0], effort.numpy()[0]]))
    c_response, source_response = np.asarray(c_response), np.asarray(source_response)
    report["checks"]["response_quantized_legs"] = compare(c_response[:, :4], source_response[:, :4], 0., "rad")
    report["checks"]["response_quantized_wheels"] = compare(c_response[:, 4:6], source_response[:, 4:6], 0., "rad_per_s")
    report["checks"]["response_delayed_legs"] = compare(c_response[:, 6:10], source_response[:, 6:10], 1e-5, "rad")
    report["checks"]["response_delayed_wheels"] = compare(c_response[:, 10:12], source_response[:, 10:12], 1e-5, "rad_per_s")
    report["checks"]["response_effort"] = compare(c_response[:, 12:], source_response[:, 12:], 1e-5, "Nm")
    initial = np.load(args.trajectory.parent / "initial.npz", allow_pickle=False)
    control_gyro = floats(np.concatenate([initial["state_angular_velocity"][:1], trajectory["angular_velocity"][:steps-1, 0]]))
    control_gravity = floats(trajectory["recovery_history"][:steps, 0, -19:-16])
    gyro = floats(np.c_[control_gyro[:, 1], -control_gyro[:, 0], control_gyro[:, 2]])
    gravity = floats(np.c_[control_gravity[:, 1], -control_gravity[:, 0], control_gravity[:, 2]])
    report["frame_contract"] = {"c_sensor_imu": "USD_base_link_geometry_frame", "estimator": "USD_base_link_geometry_frame",
                                "actor_imu": "control_frame_R_control_from_usd", "R_control_from_usd": [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
                                "c_sensor_wheel_velocity": "native_axis", "actor_wheel_velocity_signs": [1, -1]}
    sources = {task: read_json(args.models / "fudan" / task / "export.json") for task in ("walking", "recovery")}
    refs = floats(np.concatenate([sources["recovery"]["action_reference_rad"], sources["recovery"]["observation_reference_rad"],
                                 sources["walking"]["action_reference_rad"], sources["walking"]["observation_reference_rad"]]))
    c_observation = ct.create_string_buffer(dll.numeric_observation_size())
    checked(dll.numeric_observation_init(c_observation, refs), "observation init")
    observations = Observations(1, refs[:4], refs[8:12], "cpu", recovery_observation_reference=refs[4:8], walking_observation_reference=refs[12:])
    c_histories, source_histories = [], []
    for frame in range(steps):
        position, velocity = virtual_q[frame*4], virtual_dq[frame*4]
        actor_velocity = velocity.copy()
        actor_velocity[5] *= -1
        state = {"angular_velocity": torch.from_numpy(control_gyro[frame:frame+1].copy()), "projected_gravity": torch.from_numpy(control_gravity[frame:frame+1].copy()),
                 "joint_position": torch.from_numpy(position[None].copy()), "joint_velocity": torch.from_numpy(actor_velocity[None])}
        command = floats(trajectory["command"][frame, 0])
        previous = None if frame == 0 else floats(trajectory["applied_targets"][frame-1, 0])
        inputs = observations.observe(frame, state, torch.from_numpy(command[None].copy()), None if previous is None else torch.from_numpy(previous[None].copy()))
        result = np.empty(235, dtype=np.float32)
        checked(dll.numeric_observation(c_observation, frame, floats(position[:4]), velocity, gyro[frame], gravity[frame], command,
                    None if previous is None else ct.c_void_p(previous.ctypes.data), result), "observation update")
        c_histories.append(result)
        source_histories.append(np.r_[inputs.recovery.numpy()[0], inputs.walking.numpy()[0]])
    c_histories, source_histories = np.asarray(c_histories), np.asarray(source_histories)
    report["checks"]["recovery_observation_history"] = compare(c_histories[:, :110], source_histories[:, :110], 1e-5, "normalized_actor_input")
    report["checks"]["walking_observation_history"] = compare(c_histories[:, 110:], source_histories[:, 110:], 1e-5, "normalized_actor_input")
    estimator = source_estimator()
    blob = args.blob.read_bytes()
    c_blob = ct.create_string_buffer(blob)
    c_estimates, source_estimates = [], []
    for frame in range(steps):
        position, velocity = virtual_q[frame*4], virtual_dq[frame*4]
        result = np.empty(10, dtype=np.float32)
        checked(dll.numeric_estimate(c_blob, len(blob), position, velocity, gravity[frame], gyro[frame], result), "estimator")
        readings = SensorReadings(JOINTS, position[None], velocity[None], gravity[frame:frame+1], gyro[frame:frame+1])
        expected = estimator.estimate(readings)
        source_estimates.append([expected[key][0] for key in ("height", "tilt", "xy_speed", "angular_speed", "wheel_height_difference", "known_nonwheel_clearance", "velocity_disagreement")] + [True, expected["support_geometry_consistent"][0], expected["ready"][0]])
        c_estimates.append(result)
    c_estimates, source_estimates = np.asarray(c_estimates), np.asarray(source_estimates)
    units = ("m", "rad", "m_per_s", "rad_per_s", "m", "m", "m_per_s")
    for index, (name, unit) in enumerate(zip(("height", "tilt", "speed", "angular_speed", "height_difference", "nonwheel_clearance", "velocity_disagreement"), units)):
        report["checks"]["estimator_" + name] = compare(c_estimates[:, index], source_estimates[:, index], 1e-5, unit)
    report["checks"]["estimator_validity_gates"] = compare(c_estimates[:, 7:], source_estimates[:, 7:], 0., "boolean")
    invalid = q[0, :4].copy()
    invalid[0] = np.nan
    output = np.full(20, 123., dtype=np.float32)
    code = dll.numeric_geometry(invalid, output)
    state_before = bytes(c_state)
    bad_target = targets[0].copy()
    bad_target[0] = np.nan
    response_output = np.full(18, 123., dtype=np.float32)
    response_code = dll.numeric_response(c_state, bad_target, virtual_q[0], virtual_dq[0], response_output)
    report["checks"]["nonfinite_rejected_without_partial_state"] = {"passed": bool(code == 2 and np.all(output == 123.) and response_code == 2 and bytes(c_state) == state_before and np.all(response_output == 123.)), "geometry_code": code, "response_code": response_code}
    report["sources"] = {name: file_record(ROOT / name) for name in (
        "sim2real_h723/src/h723_geometry.c", "sim2real_h723/src/h723_response.c", "sim2real_h723/src/h723_observation.c",
        "sim2real_h723/src/h723_controller.c", "sim2real_h723/src/h723_estimator.c", "sim2real_h723/tests/numeric_ffi.c",
        "policy_switching/training/mapped_control.py", "policy_switching/sensor_estimation.py",
        "dreamwaq_supermimic_official/src/supermimic_isaac/mit_velocity_response.py", "university_reproduction/evaluation/observations.py")}
    np.savez_compressed(args.output / "comparisons.npz", motor_q=q, motor_dq=dq, virtual_q=virtual_q, virtual_dq=virtual_dq,
                        targets=targets, c_geometry=c_geometry, source_jacobians=jacobians, c_response=c_response,
                        source_response=source_response, c_histories=c_histories, source_histories=source_histories,
                        c_estimates=c_estimates, source_estimates=source_estimates)
    report["comparison_arrays"] = file_record(args.output / "comparisons.npz")
    report["passed"] = all(row["passed"] for row in report["checks"].values())
    write_json(args.output / "numeric_comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Compare real-recording inputs through actual H723 production C and original Python implementations, without physical simulation")
    parser.add_argument("--library", type=Path, default=ROOT / "sim2real_h723/build/numeric/numeric.dll")
    parser.add_argument("--build-manifest", type=Path)
    parser.add_argument("--trajectory", type=Path, default=TRAJECTORY)
    parser.add_argument("--blob", type=Path, default=ROOT / "sim2real_h723/assets/sensor_geometry.bin")
    parser.add_argument("--models", type=Path, default=ROOT / "sim2real_h723/models/export_20261127_d")
    parser.add_argument("--control-steps", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.control_steps < 1 or args.output.exists():
        parser.error("Positive prefix and a fresh evidence directory required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        result = check(args)
    except Exception as error:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "failure.json", {"error": str(error), "type": type(error).__name__, "traceback": traceback.format_exc(), "hardware_touched": False})
        raise
    print(json.dumps({"passed": result["passed"], "checks": result["checks"]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
