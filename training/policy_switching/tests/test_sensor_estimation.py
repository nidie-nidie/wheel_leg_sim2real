from dataclasses import fields, replace
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from policy_switching.contracts import JOINTS, ROOT
from policy_switching.sensor_estimation import ImuEncoderEstimator, SensorReadings


RECORDINGS = (
    "switch_common_nonwheel60_isaac_all8_20261123_a",
    "switch_common_nonwheel60_mujoco_all8_20261123_a",
)


@pytest.fixture(scope="module", params=RECORDINGS)
def recorded_estimation(request):
    directory = ROOT / "policy_switching/artifacts" / request.param
    initial = json.loads((directory / "initial_state.json").read_text(encoding="utf-8"))
    with np.load(directory / "transitions.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in (
            "joint_position", "joint_velocity", "root_link_pose_w", "body_link_pose_w",
            "root_com_position_w", "root_com_velocity_w", "root_angular_velocity_w",
            "origin_w", "wheel_support", "nonwheel_support_n", "total_mass_kg", "phase",
        )}
    steps, count = arrays["joint_position"].shape[:2]
    assert steps > 1000 and count == 8
    rotation = Rotation.from_quat(
        arrays["root_link_pose_w"][..., [4, 5, 6, 3]].reshape(-1, 4)
    )
    encoder_ids = [initial["joint_names"].index(name) for name in JOINTS]
    readings = SensorReadings(
        JOINTS,
        arrays["joint_position"][..., encoder_ids].reshape(-1, 6),
        arrays["joint_velocity"][..., encoder_ids].reshape(-1, 6),
        rotation.inv().apply(np.tile([0., 0., -1.], (steps * count, 1))),
        rotation.inv().apply(arrays["root_angular_velocity_w"].reshape(-1, 3)),
    )
    estimator = ImuEncoderEstimator()
    return {
        "source": request.param, "initial": initial, "arrays": arrays,
        "readings": readings, "estimator": estimator,
        "estimate": estimator.estimate(readings), "rotation": rotation,
    }


def error_statistics(error):
    error = np.asarray(error)
    return {
        "samples": int(error.size),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "p95_absolute": float(np.percentile(np.abs(error), 95)),
        "maximum_absolute": float(np.max(np.abs(error))),
    }


def test_sensor_interface_contains_only_imu_and_encoders(recorded_estimation):
    assert tuple(entry.name for entry in fields(SensorReadings)) == (
        "encoder_names", "position_rad", "velocity_rad_s",
        "gravity_direction_base", "angular_velocity_base_rad_s",
    )
    assert recorded_estimation["readings"].encoder_names == JOINTS
    assert recorded_estimation["estimator"].identity["unknown_randomized_com"] is True


def test_four_leg_encoder_fk_matches_real_wheel_axes(recorded_estimation):
    case = recorded_estimation
    arrays = case["arrays"]
    root_position = arrays["root_link_pose_w"][..., :3].reshape(-1, 3)
    statistics = []
    for side, chain in enumerate(case["estimator"].geometry["chains"]):
        joint = chain["joints"][-1]
        body = case["initial"]["body_names"].index(joint["name"])
        poses = arrays["body_link_pose_w"][..., body, :].reshape(-1, 7)
        body_rotation = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
        axis_world = poses[:, :3] + body_rotation.apply(joint["position_child"])
        axis_base = case["rotation"].inv().apply(axis_world - root_position)
        difference = np.linalg.norm(
            axis_base - case["estimate"]["wheel_centers_base"][:, side], axis=1
        )
        assert float(difference.max()) < 1e-5
        statistics.append(error_statistics(difference))
    print(case["source"], "真实轮轴FK误差m", statistics)


def test_nominal_com_height_matches_real_supported_geometry(recorded_estimation):
    case = recorded_estimation
    arrays = case["arrays"]
    nominal_com_world = (
        arrays["root_link_pose_w"][..., :3].reshape(-1, 3)
        + case["rotation"].apply(case["estimator"].com)
    )
    nominal_height = nominal_com_world[:, 2] - arrays["origin_w"][..., 2].reshape(-1)
    supported = arrays["wheel_support"].reshape(-1)
    assert int(supported.sum()) > 8000
    error = case["estimate"]["height"] - nominal_height
    statistics = error_statistics(error[supported])
    assert statistics["rmse"] < .001
    # 实际随机COM的位置仅作为独立评测，不能用于校正估计器。
    actual_height = (arrays["root_com_position_w"][..., 2]
                     - arrays["origin_w"][..., 2]).reshape(-1)
    print(case["source"], "双轮支撑标称COM高度误差m", statistics,
          "实际随机COM误差m", error_statistics(
              (case["estimate"]["height"] - actual_height)[supported]))


def test_wheel_revolution_count_preserves_estimation(recorded_estimation):
    case = recorded_estimation
    # 对真实记录的轮编码器增加整圈，验证周期数学性质，不代表额外物理回放。
    ids = np.arange(0, len(case["readings"].position_rad), 37)
    readings = SensorReadings(
        JOINTS, case["readings"].position_rad[ids],
        case["readings"].velocity_rad_s[ids],
        case["readings"].gravity_direction_base[ids],
        case["readings"].angular_velocity_base_rad_s[ids],
    )
    expected = case["estimator"].estimate(readings)
    for direction in (-1., 1.):
        position = readings.position_rad.copy()
        position[:, 4:] += direction * 2. * np.pi
        actual = case["estimator"].estimate(replace(readings, position_rad=position))
        assert set(actual) == set(expected)
        for name in expected:
            np.testing.assert_allclose(actual[name], expected[name], atol=1e-11, rtol=0)


def test_rolling_velocity_agrees_with_real_stable_support(recorded_estimation):
    case = recorded_estimation
    arrays = case["arrays"]
    supported = arrays["wheel_support"].reshape(-1)
    nonwheel = arrays["nonwheel_support_n"].reshape(-1)
    weight = arrays["total_mass_kg"].reshape(-1) * 9.81
    angular_speed = np.linalg.norm(case["readings"].angular_velocity_base_rad_s, axis=1)
    # 使用真实接触及阶段选取评测子集，不把接触数据提供给估计器。
    stable = (supported & (nonwheel <= .05 * weight)
              & np.isin(arrays["phase"].reshape(-1), [2, 3, 4]) & (angular_speed <= .5))
    assert int(stable.sum()) > 7000
    actual_velocity = case["rotation"].inv().apply(
        arrays["root_com_velocity_w"].reshape(-1, 3)
    )
    up = -case["readings"].gravity_direction_base
    actual_velocity -= np.sum(actual_velocity * up, axis=1)[:, None] * up
    estimated_velocity = case["estimate"]["velocity_sides_base"].mean(axis=1)
    vector_error = np.linalg.norm(estimated_velocity - actual_velocity, axis=1)
    speed_error = case["estimate"]["xy_speed"] - np.linalg.norm(actual_velocity, axis=1)
    statistics = error_statistics(vector_error[stable])
    assert statistics["rmse"] < .04
    assert statistics["p95_absolute"] < .08
    print(case["source"], "真实稳定支撑水平速度向量误差m/s", statistics,
          "速度模长误差m/s", error_statistics(speed_error[stable]),
          "全部双轮支撑向量误差m/s", error_statistics(vector_error[supported]))
