from types import SimpleNamespace

import numpy as np
import pytest
import torch

from policy_switching.contracts import ALL_JOINTS, JOINTS, KNEE_LIMITS, NOMINAL_EFFORT, RECOVERY_RUN, WALKING_RUN, check_effort, check_limits
from policy_switching.observations import Histories, frames
from policy_switching.policies import PolicyPair


@pytest.fixture(scope="module")
def recorded():
    return np.load(RECOVERY_RUN / "video_1400_final/transitions.npz", allow_pickle=False)


def recovery_snapshot(recorded, index):
    return SimpleNamespace(frame_id=index, joint_names=tuple(recorded["joint_names"].tolist()),
        root_link_pose_w=recorded["root_state_wxyz"][index, :, :7],
        root_angular_velocity_w=recorded["root_state_wxyz"][index, :, 10:13],
        joint_position=recorded["joint_positions"][index], joint_velocity=recorded["joint_velocities"][index],
        previous_action=recorded["actions"][index])


def test_real_recovery_observation_and_history(recorded):
    history = Histories()
    largest = 0.
    checked = 0
    for index in range(len(recorded["valid"]) - 1):
        snapshot = recovery_snapshot(recorded, index)
        inputs = history.observe(snapshot, np.tile([0., 0., .2], (8, 1)))
        expected = recorded["policy_observation"][index + 1]
        valid = recorded["valid"][index] & recorded["valid"][index + 1]
        actual = inputs.recovery if index >= 4 else inputs.recovery[:, -22:]
        expected = expected if index >= 4 else expected[:, -22:]
        if valid.any():
            largest = max(largest, float(np.max(np.abs(actual[valid] - expected[valid]))))
            checked += int(valid.sum())
            np.testing.assert_allclose(actual[valid], expected[valid], atol=2e-5, rtol=0)
        assert history.observe(snapshot, inputs.command) is inputs
    assert checked > 500
    print(f"真实起身记录观测与五帧历史：{checked}个样本，最大误差{largest}")


def test_real_recovery_policy_output(recorded):
    policies = PolicyPair()
    for index in (0, 10, 30, 50):
        actual, _ = policies.act(recorded["policy_observation"][index], np.zeros((8, 125)))
        np.testing.assert_allclose(actual, recorded["policy_mean"][index], atol=2e-5, rtol=0)


def test_real_walking_observation(tmp_path):
    import subprocess
    import sys

    output = tmp_path / "walking_reference.npz"
    subprocess.run([sys.executable, "-m", "policy_switching.tests.walking_reference", str(output)], check=True)
    reference = np.load(output)
    data = np.load(WALKING_RUN / "video_20261121/trajectory.npz")
    for index in (0, 1, 10, 300, 499):
        state = data["current_state"][index]
        previous = np.zeros((8, 6)) if index == 0 else data["action"][index - 1]
        snapshot = SimpleNamespace(joint_names=ALL_JOINTS, root_link_pose_w=state[:, :7],
            root_angular_velocity_w=state[:, 36:39], joint_position=state[:, 7:33],
            joint_velocity=state[:, 39:65], previous_action=previous)
        command = data["command"][index]
        _, actual = frames(snapshot, command)
        expected = reference[str(index)]
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=0)


def test_hard_limits_and_actual_effort():
    bounds = np.tile([-np.inf, np.inf], (26, 1))
    for name, limits in zip(("jOP", "jGH"), KNEE_LIMITS):
        bounds[ALL_JOINTS.index(name)] = limits
    check_limits(ALL_JOINTS, bounds)
    with pytest.raises(ValueError):
        check_limits(tuple(name if name != "jOP" else "unknown" for name in ALL_JOINTS), bounds)
    wrong = bounds.copy()
    wrong[ALL_JOINTS.index("jIO")] = [-1., 1.]
    with pytest.raises(ValueError):
        check_limits(ALL_JOINTS, wrong)
    check_effort(NOMINAL_EFFORT * .97, NOMINAL_EFFORT * .97)
    with pytest.raises(AssertionError):
        check_effort(NOMINAL_EFFORT, NOMINAL_EFFORT * .97)
    with pytest.raises(ValueError):
        check_effort(NOMINAL_EFFORT * 1.05, NOMINAL_EFFORT * 1.05)
