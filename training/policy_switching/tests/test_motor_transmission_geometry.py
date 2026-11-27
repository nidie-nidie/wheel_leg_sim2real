from pathlib import Path
import json

import numpy as np
import pytest

from policy_switching.motor_transmission import MOTOR_JOINTS, VIRTUAL_JOINTS, MotorTransmission
from policy_switching.motor_transmission.verify_geometry import _circle_failure_probes


ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
RECORDING = ARTIFACTS / "switch_common_nonwheel60_mujoco_all8_20261123_a"
MODEL = RECORDING / "models/environment_00/model.xml"


def _real_samples():
    initial = json.loads((RECORDING / "initial_state.json").read_text(encoding="utf-8"))
    names = initial["joint_names"]
    with np.load(RECORDING / "transitions.npz", allow_pickle=False) as source:
        positions = source["joint_position"]
        velocities = source["joint_velocity"]
    selection = np.linspace(0, len(positions) - 1, 24, dtype=int)
    motor = [names.index(name) for name in MOTOR_JOINTS]
    virtual = [names.index(name) for name in VIRTUAL_JOINTS]
    return (positions[selection][..., motor].reshape(-1, 4),
            velocities[selection][..., motor].reshape(-1, 4),
            positions[selection][..., virtual].reshape(-1, 4))


def test_real_recording_matches_both_knee_coordinates():
    transmission = MotorTransmission.from_mjcf(MODEL)
    motor_q, _, actual_q = _real_samples()
    predicted, _ = transmission.forward(motor_q)
    error = np.arctan2(np.sin(predicted - actual_q), np.cos(predicted - actual_q))
    np.testing.assert_allclose(error[:, [0, 2]], 0., atol=1e-12, rtol=0)
    assert np.max(np.abs(error[:, [1, 3]])) < .01


def test_analytic_derivative_matches_independent_position_difference():
    transmission = MotorTransmission.from_mjcf(MODEL)
    motor_q, _, _ = _real_samples()
    _, jacobian = transmission.forward(motor_q)
    for column in range(4):
        delta = np.zeros_like(motor_q)
        delta[:, column] = 1e-6
        plus, _ = transmission.forward(motor_q + delta)
        minus, _ = transmission.forward(motor_q - delta)
        difference = np.arctan2(np.sin(plus - minus), np.cos(plus - minus)) / 2e-6
        np.testing.assert_allclose(jacobian[:, :, column], difference, atol=1e-6, rtol=0)


def test_velocity_and_torque_preserve_virtual_work_for_real_motion():
    transmission = MotorTransmission.from_mjcf(MODEL)
    motor_q, motor_dq, _ = _real_samples()
    virtual_torque = np.tile([.17, -.23, -.19, .11], (len(motor_q), 1))
    virtual_dq = transmission.velocity(motor_q, motor_dq)
    motor_torque = transmission.map_torque(motor_q, virtual_torque)
    np.testing.assert_allclose(np.einsum("ni,ni->n", virtual_dq, virtual_torque),
                               np.einsum("ni,ni->n", motor_dq, motor_torque), atol=1e-12, rtol=0)


def test_actual_link_radii_reject_tangency_and_unreachable_intersections():
    assert _circle_failure_probes(MotorTransmission.from_mjcf(MODEL))["passed"]


def test_input_shape_and_nonfinite_values_fail():
    transmission = MotorTransmission.from_mjcf(MODEL)
    with pytest.raises(ValueError, match=r"\[N,4\]"):
        transmission.forward(np.zeros(4))
    with pytest.raises(ValueError, match="非有限"):
        transmission.forward(np.array([[0., 0., np.nan, 0.]]))
