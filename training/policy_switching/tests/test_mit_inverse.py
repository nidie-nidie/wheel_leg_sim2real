from pathlib import Path
import json
import math

import numpy as np
import pytest
import torch

from policy_switching.contracts import KNEE_LIMITS, REFERENCE
from policy_switching.motor_transmission.geometry import MotorTransmission
from policy_switching.training.mapped_control import DEFAULT_GEOMETRY, TorchTransmissionGeometry


RECORDING = Path(DEFAULT_GEOMETRY).parents[2]


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-5), (torch.float64, 1e-10)])
def test_full_real_mechanical_interval_round_trip(dtype, tolerance):
    source = MotorTransmission.from_mjcf(DEFAULT_GEOMETRY)
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=dtype)
    count = 8193
    hip = np.linspace(-4 * np.pi, 4 * np.pi, count)
    requested = np.column_stack((hip, np.linspace(*KNEE_LIMITS[0], count),
                                 hip[::-1], np.linspace(*KNEE_LIMITS[1], count)))
    reference = requested.copy()
    reference[:, 1] = reference[:, 0] - .6
    reference[:, 3] = reference[:, 2] - .6
    target, effective, projection = geometry.inverse(torch.tensor(requested, dtype=dtype),
                                                     torch.tensor(reference, dtype=dtype))
    readback, _ = source.forward(target.numpy().astype(np.float64))
    difference = readback - effective.numpy()
    np.testing.assert_allclose(np.arctan2(np.sin(difference), np.cos(difference)), 0., atol=tolerance, rtol=0.)
    assert projection.shape == (count, 4)
    assert projection.dtype == torch.bool
    assert not projection[:, [0, 2]].any()
    geometry.assert_assembly(target)


def test_reference_target_matches_real_mjcf_geometry():
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=torch.float64)
    target, effective, projection = geometry.inverse(torch.tensor(REFERENCE[None], dtype=torch.float64),
                                                     torch.zeros((1, 4), dtype=torch.float64))
    np.testing.assert_allclose(target.numpy(), [[.33367157, -.33366876774220167,
                                               .33367112, -.33366847840257696]], atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(effective.numpy(), REFERENCE[None])
    assert not projection.any()


def test_projection_only_changes_requested_knees_and_keeps_input():
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=torch.float64)
    requested = torch.tensor([[.2, -math.pi, .1, math.pi], [.4, 1., -.2, -1.]], dtype=torch.float64)
    original = requested.clone()
    target, effective, mask = geometry.inverse(requested, torch.zeros_like(requested))
    torch.testing.assert_close(requested, original, atol=0., rtol=0.)
    torch.testing.assert_close(effective[:, [0, 2]], requested[:, [0, 2]], atol=0., rtol=0.)
    np.testing.assert_allclose(effective[:, 1::2].numpy(),
                               [[KNEE_LIMITS[0, 0], KNEE_LIMITS[1, 1]],
                                [KNEE_LIMITS[0, 1], KNEE_LIMITS[1, 0]]], atol=1e-15, rtol=0.)
    assert mask.tolist() == [[False, True, False, True], [False, True, False, True]]
    readback, _ = geometry.forward(target)
    torch.testing.assert_close(readback, effective, atol=1e-10, rtol=0.)


def test_disabled_projection_keeps_geometrically_valid_current_angles():
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=torch.float64)
    requested = torch.tensor([[.2, -1.7, -.1, 1.7]], dtype=torch.float64)
    target, effective, mask = geometry.inverse(requested, torch.zeros_like(requested), project_limits=False)
    torch.testing.assert_close(effective, requested, atol=0., rtol=0.)
    assert not mask.any()
    geometry.assert_assembly(target)
    readback, _ = geometry.forward(target)
    torch.testing.assert_close(readback, requested, atol=1e-10, rtol=0.)


def test_target_outside_fixed_assembly_is_rejected_without_projection():
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=torch.float64)
    target = torch.tensor([[0., math.pi, 0., math.pi]], dtype=torch.float64)
    with pytest.raises(ValueError, match="固定装配支路"):
        geometry.inverse(target, torch.zeros_like(target), project_limits=False)


def test_real_link_circle_tangency_is_rejected():
    source = MotorTransmission.from_mjcf(DEFAULT_GEOMETRY)
    vectors = source.legs[0].vectors
    offset = vectors["IP"] - vectors["IL"]
    radius = np.linalg.norm(vectors["MK"] - vectors["ML"]) + np.linalg.norm(vectors["KN"])
    cosine = ((radius * radius - np.dot(offset, offset) - np.dot(vectors["PN"], vectors["PN"]))
              / (2 * np.linalg.norm(offset) * np.linalg.norm(vectors["PN"])))
    assert abs(cosine) <= 1.
    knee = math.acos(cosine) - math.atan2(vectors["PN"][1], vectors["PN"][0]) + math.atan2(offset[1], offset[0])
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=torch.float64)
    target = torch.tensor([[0., knee, 0., 0.]], dtype=torch.float64)
    with pytest.raises(ValueError, match="不可达或相切"):
        geometry.inverse(target, torch.zeros_like(target), project_limits=False)


def test_second_real_geometric_assembly_is_rejected():
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=torch.float64)
    alternate = torch.tensor([[.33367157, -2.990708853351401,
                               .33367112, -2.9907070431953997]], dtype=torch.float64)
    virtual, _ = geometry.forward(alternate)
    np.testing.assert_allclose(virtual.numpy(), REFERENCE[None], atol=1e-9, rtol=0.)
    with pytest.raises(ValueError, match="固定装配支路"):
        geometry.assert_assembly(alternate)


def test_assembly_matches_saved_real_motion_and_encoder_turns():
    initial = json.loads((RECORDING / "initial_state.json").read_text(encoding="utf-8"))
    names = initial["joint_names"]
    ids = [names.index(name) for name in ("jIO", "jIJ", "jAG", "jAB")]
    with np.load(RECORDING / "transitions.npz", allow_pickle=False) as recording:
        position = recording["joint_position"]
    selection = np.linspace(0, len(position) - 1, 32, dtype=int)
    actual = position[selection][..., ids].reshape(-1, 4)
    turns = np.asarray([2 * np.pi, -2 * np.pi, -4 * np.pi, 4 * np.pi])
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=torch.float64)
    geometry.assert_assembly(torch.tensor(actual, dtype=torch.float64))
    geometry.assert_assembly(torch.tensor(actual + turns, dtype=torch.float64))


def test_current_encoder_turn_count_keeps_targets_continuous():
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=torch.float64)
    hip = torch.linspace(-4 * math.pi, 4 * math.pi, 3001, dtype=torch.float64)
    requested = torch.stack((hip, torch.full_like(hip, REFERENCE[1]),
                             hip, torch.full_like(hip, REFERENCE[3])), dim=-1)
    relative_left = -.33366876774220167 - REFERENCE[0]
    relative_right = -.33366847840257696 - REFERENCE[2]
    expected = torch.stack((hip, hip + relative_left, hip, hip + relative_right), dim=-1)
    reference = expected - (hip[1] - hip[0])
    actual, _, _ = geometry.inverse(requested, reference)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0.)
    assert torch.diff(actual, dim=0).abs().max() < .01


def test_inverse_derivative_matches_real_forward_jacobian():
    source = MotorTransmission.from_mjcf(DEFAULT_GEOMETRY)
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=torch.float64)
    requested = torch.tensor(REFERENCE[None], dtype=torch.float64)
    reference = torch.zeros_like(requested)
    target, _, _ = geometry.inverse(requested, reference, project_limits=False)
    _, jacobian = source.forward(target.numpy())
    numeric = np.zeros((1, 4, 4))
    for column in range(4):
        difference = torch.zeros_like(requested)
        difference[:, column] = 1e-6
        plus, _, _ = geometry.inverse(requested + difference, target, project_limits=False)
        minus, _, _ = geometry.inverse(requested - difference, target, project_limits=False)
        numeric[:, :, column] = ((plus - minus) / 2e-6).numpy()
    np.testing.assert_allclose(numeric, np.linalg.inv(jacobian), atol=1e-7, rtol=0.)


@pytest.mark.parametrize("value", [torch.zeros(4), torch.zeros((0, 4)), torch.zeros((2, 3))])
def test_invalid_inverse_shape_fails(value):
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match=r"非空\[N,4\]"):
        geometry.inverse(value, torch.zeros((1, 4)))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_target_or_reference_fails(invalid):
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=torch.float32)
    valid = torch.zeros((1, 4))
    broken = valid.clone()
    broken[0, 0] = invalid
    with pytest.raises(ValueError, match="非有限"):
        geometry.inverse(broken, valid)
    with pytest.raises(ValueError, match="非有限"):
        geometry.inverse(valid, broken)
    with pytest.raises(ValueError, match="非有限"):
        geometry.assert_assembly(broken)


def test_inverse_dtype_shape_and_projection_switch_are_explicit():
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=torch.float64)
    valid = torch.zeros((1, 4), dtype=torch.float64)
    with pytest.raises(ValueError, match="设备和精度"):
        geometry.inverse(valid.float(), valid)
    with pytest.raises(ValueError, match="相同形状"):
        geometry.inverse(valid, valid.expand(2, 4))
    with pytest.raises(ValueError, match="布尔值"):
        geometry.inverse(valid, valid, project_limits=1)
