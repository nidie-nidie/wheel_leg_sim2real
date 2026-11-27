import math

import numpy as np
import pytest
import torch

from policy_switching.contracts import ALL_JOINTS, REFERENCE
from policy_switching.training.sources import WORKSPACE_PROFILE, use_training_sources

use_training_sources({"source_profile": WORKSPACE_PROFILE})

from policy_switching.motor_transmission.control import MOTOR_JOINTS
from policy_switching.motor_transmission.geometry import MotorTransmission
from policy_switching.training.mapped_control import DEFAULT_GEOMETRY, TorchMappedController, TorchTransmissionGeometry
from supermimic_isaac.actual_motor_response import (
    ActualMotorResponse, MODEL_SHA256, load_actual_motor_model,
)


EFFORT_FIELDS = ("last_virtual_effort", "last_unclipped_motor_effort",
                 "last_response_motor_effort", "last_motor_effort")


def _controller(profile="actual_motor_proxy_20261124"):
    count, dtype = 3, torch.float64
    scales = torch.tensor([1., .975, .95], dtype=dtype)[:, None]
    return TorchMappedController(TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu", dtype=dtype),
        torch.tensor([[120., 120., 120., 120., 0., 0.]], dtype=dtype).expand(count, -1).clone(),
        torch.tensor([[4., 4., 4., 4., .6, .6]], dtype=dtype).expand(count, -1).clone(),
        scales * torch.tensor([[18., 18., 18., 18., 2.42, 2.42]], dtype=dtype), "cpu", dtype=dtype,
        response_profile=profile)


def _state():
    position = torch.zeros((3, len(ALL_JOINTS)), dtype=torch.float64)
    motor_ids = [ALL_JOINTS.index(name) for name in MOTOR_JOINTS]
    position[:, motor_ids] = torch.tensor([
        [0., 0., 0., 0., .2, -.3], [.1, -.08, -.05, .09, -.4, .5],
        [-.12, .06, .11, -.04, .6, -.7]], dtype=torch.float64)
    velocity = torch.zeros_like(position)
    velocity[:, motor_ids] = torch.tensor([.1, -.2, .3, -.4, 1.2, -1.3], dtype=torch.float64)
    action = torch.tensor([[.2, -.3, .4, -.5, .6, -.7], [-.4, .3, -.2, .1, -.5, .6],
                           [.1, .2, -.3, -.4, .7, -.6]], dtype=torch.float64)
    return position, velocity, action


def _pure_pd_reference(geometry, controller, action, position, velocity):
    ids = [ALL_JOINTS.index(name) for name in MOTOR_JOINTS]
    motor_position, motor_velocity = position.numpy()[:, ids], velocity.numpy()[:, ids]
    virtual, jacobian = geometry.forward(motor_position[:, :4])
    virtual_velocity = np.einsum("nij,nj->ni", jacobian, motor_velocity[:, :4])
    target = REFERENCE + .35 * action.numpy()[:, :4]
    effort = np.empty((3, 6))
    effort[:, :4] = (controller.stiffness.numpy()[:, :4] * (target - virtual)
                     - controller.damping.numpy()[:, :4] * virtual_velocity)
    effort[:, 4:] = controller.damping.numpy()[:, 4:] * (25. * action.numpy()[:, 4:] * [1., -1.]
                                                             - motor_velocity[:, 4:])
    raw = effort.copy()
    raw[:, :4] = np.einsum("nji,nj->ni", jacobian, effort[:, :4])
    np.testing.assert_allclose((raw[:, :4] * motor_velocity[:, :4]).sum(-1),
                               (effort[:, :4] * virtual_velocity).sum(-1), atol=1e-10, rtol=1e-12)
    return effort, raw


def test_actual_motor_response_uses_pure_pd_then_mapping_then_real_artifact_response():
    controller = _controller()
    assert controller.responses == ()
    assert isinstance(controller.motor_response, ActualMotorResponse)
    model = load_actual_motor_model()
    channels_by_joint = {channel["actual_joint"]: channel for channel in model["channels"]}
    channels = [channels_by_joint[name]["response"] for name in MOTOR_JOINTS]
    gain = np.array([channel["gain"] for channel in channels])
    bias = np.array([channel["bias_nm"] for channel in channels])
    delays = [channel["delay_s"] / .005 for channel in channels]
    geometry = MotorTransmission.from_mjcf(DEFAULT_GEOMETRY)
    position, velocity, action = _state()
    controller.prime(position, ALL_JOINTS)
    requests = []
    response_changed = False
    saturation_observed = False
    for step in range(12):
        current_position = position.clone()
        current_position[:, ALL_JOINTS.index("jIJ")] += .002 * step
        current_action = action * (1. - .04 * step)
        expected_virtual, expected_raw = _pure_pd_reference(
            geometry, controller, current_action, current_position, velocity)
        requests.append(expected_raw)
        delayed = np.zeros((3, 6))
        for axis, delay in enumerate(delays):
            whole, fraction = math.floor(delay), delay - math.floor(delay)
            recent, older = step - whole, step - whole - 1
            if recent >= 0:
                delayed[:, axis] += (1. - fraction) * requests[recent][:, axis]
            if older >= 0:
                delayed[:, axis] += fraction * requests[older][:, axis]
        expected_response = gain * delayed + bias
        expected_applied = np.clip(expected_response, -controller.effort_limits.numpy(), controller.effort_limits.numpy())
        applied = controller.compute(current_action, current_position, velocity, ALL_JOINTS)
        np.testing.assert_allclose(controller.last_virtual_effort.numpy(), expected_virtual, atol=1e-8, rtol=1e-10)
        np.testing.assert_allclose(controller.last_unclipped_motor_effort.numpy(), expected_raw, atol=1e-8, rtol=1e-10)
        np.testing.assert_allclose(controller.last_response_motor_effort.numpy(), expected_response, atol=1e-8, rtol=1e-10)
        np.testing.assert_allclose(applied.numpy(), expected_applied, atol=1e-8, rtol=1e-10)
        torch.testing.assert_close(controller.motor_response.computed_effort, controller.last_response_motor_effort)
        response_changed |= not np.allclose(expected_response, expected_raw)
        saturation_observed |= bool((np.abs(expected_response) > controller.effort_limits.numpy()).any())
    assert response_changed and saturation_observed
    assert controller.steps == 12
    assert torch.equal(controller.motor_response.steps, torch.full((3,), 12, dtype=torch.int64))
    contract = controller.response_contract()
    assert contract["version"] == "actual_motor_proxy_20261124"
    assert contract["model_sha256"] == MODEL_SHA256
    assert contract["formal_quality_passed"] is False


def test_actual_motor_response_partial_prime_clears_selected_history_and_preserves_other_rows():
    controller = _controller()
    position, velocity, action = _state()
    controller.prime(position, ALL_JOINTS)
    for _ in range(7):
        controller.compute(action, position, velocity, ALL_JOINTS)
    selected, untouched = torch.tensor([1]), torch.tensor([0, 2])
    output_fields = EFFORT_FIELDS + ("last_virtual_position", "last_virtual_velocity", "last_jacobian")
    saved_outputs = {name: getattr(controller, name).clone() for name in output_fields}
    response = controller.motor_response
    response_fields = ("steps", "primed", "last_input", "last_delayed_input", "computed_effort", "input_extrapolation")
    saved_response = {name: getattr(response, name).clone() for name in response_fields}
    history, pointer, steps = response.history.clone(), response.pointer, controller.steps
    reset_position = position.clone()
    reset_position[1, ALL_JOINTS.index("jIJ")] += .02
    controller.prime(reset_position, ALL_JOINTS, selected)
    for name in EFFORT_FIELDS + ("last_virtual_velocity",):
        assert torch.count_nonzero(getattr(controller, name)[selected]) == 0
    for name in output_fields:
        torch.testing.assert_close(getattr(controller, name)[untouched], saved_outputs[name][untouched], atol=0., rtol=0.)
    for name in response_fields:
        torch.testing.assert_close(getattr(response, name)[untouched], saved_response[name][untouched], atol=0., rtol=0.)
    torch.testing.assert_close(response.history[:, untouched], history[:, untouched], atol=0., rtol=0.)
    assert torch.count_nonzero(response.history[:, selected]) == 0
    assert torch.count_nonzero(response.steps[selected]) == 0
    assert torch.count_nonzero(response.computed_effort[selected]) == 0
    assert response.primed[selected].all()
    assert response.pointer == pointer and controller.steps == steps
    fresh = _controller()
    fresh.prime(reset_position, ALL_JOINTS)
    expected = fresh.compute(action, reset_position, velocity, ALL_JOINTS)
    actual = controller.compute(action, reset_position, velocity, ALL_JOINTS)
    torch.testing.assert_close(actual[selected], expected[selected], atol=1e-10, rtol=1e-10)


def test_actual_motor_response_full_prime_restarts_all_rows():
    controller = _controller()
    position, velocity, action = _state()
    controller.prime(position, ALL_JOINTS)
    for _ in range(7):
        controller.compute(action, position, velocity, ALL_JOINTS)
    controller.prime(position, ALL_JOINTS)
    assert controller.steps == 0
    for name in EFFORT_FIELDS:
        assert torch.count_nonzero(getattr(controller, name)) == 0
    assert torch.count_nonzero(controller.motor_response.history) == 0
    fresh = _controller()
    fresh.prime(position, ALL_JOINTS)
    torch.testing.assert_close(controller.compute(action, position, velocity, ALL_JOINTS),
                               fresh.compute(action, position, velocity, ALL_JOINTS), atol=1e-10, rtol=1e-10)


def test_legacy_profile_preserves_virtual_response_and_reports_its_own_contract():
    controller = _controller("legacy")
    assert controller.motor_response is None
    assert len(controller.responses) == 2
    position, velocity, action = _state()
    controller.prime(position, ALL_JOINTS)
    controller.compute(action, position, velocity, ALL_JOINTS)
    torch.testing.assert_close(controller.last_response_motor_effort, controller.last_unclipped_motor_effort)
    assert controller.response_contract()["version"] == "pace_provisional_serial.v1"


def test_unknown_response_profile_is_rejected():
    with pytest.raises(ValueError, match="未知mapped执行器响应配置"):
        _controller("unknown")
