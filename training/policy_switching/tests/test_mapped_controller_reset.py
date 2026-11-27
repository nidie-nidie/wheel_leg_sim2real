import torch

from policy_switching.contracts import ALL_JOINTS
from policy_switching.motor_transmission.control import MOTOR_JOINTS
from policy_switching.training.mapped_control import (
    DEFAULT_GEOMETRY,
    TorchMappedController,
    TorchTransmissionGeometry,
)
from supermimic_isaac.pace_response import PaceResponse


OUTPUT_FIELDS = (
    "last_virtual_effort",
    "last_unclipped_motor_effort",
    "last_response_motor_effort",
    "last_motor_effort",
    "last_virtual_position",
    "last_virtual_velocity",
    "last_jacobian",
)
RESPONSE_FIELDS = (
    "primed",
    "steps",
    "last_joint_pos",
    "last_joint_vel",
    "last_targets",
    "last_delayed_targets",
    "computed_effort",
    "applied_effort",
    "last_stiffness",
    "last_damping",
    "last_effort_limit",
)


def _controller(count):
    geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu")
    stiffness = torch.tensor([120., 120., 120., 120., 0., 0.]).expand(count, -1).clone()
    damping = torch.tensor([4., 4., 4., 4., .6, .6]).expand(count, -1).clone()
    limits = torch.tensor([18., 18., 18., 18., 2.42, 2.42]).expand(count, -1).clone()
    controller = TorchMappedController(geometry, stiffness, damping, limits, device="cpu")
    assert all(isinstance(response, PaceResponse) for response in controller.responses)
    return controller


def _positions():
    position = torch.zeros((3, len(ALL_JOINTS)))
    motor_ids = [ALL_JOINTS.index(name) for name in MOTOR_JOINTS]
    position[:, motor_ids] = torch.tensor([
        [0., 0., 0., 0., .2, -.3],
        [.1, -.08, -.05, .09, -.4, .5],
        [-.12, .06, .11, -.04, .6, -.7],
    ])
    return position


def _excite(controller, position):
    velocity = torch.zeros_like(position)
    motor_ids = [ALL_JOINTS.index(name) for name in MOTOR_JOINTS]
    velocity[:, motor_ids] = torch.tensor([.1, -.2, .3, -.4, 1.2, -1.3])
    action = torch.tensor([
        [.2, -.3, .4, -.5, .6, -.7],
        [-.4, .3, -.2, .1, -.5, .6],
        [.1, .2, -.3, -.4, .7, -.6],
    ])
    controller.prime(position, ALL_JOINTS)
    for _ in range(5):
        controller.compute(action, position, velocity, ALL_JOINTS)
    assert torch.count_nonzero(controller.last_motor_effort) > 0
    return action, velocity


def _assert_reset_outputs(controller, position, selected):
    for name in OUTPUT_FIELDS[:4] + ("last_virtual_velocity",):
        assert torch.count_nonzero(getattr(controller, name)[selected]) == 0
    motor_ids = [ALL_JOINTS.index(name) for name in MOTOR_JOINTS]
    motor_position = position[:, motor_ids]
    expected_virtual, expected_jacobian = controller.geometry.forward(motor_position[:, :4])
    expected_position = torch.cat((expected_virtual, motor_position[:, 4:]), dim=-1)
    torch.testing.assert_close(controller.last_virtual_position[selected], expected_position[selected])
    torch.testing.assert_close(controller.last_jacobian[selected], expected_jacobian[selected])
    for response in controller.responses:
        assert response.primed[selected].all()
        assert torch.count_nonzero(response.steps[selected]) == 0
        assert torch.count_nonzero(response.computed_effort[selected]) == 0
        assert torch.count_nonzero(response.applied_effort[selected]) == 0


def test_real_mapped_controller_partial_prime_preserves_running_rows():
    controller = _controller(3)
    position = _positions()
    action, velocity = _excite(controller, position)
    selected = torch.tensor([1])
    untouched = torch.tensor([0, 2])
    saved_outputs = {name: getattr(controller, name).clone() for name in OUTPUT_FIELDS}
    saved_responses = [
        {name: getattr(response, name).clone() for name in RESPONSE_FIELDS}
        for response in controller.responses
    ]
    saved_histories = [response.history.clone() for response in controller.responses]
    saved_pointers = [response.pointer for response in controller.responses]
    saved_steps = controller.steps
    reset_position = position.clone()
    motor_ids = [ALL_JOINTS.index(name) for name in MOTOR_JOINTS]
    reset_position[1, motor_ids] = torch.tensor([-.04, .02, .03, -.02, .9, -.8])

    controller.prime(reset_position, ALL_JOINTS, selected)

    _assert_reset_outputs(controller, reset_position, selected)
    assert controller.steps == saved_steps
    for name in OUTPUT_FIELDS:
        torch.testing.assert_close(getattr(controller, name)[untouched], saved_outputs[name][untouched],
                                   rtol=0., atol=0.)
    for index, response in enumerate(controller.responses):
        assert response.pointer == saved_pointers[index]
        for name in RESPONSE_FIELDS:
            torch.testing.assert_close(getattr(response, name)[untouched],
                                       saved_responses[index][name][untouched], rtol=0., atol=0.)
        torch.testing.assert_close(response.history[:, untouched], saved_histories[index][:, untouched],
                                   rtol=0., atol=0.)

    fresh = _controller(3)
    fresh.prime(reset_position, ALL_JOINTS)
    expected = fresh.compute(action, reset_position, velocity, ALL_JOINTS)
    actual = controller.compute(action, reset_position, velocity, ALL_JOINTS)
    torch.testing.assert_close(actual[selected], expected[selected], rtol=1e-6, atol=1e-6)


def test_real_mapped_controller_full_prime_clears_previous_episode_effort():
    controller = _controller(3)
    position = _positions()
    action, velocity = _excite(controller, position)
    reset_position = _positions().flip(0)

    controller.prime(reset_position, ALL_JOINTS)

    _assert_reset_outputs(controller, reset_position, slice(None))
    assert controller.steps == 0
    fresh = _controller(3)
    fresh.prime(reset_position, ALL_JOINTS)
    expected = fresh.compute(action, reset_position, velocity, ALL_JOINTS)
    actual = controller.compute(action, reset_position, velocity, ALL_JOINTS)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
