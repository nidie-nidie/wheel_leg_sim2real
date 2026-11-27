from copy import deepcopy
import json

import numpy as np
import torch

from policy_switching.contracts import KNEE_LIMITS, REFERENCE
from policy_switching.training.mapped_control import DEFAULT_GEOMETRY, TorchTransmissionGeometry
from policy_switching.training.mit_control import ActualMitVelocityController, PARAMETER_PRIOR


def real_states():
    folder = DEFAULT_GEOMETRY.parents[2]
    initial = json.loads((folder / "initial_state.json").read_text(encoding="utf-8"))
    with np.load(folder / "transitions.npz", allow_pickle=False) as recording:
        position = torch.tensor(recording["joint_position"][0], dtype=torch.float32)
        velocity = torch.tensor(recording["joint_velocity"][0], dtype=torch.float32)
    return initial["joint_names"], position, velocity


def controller_for(position, seed=20261124):
    geometry = TorchTransmissionGeometry(device="cpu")
    caps = position.new_tensor([18., 18., 18., 18., 2.42, 2.42]).expand(len(position), -1)
    return ActualMitVelocityController(geometry, caps, "cpu", seed)


def test_real_geometry_model_composition_preserves_large_actions_and_projects_knees():
    names, position, velocity = real_states()
    controller = controller_for(position)
    controller.prime(position, names)
    action = position.new_tensor([1.5, -10., -1.5, 10., 30., -30.]).expand(len(position), -1).clone()
    original = action.clone()
    for _ in range(16):
        applied = controller.compute(action, position, velocity, names)
    torch.testing.assert_close(action, original, atol=0., rtol=0.)
    expected = action.new_tensor(REFERENCE) + .35 * action[:, :4]
    torch.testing.assert_close(controller.last_virtual_target[:, [0, 2]], expected[:, [0, 2]], atol=0., rtol=0.)
    torch.testing.assert_close(controller.last_virtual_target[:, 1], action.new_full((len(action),), KNEE_LIMITS[0, 0]))
    torch.testing.assert_close(controller.last_virtual_target[:, 3], action.new_full((len(action),), KNEE_LIMITS[1, 1]))
    assert controller.last_inverse_residual_rad.abs().max() <= 1e-5
    assert torch.isfinite(applied).all()
    assert (applied.abs() <= controller.effort_limits).all()
    assert (applied.abs() == controller.effort_limits).any()
    assert controller.last_motor_target[:, 4:].abs().min() == 750.
    actual_ids = [names.index(name) for name in controller.response.joint_names]
    power_loss = (controller.last_friction_loss * velocity[:, actual_ids]).sum(-1)
    assert (power_loss >= -1e-9).all()


def test_partial_reset_of_real_states_preserves_other_motor_histories():
    names, position, velocity = real_states()
    controller = controller_for(position)
    controller.prime(position, names)
    actions = position.new_full((len(position), 6), .1)
    for _ in range(4):
        controller.compute(actions, position, velocity, names)
    reference = deepcopy(controller)
    ids = torch.tensor([0, 2], dtype=torch.long)
    remaining = torch.tensor([i for i in range(len(position)) if i not in ids], dtype=torch.long)
    controller.prime(position, names, ids)
    assert (controller.last_motor_target[ids, 4:] == 0).all()
    torch.testing.assert_close(controller.response.history[:, remaining], reference.response.history[:, remaining], atol=0., rtol=0.)
    output = controller.compute(actions, position, velocity, names)
    expected = reference.compute(actions, position, velocity, names)
    torch.testing.assert_close(output[remaining], expected[remaining], atol=0., rtol=0.)


def test_unknown_motor_parameters_are_reproducible_priors():
    _, position, _ = real_states()
    first, repeat, different = (controller_for(position, seed) for seed in (14, 14, 15))
    for attr, key in (("armature", "armature_kg_m2"), ("dry_friction", "dry_friction_nm"),
                      ("viscous_friction", "viscous_friction_nm_s_per_rad")):
        actual = getattr(first, attr)
        torch.testing.assert_close(actual, getattr(repeat, attr), atol=0., rtol=0.)
        assert not torch.equal(actual, getattr(different, attr))
        maximum = actual.new_tensor([PARAMETER_PRIOR[key]["DM8009"][1]] * 4
                                    + [PARAMETER_PRIOR[key]["LK9025"][1]] * 2)
        assert (actual >= 0).all() and (actual <= maximum).all()
    assert first.response_contract()["motor_parameter_prior"]["measurement_verified"] is False
