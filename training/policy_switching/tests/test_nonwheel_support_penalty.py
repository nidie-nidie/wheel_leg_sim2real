import pytest
import torch

from policy_switching.training.nonwheel_support_penalty import compute_nonwheel_support_penalty


def test_nonwheel_support_penalty_uses_weight_and_height_gate():
    force = torch.tensor([0., 41., 41.], dtype=torch.float32)
    weight = torch.tensor([100., 100., 100.], dtype=torch.float32)
    height = torch.tensor([.10, .124, .18], dtype=torch.float32)

    penalty, fraction, gate = compute_nonwheel_support_penalty(force, weight, height)

    assert penalty[0].item() == pytest.approx(0.)
    assert penalty[1].item() == pytest.approx(-.0982231, abs=1e-5)
    assert penalty[2].item() == pytest.approx(-.4547368, abs=1e-5)
    assert fraction.tolist() == pytest.approx([0., .41, .41])
    assert gate.tolist() == pytest.approx([0., .216, 1.], abs=1e-5)


def test_nonwheel_support_penalty_accepts_per_environment_weight():
    force = torch.tensor([20., 20.], dtype=torch.float64)
    weight = torch.tensor([100., 200.], dtype=torch.float64)
    height = torch.tensor([.18, .18], dtype=torch.float64)

    penalty, fraction, _ = compute_nonwheel_support_penalty(force, weight, height)

    assert fraction.tolist() == pytest.approx([.2, .1])
    assert penalty[0].item() < penalty[1].item()
