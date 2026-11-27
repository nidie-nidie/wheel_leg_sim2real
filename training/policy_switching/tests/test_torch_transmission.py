import numpy as np
import torch

from policy_switching.motor_transmission.geometry import MotorTransmission
from policy_switching.training.mapped_control import TorchTransmissionGeometry


GEOMETRY = "policy_switching/artifacts/switch_common_nonwheel60_mujoco_all8_20261123_a/models/environment_00/model.xml"


def test_torch_geometry_matches_numpy_geometry():
    numpy_geometry = MotorTransmission.from_mjcf(GEOMETRY)
    torch_geometry = TorchTransmissionGeometry(GEOMETRY, device="cpu", dtype=torch.float64)
    samples = np.asarray([[0., 0., 0., 0.], [.1, -.08, -.05, .09], [-.12, .06, .11, -.04]])
    expected_q, expected_j = numpy_geometry.forward(samples)
    actual_q, actual_j = torch_geometry.forward(torch.as_tensor(samples, dtype=torch.float64))
    np.testing.assert_allclose(actual_q.numpy(), expected_q, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(actual_j.numpy(), expected_j, atol=1e-9, rtol=0.)

