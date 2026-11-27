from __future__ import annotations

import json

import numpy as np
import torch

from policy_switching.contracts import ROOT, digest, write_json
from policy_switching.standalone_state import _source_state
from policy_switching.training.mapped_control import TorchTransmissionGeometry
from .control import IdealComparisonControl, KP, KD, LIMITS


def main():
    source = ROOT / "policy_switching/artifacts/mit_velocity_adaptation_20261124_accepted/walking_physics/physical_readback_00000000.json"
    saved = json.loads(source.read_text(encoding="utf-8"))["parameters"]
    joint_names, body_names = saved["joint_names"], saved["body_names"]
    state, identity = _source_state(tuple(range(8)), joint_names, body_names)
    geometry = TorchTransmissionGeometry(device="cpu", dtype=torch.float64)
    q, dq = (torch.tensor(state[key], dtype=torch.float64) for key in ("joint_position", "joint_velocity"))
    motors = saved["motor_parameters"]
    dry = torch.tensor(motors["dry_friction_nm"][0], dtype=torch.float64).expand(8, -1).clone()
    viscous = torch.tensor(motors["viscous_friction_nm_s_per_rad"][0], dtype=torch.float64).expand(8, -1).clone()
    checks = {}
    for mode in ("A", "B"):
        controller = IdealComparisonControl(geometry, mode, joint_names, 8, dry, viscous)
        virtual, _ = geometry.forward(q[:, controller.actual_ids[:4]])
        target = virtual + virtual.new_tensor([.02, -.02, .02, -.02])
        applied, audit = controller.compute(q, dq, target, q.new_zeros((8, 2)))
        actual_q, actual_dq = q[:, controller.actual_ids].numpy(), dq[:, controller.actual_ids].numpy()
        if mode == "A":
            tauv = KP * (audit["virtual_target"].numpy() - audit["virtual_position"].numpy()) - KD * audit["virtual_velocity"].numpy()
            legs = np.einsum("nji,nj->ni", audit["jacobian"].numpy(), tauv)
        else:
            legs = KP * (audit["motor_target"].numpy() - actual_q[:, :4]) - KD * actual_dq[:, :4]
        requested = np.c_[legs, -KD * actual_dq[:, 4:]]
        friction = dry.numpy() * np.tanh(actual_dq / .05) + viscous.numpy() * actual_dq
        expected = np.clip(requested - friction, -np.array(LIMITS), np.array(LIMITS))
        np.testing.assert_allclose(applied.numpy(), expected, atol=1e-12, rtol=1e-12)
        assert audit["inverse_error_rad"].abs().amax() <= 1e-5
        assert audit["virtual_work_residual_w"].abs().amax() <= 1e-10
        assert (applied.abs() <= applied.new_tensor(LIMITS)).all()
        checks[mode] = {"independent_numpy_maximum_error_nm": float(np.max(np.abs(applied.numpy() - expected))),
            "inverse_error_rad": float(audit["inverse_error_rad"].abs().amax()),
            "virtual_work_residual_w": float(audit["virtual_work_residual_w"].abs().amax())}
    report = {"passed": True, "source_parameters_sha256": digest(source), "source_states": identity["files"],
        "real_source_states": 8, "geometry": geometry.identity, "checks": checks,
        "physical_dynamics_verified": False}
    output = ROOT / "outputs/linkage_trials_20261124/control_verification.json"
    write_json(output, report)
    print(json.dumps({"output": str(output), "passed": True, "checks": checks}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
