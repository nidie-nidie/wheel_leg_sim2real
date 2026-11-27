from __future__ import annotations

from pathlib import Path

import torch

from policy_switching.contracts import write_json
from .geometry import bind_geometry, check_geometry
from .response import FixedRowGeometry, MappedResponse


def cpu(values):
    return {key: value.detach().cpu().clone() for key, value in values.items()}


def create_physics(case, device, output):
    from university_reproduction.common.physics_contract import contract_for_recovery
    from university_reproduction.evaluation.backend import (
        WalkingEvaluationBackend, RecoveryEvaluationBackend, bind_runtime_sources,
    )

    class ControlEvidence:
        def _guard(self, before, inputs):
            recorded = self.evaluation_live & ~self.evaluation_fault_seen
            self.replay_substeps.append({**cpu(inputs), "recorded": recorded.detach().cpu().clone()})
            return super()._guard(before, inputs)

    class Walking(ControlEvidence, WalkingEvaluationBackend):
        pass

    class Recovery(ControlEvidence, RecoveryEvaluationBackend):
        pass

    args = ("scut", case["num_envs"], device, case["seed"], Path(output) / "physics")
    physics = contract_for_recovery("scut")
    if case["task"] == "walking":
        backend = Walking(*args, physics_contract=physics)
        initial = backend.initial_pose_validation
    else:
        bank = case["sources"]["recovery"]["config"]["legacy"]["multi_pose"]["bank_path"]
        backend = Recovery(*args, pose_bank=bank, physics_contract=physics)
        initial = backend.initial_recovery_pose_validation
    try:
        backend.initialize_evidence()
        backend.replay_substeps = []
        if initial.get("strict_passed") is not True:
            raise ValueError("完整机构初态没有通过原严格重置核验")
        binding = bind_runtime_sources(backend.metadata(), case)
        write_json(Path(output) / "backend.json", {"metadata": backend.metadata(),
                   "initial_validation": initial, "source_runtime_binding": binding,
                   "initial_audit": backend.audit()})
        return backend
    except BaseException:
        backend.close()
        raise


class IsaacBackend:
    def __init__(self, case, output, device="cuda:0"):
        self.case, self.output = case, Path(output)
        self.count, self.device = case["num_envs"], torch.device("cpu")
        self.backend = create_physics(case["physical_case"], device, output)
        try:
            self._configure(case)
        except BaseException:
            self.backend.close()
            raise

    def _configure(self, case):
        backend = self.backend
        self.action_reference_rad = torch.tensor(case["sources"]["walking" if case["task"] == "walking"
            else "recovery"]["action_reference_rad"], dtype=torch.float32)
        self.observation_reference_rad = torch.tensor(next(iter(case["sources"].values()))[
            "action_contract"]["observation_reference_rad"], dtype=torch.float32)
        self.joint_names, self.body_names = backend.joint_names, backend.body_names
        self.evaluation_terminal = backend.evaluation_terminal
        self.control_steps = self.physics_steps = 0
        self.solver_substeps = 4
        self.retired = torch.zeros(self.count, dtype=torch.bool)
        binding = bind_geometry(backend.asset_path, backend._transmission, backend.geometry.identity, self.output)
        backend._transmission = FixedRowGeometry(backend._transmission)
        if case["policy_arm"] == "fudan":
            backend.response = MappedResponse(backend.response, backend._transmission)
            backend.response.prime(backend.robot.data.joint_pos[:, backend.active_ids])
        report = {"policy_arm": case["policy_arm"], "mechanism": "scut", "geometry_binding": binding,
            "control_path": "virtual_response_JT_actual_loss_limits" if case["policy_arm"] == "fudan"
                else "actual_MIT_response_actual_loss_limits",
            "response": backend.response.contract(), "action_reference_rad": self.action_reference_rad.tolist(),
            "underlying_frozen_reference_rad": backend.action_reference_rad.cpu().tolist(),
            "target_encoding": "virtual_target_reencoded_into_frozen_backend_reference_without_inverse",
            "training_physics_equivalent": False, "hardware_verified": False}
        write_json(self.output / "adaptation.json", report)
        state = backend.robot.data.joint_pos[:, backend.active_ids][:, :4].detach().cpu()
        write_json(self.output / "geometry_math.json", check_geometry(backend._transmission, state))

    def state(self):
        return cpu(self.backend.state())

    def measurements(self):
        state, measured = self.backend.measurements()
        return cpu(state), cpu(measured)

    def audit(self):
        return self.backend.audit()

    def step(self, action, live):
        from university_reproduction.evaluation.worker import quarantine

        b = self.backend
        retired = (~live).nonzero().flatten().to(b.device)
        if len(retired):
            quarantine(b, retired)
        b.evaluation_live.copy_(live.to(b.device))
        if isinstance(b.response, MappedResponse):
            b.response.clear_records()
        b.replay_substeps.clear()
        intended = self.action_reference_rad[None] + .35 * action[:, :4]
        encoded = action.clone().to(b.device)
        encoded[:, :4] = (intended.to(b.device) - b.action_reference_rad[None]) / .35
        submitted = b.action_reference_rad[None] + .35 * encoded[:, :4]
        encoding_error = (submitted.cpu() - intended).abs()
        if encoding_error.max() > 1e-6:
            raise ValueError("底层冻结参考角编码不能保持虚拟目标")
        result = b.step(encoded)
        self.control_steps, self.physics_steps = b.control_steps, b.physics_steps
        physical = {"failures": cpu(result["failures"]),
            "loop_error_m": b.evaluation_loop.detach().cpu().clone(),
            "collider_minimum_height_m": b.evaluation_minimum.detach().cpu().clone(),
            "motor_saturation_fraction": b.evaluation_saturation.detach().cpu().clone(),
            "torque_nm": b.last_effort.detach().cpu().clone(),
            "unclipped_torque_nm": b.last_unclipped_effort.detach().cpu().clone(),
            "joint_position": b.robot.data.joint_pos.detach().cpu().clone(),
            "joint_velocity": b.robot.data.joint_vel.detach().cpu().clone(),
            **cpu(b.evaluation_peaks)}
        physical["backend_encoded_action"] = encoded.cpu().clone()
        physical["backend_target_encoding_error_rad"] = encoding_error
        if isinstance(b.response, MappedResponse):
            rows = b.response.records
            if len(rows) != 4:
                raise ValueError("Isaac映射响应没有四个真实5ms记录")
            for key in rows[0]:
                physical[key] = torch.stack([row[key] for row in rows], dim=1)
            if len(b.replay_substeps) != 4:
                raise ValueError("Isaac现场施力记录没有四个5ms子步")
            for target, original in (("mapping_actual_friction_nm", "friction_effort_nm"),
                    ("mapping_actual_requested_nm", "raw_effort_nm"),
                    ("mapping_actual_limited_nm", "limited_effort_nm"),
                    ("mapping_physx_readback_nm", "physx_actuation_effort_nm"),
                    ("mapping_recorded", "recorded")):
                physical[target] = torch.stack([row[original] for row in b.replay_substeps], dim=1)
            submitted = physical["mapping_actual_limited_nm"]
            readback = physical["mapping_physx_readback_nm"]
            torch.testing.assert_close(submitted, readback, atol=1e-5, rtol=0.)
        return physical

    def close(self):
        self.backend.close()
