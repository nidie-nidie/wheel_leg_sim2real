from __future__ import annotations

from copy import deepcopy

import torch

from policy_switching.contracts import REFERENCE
from policy_switching.motor_transmission.control import MOTOR_JOINTS


PROFILE = "actual_mit_velocity_20261124"
TRANSMISSION = "chassis_mit_velocity"
PARAMETER_PRIOR = {
    "schema_version": "ActualMotorUnverifiedPriorV1",
    "measurement_verified": False,
    "armature_kg_m2": {"DM8009": [0., .005], "LK9025": [0., .001]},
    "dry_friction_nm": {"DM8009": [0., .1], "LK9025": [0., .005]},
    "viscous_friction_nm_s_per_rad": {"DM8009": [0., .01], "LK9025": [0., .001]},
    "transition_velocity_rad_s": .05,
    "distribution": "uniform_independent_per_actual_axis_at_creation",
    "passive_armature_kg_m2": 0.,
}


class ActualMitVelocityController:
    def __init__(self, geometry, effort_limits, device, seed, dtype=torch.float32):
        from supermimic_isaac.mit_velocity_response import MitVelocityResponse

        if effort_limits.ndim != 2 or effort_limits.shape[1] != 6:
            raise ValueError("实际电机能力必须为N×6")
        self.device, self.dtype = torch.device(device), dtype
        self.geometry = geometry
        self.response_profile = PROFILE
        self.effort_limits = effort_limits.to(device=self.device, dtype=dtype).clone()
        nominal = self.effort_limits.new_tensor([18., 18., 18., 18., 2.42, 2.42])
        if (not torch.isfinite(self.effort_limits).all() or (self.effort_limits <= 0).any()
                or (self.effort_limits > nominal + 1e-5).any()):
            raise ValueError("实际电机能力超出约定的18/2.42Nm")
        count = effort_limits.shape[0]
        self.response = MitVelocityResponse(count, device=self.device, dtype=dtype)
        generator = torch.Generator(device=self.device).manual_seed(int(seed) + 219041)
        for name, key in (("armature", "armature_kg_m2"), ("dry_friction", "dry_friction_nm"),
                          ("viscous_friction", "viscous_friction_nm_s_per_rad")):
            ranges = self.effort_limits.new_tensor([PARAMETER_PRIOR[key]["DM8009"]] * 4
                                                   + [PARAMETER_PRIOR[key]["LK9025"]] * 2)
            random = torch.rand((count, 6), device=self.device, dtype=dtype, generator=generator)
            setattr(self, name, ranges[:, 0] + random * (ranges[:, 1] - ranges[:, 0]))
        self.steps = 0
        self.trace_records = None
        for name in ("last_virtual_effort", "last_unclipped_motor_effort", "last_response_motor_effort",
                     "last_motor_effort", "last_virtual_position", "last_virtual_velocity",
                     "last_motor_target", "last_friction_loss", "last_projection"):
            setattr(self, name, torch.zeros_like(self.effort_limits))
        self.last_jacobian = self.effort_limits.new_zeros((count, 4, 4))
        self.last_virtual_target = self.effort_limits.new_zeros((count, 4))
        self.last_inverse_residual_rad = self.effort_limits.new_zeros((count, 4))
        self.projection_count = torch.zeros(count, device=self.device, dtype=torch.long)

    def response_contract(self):
        result = self.response.contract()
        return {**result, "version": PROFILE, "control_path": "virtual_target_inverse_actual_MIT_and_LK_velocity",
                "motor_parameter_prior": deepcopy(PARAMETER_PRIOR),
                "torque_mapping": "actual_axis_output_without_jacobian_transpose",
                "nominal_actual_effort_limits_nm": [18., 18., 18., 18., 2.42, 2.42]}

    def install_physical_parameters(self, robot):
        actual_ids = [robot.joint_names.index(name) for name in MOTOR_JOINTS]
        full_armature = robot.data.joint_pos.new_zeros(robot.data.joint_pos.shape)
        full_armature[:, actual_ids] = self.armature
        robot.write_joint_armature_to_sim(full_armature)
        zeros = torch.zeros_like(full_armature)
        robot.write_joint_friction_coefficient_to_sim(zeros, zeros, zeros)
        for actuator in robot.actuators.values():
            actuator.armature.copy_(full_armature[:, actuator.joint_indices])
            actuator.friction.zero_()
            actuator.dynamic_friction.zero_()
            actuator.viscous_friction.zero_()
        self.validate_physical_parameters(robot)

    def validate_physical_parameters(self, robot):
        view = robot.root_physx_view
        actual_ids = [robot.joint_names.index(name) for name in MOTOR_JOINTS]
        expected = self.armature.new_zeros(robot.data.joint_pos.shape)
        expected[:, actual_ids] = self.armature
        torch.testing.assert_close(view.get_dof_armatures().to(self.device), expected, atol=1e-8, rtol=0)
        friction = view.get_dof_friction_properties()
        if friction.shape != (*expected.shape, 3):
            raise ValueError("原生关节摩擦读回必须包含静摩擦、动摩擦及黏性摩擦")
        if (friction != 0).any():
            raise ValueError("实际电机附加摩擦必须只由软件计算一次")
        return {"prior": deepcopy(PARAMETER_PRIOR), "actual_joint_names": list(MOTOR_JOINTS),
                "armature_kg_m2": self.armature.cpu().tolist(),
                "dry_friction_nm": self.dry_friction.cpu().tolist(),
                "viscous_friction_nm_s_per_rad": self.viscous_friction.cpu().tolist(),
                "passive_armature_zero": True, "native_joint_friction_zero": True}

    def prime(self, full_position, joint_names, env_ids=None):
        ids = [joint_names.index(name) for name in MOTOR_JOINTS]
        motor = full_position[:, ids]
        selected = slice(None) if env_ids is None else env_ids
        self.geometry.assert_assembly(motor[selected, :4])
        self.response.prime(motor, env_ids)
        virtual, jacobian = self.geometry.forward(motor[:, :4])
        for name in ("last_virtual_effort", "last_unclipped_motor_effort", "last_response_motor_effort",
                     "last_motor_effort", "last_virtual_velocity", "last_friction_loss", "last_projection",
                     "last_inverse_residual_rad"):
            getattr(self, name)[selected] = 0.
        self.last_virtual_position[selected] = torch.cat((virtual, motor[:, 4:]), -1)[selected]
        self.last_jacobian[selected] = jacobian[selected]
        self.last_motor_target[selected] = motor[selected]
        self.last_motor_target[selected, 4:] = 0.
        self.last_virtual_target[selected] = virtual[selected]
        self.projection_count[selected] = 0
        if env_ids is None:
            self.steps = 0

    @torch.inference_mode()
    def compute(self, action, full_position, full_velocity, joint_names):
        if action.shape != self.effort_limits.shape or not torch.isfinite(action).all():
            raise ValueError("实际MIT控制动作必须为有限N×6")
        ids = [joint_names.index(name) for name in MOTOR_JOINTS]
        q, dq = full_position[:, ids], full_velocity[:, ids]
        virtual, jacobian = self.geometry.forward(q[:, :4])
        requested = action.new_tensor(REFERENCE) + .35 * action[:, :4]
        target, effective, projected = self.geometry.inverse(requested, q[:, :4])
        self.last_virtual_target.copy_(effective)
        self.last_projection.zero_()
        self.last_projection[:, :4] = requested - effective
        self.projection_count += projected.reshape(len(q), -1).any(-1).long()
        virtual_check, _ = self.geometry.forward(target)
        error = virtual_check - effective
        self.last_inverse_residual_rad.copy_(torch.atan2(torch.sin(error), torch.cos(error)))
        targets = torch.cat((target, 25. * action[:, 4:] * action.new_tensor([1., -1.])), -1)
        response = self.response.compute(targets, q, dq)
        self.last_unclipped_motor_effort.copy_(response)
        loss = self.dry_friction * torch.tanh(dq / PARAMETER_PRIOR["transition_velocity_rad_s"])
        loss += self.viscous_friction * dq
        self.last_friction_loss.copy_(loss)
        requested_effort = response - loss
        self.last_response_motor_effort.copy_(requested_effort)
        effort = requested_effort.clamp(-self.effort_limits, self.effort_limits)
        if not torch.isfinite(effort).all() or not torch.isfinite(requested_effort).all():
            raise FloatingPointError("实际MIT/PACE控制出现非有限力矩")
        self.last_motor_effort.copy_(effort)
        self.last_motor_target.copy_(targets)
        self.last_virtual_position.copy_(torch.cat((virtual, q[:, 4:]), -1))
        velocity = torch.bmm(jacobian, dq[:, :4, None]).squeeze(-1)
        self.last_virtual_velocity.copy_(torch.cat((velocity, dq[:, 4:]), -1))
        self.last_jacobian.copy_(jacobian)
        if self.trace_records is not None:
            self.trace_records.append({"substep": self.steps, "phase": "command_before_physics",
                **{name: value.detach().cpu().clone() for name, value in {
                    "action": action, "motor_position": q, "motor_velocity": dq,
                    "virtual_request": requested, "virtual_target": effective,
                    "motor_target": targets, "quantized_target": self.response.last_quantized_targets,
                    "protocol_target_limited": self.response.target_clipped,
                    "delayed_target": self.response.last_delayed_targets,
                    "inverse_residual_rad": self.last_inverse_residual_rad,
                    "target_projection_rad": self.last_projection,
                    "mit_effort_nm": self.response.last_mit_effort,
                    "response_effort_nm": response, "friction_loss_nm": loss,
                    "effort_before_limit_nm": requested_effort, "actual_effort_nm": effort}.items()}})
        self.steps += 1
        return effort


def build_controller(geometry, stiffness, damping, effort_limits, device, *, response_profile, seed):
    if response_profile == PROFILE:
        return ActualMitVelocityController(geometry, effort_limits, device, seed)
    from .mapped_control import TorchMappedController

    return TorchMappedController(geometry, stiffness, damping, effort_limits, device,
                                 response_profile=response_profile)
