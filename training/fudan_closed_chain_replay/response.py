from __future__ import annotations

import torch

from policy_switching.training.mapped_control import TorchTransmissionGeometry


IDEAL_POWER_TOLERANCE = 1e-12
ACTUAL_POWER_TOLERANCE = 2e-6


def power_consistency(jacobian, virtual_effort, motor_velocity, virtual_velocity, mapped_effort):
    count = virtual_effort.shape[0]
    values = {"jacobian": jacobian, "virtual_effort": virtual_effort, "motor_velocity": motor_velocity,
              "virtual_velocity": virtual_velocity, "mapped_effort": mapped_effort}
    for name, value in values.items():
        shape = (count, 4, 4) if name == "jacobian" else (count, 6)
        if (value.shape != shape or value.device != virtual_effort.device
                or not value.is_floating_point() or not torch.isfinite(value).all()):
            raise FloatingPointError(f"功率核验输入的维度、设备或有限性无效：{name}")
    derivative, effort, velocity = jacobian.double(), virtual_effort.double(), motor_velocity.double()
    ideal_virtual_velocity = velocity.clone()
    ideal_mapped_effort = effort.clone()
    for index in range(count):
        ideal_virtual_velocity[index, :4] = torch.mv(derivative[index], velocity[index, :4])
        ideal_mapped_effort[index, :4] = torch.mv(derivative[index].T, effort[index, :4])
    terms = {"ideal_virtual": effort * ideal_virtual_velocity,
             "ideal_motor": ideal_mapped_effort * velocity,
             "actual_virtual": effort * virtual_velocity.double(),
             "actual_motor": mapped_effort.double() * velocity}
    records = {}
    for kind in ("ideal", "actual"):
        virtual_terms, motor_terms = terms[f"{kind}_virtual"], terms[f"{kind}_motor"]
        virtual_power, motor_power = virtual_terms.sum(-1), motor_terms.sum(-1)
        residual = virtual_power - motor_power
        absolute_scale = 1. + virtual_terms.abs().sum(-1) + motor_terms.abs().sum(-1)
        records.update({f"mapping_{kind}_virtual_power_f64_w": virtual_power,
                        f"mapping_{kind}_motor_power_f64_w": motor_power,
                        f"mapping_{kind}_work_residual_f64_w": residual,
                        f"mapping_{kind}_absolute_power_scale_w": absolute_scale,
                        f"mapping_{kind}_relative_work_residual": residual.abs() / absolute_scale})
    if any(not torch.isfinite(value).all() for value in records.values()):
        raise FloatingPointError("双精度理想或实际功率核验产生非有限值")
    return records


class FixedRowGeometry:
    def __init__(self, geometry):
        self.cpu_geometry = TorchTransmissionGeometry(geometry.identity["model_path"], device="cpu")
        self.identity = self.cpu_geometry.identity

    def forward(self, position):
        cpu_position = position.detach().cpu()
        rows = [self.cpu_geometry.forward(row[None]) for row in cpu_position]
        return (torch.cat([row[0] for row in rows]).to(position.device),
                torch.cat([row[1] for row in rows]).to(position.device))


class MappedResponse:
    def __init__(self, inner, geometry):
        self.inner = inner
        self.geometry = TorchTransmissionGeometry(geometry.identity["model_path"], device="cpu")
        self.device, self.dtype = inner.device, inner.dtype
        self.count = inner.num_envs
        self.last_motor_position = torch.zeros_like(inner.computed_effort)
        self.last_motor_velocity = torch.zeros_like(inner.computed_effort)
        self.last_virtual_position = torch.zeros_like(inner.computed_effort)
        self.last_virtual_velocity = torch.zeros_like(inner.computed_effort)
        self.last_virtual_effort = torch.zeros_like(inner.computed_effort)
        self.last_mapped_effort = torch.zeros_like(inner.computed_effort)
        self.last_jacobian = torch.zeros((self.count, 4, 4), device=self.device, dtype=self.dtype)
        self.last_virtual_power = torch.zeros(self.count, device=self.device, dtype=self.dtype)
        self.last_mapped_power = torch.zeros_like(self.last_virtual_power)
        self.work_residual = torch.zeros_like(self.last_virtual_power)
        self.power_evidence = {f"mapping_{kind}_{field}": torch.zeros(self.count, device=self.device, dtype=torch.float64)
            for kind in ("ideal", "actual") for field in ("virtual_power_f64_w", "motor_power_f64_w",
                "work_residual_f64_w", "absolute_power_scale_w", "relative_work_residual")}
        self.records = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _feedback(self, position, velocity):
        cpu_q, cpu_dq = position.detach().cpu(), velocity.detach().cpu()
        virtual, derivative, jacobians = [], [], []
        for index in range(self.count):
            value, jacobian = self.geometry.forward(cpu_q[index:index + 1, :4])
            speed = torch.bmm(jacobian, cpu_dq[index:index + 1, :4, None]).squeeze(-1)
            virtual.append(value)
            derivative.append(speed)
            jacobians.append(jacobian)
        q = torch.cat((torch.cat(virtual), cpu_q[:, 4:]), dim=-1).to(self.device)
        dq = torch.cat((torch.cat(derivative), cpu_dq[:, 4:]), dim=-1).to(self.device)
        return q, dq, torch.cat(jacobians).to(self.device)

    @torch.no_grad()
    def prime(self, motor_position, env_ids=None):
        q, _, _ = self._feedback(motor_position, torch.zeros_like(motor_position))
        self.inner.prime(q, env_ids)

    @torch.no_grad()
    def reset(self, env_ids=None):
        self.inner.reset(env_ids)

    @torch.no_grad()
    def compute(self, targets, motor_position, motor_velocity):
        self.fault_inputs = {"targets": targets.detach().cpu().clone(),
                             "motor_position": motor_position.detach().cpu().clone(),
                             "motor_velocity": motor_velocity.detach().cpu().clone()}
        self.compute_stage = "feedback"
        q, dq, jacobian = self._feedback(motor_position, motor_velocity)
        self.compute_stage = "virtual_response"
        self.fault_inputs.update(virtual_position=q.detach().cpu().clone(),
                                 virtual_velocity=dq.detach().cpu().clone(), jacobian=jacobian.detach().cpu().clone())
        virtual_effort = self.inner.compute(targets, q, dq).clone()
        self.compute_stage = "torque_mapping"
        self.fault_inputs["virtual_effort_nm"] = virtual_effort.detach().cpu().clone()
        mapped = virtual_effort.clone()
        for index in range(self.count):
            mapped[index, :4] = torch.mv(jacobian[index].T, virtual_effort[index, :4])
        self.last_motor_position.copy_(motor_position)
        self.last_motor_velocity.copy_(motor_velocity)
        self.last_virtual_position.copy_(q)
        self.last_virtual_velocity.copy_(dq)
        self.last_jacobian.copy_(jacobian)
        self.last_virtual_effort.copy_(virtual_effort)
        self.last_mapped_effort.copy_(mapped)
        self.last_virtual_power.copy_((virtual_effort * dq).sum(-1))
        self.last_mapped_power.copy_((mapped * motor_velocity).sum(-1))
        self.work_residual.copy_(self.last_virtual_power - self.last_mapped_power)
        self.compute_stage = "power_consistency"
        self.fault_inputs["mapped_effort_nm"] = mapped.detach().cpu().clone()
        for key, value in power_consistency(jacobian, virtual_effort, motor_velocity, dq, mapped).items():
            self.power_evidence[key].copy_(value)
        self.fault_inputs.update({key: value.detach().cpu().clone() for key, value in self.power_evidence.items()})
        if any(not torch.isfinite(value).all() for value in
               (self.last_virtual_power, self.last_mapped_power, self.work_residual)):
            raise FloatingPointError("实际float32功率计算产生非有限值")
        if (self.power_evidence["mapping_ideal_relative_work_residual"] > IDEAL_POWER_TOLERANCE).any():
            raise FloatingPointError("float64理想虚功恒等式残差超限")
        if (self.power_evidence["mapping_actual_relative_work_residual"] > ACTUAL_POWER_TOLERANCE).any():
            raise FloatingPointError("实际float32映射输出的绝对功率项归一化残差超限")
        self.records.append({key: value.detach().cpu().clone() for key, value in self.evidence().items()})
        self.compute_stage = "completed"
        return self.last_mapped_effort.clone()

    def clear_records(self):
        self.records.clear()

    def contract(self):
        return {**self.inner.contract(), "replay_mapping": {
            "input_coordinates": "virtual_joint_target_rad_and_wheel_velocity_rad_s",
            "response_role": "source_training_virtual_actuator_proxy",
            "output_coordinates": "actual_motor_torque_nm",
            "torque_mapping": "J(qm).T_after_virtual_response_before_actual_friction_and_limits",
            "virtual_effort_limit_before_mapping": False,
            "power_validation": {
                "ideal": {"dtype": "float64", "velocity": "J_float64_times_motor_velocity_float64",
                          "effort": "J_float64_transpose_times_virtual_effort_float64",
                          "relative_tolerance": IDEAL_POWER_TOLERANCE},
                "actual": {"inputs": "actual_float32_feedback_and_mapped_effort",
                           "power_accumulation_dtype": "float64", "relative_tolerance": ACTUAL_POWER_TOLERANCE},
                "normalization": "1W_plus_sum_abs_per_axis_virtual_power_plus_sum_abs_per_axis_motor_power",
                "scope": "before_actual_friction_and_effort_limits", "nonfinite_is_error": True},
            "geometry": self.geometry.identity, "hardware_verified": False,
            "external_torque_response_identified": False}}

    def evidence(self):
        return {"mapping_motor_position": self.last_motor_position.clone(),
                "mapping_motor_velocity": self.last_motor_velocity.clone(),
                "mapping_virtual_position": self.last_virtual_position.clone(),
                "mapping_virtual_velocity": self.last_virtual_velocity.clone(),
                "mapping_jacobian": self.last_jacobian.clone(),
                "mapping_virtual_effort_nm": self.last_virtual_effort.clone(),
                "mapping_motor_effort_nm": self.last_mapped_effort.clone(),
                "mapping_virtual_power_w": self.last_virtual_power.clone(),
                "mapping_motor_power_w": self.last_mapped_power.clone(),
                "mapping_work_residual_w": self.work_residual.clone(),
                **{key: value.clone() for key, value in self.power_evidence.items()}}
