from __future__ import annotations

import torch

from policy_switching.contracts import JOINTS
from policy_switching.motor_transmission.control import MOTOR_JOINTS


KP = 19.902319902319903
KD = .5995115995115995
LIMITS = (18., 18., 18., 18., 2.42, 2.42)


class IdealComparisonControl:
    def __init__(self, geometry, mode, joint_names, count, dry_friction, viscous_friction):
        if mode not in ("A", "B") or len(joint_names) != 26 or count < 1:
            raise ValueError("对照控制需要明确A/B及完整26关节")
        self.geometry, self.mode = geometry, mode
        self.actual_ids = [joint_names.index(name) for name in MOTOR_JOINTS]
        self.virtual_ids = [joint_names.index(name) for name in JOINTS]
        self.count = count
        if dry_friction.shape != (count, 6) or viscous_friction.shape != (count, 6):
            raise ValueError("实际轴摩擦参数必须为N×6")
        self.dry_friction, self.viscous_friction = dry_friction, viscous_friction

    @torch.inference_mode()
    def compute(self, full_q, full_dq, virtual_request, wheel_target):
        if (full_q.shape != (self.count, 26) or full_dq.shape != full_q.shape
                or virtual_request.shape != (self.count, 4) or wheel_target.shape != (self.count, 2)
                or not all(torch.isfinite(v).all() for v in (full_q, full_dq, virtual_request, wheel_target))):
            raise ValueError("对照输入形状或数值无效")
        qm, dqm = full_q[:, self.actual_ids], full_dq[:, self.actual_ids]
        qv, jacobian = self.geometry.forward(qm[:, :4])
        dqv = torch.bmm(jacobian, dqm[:, :4, None]).squeeze(-1)
        motor_target, effective, projection = self.geometry.inverse(virtual_request, qm[:, :4])
        verified, _ = self.geometry.forward(motor_target)
        inverse_error = torch.atan2(torch.sin(verified - effective), torch.cos(verified - effective))
        if inverse_error.abs().amax() > 1e-5:
            raise ValueError("对照目标逆解回环误差超过1e-5rad")
        virtual_effort = KP * (effective - qv) - KD * dqv
        mapped_effort = torch.bmm(jacobian.transpose(1, 2), virtual_effort[..., None]).squeeze(-1)
        actual_pd_effort = KP * (motor_target - qm[:, :4]) - KD * dqm[:, :4]
        requested = torch.cat((mapped_effort if self.mode == "A" else actual_pd_effort,
                               KD * (wheel_target - dqm[:, 4:])), -1)
        loss = self.dry_friction * torch.tanh(dqm / .05) + self.viscous_friction * dqm
        before_limit = requested - loss
        limits = requested.new_tensor(LIMITS)
        applied = before_limit.clamp(-limits, limits)
        if not torch.isfinite(applied).all():
            raise FloatingPointError("对照力矩包含非有限值")
        power_virtual = (virtual_effort * dqv).sum(-1)
        power_mapped = (mapped_effort * dqm[:, :4]).sum(-1)
        singular_values = torch.linalg.svdvals(jacobian)
        audit = {
            "full_position_rad": full_q, "full_velocity_rad_s": full_dq,
            "virtual_request": virtual_request, "virtual_target": effective,
            "motor_target": motor_target, "target_projection": projection,
            "target_projection_rad": virtual_request - effective,
            "inverse_error_rad": inverse_error, "actual_position": qm, "actual_velocity": dqm,
            "virtual_position": qv, "virtual_velocity": dqv, "jacobian": jacobian,
            "jacobian_condition_number": singular_values[:, 0] / singular_values[:, -1],
            "truth_virtual_position": full_q[:, self.virtual_ids[:4]],
            "truth_virtual_velocity": full_dq[:, self.virtual_ids[:4]],
            "virtual_pd_effort_nm": virtual_effort, "mapped_effort_nm": mapped_effort,
            "actual_pd_effort_nm": actual_pd_effort, "requested_effort_nm": requested,
            "friction_loss_nm": loss, "before_limit_effort_nm": before_limit,
            "applied_effort_nm": applied, "saturation": before_limit.abs() > limits,
            "virtual_work_residual_w": power_mapped - power_virtual,
            "applied_power_w": (applied * dqm).sum(-1),
            "saturation_power_difference_w": ((applied - before_limit) * dqm).sum(-1),
        }
        return applied, audit
