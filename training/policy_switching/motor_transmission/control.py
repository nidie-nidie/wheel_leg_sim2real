from __future__ import annotations

from copy import copy

import numpy as np
import torch

from policy_switching.bootstrap import use_frozen_sources
from policy_switching.contracts import JOINTS, REFERENCE, check_effort


MOTOR_JOINTS = ("jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right")
MODES = ("virtual_direct_ideal", "chassis_mapped_ideal", "chassis_mapped_legacy_pace")


def shortest_angle(value):
    return np.arctan2(np.sin(value), np.cos(value))


class TransmissionController:
    def __init__(self, geometry, stiffness, damping, effort_limits, mode):
        if mode not in MODES:
            raise ValueError(f"未知传动验证条件：{mode}")
        self.geometry, self.mode = geometry, mode
        self.stiffness = np.asarray(stiffness, dtype=float).copy()
        self.damping = np.asarray(damping, dtype=float).copy()
        self.effort_limits = np.asarray(effort_limits, dtype=float).copy()
        if (self.stiffness.ndim != 2 or self.stiffness.shape[1] != 6
                or self.damping.shape != self.stiffness.shape
                or self.effort_limits.shape != self.stiffness.shape
                or not np.isfinite(self.stiffness).all() or not np.isfinite(self.damping).all()
                or np.any(self.stiffness < 0) or np.any(self.damping < 0)):
            raise ValueError("传动控制器需要有限[N,6]软件增益与能力")
        check_effort(self.effort_limits, self.effort_limits)
        self.count = len(self.stiffness)
        self.motor_joint_names = JOINTS if mode == MODES[0] else MOTOR_JOINTS
        self.responses = None
        self.steps = 0
        if mode == MODES[2]:
            use_frozen_sources()
            from supermimic_isaac.pace_response import PaceResponse

            self.responses = (PaceResponse(JOINTS[:4], self.count, dtype=torch.float64),
                              PaceResponse(JOINTS[4:], self.count, dtype=torch.float64))

    def prime(self, full_q, joint_names):
        position = np.asarray(full_q, dtype=float)
        if position.shape != (self.count, len(joint_names)) or not np.isfinite(position).all():
            raise ValueError("传动初始化需要全部有限真实关节角")
        motor = position[:, [joint_names.index(name) for name in MOTOR_JOINTS]]
        virtual, _ = self.geometry.forward(motor[:, :4])
        if self.responses is not None:
            self.responses[0].prime(torch.as_tensor(virtual))
            self.responses[1].prime(torch.as_tensor(motor[:, 4:].copy()))
        self.steps = 0

    def compute(self, action, full_q, full_dq, joint_names):
        action = np.asarray(action, dtype=float)
        if action.shape != (self.count, 6) or not np.isfinite(action).all():
            raise ValueError("传动动作必须是有限[N,6]")
        targets = np.zeros((self.count, 6, 3))
        targets[:, :4, 0] = REFERENCE + .35 * action[:, :4]
        targets[:, 4:, 1] = 25. * action[:, 4:] * [1., -1.]
        return self.compute_targets(targets, full_q, full_dq, joint_names)

    def compute_targets(self, targets, full_q, full_dq, joint_names):
        q, dq, targets = (np.asarray(value, dtype=float) for value in (full_q, full_dq, targets))
        if (q.shape != (self.count, len(joint_names)) or dq.shape != q.shape
                or targets.shape != (self.count, 6, 3)
                or not all(np.isfinite(value).all() for value in (q, dq, targets))):
            raise ValueError("传动状态和目标形状或数值无效")
        motor_ids = [joint_names.index(name) for name in MOTOR_JOINTS]
        virtual_ids = [joint_names.index(name) for name in JOINTS]
        qm, dqm = q[:, motor_ids], dq[:, motor_ids]
        qv, jacobian = self.geometry.forward(qm[:, :4])
        dqv = np.einsum("nij,nj->ni", jacobian, dqm[:, :4])
        truth_q, truth_dq = q[:, virtual_ids], dq[:, virtual_ids]
        feedback_q = np.concatenate((qv, qm[:, 4:]), axis=-1)
        feedback_dq = np.concatenate((dqv, dqm[:, 4:]), axis=-1)
        if self.mode == MODES[0]:
            feedback_q, feedback_dq = truth_q.copy(), truth_dq.copy()
        pd = (self.stiffness * (targets[..., 0] - feedback_q)
              + self.damping * (targets[..., 1] - feedback_dq) + targets[..., 2])
        response_effort = pd.copy()
        pace = {}
        if self.responses is not None:
            for name, columns, response in (("legs", slice(0, 4), self.responses[0]),
                                            ("wheels", slice(4, 6), self.responses[1])):
                response.compute(torch.as_tensor(targets[:, columns].copy()),
                    torch.as_tensor(feedback_q[:, columns].copy()), torch.as_tensor(feedback_dq[:, columns].copy()),
                    torch.as_tensor(self.stiffness[:, columns].copy()), torch.as_tensor(self.damping[:, columns].copy()),
                    torch.full_like(torch.as_tensor(self.effort_limits[:, columns]), 1e30))
                response_effort[:, columns] = response.computed_effort.numpy()
                pace[name] = {"steps": response.steps.numpy().copy(),
                              "delayed_targets": response.last_delayed_targets.numpy().copy()}
        mapped = response_effort.copy()
        if self.mode != MODES[0]:
            mapped[:, :4] = np.einsum("nji,nj->ni", jacobian, response_effort[:, :4])
        applied = np.clip(mapped, -self.effort_limits, self.effort_limits)
        power_virtual = np.sum(response_effort[:, :4] * dqv, axis=-1)
        mapped_power = np.sum(mapped[:, :4] * dqm[:, :4], axis=-1)
        actual_power = np.sum(applied[:, :4] * dqm[:, :4], axis=-1)
        if self.mode == MODES[0]:
            power_virtual = np.sum(response_effort[:, :4] * truth_dq[:, :4], axis=-1)
            mapped_power = np.sum(mapped[:, :4] * truth_dq[:, :4], axis=-1)
            actual_power = np.sum(applied[:, :4] * truth_dq[:, :4], axis=-1)
        singular_values = np.linalg.svd(jacobian, compute_uv=False)
        audit = {"mode": self.mode, "steps": self.steps + 1,
            "motor_joint_names": list(self.motor_joint_names), "encoder_joint_names": list(MOTOR_JOINTS),
            "pace_coordinate_approximation": self.responses is not None,
            "encoder_position_rad": qm.copy(), "encoder_velocity_rad_s": dqm.copy(),
            "virtual_position_rad": qv, "virtual_velocity_rad_s": dqv,
            "truth_virtual_position_rad": truth_q[:, :4].copy(),
            "truth_virtual_velocity_rad_s": truth_dq[:, :4].copy(),
            "position_error_rad": shortest_angle(qv - truth_q[:, :4]),
            "velocity_error_rad_s": dqv - truth_dq[:, :4], "jacobian": jacobian,
            "minimum_singular_value": singular_values[:, -1],
            "condition_number": singular_values[:, 0] / singular_values[:, -1],
            "targets": targets.copy(), "ideal_virtual_effort_nm": pd,
            "response_virtual_effort_nm": response_effort, "unclipped_motor_effort_nm": mapped,
            "applied_motor_effort_nm": applied, "effort_limits_nm": self.effort_limits.copy(),
            "motor_saturation": np.abs(mapped) > self.effort_limits,
            "virtual_power_w": power_virtual, "unclipped_motor_power_w": mapped_power,
            "virtual_work_residual_w": mapped_power - power_virtual,
            "saturated_motor_power_w": actual_power, "saturation_power_difference_w": actual_power - mapped_power,
            "pace": pace}
        if not all(np.isfinite(value).all() for value in (pd, response_effort, mapped, applied, singular_values)):
            raise FloatingPointError("传动力矩或雅可比包含非有限值")
        self.steps += 1
        return applied, audit


class EncoderHistories:
    def __init__(self, backend, mode):
        from policy_switching.observations import Histories

        self.backend, self.mode, self.histories = backend, mode, Histories()

    def observe(self, snapshot, command):
        if self.mode == MODES[0]:
            return self.histories.observe(snapshot, command)
        motor_ids = [snapshot.joint_names.index(name) for name in MOTOR_JOINTS[:4]]
        virtual_ids = [snapshot.joint_names.index(name) for name in JOINTS[:4]]
        geometry = self.backend.geometry
        qv, jacobian = geometry.forward(snapshot.joint_position[:, motor_ids])
        dqv = np.einsum("nij,nj->ni", jacobian, snapshot.joint_velocity[:, motor_ids])
        observed = copy(snapshot)
        observed.joint_position = snapshot.joint_position.copy()
        observed.joint_velocity = snapshot.joint_velocity.copy()
        observed.joint_position[:, virtual_ids] = qv
        observed.joint_velocity[:, virtual_ids] = dqv
        return self.histories.observe(observed, command)


def make_encoder_histories(backend, mode):
    """Create the Fudan-style encoder feedback history for a mapped backend."""
    if mode == MODES[0]:
        return EncoderHistories(backend, mode)
    if mode not in MODES:
        raise ValueError(f"未知传动观测模式：{mode}")
    return EncoderHistories(backend, mode)
