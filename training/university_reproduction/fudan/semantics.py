from __future__ import annotations

from dataclasses import dataclass

import torch

from .contract import LEG_INDICES, WHEEL_INDICES
from .upstream import task_config


REWARD_WEIGHTS = task_config()["rewards"]["scales"]


def periodic_velocity(q: torch.Tensor, previous_q: torch.Tensor, dt: float) -> torch.Tensor:
    return (torch.remainder(q - previous_q + torch.pi, 2 * torch.pi) - torch.pi) / dt


def rotate_inverse(quaternion_wxyz: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    scalar = quaternion_wxyz[..., :1]
    axis = quaternion_wxyz[..., 1:]
    return vectors * (2 * scalar.square() - 1) - 2 * scalar * torch.cross(axis, vectors, dim=-1) + 2 * axis * (axis * vectors).sum(-1, keepdim=True)


def serial_torques(actions, q, dq, default_q, kp, kd, torque_scale, effort_limits):
    pos_ref = actions * 0.5
    pos_ref[:, WHEEL_INDICES] = 0
    vel_ref = actions * 10.0
    vel_ref[:, LEG_INDICES] = 0
    raw = (kp * (pos_ref + default_q - q) + kd * (vel_ref - dq)) * torque_scale
    return torch.clamp(raw, -effort_limits, effort_limits)


def proprioception(base_ang_vel, projected_gravity, commands, q, default_q, dq, actions):
    scales = commands.new_tensor([2.0, 0.25, 5.0])
    result = torch.cat((base_ang_vel * 0.25, projected_gravity, commands[:, :3] * scales,
                        (q[:, LEG_INDICES] - default_q[:, LEG_INDICES]), dq * 0.05, actions), dim=-1)
    if result.shape[1] != 25:
        raise ValueError("复旦Actor观测必须为25维")
    return result


def privileged_observation(base_lin_vel, clean_obs, previous_actions, dof_acc, root_z,
                          measured_heights, torques, base_mass, base_com_offset,
                          default_q, raw_default_q, friction, restitution):
    heights = torch.clamp(root_z[:, None] - 0.5 - measured_heights, -1.0, 1.0) * 5.0
    result = torch.cat((base_lin_vel * 2.0, clean_obs, previous_actions[:, :, 0],
                        previous_actions[:, :, 1], dof_acc * 0.0025, heights,
                        torques * 0.05, (base_mass - base_mass.mean()).view(-1, 1),
                        base_com_offset, default_q - raw_default_q,
                        friction.reshape(-1, 1), restitution.reshape(-1, 1)), dim=-1)
    if result.shape[1] != 141:
        raise ValueError("复旦特权观测必须为141维，需要77个高度采样点")
    return result


def noise_scales(reference: torch.Tensor) -> torch.Tensor:
    scales = reference.new_zeros(25)
    scales[:3] = 0.2 * 0.25
    scales[3:6] = 0.05
    scales[9:13] = 0.02
    scales[13:19] = 1.5 * 0.05
    return scales


def observation_and_history(clean_obs, history, generator=None, add_noise=True):
    obs = clean_obs.clone()
    if add_noise:
        noise = torch.rand(obs.shape, dtype=obs.dtype, device=obs.device, generator=generator)
        obs += (2 * noise - 1) * noise_scales(obs)
    # 原任务先更新历史，再在step返回处裁剪obs；历史保留裁剪前的数值。
    history = torch.cat((history[:, 25:], obs), dim=-1)
    return torch.clamp(obs, -100.0, 100.0), history


def soft_position_limits(lower, upper):
    bounded = torch.isfinite(lower) & torch.isfinite(upper)
    middle = (torch.where(bounded, lower, 0) + torch.where(bounded, upper, 0)) / 2
    radius = (torch.where(bounded, upper, 0) - torch.where(bounded, lower, 0)) * 0.5 * 0.97
    return torch.stack((torch.where(bounded, middle - radius, lower),
                        torch.where(bounded, middle + radius, upper)), dim=-1)


@dataclass
class RewardState:
    base_lin_vel: torch.Tensor
    base_ang_vel: torch.Tensor
    projected_gravity: torch.Tensor
    commands: torch.Tensor
    base_height: torch.Tensor
    theta0: torch.Tensor
    q: torch.Tensor
    dq: torch.Tensor
    dof_acc: torch.Tensor
    torques: torch.Tensor
    actions: torch.Tensor
    previous_actions: torch.Tensor
    contact_forces: torch.Tensor
    penalized_contact_indices: torch.Tensor
    position_limits: torch.Tensor


def reward_terms(state: RewardState) -> dict[str, torch.Tensor]:
    s = state
    lin_error = (s.commands[:, 0] - s.base_lin_vel[:, 0]).square()
    ang_error = (s.commands[:, 1] - s.base_ang_vel[:, 2]).square()
    q = s.q[:, LEG_INDICES]
    limits = s.position_limits[list(LEG_INDICES)]
    past = s.previous_actions
    raw = {
        "tracking_lin_vel": torch.exp(-lin_error / 0.25),
        "tracking_lin_vel_enhance": torch.exp(-lin_error / 2.5) - 1,
        "tracking_ang_vel": torch.exp(-ang_error / 0.25),
        "tracking_ang_vel_enhance": torch.exp(-ang_error / 2.5) - 1,
        "base_height": torch.exp(-(s.base_height - s.commands[:, 2]).square() / 0.001),
        "nominal_state": (s.theta0[:, 0] - s.theta0[:, 1]).square(),
        "lin_vel_z": s.base_lin_vel[:, 2].square(),
        "ang_vel_xy": s.base_ang_vel[:, :2].square().sum(-1),
        "orientation": s.projected_gravity[:, :2].square().sum(-1),
        "dof_vel": s.dq[:, :2].square().sum(-1) + s.dq[:, 3:5].square().sum(-1),
        "dof_acc": s.dof_acc.square().sum(-1),
        "torques": s.torques.square().sum(-1),
        "action_rate": (past[:, :, 0] - s.actions).square().sum(-1),
        "action_smooth": (s.actions[:, LEG_INDICES] - 2 * past[:, LEG_INDICES, 0] + past[:, LEG_INDICES, 1]).square().sum(-1),
        "collision": (s.contact_forces[:, s.penalized_contact_indices].norm(dim=-1) > 0.1).float().sum(-1),
        "dof_pos_limits": ((limits[:, 0] - q).clamp(min=0) + (q - limits[:, 1]).clamp(min=0)).sum(-1),
    }
    return raw


def rewards(state: RewardState, dt=0.01):
    terms = {name: torch.clamp(value * REWARD_WEIGHTS[name] * dt, -dt, dt)
             for name, value in reward_terms(state).items()}
    return torch.stack(tuple(terms.values())).sum(0), terms


def termination(projected_gravity, contact_forces, termination_indices, fail_count,
                episode_length, dt=0.01, episode_seconds=20.0):
    failure = (contact_forces[:, termination_indices].norm(dim=-1) > 10.0).any(-1)
    failure |= projected_gravity[:, 2] > -0.1
    updated = fail_count * failure + failure.to(fail_count.dtype)
    timeout = episode_length > int(episode_seconds / dt)
    done = (updated > 1.0 / dt) | timeout
    return done, timeout, updated


def sample_commands(ranges: torch.Tensor, generator=None):
    if ranges.ndim != 3 or ranges.shape[1:] != (3, 2):
        raise ValueError("命令范围必须为[N,3,2]")
    uniform = torch.rand(ranges.shape[:2], dtype=ranges.dtype, device=ranges.device, generator=generator)
    return ranges[:, :, 0] + (ranges[:, :, 1] - ranges[:, :, 0]) * uniform


def theta0_from_body_positions(root_quaternion, hip_positions, wheel_positions):
    directions = wheel_positions - hip_positions
    quaternion = root_quaternion[:, None, :].expand(-1, 2, -1)
    local = rotate_inverse(quaternion, directions)
    return torch.atan2(local[:, :, 0], -local[:, :, 2])
