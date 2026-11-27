from __future__ import annotations

import torch

from .contract import BODY_NAMES, JOINT_NAMES, HardwareContract
from .semantics import (
    RewardState, observation_and_history, periodic_velocity, privileged_observation,
    proprioception, rewards, rotate_inverse, sample_commands, serial_torques,
    soft_position_limits, termination, theta0_from_body_positions,
)
from .upstream import task_config


class SerialEnvironment:
    num_obs = 25
    num_privileged_obs = 141
    num_actions = 6
    obs_history_length = 5
    dt = 0.01
    max_episode_length_s = 20.0
    max_episode_length = 2000

    def __init__(self, backend, hardware: HardwareContract, seed=1, randomization=True, add_noise=True):
        hardware.validate()
        if tuple(backend.joint_names) != JOINT_NAMES or tuple(backend.body_names) != BODY_NAMES:
            raise ValueError("真实串联后端必须按声明顺序提供六轴和七个刚体")
        if abs(backend.physics_dt - 0.005) > 1e-12:
            raise ValueError("复旦原任务物理周期必须为5ms")
        if getattr(backend, "is_physical_backend", False) is not True:
            raise ValueError("训练环境需要真实物理后端")
        self.backend = backend
        self.hardware = hardware
        self.num_envs = backend.num_envs
        self.device = torch.device(backend.device)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.randomization = randomization
        self.add_noise = add_noise
        n = self.num_envs
        z = lambda *shape: torch.zeros(*shape, device=self.device)
        self.raw_default_q = torch.tensor(hardware.default_q_rad, device=self.device)
        self.default_q = self.raw_default_q.expand(n, -1).clone()
        self.kp = torch.tensor(hardware.stiffness_nm_rad, device=self.device).expand(n, -1).clone()
        self.kd = torch.tensor(hardware.damping_nm_s_rad, device=self.device).expand(n, -1).clone()
        self.torque_scale = torch.ones(n, 6, device=self.device)
        self.effort_limits = torch.tensor(hardware.effort_limit_nm, device=self.device)
        self.position_limits = soft_position_limits(
            torch.tensor(hardware.lower_limit_rad, device=self.device),
            torch.tensor(hardware.upper_limit_rad, device=self.device))
        self.base_com_offset = z(n, 3)
        self.base_mass_for_observation = backend.base_mass.clone()
        self._initialize_randomization()
        self.actions = z(n, 6)
        self.previous_actions = z(n, 6, 2)
        self.torques = z(n, 6)
        self.obs_history = z(n, 125)
        self.obs_buf = z(n, 25)
        self.privileged_obs_buf = z(n, 141)
        self.commands = z(n, 3)
        self.command_ranges = torch.tensor([[-2.0, 2.0], [-2.0, 2.0], [0.10, 0.20]],
                                           device=self.device).expand(n, -1, -1).clone()
        self.episode_length_buf = torch.zeros(n, device=self.device, dtype=torch.long)
        self.fail_count = torch.zeros_like(self.episode_length_buf)
        self.reset_buf = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.time_out_buf = torch.zeros_like(self.reset_buf)
        self.common_step_counter = 0
        self.penalized_indices = torch.empty(0, dtype=torch.long, device=self.device)
        self.termination_indices = torch.empty(0, dtype=torch.long, device=self.device)
        self.measured_heights = z(n, 77)
        self.episode_sums = {key: z(n) for key in task_config()["rewards"]["scales"]}
        backend.refresh()
        self.last_q = backend.q.clone()
        self.dq = backend.dq.clone()
        self.last_dq = self.dq.clone()
        self.dof_acc = z(n, 6)
        self.last_base_position = backend.root_pos_w.clone()
        self.base_lin_vel = z(n, 3)
        self.base_ang_vel = z(n, 3)
        self.projected_gravity = z(n, 3)
        self.theta0 = z(n, 2)
        self.base_height = z(n)
        self._update_derived_state()
        self.extras = {}

    def _uniform(self, shape, low, high):
        return low + (high - low) * torch.rand(shape, device=self.device, generator=self.generator)

    def _initialize_randomization(self):
        if not self.randomization:
            return
        n = self.num_envs
        buckets = self._uniform((64,), 0.6, 1.4)
        bucket_ids = torch.randint(64, (n,), device=self.device, generator=self.generator)
        parameters = {
            "base_add_mass_kg": self._uniform((n,), -1.0, 2.0),
            "base_com_offset_m": self._uniform((n, 3), -0.02, 0.02),
            "body_mass_inertia_scale": self._uniform((n, 7), 0.9, 1.1),
            "friction_coefficient": buckets[bucket_ids],
            "restitution": self._uniform((n,), 0.6, 1.0),
        }
        self.base_com_offset = parameters["base_com_offset_m"]
        self.base_mass_for_observation += parameters["base_add_mass_kg"]
        if (self.base_mass_for_observation <= 0).any():
            raise ValueError("原始质量随机化范围使本车质量非正，需显式调整硬件适配合同")
        self.backend.apply_randomization(parameters, torch.arange(n, device=self.device))
        self.kp *= self._uniform((n, 6), 0.95, 1.05)
        self.kd *= self._uniform((n, 6), 0.95, 1.05)
        self.torque_scale *= self._uniform((n, 6), 0.95, 1.05)
        self.default_q += self._uniform((n, 6), -0.03, 0.03)

    def _resample(self, ids):
        if ids.numel():
            self.commands[ids] = sample_commands(self.command_ranges[ids], self.generator)

    def _update_derived_state(self):
        b = self.backend
        self.base_lin_vel = rotate_inverse(b.root_quat_wxyz, (b.root_pos_w - self.last_base_position) / self.dt)
        self.base_ang_vel = rotate_inverse(b.root_quat_wxyz, b.root_ang_vel_w)
        gravity = b.root_pos_w.new_tensor([0.0, 0.0, -1.0]).expand(self.num_envs, -1)
        self.projected_gravity = rotate_inverse(b.root_quat_wxyz, gravity)
        self.dof_acc = (self.last_dq - self.dq) / self.dt
        self.base_height = b.root_pos_w[:, 2] - b.origins[:, 2]
        self.theta0 = theta0_from_body_positions(b.root_quat_wxyz, b.hip_pos_w, b.wheel_pos_w)

    def _clean_observation(self):
        return proprioception(self.base_ang_vel, self.projected_gravity, self.commands,
                               self.backend.q, self.default_q, self.dq, self.actions)

    def _observations(self):
        clean = self._clean_observation()
        self.privileged_obs_buf = privileged_observation(
            self.base_lin_vel, clean, self.previous_actions, self.dof_acc,
            self.backend.root_pos_w[:, 2] - self.backend.origins[:, 2], self.measured_heights,
            self.torques, self.base_mass_for_observation, self.base_com_offset,
            self.default_q, self.raw_default_q, self.backend.friction, self.backend.restitution)
        self.privileged_obs_buf.clamp_(-100, 100)
        self.obs_buf, self.obs_history = observation_and_history(
            clean, self.obs_history, self.generator, self.add_noise)

    def _command_curriculum(self, ids):
        if ids.numel() == 0 or self.common_step_counter % self.max_episode_length:
            return
        threshold = 0.7 * self.dt
        if (self.episode_sums["tracking_lin_vel"][ids].mean() / self.max_episode_length > threshold
                and self.episode_sums["tracking_ang_vel"][ids].mean() / self.max_episode_length > threshold * 0.8):
            self.command_ranges[:, 0, 0] = (self.command_ranges[:, 0, 0] - 0.1).clamp(-2.5, 0)
            self.command_ranges[:, 0, 1] = (self.command_ranges[:, 0, 1] + 0.1).clamp(0, 2.5)

    def _reset_idx(self, ids):
        if not ids.numel():
            return
        self._command_curriculum(ids)
        count = len(ids)
        root_pos = torch.tensor(self.hardware.initial_root_position_m, device=self.device).expand(count, -1) + self.backend.origins[ids]
        root_quat = torch.tensor(self.hardware.initial_root_quaternion_wxyz, device=self.device).expand(count, -1).clone()
        root_velocity = self._uniform((count, 6), -0.5, 0.5)
        self.backend.reset(ids, self.default_q[ids], torch.zeros(count, 6, device=self.device),
                           root_pos, root_quat, root_velocity)
        self.dq[ids] = 0
        self.previous_actions[ids] = 0
        self.last_dq[ids] = 0
        self.last_q[ids] = self.backend.q[ids]
        self.last_base_position[ids] = self.backend.root_pos_w[ids]
        self.episode_length_buf[ids] = 0
        self.fail_count[ids] = 0
        self._resample(ids)
        self.obs_history[ids] = self._clean_observation()[ids].repeat(1, 5)
        self.extras["episode"] = {}
        for name, values in self.episode_sums.items():
            self.extras["episode"]["rew_" + name] = values[ids].mean() / self.max_episode_length_s
            values[ids] = 0
        self.extras["episode"]["a_flat_max_command_x"] = self.command_ranges[:, 0, 1].mean()

    def reset(self):
        self.extras = {}
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        self.step(torch.zeros_like(self.actions))
        return self.obs_buf, self.obs_history

    def step(self, actions):
        if actions.shape != (self.num_envs, 6) or not torch.isfinite(actions).all():
            raise ValueError("Actor动作尺寸错误或出现非有限值")
        self.actions = actions.to(self.device).clamp(-100, 100)
        for _ in range(2):
            self.torques = serial_torques(self.actions, self.backend.q, self.dq,
                                          self.default_q, self.kp, self.kd,
                                          self.torque_scale, self.effort_limits)
            self.backend.step(self.torques)
            self.dq = periodic_velocity(self.backend.q, self.last_q, 0.005)
            self.last_q.copy_(self.backend.q)
        self.backend.refresh()
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self._update_derived_state()
        self._resample((self.episode_length_buf % 500 == 0).nonzero().flatten())
        self.reset_buf, self.time_out_buf, self.fail_count = termination(
            self.projected_gravity, self.backend.contact_forces_w, self.termination_indices,
            self.fail_count, self.episode_length_buf)
        state = RewardState(self.base_lin_vel, self.base_ang_vel, self.projected_gravity,
                            self.commands, self.base_height, self.theta0, self.backend.q,
                            self.dq, self.dof_acc, self.torques, self.actions,
                            self.previous_actions, self.backend.contact_forces_w,
                            self.penalized_indices, self.position_limits)
        reward, terms = rewards(state)
        for name, value in terms.items():
            self.episode_sums[name] += value
        self.extras = {"time_outs": self.time_out_buf.clone()}
        done = self.reset_buf.clone()
        self._reset_idx(done.nonzero().flatten())
        self._observations()
        self.previous_actions[:, :, 1] = self.previous_actions[:, :, 0]
        self.previous_actions[:, :, 0] = self.actions
        self.last_dq.copy_(self.dq)
        self.last_base_position.copy_(self.backend.root_pos_w)
        return (self.obs_buf, self.privileged_obs_buf, reward, done, self.extras, self.obs_history)

    def get_observations(self):
        return self.obs_buf, self.obs_history

    def get_privileged_observations(self):
        return self.privileged_obs_buf
