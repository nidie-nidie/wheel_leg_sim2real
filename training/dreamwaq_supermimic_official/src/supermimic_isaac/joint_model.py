from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from tensordict import TensorDict

from mjlab.utils.lab_api.math import quat_inv, quat_mul
from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.models import Dynamics
from supermimic.replay_buffer import ReplayBuffer
from supermimic.representations import StateRepresentation
from supermimic.utils.helpers import quat_to_rot6d
from wheelleg_dreamwaq.schemas.frames import projected_gravity_from_quaternion, quat_rotate_inverse_wxyz
from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.observations import (
    ActorObservationNoiseV1, PhysicalActorFieldsV1, add_actor_observation_noise,
)
from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.rewards import (
    RawSplitStraightRewardWeights, compute_reward_terms,
)

from .baseline701 import sample_actor_noise
from .contracts import REWARD_TERM_NAMES
from .dreamwaq_reward import DreamWaQRewardState, reward_contract
from .model_env import StandingRepresentation
from .heading import heading_parameters, heading_step
from .task import TaskConfig, append_history, projected_gravity, quat_apply_inverse


@dataclass
class JointWorldModelLearnerCfg(WorldModelLearnerCfg):
    nominal_error_torque: float = 1.0
    nominal_error_phi_phase: float = .1


class JointRepresentation(StateRepresentation):
    LOSS_WEIGHT_CONFIG = {
        **StandingRepresentation.LOSS_WEIGHT_CONFIG,
        "reward_torque": "nominal_error_torque",
        "reward_phi_phase": "nominal_error_phi_phase",
    }

    def __init__(self, task: TaskConfig):
        super().__init__()
        self.base = StandingRepresentation(task)
        self.task = task
        self.full_state_dim = 73
        self.rep_state_dim = 74
        self.prediction_dim = 42
        self.num_joints = 26
        self.dt = task.dt
        self.substep_coeff = self.base.substep_coeff

    def represent(self, full_state: Tensor) -> Tensor:
        if full_state.shape[-1] != self.full_state_dim:
            raise ValueError("联合世界模型真实状态必须为73维")
        phi = full_state[..., 71:73]
        phase = torch.stack((phi.sin(), phi.cos()), dim=-1).flatten(-2)
        return torch.cat((self.base.represent(full_state[..., :65]), full_state[..., 65:71], phase), -1)

    def extract_aux_state(self, full_state: Tensor) -> Tensor:
        return full_state[..., :7]

    def apply_prediction(
        self, aux_state: Tensor, curr_rep_state: Tensor, prediction: Tensor, dt: float,
    ) -> tuple[Tensor, Tensor]:
        if curr_rep_state.shape[-1] != 74 or prediction.shape[-1] != 42:
            raise ValueError("联合表示和预测必须分别为74和42维")
        auxiliary, base = self.base.apply_prediction(aux_state, curr_rep_state[..., :64], prediction[..., :32], dt)
        # phi相位预测为残差；零输出保持原相位，并在每步投影回单位圆。
        phase = (curr_rep_state[..., 70:74] + prediction[..., 38:42]).unflatten(-1, (2, 2))
        norm = torch.linalg.vector_norm(phase, dim=-1, keepdim=True)
        # 极端残差恰好抵消原相位时保留原方向，避免atan2(0,0)。
        normalized = phase / norm.clamp_min(1e-6)
        normalized = torch.where(norm > 1e-6, normalized, curr_rep_state[..., 70:74].unflatten(-1, (2, 2)))
        return auxiliary, torch.cat((base, prediction[..., 32:38], normalized.flatten(-2)), -1)

    def reconstruct_full_state(self, aux_state: Tensor, rep_state: Tensor) -> Tensor:
        if rep_state.shape[-1] != 74:
            raise ValueError("联合世界模型表示必须为74维")
        phase = rep_state[..., 70:74].unflatten(-1, (2, 2))
        phi = torch.atan2(phase[..., 0], phase[..., 1])
        return torch.cat((self.base.reconstruct_full_state(aux_state, rep_state[..., :64]),
                          rep_state[..., 64:70], phi), -1)

    def loss_blocks(self, rep_state: Tensor, aux_state: Tensor) -> dict[str, Tensor]:
        return {**self.base.loss_blocks(rep_state[..., :64], aux_state),
                "reward_torque": rep_state[..., 64:70], "reward_phi_phase": rep_state[..., 70:74]}

    def joint_state(self, rep_state: Tensor) -> Tensor:
        return self.base.joint_state(rep_state[..., :64])

    def world_frame_bodies(self, aux_state: Tensor, rep_state: Tensor):
        return self.base.world_frame_bodies(aux_state, rep_state[..., :64])

    def compute_wm_obs(self, rep_state: Tensor, aux_state: Tensor, joint_state: Tensor, sim_ctx: Tensor) -> Tensor:
        return self.base.compute_wm_obs(rep_state[..., :64], aux_state, joint_state, sim_ctx)


class JointContext(nn.Module):
    def __init__(self, task: TaskConfig):
        super().__init__()
        data = task.metadata["physics"]["randomization"]
        if data.get("physx_readback_verified") is not True:
            raise ValueError("联合上下文要求已核对PhysX实际随机化")
        names = ("wheel_friction", "environment_leg_reference", "realized_stiffness",
                 "realized_damping", "realized_effort_limit")
        widths = (1, 4, 6, 6, 6)
        chunks = []
        count = None
        for name, width in zip(names, widths, strict=True):
            if name not in data:
                raise ValueError(f"联合上下文缺少实际随机化字段{name}")
            values = torch.as_tensor(data[name], device=task.device, dtype=torch.float32)
            if name == "wheel_friction" and values.ndim == 1:
                values = values[:, None]
            if count is None:
                count = values.shape[0]
            if values.shape != (count, width) or not torch.isfinite(values).all():
                raise ValueError(f"联合上下文字段{name}形状或数值不合法")
            chunks.append(values)
        raw = torch.cat(chunks, -1)
        center = torch.cat((raw.new_tensor([1.]), task.q_reference[:4],
                            raw.new_tensor([120.] * 4 + [0.] * 2 + [4.] * 4 + [.6] * 2
                                           + [18.] * 4 + [2.42] * 2)))
        half_width = raw.new_tensor([.4] + [.03] * 4 + [6.] * 4 + [1.] * 2
                                   + [.2] * 4 + [.03] * 2 + [.9] * 4 + [.121] * 2)
        normalized = (raw - center) / half_width
        if count == 0 or (normalized.abs() > 1.0001).any():
            raise ValueError("实际随机化超出701固定物理缩放范围")
        if raw[:, 9:11].count_nonzero():
            raise ValueError("701轮端实际刚度必须为零")
        self.register_buffer("raw", raw)
        self.register_buffer("normalized", normalized)
        self.register_buffer("center", center)
        self.register_buffer("half_width", half_width)

    @property
    def reference(self) -> Tensor:
        return self.raw[:, 1:5]

    def by_environment(self, ids: Tensor | None = None) -> Tensor:
        return self.normalized if ids is None else self.normalized[ids]

    def denormalize(self, normalized: Tensor) -> Tensor:
        if normalized.shape[-1] != 23:
            raise ValueError("联合动力学上下文必须为23维")
        return normalized * self.half_width + self.center

    def validate_friction(self, friction: Tensor) -> None:
        values = torch.as_tensor(friction, device=self.raw.device, dtype=self.raw.dtype)
        if values.ndim == 1:
            values = values[:, None]
        if values.shape != self.raw[:, :1].shape or not torch.equal(values, self.raw[:, :1]):
            raise ValueError("实际摩擦与联合上下文不同")


def _control_vector(values: Tensor) -> Tensor:
    # ControlFrameV1固定矩阵的同一分量重排，展开内无全局CPU张量传输。
    return torch.stack((-values[..., 1], values[..., 0], values[..., 2]), -1)


def joint_actor_observation(
    full_state: Tensor, command: Tensor, previous_action: Tensor, task: TaskConfig,
    *, reference: Tensor, noise: ActorObservationNoiseV1 | None = None,
) -> Tensor:
    angular = quat_apply_inverse(full_state[..., 3:7], full_state[..., 36:39])
    gravity = projected_gravity(full_state)
    if task.control_frame == "ControlFrameV1":
        angular = _control_vector(angular)
        gravity = _control_vector(gravity)
    physical = PhysicalActorFieldsV1(angular, gravity, command, full_state[..., 7:11] - reference,
                                    full_state[..., 39:45] * task.control_sign, previous_action)
    if noise is not None:
        physical = add_actor_observation_noise(physical, noise)
    n = task.normalization
    # raw动作的有限性在采集边界核验；展开内避免同步CPU布尔判断。
    return torch.cat((n.normalize_angular_velocity(physical.angular_velocity),
                      n.normalize_projected_gravity(physical.projected_gravity),
                      n.normalize_command(physical.command),
                      n.normalize_leg_position_error(physical.leg_position_error),
                      n.normalize_joint_velocity(physical.joint_velocity), physical.previous_action), -1)


def joint_command(initial_command: Tensor, episode_step: Tensor) -> Tensor:
    boundaries = episode_step.new_tensor([100, 150, 250, 300, 400], dtype=torch.long)
    indices = torch.bucketize(episode_step.contiguous(), boundaries, right=True)
    factors = initial_command.new_tensor([1., 0., -1., 0., 1., 0.])[indices]
    return torch.cat((initial_command[..., :2] * factors[..., None], initial_command[..., 2:3]), -1)


def joint_reward(
    before: Tensor, terminal: Tensor, action: Tensor, previous_action: Tensor,
    previous_previous_action: Tensor, command: Tensor, terminated: Tensor,
    task: TaskConfig, weights: RawSplitStraightRewardWeights,
) -> tuple[Tensor, Tensor]:
    # 保留原reward_state的物理坐标、四元数归一化、速度差分和所有字段定义。
    # 符号使用已有设备buffer，固定旋转用分量重排，避免CUDA Graph中的CPU常量复制。
    quaternion = terminal[..., 3:7]
    velocity = terminal[..., 39:45] * task.control_sign
    before_velocity = before[..., 39:45] * task.control_sign
    state = DreamWaQRewardState(
        _control_vector(quat_rotate_inverse_wxyz(quaternion, terminal[..., 33:36])),
        _control_vector(quat_rotate_inverse_wxyz(quaternion, terminal[..., 36:39])),
        _control_vector(projected_gravity_from_quaternion(quaternion)), terminal[..., 2:3],
        terminal[..., 7:13] * task.control_sign, velocity, (velocity - before_velocity) / task.dt,
        terminal[..., 65:71] * task.control_sign, action, previous_action, previous_previous_action,
        command, terminal[..., 71:73],
    )
    terms = compute_reward_terms(state, weights, terminated)
    weighted = [terms[name] * (getattr(weights, name) * task.dt) for name in REWARD_TERM_NAMES]
    matrix = torch.stack(weighted, -1)
    # 与真实原实现保持同一分项累加顺序，数值核验允许浮点舍入误差。
    total = torch.zeros_like(terminated, dtype=terminal.dtype)
    for name, term in terms.items():
        total = total + term * (getattr(weights, name) * task.dt)
    return total, matrix


def joint_termination(state: Tensor, episode_step: Tensor, task: TaskConfig, soft: bool = False) -> Tensor:
    upright = -projected_gravity(state)[..., 2]
    active = episode_step >= task.grace_steps
    if soft:
        midpoint = (task.min_base_height + task.max_base_height) / 2.
        half_range = (task.max_base_height - task.min_base_height) / 2.
        height_error = (state[..., 2] - midpoint).abs() / half_range
        tilt_error = (1. - upright) / (1. - math.cos(task.tilt_threshold))
        probability = torch.sigmoid((torch.maximum(height_error, tilt_error) - 1.) / .05)
        return torch.where(active, probability, torch.zeros_like(probability))
    invalid = ((state[..., 2] < task.min_base_height) | (state[..., 2] > task.max_base_height)
               | (upright < math.cos(task.tilt_threshold)))
    return active & invalid


def joint_critic_observation(
    full_state: Tensor, command: Tensor, sim_ctx: Tensor, episode_step: Tensor,
    previous_action: Tensor, previous_previous_action: Tensor, representation: JointRepresentation,
    initial_command: Tensor,
    heading_reference: Tensor | None = None, heading_was_turning: Tensor | None = None,
) -> Tensor:
    task = representation.task
    quaternion = full_state[..., 3:7]
    relative_position = quat_apply_inverse(quaternion, task.target_position - full_state[..., :3])
    target_quaternion = task.target_quaternion.expand_as(quaternion)
    relative_rotation = quat_to_rot6d(quat_mul(quat_inv(quaternion), target_quaternion))
    progress = (episode_step / task.episode_steps).unsqueeze(-1)
    result = torch.cat((representation.represent(full_state), relative_position, relative_rotation,
                        command, sim_ctx, progress, previous_action, previous_previous_action, initial_command), -1)
    if task.metadata["physics"].get("heading_control") is not None:
        if heading_reference is None or heading_was_turning is None:
            raise ValueError("航向Critic缺少完整控制状态")
        controller = torch.stack((heading_reference.sin(), heading_reference.cos(), heading_was_turning.float()), -1)
        result = torch.cat((result, controller), -1)
    return result


class JointModelEnv:
    def __init__(
        self, dynamics: Dynamics, representation: JointRepresentation, task: TaskConfig,
        replay_buffer: ReplayBuffer, batch_size: int = 4096,
    ):
        self.dynamics = dynamics
        self.representation = representation
        self.task = task
        self.replay_buffer = replay_buffer
        self.num_envs = batch_size
        self.num_actions = 6
        self.max_step_reward = .08
        self.device = task.device
        self.sim_context = JointContext(task)
        self.weights = RawSplitStraightRewardWeights(**reward_contract()["weights"])
        self.heading_parameters = heading_parameters(task.metadata)
        # 原坐标转换含CPU字面常量；CUDA展开在官方预热时成图，捕获时仅运行设备运算。
        compile_functions = self.device.type == "cuda"
        self._reward = torch.compile(joint_reward, fullgraph=True) if compile_functions else joint_reward
        self._actor_observation = (torch.compile(joint_actor_observation, fullgraph=True)
                                   if compile_functions else joint_actor_observation)
        self._command = torch.compile(joint_command, fullgraph=True) if compile_functions else joint_command

    def sample_initial_states(self) -> TensorDict:
        window, padded = self.replay_buffer.sample_causal(5, self.num_envs)
        current = window[:, -1]
        states = window["state"]
        context = self.sim_context.denormalize(window["sim_ctx"])
        history = joint_actor_observation(
            states.reshape(-1, 73), window["command"].reshape(-1, 3),
            window["prev_action"].reshape(-1, 6), self.task,
            reference=context[..., 1:5].reshape(-1, 4),
            noise=sample_actor_noise(self.num_envs * 5, self.device),
        ).reshape(self.num_envs, 5, 25)
        first_real = padded.long().sum(-1)
        initial_frame = history[torch.arange(self.num_envs, device=self.device), first_real]
        history = torch.where(padded[..., None], initial_frame[:, None], history)
        fields = {"state": current["state"], "history": history, "prev_action": current["prev_action"],
             "prev_prev_action": current["prev_prev_action"], "command": current["command"],
             "initial_command": current["initial_command"], "sim_ctx": current["sim_ctx"],
             "episode_step": current["episode_step"]}
        if self.heading_parameters:
            fields.update(heading_reference=current["heading_reference"],
                          heading_was_turning=current["heading_was_turning"])
        return TensorDict(fields, batch_size=[self.num_envs], device=self.device).detach()

    def reset(self, batch: TensorDict | None = None) -> TensorDict:
        batch = self.sample_initial_states() if batch is None else batch.detach()
        self.aux_state = self.representation.extract_aux_state(batch["state"])
        self.rep_state = self.representation.represent(batch["state"])
        self.history = batch["history"]
        self.last_actions = batch["prev_action"]
        self.previous_previous_actions = batch["prev_prev_action"]
        self.command = batch["command"]
        self.initial_command = batch["initial_command"]
        self.sim_ctx = batch["sim_ctx"]
        self.episode_step = batch["episode_step"]
        self.heading_reference = batch["heading_reference"].squeeze(-1) if self.heading_parameters else None
        self.heading_was_turning = batch["heading_was_turning"] if self.heading_parameters else None
        return self.get_observations()

    def get_observations(self) -> TensorDict:
        full = self.representation.reconstruct_full_state(self.aux_state, self.rep_state)
        critic = joint_critic_observation(full, self.command, self.sim_ctx, self.episode_step,
                                          self.last_actions, self.previous_previous_actions, self.representation,
                                          self.initial_command, self.heading_reference, self.heading_was_turning)
        return TensorDict({"history": self.history, "critic": critic},
                          batch_size=[full.shape[0]], device=self.device)

    def step(self, raw_action: Tensor) -> tuple[TensorDict, Tensor, Tensor, dict]:
        before = self.representation.reconstruct_full_state(self.aux_state, self.rep_state)
        self.aux_state, self.rep_state = self.dynamics(self.rep_state, raw_action, self.aux_state, self.sim_ctx)
        terminal = self.representation.reconstruct_full_state(self.aux_state, self.rep_state)
        self.episode_step = self.episode_step + 1
        probability = joint_termination(terminal, self.episode_step, self.task, soft=True)
        reward, terms = self._reward(before, terminal, raw_action, self.last_actions,
                                    self.previous_previous_actions, self.command, probability, self.task, self.weights)
        done = torch.where(self.episode_step >= self.task.episode_steps, torch.ones_like(probability), probability)
        self.command = self._command(self.initial_command, self.episode_step)
        if self.heading_parameters:
            self.command, self.heading_reference, self.heading_was_turning = heading_step(
                terminal, self.command, self.heading_reference, self.heading_was_turning, **self.heading_parameters)
        reference = self.sim_context.denormalize(self.sim_ctx)[..., 1:5]
        observation = self._actor_observation(terminal, self.command, raw_action, self.task, reference=reference,
                                             noise=sample_actor_noise(raw_action.shape[0], self.device))
        self.history = append_history(self.history, observation)
        self.previous_previous_actions = self.last_actions
        self.last_actions = raw_action
        return self.get_observations(), reward, done, {"reward_terms": terms}
