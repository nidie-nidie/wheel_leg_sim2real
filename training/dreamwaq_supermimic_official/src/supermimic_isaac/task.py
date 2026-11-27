from __future__ import annotations

import math
from dataclasses import asdict, fields, is_dataclass
from typing import Any

import torch
from torch import Tensor, nn

from wheelleg_dreamwaq.schemas.normalization import NormalizationV2, RawActionNormalizationV1
from wheelleg_dreamwaq.schemas.observation import assemble_actor_obs
from wheelleg_dreamwaq.schemas.frames import transform_usd_vector_to_control
from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.observations import (
    ActorObservationNoiseV1, PhysicalActorFieldsV1, add_actor_observation_noise, normalize_actor_fields,
)

from . import SCHEMA_VERSION
from .contracts import ACTION_PROCESSING
from .control_profile import control_contract, control_joint_indices
from .physics_audit import serial_episode_safety
from .dreamwaq_reward import reward_contract

class TaskConfig(nn.Module):
    def __init__(self, metadata: Any, device: str | torch.device = "cpu"):
        super().__init__()
        data = asdict(metadata) if is_dataclass(metadata) else dict(metadata)
        if data["schema_version"] != SCHEMA_VERSION:
            raise ValueError("任务接口版本不一致")
        self.metadata = data
        self.task_signature = data["task_signature"]
        self.num_joints = 26
        self.decimation = int(data["decimation"])
        self.dt = float(data["physics_dt"]) * self.decimation
        if self.decimation != 4 or not math.isclose(self.dt, 0.02):
            raise ValueError("任务物理周期不一致")
        shapes = {
            "action_scale": (6,), "action_offset": (6,),
            "q_reference": (26,),
        }
        for name, shape in shapes.items():
            value = torch.as_tensor(data[name], dtype=torch.float32, device=device)
            if tuple(value.shape) != shape or not torch.isfinite(value).all():
                raise ValueError(f"{name}形状或数值不合法")
            self.register_buffer(name, value.clone())
        raw_limits = data["soft_joint_limits"]
        if len(raw_limits) != 26 or any(len(row) != 2 for row in raw_limits):
            raise ValueError("软关节限位形状必须为[26,2]")
        parsed_limits = []
        for lower, upper in raw_limits:
            if any(value is not None and not math.isfinite(value) for value in (lower, upper)):
                raise ValueError("软关节限位无界必须使用null表示")
            parsed_limits.append([
                -math.inf if lower is None else lower,
                math.inf if upper is None else upper,
            ])
        limits = torch.tensor(parsed_limits, dtype=torch.float32, device=device)
        if (limits[:, 0] >= limits[:, 1]).any():
            raise ValueError("软关节限位区间必须非空")
        self.register_buffer("soft_joint_limits", limits, persistent=False)
        if (self.action_scale == 0).any():
            raise ValueError("动作映射尺度不能为零")
        norm_data = dict(data["normalization"])
        normalization_type = (RawActionNormalizationV1
                              if data["physics"].get("action_processing") == ACTION_PROCESSING else NormalizationV2)
        if "schema_version" in norm_data:
            if norm_data.pop("schema_version") != normalization_type.schema_version:
                raise ValueError("观测归一化版本不一致")
        if set(norm_data) != {field.name for field in fields(NormalizationV2)}:
            raise ValueError("归一化参数必须完整")
        self.normalization = normalization_type(**norm_data)
        if asdict(self.normalization) != asdict(NormalizationV2()):
            raise ValueError("观测归一化参数不符合原DreamWaQ契约")
        self.register_buffer("target_position", torch.tensor([0., 0., .2], device=device))
        self.register_buffer("target_quaternion", torch.tensor([1., 0., 0., 0.], device=device))
        self.register_buffer("control_sign", torch.tensor([1., 1., 1., 1., 1., -1.], device=device))
        indices = torch.tensor(control_joint_indices(data["physics"].get("control_profile")),
                               dtype=torch.long, device=device)
        self.register_buffer("control_joint_indices", indices, persistent=False)
        self.register_buffer("control_position_indices", indices + 7, persistent=False)
        self.register_buffer("control_velocity_indices", indices + 39, persistent=False)
        profile = data["physics"].get("control_profile")
        actuator_profile = data["physics"].get("actuator_profile")
        if actuator_profile is not None:
            from .pace_response import pace_contract

            contract = pace_contract(actuator_profile)
            readback = data["physics"].get("control_readback", {})
            if (profile != "serial_position.v1" or data["physics"].get("pace_response") != contract
                    or data["source_sha256"].get(contract["model_path"]) != contract["model_sha256"]
                    or readback.get("actuator_profile") != actuator_profile
                    or readback.get("native_pd_zero_verified") is not True
                    or readback.get("software_effort_verified") is not True
                    or readback.get("stiffness_range") != [[0., 0.]] * 6
                    or readback.get("damping_range") != [[0., 0.]] * 6):
                raise ValueError("PACE任务缺少同来源模型及原生零PD真实读回合同")
        elif data["physics"].get("pace_response") is not None:
            raise ValueError("PACE响应合同缺少明确执行器配置")
        if profile is not None:
            if data["physics"].get("control_mapping") != control_contract(profile):
                raise ValueError("任务串联控制映射不符")
            expected = self.action_scale.new_tensor([.35, .35, .35, .35, 25., -25.])
            if (not torch.equal(self.action_scale, expected)
                    or not torch.equal(self.action_offset[:4], self.control_reference)
                    or (self.action_offset[4:] != 0).any()):
                raise ValueError("任务串联动作尺度或参考不符")
        self.height_threshold = data["physics"]["height_error_threshold"]
        self.tilt_threshold = data["physics"]["tilt_threshold"]
        self.grace_steps = data["physics"]["grace_steps"]
        self.min_base_height = data["physics"].get("min_base_height", .2 - self.height_threshold)
        self.max_base_height = data["physics"].get("max_base_height", .2 + self.height_threshold)
        self.episode_steps = data["physics"]["episode_steps"]
        self.control_frame = data["physics"].get("control_frame", "usd_body")
        if self.control_frame not in ("usd_body", "ControlFrameV1"):
            raise ValueError("不支持的Actor控制坐标")
        self.episode_safety = data["physics"].get("episode_safety")
        safety_indices, safety_limits = [], []
        if self.episode_safety is not None:
            if "joint_world_model" in data["physics"]:
                raise ValueError("串联限位回合终止仅用于真实PPO任务")
            actual = data["physics"].get("asset_readback", {}).get("passive_joint_limits_rad", {})
            expected_safety = serial_episode_safety(profile, actual)
            if self.episode_safety != expected_safety:
                raise ValueError("串联限位回合终止与实际硬限位契约不同")
            safety_indices = self.episode_safety["state_joint_indices"]
            safety_limits = self.episode_safety["hard_limits_rad"]
        self.register_buffer("joint_limit_position_indices",
                             torch.tensor(safety_indices, dtype=torch.long, device=device) + 7,
                             persistent=False)
        self.register_buffer("joint_limit_hard_limits",
                             torch.tensor(safety_limits, dtype=torch.float64, device=device).reshape(-1, 2),
                             persistent=False)
        self.serial_buffer_reward = profile is not None
        reward_indices, reward_limits = [], []
        if self.serial_buffer_reward:
            contract = reward_contract(profile)
            if data["physics"].get("real_reward") != contract or self.episode_safety is None:
                raise ValueError("串联任务缺少匹配的5度缓冲奖励及限位终止合同")
            rule = contract["joint_limit_penalty"]
            actual = data["physics"]["asset_readback"]["passive_joint_limits_rad"]
            reward_limits = [actual[name] for name in rule["joint_names"]]
            if not torch.allclose(torch.tensor(reward_limits, dtype=torch.float64),
                                  torch.tensor(rule["hard_limits_rad"], dtype=torch.float64),
                                  atol=1e-6, rtol=0):
                raise ValueError("串联奖励实际硬界与合同不同")
            limited = rule["state_joint_indices"]
            for index, row in enumerate(raw_limits):
                if index in limited:
                    expected = torch.tensor(reward_limits[limited.index(index)], dtype=torch.float64)
                    if any(value is None for value in row) or not torch.allclose(
                            torch.tensor(row, dtype=torch.float64), expected, atol=1e-6, rtol=0):
                        raise ValueError("串联状态关节限位与真实硬界不同")
                elif row != [None, None]:
                    raise ValueError("串联仅允许jOP/jGH存在角度边界")
            reward_indices = rule["controlled_joint_indices"]
        self.register_buffer("reward_limit_control_indices",
                             torch.tensor(reward_indices, dtype=torch.long, device=device), persistent=False)
        self.register_buffer("reward_joint_hard_limits",
                             torch.tensor(reward_limits, dtype=torch.float64, device=device).reshape(-1, 2),
                             persistent=False)

    @property
    def device(self) -> torch.device:
        return self.action_scale.device

    @property
    def control_reference(self) -> Tensor:
        return self.q_reference[self.control_joint_indices[:4]]


class ActionMap(nn.Module):
    def __init__(self, task: TaskConfig):
        super().__init__()
        self.register_buffer("scale", task.action_scale)
        self.register_buffer("offset", task.action_offset)
    def proc(self, raw: Tensor) -> Tensor:
        return raw * self.scale + self.offset


def quat_conjugate(quaternion: Tensor) -> Tensor:
    return torch.cat((quaternion[..., :1], -quaternion[..., 1:]), dim=-1)


def quat_apply(quaternion: Tensor, vector: Tensor) -> Tensor:
    xyz = quaternion[..., 1:]
    cross = 2. * torch.linalg.cross(xyz, vector, dim=-1)
    return vector + quaternion[..., :1] * cross + torch.linalg.cross(xyz, cross, dim=-1)


def quat_apply_inverse(quaternion: Tensor, vector: Tensor) -> Tensor:
    return quat_apply(quat_conjugate(quaternion), vector)


def full_state_from_physics(
    root_com_pos: Tensor,
    root_quat: Tensor,
    joint_pos: Tensor,
    root_com_lin_vel: Tensor,
    root_ang_vel: Tensor,
    joint_vel: Tensor,
    env_origins: Tensor | None = None,
) -> Tensor:
    if joint_pos.shape[-1] != 26 or joint_vel.shape != joint_pos.shape:
        raise ValueError("物理关节状态必须采用完整26关节顺序")
    position = root_com_pos if env_origins is None else root_com_pos - env_origins
    return torch.cat((position, root_quat, joint_pos, root_com_lin_vel, root_ang_vel, joint_vel), -1)


def projected_gravity(full_state: Tensor) -> Tensor:
    down = torch.zeros_like(full_state[..., :3])
    down[..., 2] = -1.
    return quat_apply_inverse(full_state[..., 3:7], down)


def body_linear_velocity(full_state: Tensor, task: TaskConfig | None = None) -> Tensor:
    velocity = quat_apply_inverse(full_state[..., 3:7], full_state[..., 33:36])
    return transform_usd_vector_to_control(velocity) if task is not None and task.control_frame == "ControlFrameV1" else velocity


def actor_observation(
    full_state: Tensor, command: Tensor, previous_action: Tensor, task: TaskConfig,
    *, reference: Tensor | None = None, noise: ActorObservationNoiseV1 | None = None,
) -> Tensor:
    n = task.normalization
    angular_velocity = quat_apply_inverse(full_state[..., 3:7], full_state[..., 36:39])
    gravity = projected_gravity(full_state)
    if task.control_frame == "ControlFrameV1":
        angular_velocity = transform_usd_vector_to_control(angular_velocity)
        gravity = transform_usd_vector_to_control(gravity)
    if reference is not None or noise is not None:
        ref = task.control_reference if reference is None else reference
        fields = PhysicalActorFieldsV1(
            angular_velocity, gravity, command,
            full_state.index_select(-1, task.control_position_indices[:4]) - ref,
            full_state.index_select(-1, task.control_velocity_indices) * task.control_sign, previous_action)
        if noise is not None:
            fields = add_actor_observation_noise(fields, noise)
        return normalize_actor_fields(fields, n)
    return assemble_actor_obs(
        angular_velocity=n.normalize_angular_velocity(angular_velocity),
        projected_gravity=n.normalize_projected_gravity(gravity),
        command=n.normalize_command(command),
        leg_position_error=n.normalize_leg_position_error(
            full_state.index_select(-1, task.control_position_indices[:4]) - task.control_reference),
        joint_velocity=n.normalize_joint_velocity(
            full_state.index_select(-1, task.control_velocity_indices) * task.control_sign),
        previous_action=n.normalize_previous_action(previous_action),
    )


def initialize_history(current: Tensor) -> Tensor:
    return current.unsqueeze(1).repeat(1, 5, 1)


def append_history(history: Tensor, next_observation: Tensor, done: Tensor | None = None) -> Tensor:
    updated = torch.cat((history[:, 1:], next_observation.unsqueeze(1)), dim=1)
    if done is not None:
        updated = torch.where(done[:, None, None], initialize_history(next_observation), updated)
    return updated


def standing_reference(aux_state: Tensor, task: TaskConfig) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    batch_shape = aux_state.shape[:-1]
    position = task.target_position.expand(*batch_shape, 1, 3)
    quaternion = task.target_quaternion.expand(*batch_shape, 1, 4)
    zeros = torch.zeros_like(position)
    return position, quaternion, zeros, zeros


def standing_reward(full_state: Tensor, action: Tensor, previous_action: Tensor, task: TaskConfig) -> Tensor:
    from mjlab.utils.lab_api.math import matrix_from_quat
    from supermimic.utils.tracking_reward import tracking_reward

    reference = standing_reference(full_state[..., :7], task)
    joint_state = torch.cat((full_state[..., 7:33], full_state[..., 39:65]), -1)
    return tracking_reward(
        full_state[..., :7], full_state[..., :3].unsqueeze(-2),
        matrix_from_quat(full_state[..., 3:7]).unsqueeze(-3),
        full_state[..., 33:36].unsqueeze(-2), full_state[..., 36:39].unsqueeze(-2),
        joint_state, action, previous_action, *reference, task.soft_joint_limits, task.dt,
    )


def joint_limit_termination(full_state: Tensor, task: TaskConfig) -> Tensor:
    if task.episode_safety is None:
        return torch.zeros(full_state.shape[:-1], dtype=torch.bool, device=full_state.device)
    position = full_state.index_select(-1, task.joint_limit_position_indices).double()
    limits = task.joint_limit_hard_limits
    violation = torch.maximum(limits[:, 0] - position, position - limits[:, 1])
    return (violation > math.radians(task.episode_safety["limit_tolerance_deg"])).any(dim=-1)


def termination(full_state: Tensor, episode_step: Tensor, task: TaskConfig, soft: bool = False) -> Tensor:
    gravity_z = projected_gravity(full_state)[..., 2]
    height_error = (full_state[..., 2] - task.target_position[2]).abs()
    active = episode_step >= task.grace_steps
    if soft:
        if task.episode_safety is not None:
            raise ValueError("真实串联限位终止未定义模型软终止")
        orientation_error = (1. + gravity_z) / (1. - math.cos(task.tilt_threshold))
        error = torch.maximum(height_error / task.height_threshold, orientation_error)
        return torch.where(active, torch.sigmoid((error - 1.) / .05), torch.zeros_like(error))
    physical = ((full_state[..., 2] < task.min_base_height) | (full_state[..., 2] > task.max_base_height)
                | (-gravity_z < math.cos(task.tilt_threshold)))
    return (active & physical) | joint_limit_termination(full_state, task)
