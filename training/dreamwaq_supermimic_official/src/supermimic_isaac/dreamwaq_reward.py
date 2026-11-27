from __future__ import annotations

import json
import hashlib
import math
from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch
from wheelleg_dreamwaq.schemas.action import controlled_joint_feedback_usd_to_control
from wheelleg_dreamwaq.schemas.frames import (
    projected_gravity_from_quaternion, quat_rotate_inverse_wxyz, transform_usd_vector_to_control,
)
from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.rewards import (
    RawSplitStraightRewardWeights, compute_reward, reward_schema_version,
)

from .contracts import REWARD_TERM_NAMES
from .control_profile import SERIAL_PROFILE


REWARD_CONFIG = Path(__file__).resolve().parents[2] / "configs/reward_model400.json"
SERIAL_REWARD_VERSION = "serial_buffer_limits.v1"


def reward_contract(control_profile: str | None = None) -> dict:
    if control_profile not in (None, SERIAL_PROFILE):
        raise ValueError("未知奖励控制配置")
    payload = REWARD_CONFIG.read_bytes()
    if hashlib.sha256(payload).hexdigest() != "6983dd7b7dc6cc1d789df8dffacdd104b1c938eea83cfd83d8a28d1a889c06b0":
        raise ValueError("冻结奖励配置与400轮来源不一致")
    value = json.loads(payload)
    expected = {"version", "source_checkpoint", "source_checkpoint_sha256", "source_manifest_sha256",
                "source_completed_updates", "schema", "raw_action_history", "weights"}
    if set(value) != expected or value["version"] != "dreamwaq_model400.v1":
        raise ValueError("DreamWaQ奖励配置字段或版本错误")
    if (value["source_completed_updates"] != 401
            or value["source_checkpoint_sha256"] != "6ac197fbebbd981adeb4fd18b55d0e59b3bc81f438b48e5a7252b7e931e50d58"
            or value["source_manifest_sha256"] != "18ffbfb7359197bcbc2bc2be9f5fe7416fa06841700b2360e88e9915419f053e"
            or value["raw_action_history"] != "unclipped_policy_sample"):
        raise ValueError("DreamWaQ奖励来源与400轮检查点不同")
    weights = value["weights"]
    if set(weights) != {f.name for f in fields(RawSplitStraightRewardWeights)}:
        raise ValueError("必须提供400轮奖励的全部权重")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in weights.values()):
        raise ValueError("奖励权重必须为有限数值")
    if reward_schema_version(RawSplitStraightRewardWeights(**weights)) != value["schema"]:
        raise ValueError("奖励schema与实际原实现不一致")
    if control_profile == SERIAL_PROFILE:
        value["version"] = SERIAL_REWARD_VERSION
        value["source_schema"] = value["schema"]
        value["schema"] = SERIAL_REWARD_VERSION
        value["weights"]["dof_pos_limits"] = -10.
        value["joint_limit_penalty"] = {
            "version": SERIAL_REWARD_VERSION, "joint_names": ["jOP", "jGH"],
            "controlled_joint_indices": [1, 3], "state_joint_indices": [6, 9],
            "hard_limits_rad": [[math.radians(-92.5), math.radians(3.)],
                                [math.radians(-3.), math.radians(92.5)]],
            "hard_limit_source": "physics.asset_readback.passive_joint_limits_rad",
            "buffer_width_deg": 5., "formula": "sum_normalized_squared_inward_buffer_penetration",
            "weight": -10., "control_dt": .02, "position_reference": "absolute_native_joint_angle",
            "cost_clip": None}
    return value


@dataclass
class DreamWaQRewardState:
    root_com_linear_velocity: torch.Tensor
    root_angular_velocity: torch.Tensor
    projected_gravity: torch.Tensor
    base_height: torch.Tensor
    joint_position: torch.Tensor
    joint_velocity: torch.Tensor
    joint_acceleration: torch.Tensor
    applied_torque: torch.Tensor
    last_applied_action: torch.Tensor
    previous_applied_action: torch.Tensor
    previous_previous_applied_action: torch.Tensor
    command: torch.Tensor
    virtual_leg_phi0_true: torch.Tensor


def reward_state(terminal_state, before_state, torque_usd, action, previous_action,
                 previous_previous_action, command, phi0, *, task=None) -> DreamWaQRewardState:
    quat = terminal_state[:, 3:7]
    position = (terminal_state[:, 7:13] if task is None
                else terminal_state.index_select(-1, task.control_position_indices))
    velocity_usd = (terminal_state[:, 39:45] if task is None
                    else terminal_state.index_select(-1, task.control_velocity_indices))
    before_usd = (before_state[:, 39:45] if task is None
                  else before_state.index_select(-1, task.control_velocity_indices))
    velocity = controlled_joint_feedback_usd_to_control(velocity_usd)
    before_velocity = controlled_joint_feedback_usd_to_control(before_usd)
    return DreamWaQRewardState(
        transform_usd_vector_to_control(quat_rotate_inverse_wxyz(quat, terminal_state[:, 33:36])),
        transform_usd_vector_to_control(quat_rotate_inverse_wxyz(quat, terminal_state[:, 36:39])),
        transform_usd_vector_to_control(projected_gravity_from_quaternion(quat)),
        terminal_state[:, 2:3], controlled_joint_feedback_usd_to_control(position),
        velocity, (velocity - before_velocity) / .02,
        controlled_joint_feedback_usd_to_control(torque_usd), action, previous_action,
        previous_previous_action, command, phi0,
    )


def serial_joint_limit_cost(position, task):
    selected = position.index_select(-1, task.reward_limit_control_indices).double()
    bounds = task.reward_joint_hard_limits
    delta = math.radians(5.)
    return (((bounds[:, 0] + delta - selected).relu() / delta).square()
            + ((selected - (bounds[:, 1] - delta)).relu() / delta).square()).sum(dim=-1)


def evaluate_reward(state: DreamWaQRewardState, terminated, weights, *, task=None):
    serial = task is not None and task.serial_buffer_reward
    actual_weights = replace(weights, dof_pos_limits=0.) if serial else weights
    total, terms = compute_reward(state, actual_weights, control_dt=.02, terminated=terminated)
    if set(terms) != set(REWARD_TERM_NAMES):
        raise ValueError("原DreamWaQ奖励分项发生变化")
    if serial:
        if weights.dof_pos_limits != -10.:
            raise ValueError("串联缓冲奖励权重必须为-10")
        terms["dof_pos_limits"] = (serial_joint_limit_cost(state.joint_position, task) * (-10. * .02)).to(total.dtype)
    matrix = torch.stack([terms[name] for name in REWARD_TERM_NAMES], dim=-1)
    if serial:
        total = matrix.sum(dim=-1)
    if not torch.isfinite(matrix).all():
        raise FloatingPointError("真实DreamWaQ奖励分项包含非有限值")
    return total, matrix
