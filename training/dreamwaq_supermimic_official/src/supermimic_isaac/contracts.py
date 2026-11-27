from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np

from . import SCHEMA_VERSION

WIRE_VERSION = "supermimic_isaac.wire.v5"
ACTION_PROCESSING = {"version": "raw_affine.v1", "clip_actions": None, "clip_actor_mean": None,
                     "map": "raw*scale+offset"}
JOINT_WORLD_MODEL = {"version": "joint_701.v1", "full_state_dim": 73,
                     "rep_state_dim": 74, "sim_context_dim": 23}
REWARD_TERM_NAMES = (
    "tracking_vx", "tracking_vx_enhance", "tracking_yaw_rate", "tracking_yaw_rate_enhance",
    "tracking_base_height", "lin_vel_z", "ang_vel_xy", "orientation", "dof_vel", "dof_acc",
    "torques", "action_rate", "dof_pos_limits", "phi0_symmetry", "termination",
    "action_smooth_leg", "action_smooth_wheel", "wheel_differential",
)

JOINT_NAMES = (
    "jIJ", "jIO", "jAB", "jAG", "jwheel_left", "jwheel_right",
    "jOP", "jIO_dummy_child_link1", "jIO_dummy_child_link2",
    "jGH", "jAG_dummy_child_link1", "jAG_dummy_child_link2",
    "jJM", "jMK", "jKN", "jKN_dummy_child_link1", "jKN_dummy_child_link2",
    "jMK_dummy_child1", "jMK_dummy_child2", "jBE", "jEC", "jCF",
    "jCF_dummy_child_link1", "jCF_dummy_child_link2", "jEC_dummy_child_link1",
    "jEC_dummy_child_link2",
)


def canonical_hash(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def encode_physical_upper_limits(value: np.ndarray, path: str) -> list:
    result = []
    for index, number in enumerate(value.tolist()):
        location = f"{path}[{index}]"
        if math.isnan(number) or number == -math.inf:
            raise FloatingPointError(f"物理上限{location}不是合法上限：{number}")
        if number == math.inf:
            print(f"PHYSICS_UNBOUNDED_LIMIT {location}=+inf", flush=True)
            result.append("unbounded")
        else:
            result.append(number)
    return result


def encode_soft_joint_limits(value: np.ndarray) -> list[list[float | None]]:
    if value.shape != (26, 2):
        raise ValueError("真实软关节限位必须为26×2")
    result = []
    for index, (lower, upper) in enumerate(value.tolist()):
        if math.isnan(lower) or math.isnan(upper) or lower == math.inf or upper == -math.inf:
            raise FloatingPointError(f"软关节限位[{index}]含NaN或方向错误的无穷值")
        if lower >= upper:
            raise ValueError(f"软关节限位[{index}]区间为空")
        result.append([None if lower == -math.inf else lower, None if upper == math.inf else upper])
    return result


def require_finite_metadata(value: Any, path: str = "metadata") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError(f"任务元数据{path}包含非有限值：{value}")
    if isinstance(value, dict):
        for key, item in value.items():
            require_finite_metadata(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            require_finite_metadata(item, f"{path}[{index}]")


def check_array(name: str, value: np.ndarray, shape: tuple[int, ...], dtype: str) -> None:
    if not isinstance(value, np.ndarray) or value.shape != shape:
        raise ValueError(f"{name}形状应为{shape}")
    if value.dtype != np.dtype(dtype) or not value.flags.c_contiguous:
        raise TypeError(f"{name}必须为连续{dtype}数组")
    if not np.isfinite(value).all():
        raise FloatingPointError(f"{name}含有非有限数值")


@dataclass(frozen=True)
class Snapshot:
    state: np.ndarray
    command: np.ndarray
    previous_action: np.ndarray
    episode_id: np.ndarray
    episode_step: np.ndarray
    friction: np.ndarray

    def validate(self, num_envs: int) -> None:
        if (not isinstance(self.state, np.ndarray) or self.state.ndim != 2
                or self.state.shape[1] not in (65, JOINT_WORLD_MODEL["full_state_dim"])):
            raise ValueError("state必须采用65维历史状态或73维联合状态")
        for name, tail, dtype in (
            ("state", (self.state.shape[1],), "<f4"), ("command", (3,), "<f4"),
            ("previous_action", (6,), "<f4"), ("episode_id", (), "<i8"),
            ("episode_step", (), "<i8"), ("friction", (1,), "<f4"),
        ):
            check_array(name, getattr(self, name), (num_envs, *tail), dtype)
        norm = np.linalg.norm(self.state[:, 3:7], axis=1)
        if not np.allclose(norm, 1.0, atol=1e-3, rtol=0):
            raise ValueError("真实姿态必须为单位四元数")
        if (self.episode_id < 0).any() or (self.episode_step < 0).any():
            raise ValueError("回合编号及步数不能为负数")
        if ((self.friction < .6) | (self.friction > 1.4)).any():
            raise ValueError("实际摩擦必须位于物理范围[.6,1.4]")


@dataclass(frozen=True)
class StepPacket:
    sequence: int
    before: Snapshot
    terminal: Snapshot
    current: Snapshot
    action: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    raw_action: np.ndarray
    reward: np.ndarray
    reward_terms: np.ndarray

    def validate(self, num_envs: int) -> None:
        if type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("STEP序号必须为非负整数")
        for snapshot in (self.before, self.terminal, self.current):
            snapshot.validate(num_envs)
        if self.before.state.shape != self.terminal.state.shape or self.before.state.shape != self.current.state.shape:
            raise ValueError("STEP的before、terminal和current必须采用同一状态宽度")
        check_array("action", self.action, (num_envs, 6), "<f4")
        check_array("terminated", self.terminated, (num_envs,), "bool")
        check_array("truncated", self.truncated, (num_envs,), "bool")
        check_array("raw_action", self.raw_action, (num_envs, 6), "<f4")
        if not np.array_equal(self.raw_action, self.action):
            raise ValueError("原始动作必须与仿真输入逐项相同")
        check_array("reward", self.reward, (num_envs,), "<f4")
        check_array("reward_terms", self.reward_terms, (num_envs, len(REWARD_TERM_NAMES)), "<f4")
        if not np.allclose(self.reward_terms.sum(axis=1), self.reward, rtol=2e-5, atol=2e-6):
            raise ValueError("真实奖励与分项求和不一致")
        if not np.array_equal(self.terminal.previous_action, self.action):
            raise ValueError("terminal.previous_action必须等于实际动作")
        if not np.array_equal(self.terminal.episode_id, self.before.episode_id):
            raise ValueError("terminal必须属于执行前回合")
        if not np.array_equal(self.terminal.episode_step, self.before.episode_step + 1):
            raise ValueError("terminal步数必须增长1")
        if not np.array_equal(self.terminal.command, self.before.command):
            raise ValueError("terminal必须保留本步执行指令")
        done = self.terminated | self.truncated
        if not np.array_equal(self.current.episode_id, self.before.episode_id + done):
            raise ValueError("current回合编号必须准确反映自动重置")
        if (self.current.episode_step[done] != 0).any() or (self.current.previous_action[done] != 0).any():
            raise ValueError("自动重置后步数和上一动作必须清零")
        for field in fields(Snapshot):
            if field.name == "command":
                continue
            if not np.array_equal(getattr(self.current, field.name)[~done], getattr(self.terminal, field.name)[~done]):
                current, terminal = getattr(self.current, field.name)[~done], getattr(self.terminal, field.name)[~done]
                indices = np.argwhere(current != terminal)
                preview = [(index.tolist(), current[tuple(index)].item(), terminal[tuple(index)].item())
                           for index in indices[:8]]
                maximum = np.max(np.abs(current.astype(np.float64) - terminal.astype(np.float64)))
                raise ValueError(f"未结束环境的{field.name}必须保持一致：max={maximum}，indices/current/terminal={preview}")


@dataclass(frozen=True)
class TaskMetadata:
    schema_version: str
    task_signature: str
    num_envs: int
    joint_names: list[str]
    physics_dt: float
    decimation: int
    action_scale: list[float]
    action_offset: list[float]
    action_lower: list[float | None]
    action_upper: list[float | None]
    q_reference: list[float]
    soft_joint_limits: list[list[float | None]]
    root_com_offset: list[float]
    asset_sha256: str
    normalization: dict
    source_sha256: dict
    runtime: dict
    physics: dict

    @property
    def full_state_dim(self) -> int:
        if "joint_world_model" not in self.physics:
            return 65
        contract = self.physics["joint_world_model"]
        if contract != JOINT_WORLD_MODEL:
            raise ValueError("联合世界模型元数据与joint_701.v1契约不一致")
        return JOINT_WORLD_MODEL["full_state_dim"]

    def signature(self) -> str:
        value = asdict(self)
        del value["task_signature"]
        del value["runtime"]
        return canonical_hash(value)

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION or self.task_signature != self.signature():
            raise ValueError("任务版本或SHA256摘要不匹配")
        if type(self.num_envs) is not int or self.num_envs < 1:
            raise ValueError("环境数量必须为正整数")
        if tuple(self.joint_names) != JOINT_NAMES:
            raise ValueError("完整关节顺序与契约不符")
        if self.physics_dt != .005 or self.decimation != 4:
            raise ValueError("控制周期必须为0.005×4秒")
        _ = self.full_state_dim
        for name, shape in (("action_scale", (6,)), ("action_offset", (6,)),
                            ("q_reference", (26,)),
                            ("root_com_offset", (3,))):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"metadata.{name}形状或数值不合法")
        if len(self.action_lower) != 6 or len(self.action_upper) != 6:
            raise ValueError("动作边界必须各包含六个值")
        for lower, upper in zip(self.action_lower, self.action_upper, strict=True):
            if any(v is not None and (not isinstance(v, (int, float)) or not math.isfinite(v))
                   for v in (lower, upper)):
                raise ValueError("动作边界必须使用finite值或null")
            if (-math.inf if lower is None else lower) >= (math.inf if upper is None else upper):
                raise ValueError("动作区间必须非空")
        if self.physics.get("action_processing") == ACTION_PROCESSING and (
            self.action_lower != [None] * 6 or self.action_upper != [None] * 6
        ):
            raise ValueError("原始动作契约必须采用无界动作元数据")
        if len(self.soft_joint_limits) != 26:
            raise ValueError("软关节限位必须包含26个关节")
        for index, bounds in enumerate(self.soft_joint_limits):
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError(f"软关节限位[{index}]必须为下界和上界")
            if any(v is not None and (not isinstance(v, (int, float)) or not math.isfinite(v)) for v in bounds):
                raise ValueError(f"软关节限位[{index}]必须使用finite值或null")
            lower = -math.inf if bounds[0] is None else bounds[0]
            upper = math.inf if bounds[1] is None else bounds[1]
            if lower >= upper:
                raise ValueError(f"软关节限位[{index}]区间为空")
        if len(self.asset_sha256) != 64:
            raise ValueError("资产SHA256长度错误")
        json.dumps(asdict(self), allow_nan=False)

    @classmethod
    def from_dict(cls, value: dict) -> TaskMetadata:
        if set(value) != {field.name for field in fields(cls)}:
            raise ValueError("metadata字段与契约不符")
        result = cls(**value)
        result.validate()
        return result


def snapshot_arrays(snapshot: Snapshot, prefix: str = "") -> dict[str, np.ndarray]:
    return {prefix + f.name: getattr(snapshot, f.name) for f in fields(Snapshot)}


def snapshot_from_arrays(arrays: dict[str, np.ndarray], prefix: str = "") -> Snapshot:
    return Snapshot(**{f.name: arrays[prefix + f.name] for f in fields(Snapshot)})
