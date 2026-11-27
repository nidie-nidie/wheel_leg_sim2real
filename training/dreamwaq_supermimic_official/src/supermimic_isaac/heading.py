from dataclasses import asdict

import torch
from torch import Tensor
from wheelleg_dreamwaq.schemas.heading_control import HeadingHoldConfig, heading_contract

from .task import quat_apply_inverse


def heading_config(config: dict) -> HeadingHoldConfig | None:
    if "heading_control" not in config:
        return None
    values = config["heading_control"]
    expected = {"enabled", "kp", "kd", "max_yaw_rate", "control_dt_s"}
    if not isinstance(values, dict) or set(values) != expected:
        raise ValueError("航向控制配置字段不完整")
    if any(type(values[name]) not in (float, int) for name in expected - {"enabled"}):
        raise TypeError("航向控制参数必须为JSON数值")
    result = HeadingHoldConfig(**values)
    if result != HeadingHoldConfig(enabled=True, kp=1., kd=0., max_yaw_rate=1., control_dt_s=.02):
        raise ValueError("联合航向任务要求P=1、D=0、.02秒周期和1rad/s指令上限")
    if config.get("policy_update") != "world_model_bptt" or config.get("train_world_model") is not True:
        raise ValueError("航向保持必须使用显式联合任务")
    return result


def heading_metadata(config: dict) -> dict | None:
    value = heading_config(config)
    return None if value is None else heading_contract(value)


def heading_parameters(metadata: dict) -> dict:
    values = metadata["physics"].get("heading_control")
    if values is None:
        return {}
    fields = ("enabled", "kp", "kd", "max_yaw_rate", "control_dt_s")
    cfg = HeadingHoldConfig(**{key: values[key] for key in fields})
    if (values != heading_contract(cfg)
            or cfg != HeadingHoldConfig(enabled=True, kp=1., kd=0., max_yaw_rate=1., control_dt_s=.02)):
        raise ValueError("航向任务元数据契约不完整")
    return {key: asdict(cfg)[key] for key in ("kp", "kd", "max_yaw_rate")}


def heading_yaw(state: Tensor) -> Tensor:
    q = state[..., 3:7]
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(-1)
    # ControlFrameV1为绕z轴旋转90度后的姿态，等价于原C@R@C.T。
    return torch.atan2(2*(w*z-x*y), 1-2*(x*x+z*z))


def heading_step(
    state: Tensor, source: Tensor, reference: Tensor, was_turning: Tensor,
    kp: float, kd: float, max_yaw_rate: float,
) -> tuple[Tensor, Tensor, Tensor]:
    yaw = heading_yaw(state)
    turning = source[..., 1] != 0
    reference = torch.where(turning | was_turning, yaw, reference)
    delta = reference-yaw
    error = torch.atan2(torch.sin(delta), torch.cos(delta))
    yaw_rate = quat_apply_inverse(state[..., 3:7], state[..., 36:39])[..., 2]
    correction = (kp*error-kd*yaw_rate).clamp(-max_yaw_rate, max_yaw_rate)
    effective = torch.stack((source[..., 0], torch.where(turning, source[..., 1], correction), source[..., 2]), -1)
    return effective, reference, turning
