from __future__ import annotations

from dataclasses import dataclass

import torch

from policy_switching.contracts import REFERENCE
from policy_switching.training.sources import WORKSPACE_PROFILE, use_training_sources


def _checked_tensor(value, shape, device, name):
    if (not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(shape)
            or value.dtype != torch.float32 or value.device != device
            or not torch.isfinite(value).all()):
        raise ValueError(f"{name}必须为同device有限float32{tuple(shape)}")
    return value


def _reference(value, device, name):
    result = torch.as_tensor(value, device=device, dtype=torch.float32)
    if result.shape != (4,) or not torch.isfinite(result).all():
        raise ValueError(f"{name}必须为四个有限参考角")
    return result.clone()


class Targets:
    # 双轮目标保持策略正方向；实际右轮符号由物理后端处理。
    @staticmethod
    def decode(action, reference):
        if not isinstance(action, torch.Tensor) or action.ndim != 2 or action.shape[1] != 6:
            raise ValueError("动作必须为[N,6]张量")
        _checked_tensor(action, action.shape, action.device, "原始动作")
        base = _reference(reference, action.device, "动作参考")
        targets = action.clone()
        targets[:, :4] = base + .35 * action[:, :4]
        targets[:, 4:] = 25. * action[:, 4:]
        return _checked_tensor(targets, action.shape, action.device, "实际轴目标")

    @staticmethod
    def encode(targets, reference):
        if not isinstance(targets, torch.Tensor) or targets.ndim != 2 or targets.shape[1] != 6:
            raise ValueError("目标必须为[N,6]张量")
        _checked_tensor(targets, targets.shape, targets.device, "实际轴目标")
        base = _reference(reference, targets.device, "动作参考")
        action = targets.clone()
        action[:, :4] = (targets[:, :4] - base) / .35
        action[:, 4:] = targets[:, 4:] / 25.
        return _checked_tensor(action, targets.shape, targets.device, "等效原始动作")


@dataclass(frozen=True)
class PolicyInputs:
    frame_id: int
    recovery: torch.Tensor
    walking: torch.Tensor
    command: torch.Tensor
    previous_recovery: torch.Tensor
    previous_walking: torch.Tensor
    recovery_frame: torch.Tensor
    walking_frame: torch.Tensor


class Observations:
    def __init__(self, count, recovery_reference, walking_reference, device, *,
                 recovery_observation_reference=None, walking_observation_reference=None):
        if type(count) is not int or count <= 0:
            raise ValueError("评估环境数量必须为正整数")
        self.count = count
        self.device = torch.empty(0, device=device).device
        self.recovery_reference = _reference(recovery_reference, self.device, "起身动作参考")
        self.walking_reference = _reference(walking_reference, self.device, "行走动作参考")
        self.recovery_observation_reference = _reference(
            REFERENCE if recovery_observation_reference is None else recovery_observation_reference,
            self.device, "起身虚拟观测参考")
        self.walking_observation_reference = _reference(
            REFERENCE if walking_observation_reference is None else walking_observation_reference,
            self.device, "行走虚拟观测参考")
        use_training_sources({"source_profile": WORKSPACE_PROFILE})
        from recovery.observations import build_actor_frame
        from wheelleg_dreamwaq.schemas.normalization import RawActionNormalizationV1
        from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.observations import (
            PhysicalActorFieldsV1, normalize_actor_fields,
        )

        self._build_recovery = build_actor_frame
        self._walking_fields = PhysicalActorFieldsV1
        self._normalize_walking = normalize_actor_fields
        self._normalization = RawActionNormalizationV1()
        self._last = None
        self._last_source = None
        self._recovery_history = None
        self._walking_history = None

    @torch.inference_mode()
    def observe(self, frame_id, state, command, applied_targets=None):
        if type(frame_id) is not int or frame_id < 0 or not isinstance(state, dict):
            raise ValueError("观测必须指定非负真实控制帧编号和共同后端状态")
        source = {}
        for name, width in (("angular_velocity", 3), ("projected_gravity", 3),
                            ("joint_position", 6), ("joint_velocity", 6)):
            source[name] = _checked_tensor(state[name], (self.count, width), self.device, name)
        source["command"] = _checked_tensor(command, (self.count, 3), self.device, "行走指令")
        if applied_targets is not None:
            source["applied_targets"] = _checked_tensor(
                applied_targets, (self.count, 6), self.device, "上次已执行目标")
        if self._last is not None:
            if frame_id == self._last.frame_id:
                if (source.keys() != self._last_source.keys()
                        or any(not torch.equal(value, self._last_source[name]) for name, value in source.items())):
                    raise ValueError("同一控制帧的状态、指令或已执行目标发生变化")
                return self._last
            if frame_id != self._last.frame_id + 1 or applied_targets is None:
                raise ValueError("真实历史必须逐控制步推进并保存前一步已执行目标")
        elif applied_targets is not None:
            raise ValueError("初始控制帧必须按训练定义使用零previous_action")

        if applied_targets is None:
            previous_recovery = command.new_zeros((self.count, 6))
            previous_walking = previous_recovery.clone()
        else:
            previous_recovery = Targets.encode(applied_targets, self.recovery_reference)
            previous_walking = Targets.encode(applied_targets, self.walking_reference)
        recovery = self._build_recovery(source["angular_velocity"], source["projected_gravity"],
            source["joint_position"], source["joint_velocity"], previous_recovery,
            self.recovery_observation_reference)
        fields = self._walking_fields(source["angular_velocity"], source["projected_gravity"], command,
            source["joint_position"][:, :4] - self.walking_observation_reference,
            source["joint_velocity"], previous_walking)
        walking = self._normalize_walking(fields, self._normalization)
        _checked_tensor(recovery, (self.count, 22), self.device, "起身观测帧")
        _checked_tensor(walking, (self.count, 25), self.device, "行走观测帧")
        if self._last is None:
            self._recovery_history = recovery[:, None].expand(-1, 5, -1).clone()
            self._walking_history = walking[:, None].expand(-1, 5, -1).clone()
        else:
            self._recovery_history = torch.cat((self._recovery_history[:, 1:], recovery[:, None]), dim=1)
            self._walking_history = torch.cat((self._walking_history[:, 1:], walking[:, None]), dim=1)
        self._last_source = {name: value.clone() for name, value in source.items()}
        self._last = PolicyInputs(frame_id, self._recovery_history.flatten(1).clone(),
            self._walking_history.flatten(1).clone(), command.clone(), previous_recovery.clone(),
            previous_walking.clone(), recovery.clone(), walking.clone())
        return self._last
