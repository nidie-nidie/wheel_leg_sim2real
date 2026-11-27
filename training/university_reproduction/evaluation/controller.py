from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math

import torch

from policy_switching.contracts import DT, SCHEDULE

from .observations import PolicyInputs, Targets, _checked_tensor, _reference


class Phase(IntEnum):
    RECOVERY = 0
    TRANSFER = 1
    WALK_STAND = 2
    WALK = 3
    DONE = 4
    FAILED = 5


@dataclass(frozen=True)
class ControlDecision:
    frame_id: int
    backend_action: torch.Tensor
    recovery_action: torch.Tensor
    walking_action: torch.Tensor
    recovery_targets: torch.Tensor
    walking_targets: torch.Tensor
    applied_targets: torch.Tensor
    weight: torch.Tensor
    phase: torch.Tensor
    command: torch.Tensor


class Controller:
    def __init__(self, count, device, backend_reference, recovery_reference, walking_reference, *,
                 recovery_policy=None, walking_policy=None, mode="combined"):
        if type(count) is not int or count <= 0 or mode not in ("recovery", "walking", "combined"):
            raise ValueError("评估环境数量或控制模式无效")
        if (mode != "walking" and not callable(recovery_policy)) or (mode != "recovery" and not callable(walking_policy)):
            raise ValueError("当前模式缺少所需确定性Actor")
        self.count, self.mode = count, mode
        self.device = torch.empty(0, device=device).device
        self.backend_reference = _reference(backend_reference, self.device, "物理后端动作参考")
        self.recovery_reference = _reference(recovery_reference, self.device, "起身动作参考")
        self.walking_reference = _reference(walking_reference, self.device, "行走动作参考")
        self.recovery_policy, self.walking_policy = recovery_policy, walking_policy
        initial = Phase.WALK_STAND if mode == "walking" else Phase.RECOVERY
        self.phase = torch.full((count,), initial, device=self.device, dtype=torch.long)
        self.phase_steps = torch.zeros_like(self.phase)
        self.elapsed_steps = torch.zeros_like(self.phase)
        self.walk_steps = torch.zeros_like(self.phase)
        self.hold_steps = torch.zeros_like(self.phase)
        self.bad_steps = torch.zeros_like(self.phase)
        self.done = torch.zeros(count, device=self.device, dtype=torch.bool)
        self.success = torch.zeros_like(self.done)
        self.recovery_success = torch.zeros_like(self.done)
        self.entered_walking = torch.zeros_like(self.done)
        self.failure_reasons = [""] * count
        self._pending = None
        self._last_committed_frame = None

    @property
    def elapsed(self):
        return self.elapsed_steps.to(torch.float64) * DT

    @torch.inference_mode()
    def command(self):
        result = torch.zeros((self.count, 3), device=self.device, dtype=torch.float32)
        result[:, 2] = .2
        walking = self.phase == Phase.WALK
        start = 0
        for end_seconds, values in SCHEDULE:
            end = round(end_seconds / DT)
            selected = walking & (self.walk_steps >= start) & (self.walk_steps < end)
            if selected.any():
                target = result.new_tensor(values)
                ramp = ((self.walk_steps[selected].float() + 1.) / 50.).clamp_max(1.)
                result[selected] += ramp[:, None] * (target - result[selected])
            start = end
        return result

    @torch.inference_mode()
    def act(self, inputs):
        if not isinstance(inputs, PolicyInputs) or self._pending is not None or self.done.all():
            raise ValueError("控制输入无效、前一步尚未提交或全部试次已经终止")
        if self._last_committed_frame is not None and inputs.frame_id != self._last_committed_frame + 1:
            raise ValueError("Actor调用必须对应下一个真实控制帧")
        _checked_tensor(inputs.recovery, (self.count, 110), self.device, "起身历史")
        _checked_tensor(inputs.walking, (self.count, 125), self.device, "行走历史")
        command = self.command()
        if not torch.equal(inputs.command, command):
            raise ValueError("观测中的行走指令与阶段指令不同")
        zeros = command.new_zeros((self.count, 6))
        recovery = zeros.clone() if self.mode == "walking" else self.recovery_policy(inputs.recovery)
        walking = zeros.clone() if self.mode == "recovery" else self.walking_policy(inputs.walking)
        _checked_tensor(recovery, (self.count, 6), self.device, "起身Actor输出")
        _checked_tensor(walking, (self.count, 6), self.device, "行走Actor输出")
        recovery, walking = recovery.clone(), walking.clone()
        recovery[self.done] = 0.
        walking[self.done] = 0.
        recovery_targets = Targets.decode(recovery, self.recovery_reference)
        walking_targets = Targets.decode(walking, self.walking_reference)
        weight = command.new_zeros(self.count)
        transfer = self.phase == Phase.TRANSFER
        weight[transfer] = (self.phase_steps[transfer].float() + 1.) / 25.
        weight[(self.phase == Phase.WALK_STAND) | (self.phase == Phase.WALK)] = 1.
        targets = recovery_targets * (1. - weight[:, None]) + walking_targets * weight[:, None]
        targets = torch.where((weight == 0.)[:, None], recovery_targets, targets)
        targets = torch.where((weight == 1.)[:, None], walking_targets, targets)
        backend_action = Targets.encode(targets, self.backend_reference)
        backend_action[self.done] = 0.
        targets[self.done] = Targets.decode(zeros, self.backend_reference)[self.done]
        decision = ControlDecision(inputs.frame_id, backend_action.clone(), recovery, walking,
            recovery_targets, walking_targets, targets, weight, self.phase.clone(), command.clone())
        self._pending = decision
        return decision

    @torch.inference_mode()
    def commit(self, height, tilt, ready, physical_failure_reasons):
        if self._pending is None:
            raise ValueError("真实控制步提交之前必须调用Actor一次")
        _checked_tensor(height, (self.count,), self.device, "真实高度")
        _checked_tensor(tilt, (self.count,), self.device, "真实倾斜角")
        if (not isinstance(ready, torch.Tensor) or ready.shape != (self.count,)
                or ready.dtype != torch.bool or ready.device != self.device):
            raise ValueError("起身门控必须为同device逐环境bool")
        if (not isinstance(physical_failure_reasons, (list, tuple))
                or len(physical_failure_reasons) != self.count
                or any(not isinstance(reason, str) for reason in physical_failure_reasons)):
            raise ValueError("物理失败原因必须逐环境提供字符串")
        decision = self._pending
        if not torch.equal(self.phase, decision.phase):
            raise ValueError("物理步之间的控制阶段发生未声明变化")
        active = ~self.done
        self.phase_steps[active] += 1
        self.elapsed_steps[active] += 1
        self.walk_steps[active & (self.phase == Phase.WALK)] += 1
        newly_done = torch.zeros_like(self.done)
        events = []
        for index in active.nonzero().flatten().cpu().tolist():
            old = Phase(int(self.phase[index]))
            age = int(self.phase_steps[index])
            reason = physical_failure_reasons[index]
            new = old
            if not reason:
                if old == Phase.RECOVERY:
                    self.hold_steps[index] = self.hold_steps[index] + 1 if bool(ready[index]) else 0
                    if age >= 400:
                        reason = "recovery_timeout"
                    elif int(self.hold_steps[index]) >= 50:
                        self.recovery_success[index] = True
                        new = Phase.DONE if self.mode == "recovery" else Phase.TRANSFER
                elif old in (Phase.TRANSFER, Phase.WALK_STAND):
                    outside = not (.12 <= float(height[index]) <= .32 and float(tilt[index]) <= math.radians(20.))
                    self.bad_steps[index] = self.bad_steps[index] + 1 if outside else 0
                    if int(self.bad_steps[index]) >= 10:
                        reason = "handoff_posture_lost"
                    elif old == Phase.TRANSFER and age >= 25:
                        new = Phase.WALK_STAND
                    elif old == Phase.WALK_STAND:
                        self.hold_steps[index] = self.hold_steps[index] + 1 if bool(ready[index]) else 0
                        if int(self.hold_steps[index]) >= 100:
                            self.entered_walking[index] = True
                            new = Phase.WALK
                        elif age >= 250:
                            reason = "walking_stand_timeout"
                elif old == Phase.WALK:
                    outside = float(height[index]) < .1 or float(tilt[index]) > math.radians(45.)
                    self.bad_steps[index] = self.bad_steps[index] + 1 if outside else 0
                    if int(self.bad_steps[index]) >= 10:
                        reason = "walking_fall"
                    elif int(self.walk_steps[index]) >= 1000:
                        new = Phase.DONE
            if reason:
                new = Phase.FAILED
                self.failure_reasons[index] = reason
            if new != old:
                events.append({"environment": index, "frame_id": decision.frame_id + 1,
                    "from": old.name, "to": new.name, "reason": reason,
                    "phase_steps": age, "elapsed_s": float(self.elapsed[index]),
                    "walk_steps": int(self.walk_steps[index])})
                self.phase[index] = new
                if new in (Phase.DONE, Phase.FAILED):
                    self.done[index] = True
                    self.success[index] = new == Phase.DONE
                    newly_done[index] = True
                else:
                    persistent_bad = self.bad_steps[index].clone() if old == Phase.TRANSFER and new == Phase.WALK_STAND else 0
                    self.phase_steps[index] = 0
                    self.hold_steps[index] = 0
                    self.bad_steps[index] = persistent_bad
        self._last_committed_frame = decision.frame_id
        self._pending = None
        return {"events": events, "newly_done": newly_done, "phase": self.phase.clone(),
            "done": self.done.clone(), "success": self.success.clone(),
            "recovery_success": self.recovery_success.clone(), "entered_walking": self.entered_walking.clone(),
            "failure_reasons": self.failure_reasons.copy(), "phase_steps": self.phase_steps.clone(),
            "elapsed": self.elapsed.clone(), "walk_steps": self.walk_steps.clone()}
