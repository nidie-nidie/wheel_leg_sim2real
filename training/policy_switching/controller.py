from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .contracts import DT, SCHEDULE
from .observations import Histories


class Phase(IntEnum):
    RECOVERY = 0
    TRANSFER = 1
    WALK_STAND = 2
    WALK = 3
    DONE = 4
    FAILED = 5


def measurements(snapshot):
    q = snapshot.root_link_pose_w[:, 3:7]
    tilt = np.arccos(np.clip(1. - 2. * (q[:, 1] ** 2 + q[:, 2] ** 2), -1., 1.))
    height = snapshot.root_com_position_w[:, 2] - snapshot.origin_w[:, 2]
    wheels = [snapshot.body_names.index(name) for name in ("jwheel_left", "jwheel_right")]
    upward = np.maximum(snapshot.contact_force_w[..., 2], 0.)
    wheel_support = (upward[:, wheels] >= 1.).all(axis=1)
    nonwheel = upward.sum(axis=1) - upward[:, wheels].sum(axis=1)
    xy_speed = np.linalg.norm(snapshot.root_com_velocity_w[:, :2], axis=1)
    angular_speed = np.linalg.norm(snapshot.root_angular_velocity_w, axis=1)
    ready = ((np.abs(height - .2) <= .02) & (tilt <= np.deg2rad(10.))
             & (xy_speed <= .1) & (angular_speed <= .5) & wheel_support
             & (nonwheel <= .05 * 9.81 * snapshot.total_mass_kg))
    return dict(height=height, tilt=tilt, xy_speed=xy_speed, angular_speed=angular_speed,
                wheel_support=wheel_support, nonwheel_support_n=nonwheel, ready=ready)


@dataclass(frozen=True)
class ControlDecision:
    frame_id: int
    phase: np.ndarray
    recovery: np.ndarray
    walking: np.ndarray
    action: np.ndarray
    weight: np.ndarray
    command: np.ndarray


class Controller:
    def __init__(self, policies, count, histories=None):
        self.policies = policies
        self.histories = histories if histories is not None else Histories()
        self.phase = np.full(count, Phase.RECOVERY, dtype=int)
        self.age = np.zeros(count, dtype=int)
        self.hold = np.zeros(count, dtype=int)
        self.bad = np.zeros(count, dtype=int)
        self.failure_reasons = [""] * count
        self.last_commit = -1

    def command(self):
        result = np.tile([0., 0., .2], (len(self.phase), 1))
        for index in np.flatnonzero(self.phase == Phase.WALK):
            seconds = self.age[index] * DT
            target = next((value for end, value in SCHEDULE if seconds < end), SCHEDULE[-1][1])
            weight = min((self.age[index] + 1) / 50., 1.)
            result[index] += weight * (np.asarray(target) - result[index])
        return result

    def observe(self, snapshot, command=None):
        return self.histories.observe(snapshot, self.command() if command is None else command)

    def control_measurements(self, snapshot):
        return measurements(snapshot)

    def act(self, inputs):
        recovery, walking = self.policies.act(inputs.recovery, inputs.walking)
        weight = np.zeros(len(self.phase))
        weight[self.phase == Phase.TRANSFER] = (self.age[self.phase == Phase.TRANSFER] + 1) / 25.
        weight[np.isin(self.phase, [Phase.WALK_STAND, Phase.WALK, Phase.DONE])] = 1.
        action = recovery * (1 - weight[:, None]) + walking * weight[:, None]
        if (self.phase == Phase.FAILED).any():
            raise RuntimeError("终止环境不能继续执行控制")
        return ControlDecision(inputs.frame_id, self.phase.copy(), recovery, walking, action, weight, inputs.command.copy())

    def commit(self, before, decision, after, diagnostics):
        if (decision.frame_id != before.frame_id or after.frame_id != before.frame_id + 1
                or self.last_commit >= before.frame_id or not np.array_equal(decision.phase, self.phase)):
            raise ValueError("控制提交重复或物理帧时序不一致")
        np.testing.assert_allclose(after.previous_action, decision.action, atol=1e-6, rtol=0)
        reasons = diagnostics["failure_reasons"]
        if len(reasons) != len(self.phase):
            raise ValueError("物理故障必须按环境逐项返回")
        metrics = self.control_measurements(after)
        events = []
        interrupted = any(reasons)
        for index, old in enumerate(decision.phase):
            self.age[index] += 1
            reason = reasons[index] or ("peer_physics_failure" if interrupted else "")
            new = old
            if not reason:
                delta = np.broadcast_to(np.asarray(after.time_s), (len(self.phase),))[index] - np.broadcast_to(np.asarray(before.time_s), (len(self.phase),))[index]
                if not np.isclose(delta, DT, atol=1e-8, rtol=0):
                    raise ValueError("无故障控制周期必须完整推进20ms")
                if old == Phase.RECOVERY:
                    self.hold[index] = self.hold[index] + 1 if metrics["ready"][index] else 0
                    if self.age[index] >= 400:
                        reason = "recovery_timeout"
                    elif self.hold[index] >= 50:
                        new = Phase.TRANSFER
                elif old in (Phase.TRANSFER, Phase.WALK_STAND):
                    outside = not (.12 <= metrics["height"][index] <= .32 and metrics["tilt"][index] <= np.deg2rad(20))
                    self.bad[index] = self.bad[index] + 1 if outside else 0
                    if self.bad[index] >= 10:
                        reason = "handoff_posture_lost"
                    elif old == Phase.TRANSFER and self.age[index] >= 25:
                        new = Phase.WALK_STAND
                    elif old == Phase.WALK_STAND:
                        self.hold[index] = self.hold[index] + 1 if metrics["ready"][index] else 0
                        if self.hold[index] >= 100:
                            new = Phase.WALK
                        elif self.age[index] >= 250:
                            reason = "walking_stand_timeout"
                elif old in (Phase.WALK, Phase.DONE):
                    outside = metrics["height"][index] < .1 or metrics["tilt"][index] > np.deg2rad(45)
                    self.bad[index] = self.bad[index] + 1 if outside else 0
                    if self.bad[index] >= 10:
                        reason = "walking_fall"
                    elif old == Phase.WALK and self.age[index] >= round(SCHEDULE[-1][0] / DT):
                        new = Phase.DONE
            if reason:
                new = Phase.FAILED
                self.failure_reasons[index] = reason
            if new != old:
                persistent_bad = self.bad[index] if old == Phase.TRANSFER and new == Phase.WALK_STAND else 0
                events.append({"environment": index, "frame_id": after.frame_id,
                               "from": Phase(old).name, "to": Phase(new).name, "reason": reason,
                               "phase_steps": int(self.age[index])})
                self.phase[index], self.age[index], self.hold[index], self.bad[index] = new, 0, 0, persistent_bad
        self.last_commit = before.frame_id
        return {"events": events, "measurements": measurements(after), "control_measurements": metrics,
                "phase_after": self.phase.copy(),
                "hold_steps": self.hold.copy(), "failure_reasons": self.failure_reasons.copy()}
