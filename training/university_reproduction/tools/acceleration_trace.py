from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
from types import MethodType

import numpy as np
import torch


WINDOW = 400
FOCUS = 523
BLOCK = 128
GIB = 1024 ** 3


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def seal(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False, default=json_value)
        stream.write("\n")


def json_value(value):
    if torch.is_tensor(value):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError("观察记录不支持的JSON类型：" + type(value).__name__)


def rng_digest():
    result = hashlib.sha256()
    result.update(repr(random.getstate()).encode())
    state = np.random.get_state()
    result.update(state[0].encode())
    result.update(state[1].tobytes())
    result.update(repr(state[2:]).encode())
    result.update(torch.get_rng_state().numpy().tobytes())
    for value in torch.cuda.get_rng_state_all():
        result.update(value.numpy().tobytes())
    return result.hexdigest()


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu(item) for item in value)
    return value


class AccelerationTrace:
    def __init__(self, direct, output):
        self.direct = direct
        self.backend = backend = direct.backend
        self.response = response = backend.response
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        if direct.num_envs != 8192 or direct.comparison_config["arm"] != "fudan":
            raise ValueError("加速复现只接受原复旦8192环境")
        if backend.record_guard_events:
            raise ValueError("观察器不得切换原train的record_guard_events")
        if len(backend.joint_names) != 6:
            raise ValueError("原复旦六关节身份发生改变")
        self.device = backend.device
        self.count = direct.num_envs
        self.selected_bodies = [backend.body_names.index(name) for name in
                                ("base_link", "jwheel_left", "jwheel_right")]
        self.wheel_joint_ids = [backend.joint_names.index(name) for name in
                                ("jwheel_left", "jwheel_right")]
        self.floats = self._float_shapes()
        self.integers = {"reset_generation": (), "pace_steps_before": (), "pace_steps_after": (),
                         "pose_id": (), "episode_steps_before": ()}
        required = WINDOW * self.count * (4 * sum(int(np.prod(shape)) for shape in self.floats.values())
                                          + 8 * len(self.integers) + 1)
        free, total = torch.cuda.mem_get_info(self.device)
        if free < required + 2 * GIB:
            raise MemoryError(f"完整8192×400观察缓冲需要{required}字节，当前空闲{free}；不缩减环境或窗口")
        self.ring = {name: torch.empty((WINDOW, self.count, *shape), device=self.device, dtype=torch.float32)
                     for name, shape in self.floats.items()}
        self.ring.update({name: torch.empty((WINDOW, self.count), device=self.device, dtype=torch.int64)
                          for name in self.integers})
        self.ring["actor_distribution_valid"] = torch.empty((WINDOW, self.count), device=self.device, dtype=torch.bool)
        self.focus_history = torch.empty((WINDOW, 110), device=self.device)
        self.clock = {name: torch.empty(WINDOW, dtype=torch.int64) for name in
                      ("physics_step", "current_control_step", "substep", "pace_pointer_before", "pace_pointer_after")}
        self.actor_mean = torch.zeros((self.count, 6), device=self.device)
        self.actor_std = torch.zeros_like(self.actor_mean)
        self.actor_action = torch.zeros_like(self.actor_mean)
        self.actor_valid = torch.zeros(self.count, device=self.device, dtype=torch.bool)
        self.actor_focus_history = torch.zeros(110, device=self.device)
        self.written = 0
        self.pending_slot = None
        self.focus_slots = []
        self.focus_blocks = []
        self.failure_ids = []
        self.failure_step = None
        self.capture_error = None
        self.last_global = None
        self.control_peak = None
        self.global_wheel_peak = -1.
        self.global_wheel_peak_environment = None
        self.original_methods = {}
        self.call_counts = {"act": 0, "compute": 0, "guard": 0, "reset": 0}
        self.observer_rng_checks = {}
        self.reset_path = self.output / "reset_events.jsonl"
        self.global_path = self.output / "control_velocity_peaks.jsonl"
        self._reset_stream = self.reset_path.open("x", encoding="utf-8")
        self._global_stream = self.global_path.open("x", encoding="utf-8")
        write_json(self.output / "layout.json", {
            "schema": "RecoveryAccelerationTraceLayoutV1", "window_substeps": WINDOW,
            "focus_environment": FOCUS, "focus_block_substeps": BLOCK, "environments": self.count,
            "physics_dt_s": .005, "control_dt_s": .02, "ring_allocated_tensor_bytes": required,
            "cuda_free_bytes_before_allocation": free, "cuda_total_bytes": total,
            "float_shapes": {name: list(shape) for name, shape in self.floats.items()},
            "integer_fields": list(self.integers), "joint_names": backend.joint_names,
            "actual_axis_names": backend.active_names, "actual_axis_indices": list(backend.active_ids),
            "body_names": backend.body_names, "selected_body_names": [backend.body_names[i] for i in self.selected_bodies],
            "contact_normal_semantics": "world_Z_net_force_raw_signed; plane normal is +Z; no tangential impulses recorded",
            "body_velocity_semantics": "world_COM_linear_XYZ_and_angular_XYZ",
            "pace_coefficients": cpu({name: getattr(response, name) for name in
                ("wheel_a", "wheel_b", "wheel_c", "delay_steps", "alpha", "delay_s")}),
            "pace_history_shape": list(response.history.shape),
            "actor_invalid_storage": "zero initialization is unavailable data wherever actor_distribution_valid is false",
            "acceleration_rule": "only adjacent physics steps with equal reset_generation may be differenced",
            "production_record_guard_events": backend.record_guard_events,
        })

    def _float_shapes(self):
        contacts = len(self.backend.body_names)
        shapes = {}
        for prefix in ("pre", "post"):
            shapes.update({prefix + "_joint_position": (6,), prefix + "_joint_velocity": (6,),
                prefix + "_body_com_velocity_w": (3, 6), prefix + "_body_quaternion_wxyz": (3, 4),
                prefix + "_contact_force_z_n": (contacts,)})
        shapes.update({name: (6,) for name in ("action", "actor_mean", "actor_std", "target",
            "quantized_target", "delayed_target", "pace_response_effort_nm", "friction_effort_nm",
            "raw_effort_nm", "limited_effort_nm", "physx_actuation_effort_nm", "effort_limits_nm")})
        shapes.update({"arx_old_state_nm": (2,), "arx_new_state_nm": (2,),
                       "pace_target_history_before": (self.response.history.shape[0], 6)})
        return shapes

    def _copy(self, name, value, slot):
        self.ring[name][slot].copy_(value)

    def _physics(self, prefix, slot):
        data = self.backend.robot.data
        self._copy(prefix + "_joint_position", data.joint_pos, slot)
        self._copy(prefix + "_joint_velocity", data.joint_vel, slot)
        self._copy(prefix + "_body_com_velocity_w", data.body_com_vel_w[:, self.selected_bodies], slot)
        self._copy(prefix + "_body_quaternion_wxyz", data.body_link_quat_w[:, self.selected_bodies], slot)
        self._copy(prefix + "_contact_force_z_n", self.backend.contact_forces[..., 2], slot)

    def checked_observation(self, key, operation):
        first = key not in self.observer_rng_checks
        before = rng_digest() if first else None
        result = operation()
        if first:
            after = rng_digest()
            if before != after:
                raise RuntimeError("独立观察器改变随机源：" + key)
            self.observer_rng_checks[key] = {"before": before, "after": after, "unchanged": True}
        return result

    def before_compute(self, targets, position, velocity):
        if self.pending_slot is not None:
            raise RuntimeError("前一真实子步没有进入guard，禁止覆盖观察记录")
        slot = self.written % WINDOW
        self.pending_slot = slot
        self._physics("pre", slot)
        # 这里直接核对原compute实参，避免把错序状态当成控制器反馈。
        ids = self.backend.active_ids
        if not torch.equal(position, self.backend.robot.data.joint_pos[:, ids]):
            raise ValueError("PACE位置实参与原物理反馈不同")
        if not torch.equal(velocity, self.backend.robot.data.joint_vel[:, ids]):
            raise ValueError("PACE速度实参与原物理反馈不同")
        self._copy("target", targets, slot)
        self._copy("arx_old_state_nm", self.response.wheel_state, slot)
        self._copy("pace_target_history_before", self.response.history.permute(1, 0, 2), slot)
        self._copy("reset_generation", self.backend._reset_generation, slot)
        self._copy("pace_steps_before", self.response.steps, slot)
        self._copy("pose_id", self.direct.pose_ids, slot)
        self._copy("episode_steps_before", self.direct.episode_length_buf, slot)
        for name, value in (("actor_mean", self.actor_mean), ("actor_std", self.actor_std),
                            ("actor_distribution_valid", self.actor_valid)):
            self._copy(name, value, slot)
        self.focus_history[slot].copy_(self.actor_focus_history)
        self.clock["pace_pointer_before"][slot] = self.response.pointer

    def after_compute(self, result):
        slot = self.pending_slot
        if slot is None:
            raise RuntimeError("PACE响应缺少计算前观察记录")
        self._copy("quantized_target", self.response.last_quantized_targets, slot)
        self._copy("delayed_target", self.response.last_delayed_targets, slot)
        self._copy("arx_new_state_nm", self.response.wheel_state, slot)
        self._copy("pace_steps_after", self.response.steps, slot)
        self._copy("pace_response_effort_nm", result, slot)
        self.clock["pace_pointer_after"][slot] = self.response.pointer

    def before_guard(self, inputs):
        slot = self.pending_slot
        if slot is None:
            raise RuntimeError("真实guard缺少本子步PACE计算记录")
        self._physics("post", slot)
        for name in ("action", "pace_response_effort_nm", "friction_effort_nm", "raw_effort_nm",
                     "limited_effort_nm", "physx_actuation_effort_nm", "effort_limits_nm"):
            self._copy(name, inputs[name], slot)
        if not torch.equal(inputs["targets"], self.ring["target"][slot]):
            raise ValueError("guard目标与本子步compute目标不同")
        if self.actor_valid.all() and not torch.equal(inputs["action"], self.actor_action):
            raise ValueError("guard动作与原PPO实际采样动作不同")
        self.clock["physics_step"][slot] = self.backend.physics_steps
        self.clock["current_control_step"][slot] = self.backend.control_steps + 1
        self.clock["substep"][slot] = (self.backend.physics_steps - 1) % 4 + 1
        body = self.backend.robot.data.body_com_vel_w
        wheels = self.backend.robot.data.joint_vel[:, self.wheel_joint_ids].abs()
        flat_peak, flat_index = wheels.flatten().max(dim=0)
        peak, environment = float(flat_peak), int(flat_index) // 2
        if peak > self.global_wheel_peak:
            self.global_wheel_peak = peak
            self.global_wheel_peak_environment = environment
        self.last_global = {"physics_step": self.backend.physics_steps,
            "current_control_step": self.backend.control_steps + 1,
            "substep": (self.backend.physics_steps - 1) % 4 + 1,
            "maximum_wheel_speed_rad_s": peak, "wheel_peak_environment": environment,
            "maximum_body_linear_speed_m_s": float(body[..., :3].norm(dim=-1).max()),
            "maximum_body_angular_speed_rad_s": float(body[..., 3:].norm(dim=-1).max()),
            "maximum_joint_speed_rad_s": float(self.backend.robot.data.joint_vel.abs().max())}
        if self.control_peak is None:
            self.control_peak = dict(self.last_global)
            self.control_peak["covered_substeps"] = 0
        self.control_peak["covered_substeps"] += 1
        self.control_peak["last_physics_step"] = self.backend.physics_steps
        for name in ("maximum_wheel_speed_rad_s", "maximum_body_linear_speed_m_s",
                     "maximum_body_angular_speed_rad_s", "maximum_joint_speed_rad_s"):
            if self.last_global[name] > self.control_peak[name]:
                self.control_peak[name] = self.last_global[name]
                if name == "maximum_wheel_speed_rad_s":
                    self.control_peak["wheel_peak_environment"] = environment
                    self.control_peak["wheel_peak_physics_step"] = self.backend.physics_steps
        if self.last_global["substep"] == 4:
            self._global_stream.write(json.dumps(self.control_peak, allow_nan=False) + "\n")
            self._global_stream.flush()
            self.control_peak = None
        self.focus_slots.append(slot)
        self.written += 1
        self.pending_slot = None
        if len(self.focus_slots) == BLOCK:
            self.flush_focus()

    def note_failure(self, error):
        # 只记录原保护异常；不更改该异常或保护判据。
        data = self.backend.robot.data
        linear = data.body_com_vel_w[..., :3].norm(dim=-1).amax(-1)
        angular = data.body_com_vel_w[..., 3:].norm(dim=-1).amax(-1)
        joint = data.joint_vel.abs().amax(-1)
        mask = (linear > 50.) | (angular > 200.) | (joint > 1000.)
        loops = self.backend.geometry.loop_errors(data.body_link_pos_w, data.body_link_quat_w)
        if loops.shape[-1]:
            mask |= loops.amax(-1) > .005
        self.failure_ids = mask.nonzero().flatten().cpu().tolist()
        self.failure_step = self.backend.physics_steps
        self.capture_error = {"type": type(error).__name__, "message": str(error),
                              "trigger_mask_scope": "same frozen fatal linear/angular/joint/loop thresholds"}

    def after_act(self, runner, result):
        policy = runner.policy
        mean, std = policy.action_mean, policy.action_std
        if result.shape != (self.count, 6) or mean.shape != result.shape or std.shape != result.shape:
            raise ValueError("原PPO分布记录形状不同")
        self.actor_mean.copy_(mean)
        self.actor_std.copy_(std)
        self.actor_action.copy_(result)
        self.actor_valid.fill_(True)
        self.actor_focus_history.copy_(runner._observation["policy"][FOCUS])

    def after_reset(self, ids, pose_ids, generation_before, report):
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        event = {"schema": "RecoveryAccelerationResetV1", "physics_step": self.backend.physics_steps,
            "completed_control_steps": self.backend.control_steps,
            "environment_ids": ids.cpu().tolist(), "pose_ids": cpu(torch.as_tensor(pose_ids)).tolist(),
            "generation_before": generation_before.tolist(),
            "generation_after": self.backend._reset_generation[ids].cpu().tolist(),
            "pace_steps_after": self.response.steps[ids].cpu().tolist(),
            "arx_state_after_nm": self.response.wheel_state[ids].cpu().tolist(),
            "strict_passed": report.get("strict_passed") is True}
        self._reset_stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        self._reset_stream.flush()
        self.actor_valid[ids] = False

    def flush_focus(self):
        if not self.focus_slots:
            return
        indices = torch.tensor(self.focus_slots, device=self.device, dtype=torch.long)
        host = torch.tensor(self.focus_slots, dtype=torch.long)
        data = {name: value[indices, FOCUS].detach().cpu().clone() for name, value in self.ring.items()}
        data["actor_input_history"] = self.focus_history[indices].detach().cpu().clone()
        clocks = {name: value[host].clone() for name, value in self.clock.items()}
        path = self.output / "focus" / f"block_{len(self.focus_blocks):06d}.pt"
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as stream:
            torch.save({"schema": "RecoveryAccelerationFocusBlockV1", "environment_id": FOCUS,
                        "substeps": len(self.focus_slots), "clock": clocks, "values": data}, stream)
        self.focus_blocks.append(seal(path))
        self.focus_slots.clear()

    def finalize(self, outcome):
        self.flush_focus()
        if self.control_peak is not None:
            self._global_stream.write(json.dumps(self.control_peak, allow_nan=False) + "\n")
        self._reset_stream.close()
        self._global_stream.close()
        window_record = None
        if self.written:
            count = min(self.written, WINDOW)
            start = self.written - count
            slots = [(start + index) % WINDOW for index in range(count)]
            indices = torch.tensor(slots, device=self.device, dtype=torch.long)
            host = torch.tensor(slots, dtype=torch.long)
            # 候选来自当前窗口的实际轮速，不把早期全局峰值假作仍在窗口内。
            maximum = torch.zeros(self.count, device=self.device)
            wheel_ids = torch.tensor(self.wheel_joint_ids, device=self.device, dtype=torch.long)
            for slot in slots:
                maximum = torch.maximum(maximum,
                    self.ring["post_joint_velocity"][slot].index_select(1, wheel_ids).abs().amax(-1))
            candidate = int(maximum.argmax())
            ids = sorted(set([FOCUS, candidate, *self.failure_ids]))
            environment_ids = torch.tensor(ids, device=self.device, dtype=torch.long)
            values = {name: value[indices[:, None], environment_ids[None]].detach().cpu().clone()
                      for name, value in self.ring.items()}
            path = self.output / "terminal_window.pt"
            with path.open("xb") as stream:
                torch.save({"schema": "RecoveryAccelerationTerminalWindowV1", "environment_ids": ids,
                    "substeps": count, "clock": {name: value[host].clone() for name, value in self.clock.items()},
                    "values": values, "failure_environment_ids": self.failure_ids,
                    "recent_window_peak_environment": candidate,
                    "all_run_peak_environment": self.global_wheel_peak_environment,
                    "all_run_peak_wheel_speed_rad_s": self.global_wheel_peak}, stream)
            window_record = seal(path)
        report = {"schema": "RecoveryAccelerationObserverCompletionV1", "outcome": outcome,
            "recorded_physics_substeps": self.written, "original_call_counts": self.call_counts,
            "observer_rng_checks": self.observer_rng_checks, "focus_blocks": self.focus_blocks,
            "terminal_window": window_record, "failure_environment_ids": self.failure_ids,
            "failure_physics_step": self.failure_step, "original_guard_error": self.capture_error,
            "pending_incomplete_slot": self.pending_slot, "last_global_velocity": self.last_global,
            "files": [seal(self.output / "layout.json"), seal(self.reset_path), seal(self.global_path)],
            "acceptance_run": False, "production_record_guard_events": self.backend.record_guard_events}
        write_json(self.output / "observer_completion.json", report)
        return report


def attach_trace(direct, output):
    before = rng_digest()
    trace = AccelerationTrace(direct, output)
    after = rng_digest()
    if before != after:
        raise RuntimeError("观察缓冲分配改变随机源")
    trace.observer_rng_checks["construction"] = {"before": before, "after": after, "unchanged": True}
    backend, response = trace.backend, trace.response
    original_compute, original_guard, original_reset = response.compute, backend._guard, direct.reset_to_pose_ids
    trace.original_methods = {"compute": original_compute, "guard": original_guard, "reset": original_reset}

    def compute(this, targets, position, velocity):
        trace.checked_observation("compute_before", lambda: trace.before_compute(targets, position, velocity))
        trace.call_counts["compute"] += 1
        result = original_compute(targets, position, velocity)
        trace.checked_observation("compute_after", lambda: trace.after_compute(result))
        return result

    def guard(this, before_state, inputs):
        observation_error = None
        try:
            trace.checked_observation("guard_before", lambda: trace.before_guard(inputs))
        except BaseException as error:
            observation_error = error
        trace.call_counts["guard"] += 1
        try:
            result = original_guard(before_state, inputs)
        except BaseException as error:
            if observation_error is not None:
                error.add_note("原保护前观察记录失败：" + repr(observation_error))
            try:
                trace.note_failure(error)
            except BaseException as observation_error:
                error.add_note("记录原保护失败环境时观察器失败：" + repr(observation_error))
            raise
        if observation_error is not None:
            raise observation_error
        return result

    def reset(this, ids, pose_ids):
        generation_before = backend._reset_generation[ids].detach().cpu().clone()
        trace.call_counts["reset"] += 1
        report = original_reset(ids, pose_ids)
        trace.checked_observation("reset_after", lambda: trace.after_reset(ids, pose_ids, generation_before, report))
        return report

    response.compute = MethodType(compute, response)
    backend._guard = MethodType(guard, backend)
    direct.reset_to_pose_ids = MethodType(reset, direct)
    direct._acceleration_trace = trace
    return trace


@contextmanager
def observe_worker(output):
    from policy_switching.training.sources import WORKSPACE_PROFILE, use_training_sources

    use_training_sources({"source_profile": WORKSPACE_PROFILE})
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from recovery.ppo_runner import RecoveryPPORunner
    from university_reproduction.recovery.environment import ComparisonRecoveryEnvironment

    original_environment_init = ComparisonRecoveryEnvironment.__init__
    original_runner_init = RecoveryPPORunner.__init__
    traces = []

    def environment_init(direct, *args, **kwargs):
        original_environment_init(direct, *args, **kwargs)
        traces.append(attach_trace(direct, output))

    def runner_init(runner, *args, **kwargs):
        original_runner_init(runner, *args, **kwargs)
        trace = runner.env.unwrapped._acceleration_trace
        original_act = runner.algorithm.act

        def act(this, observation):
            trace.call_counts["act"] += 1
            result = original_act(observation)
            trace.checked_observation("act_after", lambda: trace.after_act(runner, result))
            return result

        runner.algorithm.act = MethodType(act, runner.algorithm)

    ComparisonRecoveryEnvironment.__init__ = environment_init
    RecoveryPPORunner.__init__ = runner_init
    try:
        yield traces
    finally:
        ComparisonRecoveryEnvironment.__init__ = original_environment_init
        RecoveryPPORunner.__init__ = original_runner_init
