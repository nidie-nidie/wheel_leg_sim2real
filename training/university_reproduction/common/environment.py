from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from policy_switching.contracts import KNEE_LIMITS, REFERENCE, write_json
from policy_switching.training.sources import training_source_identity, use_training_sources


def numpy(value):
    return value.detach().cpu().numpy().copy()


class ComparisonWalkingEnvironment:
    def __init__(self, config, run_dir):
        use_training_sources(config)
        from policy_switching.training.reward_commands import CommandController, dependency_identity, reward_contract
        from wheelleg_dreamwaq.schemas.normalization import RawActionNormalizationV1
        from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.rewards import RawSplitStraightRewardWeights
        from .backend import SharedPhysicsBackend

        self.config = deepcopy(config)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.count = int(config["num_envs"])
        self.device = torch.device(config["device"])
        self.backend = SharedPhysicsBackend(config["university_arm"], self.count, str(self.device),
                                            int(config["seed"]), self.run_dir,
                                            record_guard_events=config["run_kind"] == "preflight")
        self.action = torch.zeros((self.count, 6), device=self.device)
        self.previous_action = torch.zeros_like(self.action)
        self.previous_previous_action = torch.zeros_like(self.action)
        self.episode_step = torch.zeros(self.count, device=self.device, dtype=torch.long)
        self.pose_generator = torch.Generator(device=self.device).manual_seed(config["seed"] + 1)
        self.commands = CommandController(self.count, self.device)
        self.commands.seed(config["seed"] + 2)
        self.command = self.action.new_zeros((self.count, 3))
        self.command[:, 2] = .2
        self.normalization = RawActionNormalizationV1()
        self.reward_contract = reward_contract("serial_position.v1")
        self.weights = RawSplitStraightRewardWeights(**self.reward_contract["weights"])
        self.reward_task = SimpleNamespace(serial_buffer_reward=True,
            reward_limit_control_indices=torch.tensor([1, 3], device=self.device),
            reward_joint_hard_limits=torch.tensor(KNEE_LIMITS, device=self.device, dtype=torch.float64))
        self.control_steps = 0
        self.started = self.closed = False
        self.failure_totals = {}
        self._reset(torch.arange(self.count, device=self.device), initial=True)
        audit = self.backend.audit()
        self._parameter_sha = audit["parameters_sha256"]
        self._metadata = {
            "protocol": "common_walking_v1", "num_envs": self.count, "dt": .02,
            "physics_dt": .005, "decimation": 4, "frame_dim": 25, "critic_dim": 79,
            "velocity_target_dim": 3, "action_dim": 6, "train_world_model": False,
            "parameters_sha256": self._parameter_sha,
            "motor_transmission": config["motor_transmission"],
            "transmission_geometry": self.backend.metadata(),
            "physics_seed": config["seed"], "pose_seed": config["seed"] + 1,
            "command_seed": config["seed"] + 2,
            "resume_semantics": "reset_physics_at_update_boundary",
            "reward_contract": self.reward_contract,
            "source": {"policies": training_source_identity(config),
                       "standing_bank": self.backend.metadata()["standing_bank"],
                       "walking_dependencies": dependency_identity(),
                       "implementation": self.backend.metadata()},
            "action_contract": self.backend.action_contract,
            "university_arm": config["university_arm"],
            "action_schema": self.backend.action_contract["action_schema"],
            "backend_identity": self.backend.metadata(),
            "comparison_identity_sha256": config["comparison_identity_sha256"],
            "observation_reference": REFERENCE.tolist(),
            "height_reference": "original_base_component_randomized_com",
            "observation_noise": False,
        }
        write_json(self.run_dir / "service_metadata.json", self._metadata)

    def _reset(self, ids, *, initial=False):
        if not len(ids):
            return
        selected = ids.remainder(8) if initial else torch.randint(
            8, (len(ids),), device=self.device, generator=self.pose_generator)
        validation = self.backend.reset(ids, selected)
        self.episode_step[ids] = 0
        self.action[ids] = 0.
        self.previous_action[ids] = 0.
        self.previous_previous_action[ids] = 0.
        fixed = self.command.new_zeros((len(ids), 3))
        fixed[:, 2] = .2
        self.commands.practice.reset(ids, fixed)
        self.command[ids] = fixed
        return validation

    def metadata(self):
        return deepcopy(self._metadata)

    def _observation(self, state):
        from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.observations import (
            PhysicalActorFieldsV1, normalize_actor_fields,
        )

        fields = PhysicalActorFieldsV1(state["angular_velocity"], state["projected_gravity"], self.command,
            state["joint_position"][:, :4] - self.action.new_tensor(REFERENCE),
            state["joint_velocity"], self.action)
        frame = normalize_actor_fields(fields, self.normalization)
        velocity = self.normalization.normalize_root_linear_velocity(state["linear_velocity"])
        critic = torch.cat((frame, velocity, ((state["height"] - .2) / .2)[:, None],
            self.backend.last_effort / self.backend.effort_limits,
            self.backend.critic_context, (1. - self.episode_step.float() / 500.)[:, None],
            self.previous_action), -1)
        result = {"frame": frame, "critic": critic, "velocity_target": velocity}
        for name, width in (("frame", 25), ("critic", 79), ("velocity_target", 3)):
            if result[name].shape != (self.count, width) or not torch.isfinite(result[name]).all():
                raise FloatingPointError(f"共同任务{name}维度或数值无效")
        return {name: numpy(value) for name, value in result.items()}

    @torch.inference_mode()
    def reset(self):
        if self.started or self.closed:
            raise RuntimeError("每个物理服务仅接受一次显式reset")
        self._reset(torch.arange(self.count, device=self.device), initial=True)
        self.started = True
        return {"observation": self._observation(self.backend.state())}

    @torch.inference_mode()
    def step(self, action):
        from policy_switching.training.nonwheel_support_penalty import compute_nonwheel_support_penalty
        from policy_switching.training.reward_commands import DreamWaQRewardState, evaluate_reward
        from supermimic_isaac.contracts import REWARD_TERM_NAMES

        if self.closed or not self.started:
            raise RuntimeError("任务step必须位于reset和close之间")
        if (not isinstance(action, np.ndarray) or action.dtype != np.float32
                or action.shape != (self.count, 6) or not np.isfinite(action).all()):
            raise ValueError("动作必须为有限float32[N,6]原始样本")
        before_velocity = self.backend.state()["joint_velocity"].clone()
        self.previous_previous_action.copy_(self.previous_action)
        self.previous_action.copy_(self.action)
        self.action.copy_(torch.as_tensor(action, device=self.device))
        physical = self.backend.step(self.action)
        self.control_steps += 1
        self.episode_step += 1
        state = self.backend.state()
        height, gravity = state["height"], state["projected_gravity"]
        tilt = torch.acos((-gravity[:, 2]).clamp(-1., 1.))
        posture = (self.episode_step >= 10) & ((height < .1) | (height > .4) | (tilt > .8))
        failures = physical["failures"]
        physical_failure = torch.stack(tuple(failures.values())).any(0)
        terminated = posture | physical_failure
        truncated = (self.episode_step >= self.config["episode_steps"]) & ~terminated
        reward_q = state["joint_position"].clone()
        reward_q[:, [1, 3]] = state["actual_knee_position"]
        reward_state = DreamWaQRewardState(state["linear_velocity"], state["angular_velocity"], gravity,
            height[:, None], reward_q, state["joint_velocity"],
            (state["joint_velocity"] - before_velocity) / .02, state["torque"],
            self.action, self.previous_action, self.previous_previous_action, self.command, state["phi0"])
        reward, matrix = evaluate_reward(reward_state, terminated, self.weights, task=self.reward_task)
        force = self.backend.contact_forces[..., 2].clamp_min(0.)
        wheels = force[:, self.backend.wheel_body_ids]
        nonwheel = force[:, self.backend.nonwheel_body_ids].sum(-1)
        penalty, fraction, gate = compute_nonwheel_support_penalty(nonwheel, self.backend.weight, height)
        reward += penalty
        terminal = self._observation(state)
        terms = {name: numpy(matrix[:, index]) for index, name in enumerate(REWARD_TERM_NAMES)}
        terms["nonwheel_support"] = numpy(penalty)
        metrics = {name: value for name, value in physical.items() if name != "failures"}
        metrics.update(mean_com_height=float(height.mean()), tilt_mean_rad=float(tilt.mean()),
            xy_speed_mean_m_s=float(state["linear_velocity"][:, :2].norm(dim=-1).mean()),
            wheel_support_fraction=float((wheels >= 1.).all(-1).float().mean()),
            nonwheel_support_mean_n=float(nonwheel.mean()), nonwheel_support_fraction_mean=float(fraction.mean()),
            nonwheel_support_penalty_gate_mean=float(gate.mean()), posture_terminations=int(posture.sum()),
            time_truncations=int(truncated.sum()), control_steps=self.control_steps,
            physics_steps=self.control_steps * 4, mean_step_reward=float(reward.mean()),
            action_abs_max=float(self.action.abs().max()),
            action_outside_unit_fraction=float((self.action.abs() > 1.).float().mean()),
            world_model_training_enabled=False, physical_failure_terminations=int(physical_failure.sum()),
            environment_control_steps=self.count)
        for name, value in failures.items():
            count = int(value.sum())
            self.failure_totals[name] = self.failure_totals.get(name, 0) + count
            metrics[f"{name}_terminations"] = count
            metrics[f"cumulative_{name}_terminations"] = self.failure_totals[name]
        result = {"terminal": terminal, "reward": numpy(reward), "terminated": numpy(terminated),
            "truncated": numpy(truncated), "action": action.copy(), "reward_terms": terms, "metrics": metrics}
        done = terminated | truncated
        active = ~done
        beginning = active & (self.episode_step == self.config["warmup_steps"])
        self.commands.practice.steps[active & (self.episode_step > self.config["warmup_steps"])] += 1
        if beginning.any():
            self.commands.reset(beginning.nonzero().flatten())
        self.command.copy_(self.commands.current())
        validation = self._reset(done.nonzero().flatten())
        metrics["recovered_guard_terminations"] = int(physical_failure.sum())
        metrics["maximum_reset_position_error_m"] = 0. if validation is None else validation["full_body_position_max_error_m"]
        metrics["maximum_reset_angle_error_rad"] = 0. if validation is None else validation["full_body_angle_max_error_rad"]
        result["observation"] = self._observation(self.backend.state())
        return result

    def audit(self):
        report = self.backend.audit()
        if report["parameters_sha256"] != self._parameter_sha:
            raise RuntimeError("创建后的物理参数发生未声明变化")
        return {**report, "parameters_unchanged": True,
                "control_steps": self.control_steps, "physics_steps": self.control_steps * 4}

    def close(self):
        if not self.closed:
            self.backend.close()
            self.closed = True
