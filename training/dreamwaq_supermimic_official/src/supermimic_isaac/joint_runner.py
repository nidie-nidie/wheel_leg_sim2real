from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from tensordict import TensorDict

from supermimic.learners.policy_learner import ActorCriticPolicyLearner, ActorCriticPolicyLearnerCfg
from supermimic.learners.wm_learner import WorldModelLearner
from supermimic.models import Dynamics, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.runners.supermimic_runner import Ratio

from .artifacts import WORKSPACE, digest, export_policy, runtime_manifest, save_checkpoint, source_manifest, write_json
from .baseline701 import RANDOMIZED_TORQUE_PROFILE, configured_leg_reference, sample_actor_noise
from .command_profile import command_contract
from .contracts import ACTION_PROCESSING, JOINT_WORLD_MODEL, REWARD_TERM_NAMES
from .heading import heading_config, heading_metadata, heading_parameters, heading_step, heading_yaw
from .joint_model import (
    JointModelEnv, JointRepresentation, JointWorldModelLearnerCfg,
    joint_command, joint_critic_observation, joint_reward,
)
from .policy import DreamWaQPolicyAdapter, auxiliary_batch_from_replay
from .runner import validate_config
from .task import TaskConfig, actor_observation, append_history, body_linear_velocity, initialize_history, quat_apply_inverse


def read_joint_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("control_profile") is not None:
        raise ValueError("串联驱动实验要求真实PPO且关闭世界模型")
    extra = {"policy_update", "train_world_model", "max_actor_updates", "heading_control"}
    if (config.get("policy_update") != "world_model_bptt" or config.get("train_world_model") is not True
            or config.get("baseline701_profile") != RANDOMIZED_TORQUE_PROFILE):
        raise ValueError("联合训练必须明确启用701.v2、世界模型和BPTT")
    if type(config.get("max_actor_updates")) is not int or config["max_actor_updates"] < 1:
        raise ValueError("Actor更新目标必须为正整数")
    horizon = config["wm"]["horizon"]
    if type(horizon) is not int or horizon not in (8, 33):
        raise ValueError("联合模型监督帧数必须为8或33")
    heading_config(config)
    validate_config({key: value for key, value in config.items() if key not in extra}, world_model_horizon=horizon)
    if (config.get("commands") != command_contract()["version"] or configured_leg_reference(config) is None
            or config["buffer_size"] < horizon or config["checkpoint_interval"] < 1):
        raise ValueError("联合训练必须提供完整指令、参考及连续窗口容量")
    return config


def joint_replay_schema(heading: bool = False) -> dict[str, FieldSpec]:
    widths = {"state": 73, "action": 6, "prev_action": 6, "prev_prev_action": 6,
              "sim_ctx": 23, "actor_obs": 25, "command": 3, "initial_command": 3,
              "velocity_target": 3, "next_proprio": 16}
    fields = {name: FieldSpec(width) for name, width in widths.items()} | {
        "episode_step": FieldSpec(dtype=torch.int64),
        "terminated": FieldSpec(dtype=torch.bool), "truncated": FieldSpec(dtype=torch.bool)}
    if heading:
        fields.update(heading_reference=FieldSpec(1), heading_was_turning=FieldSpec(dtype=torch.bool))
    return fields


class JointTrainingRunner:
    def __init__(self, config: dict, simulation_client, run_dir: Path):
        self.config, self.client, self.run_dir = config, simulation_client, Path(run_dir)
        self.metadata = self.client.metadata
        self.device = torch.device(config["device"])
        if (self.metadata.num_envs != config["num_envs"]
                or self.metadata.physics.get("joint_world_model") != JOINT_WORLD_MODEL):
            raise ValueError("真实服务并行数量或联合状态身份不符")
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        self.task = TaskConfig(self.metadata, self.device)
        if self.metadata.physics.get("heading_control") != heading_metadata(config):
            raise ValueError("联合服务航向控制身份不符")
        self.heading_parameters = heading_parameters(self.task.metadata)
        self.heading_command_error_max = 0.
        for key, value in (("commands", command_contract()), ("control_frame", "ControlFrameV1"),
                           ("baseline701_profile", config["baseline701_profile"]),
                           ("action_processing", ACTION_PROCESSING), ("min_base_height", .1),
                           ("max_base_height", .4), ("tilt_threshold", .8), ("grace_steps", 10),
                           ("episode_steps", 500)):
            if self.metadata.physics.get(key) != value:
                raise ValueError(f"联合服务物理身份不符：{key}")
        reference = self.task.q_reference.new_tensor(config["leg_reference"])
        if not torch.equal(reference, self.task.q_reference[:4]) or not torch.equal(reference, self.task.action_offset[:4]):
            raise ValueError("联合服务标称参考与配置不同")
        self.sources = source_manifest()
        for relative, expected in self.metadata.source_sha256.items():
            path = (WORKSPACE / relative).resolve()
            if not path.is_relative_to(WORKSPACE.resolve()) or digest(path) != expected:
                raise ValueError(f"两进程来源不一致：{relative}")
        self.representation = JointRepresentation(self.task).to(self.device)
        self.dynamics = Dynamics(self.representation, 6, 23, self.task.action_scale, self.task.action_offset,
                                 tuple(config["dynamics_hidden_dims"])).to(self.device)
        self.replay_buffer = ReplayBuffer(joint_replay_schema(bool(self.heading_parameters)),
                                          config["buffer_size"], config["num_envs"], str(self.device))
        self.wm_env = JointModelEnv(self.dynamics, self.representation, self.task, self.replay_buffer,
                                    batch_size=config["policy"]["batch_size"])
        self.policy = DreamWaQPolicyAdapter(self.task, auxiliary_batch_size=config["policy"]["batch_size"]).to(self.device)
        self.critic = build_mlp(128 if self.heading_parameters else 125, (256, 128), 1).to(self.device)
        self.world_model_learner = WorldModelLearner(self.dynamics, self.representation,
                                                    JointWorldModelLearnerCfg(**config["wm"]), str(self.device))
        self.policy_learner = ActorCriticPolicyLearner(self.policy, self.critic, self.wm_env,
                                                      ActorCriticPolicyLearnerCfg(**config["policy"]), str(self.device))
        self.ratio = Ratio(config["num_envs"] / config["wm"]["num_batches"] / config["wm"]["batch_size"]
                           / config["wm"]["horizon"] * config["replay_ratio"])
        self.counters = {"control_steps": 0, "real_transitions": 0, "world_model_optimizations": 0,
                         "actor_optimizations": 0, "critic_optimizations": 0, "completed_episodes": 0}
        self.episode_return = torch.zeros(config["num_envs"], device=self.device)
        self.episode_length = torch.zeros(config["num_envs"], device=self.device, dtype=torch.int64)
        self.resume_note, self.last_history, self.last_metrics = None, None, {}
        self.weights = self.wm_env.weights
        self.reward_error_max = 0.

    def _parameter_digests(self):
        modules = {"dynamics": self.dynamics, "actor": self.policy.actor,
                   "cenet": self.policy.cenet, "critic": self.critic}
        result = {}
        for name, module in modules.items():
            signature = hashlib.sha256()
            for parameter in module.parameters():
                signature.update(parameter.detach().cpu().contiguous().numpy().tobytes())
            result[name] = signature.hexdigest()
        return result

    def _snapshot(self, value):
        self.wm_env.sim_context.validate_friction(torch.as_tensor(value.friction, device=self.device))
        return {key: torch.as_tensor(array, device=self.device) for key, array in asdict(value).items()}

    def _frame(self, snapshot, noisy=True):
        noise = sample_actor_noise(self.config["num_envs"], self.device) if noisy else None
        return actor_observation(snapshot["state"], snapshot["command"], snapshot["previous_action"], self.task,
                                 reference=self.wm_env.sim_context.reference, noise=noise)

    def _check_heading_command(self, snapshot, expected):
        error = float((snapshot["command"]-expected).abs().max())
        self.heading_command_error_max = max(self.heading_command_error_max, error)
        if not torch.allclose(snapshot["command"], expected, rtol=2e-5, atol=2e-6):
            raise ValueError(f"真实航向指令与独立控制状态不同：{error}")

    def _advance_heading(self, current, initial_command, done):
        self.heading_reference = torch.where(done, heading_yaw(current["state"]), self.heading_reference)
        self.heading_was_turning = torch.where(done, torch.zeros_like(done), self.heading_was_turning)
        self.heading_command, self.heading_reference, self.heading_was_turning = heading_step(
            current["state"], joint_command(initial_command, current["episode_step"]), self.heading_reference,
            self.heading_was_turning, **self.heading_parameters)
        self._check_heading_command(current, self.heading_command)

    def run(self):
        if self.run_dir.exists():
            raise FileExistsError(self.run_dir)
        self.run_dir.mkdir(parents=True)
        for name, value in (("resolved_config.json", self.config), ("task.json", asdict(self.metadata)),
                            ("runtime.json", {"learning": runtime_manifest(), "simulation": self.metadata.runtime}),
                            ("sources.json", self.sources)):
            write_json(self.run_dir / name, value)
        if self.resume_note:
            write_json(self.run_dir / "resume.json", self.resume_note)
        self.initial_parameter_digests = self._parameter_digests()
        write_json(self.run_dir / "initial_parameters.json", self.initial_parameter_digests)
        current = self._snapshot(self.client.reset(self.config["seed"]))
        history = initialize_history(self._frame(current))
        initial_command = current["command"].clone()
        self.heading_reference = heading_yaw(current["state"]) if self.heading_parameters else None
        self.heading_was_turning = torch.zeros_like(current["episode_step"], dtype=torch.bool) if self.heading_parameters else None
        if self.heading_parameters:
            self._advance_heading(current, initial_command, torch.ones_like(self.heading_was_turning))
        previous_previous = torch.zeros_like(current["previous_action"])
        start_time = time.perf_counter()
        with (self.run_dir / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            for sequence in range(self.config["max_steps"] - self.counters["control_steps"]):
                if self.counters["actor_optimizations"] >= self.config["max_actor_updates"]:
                    break
                self.policy.eval()
                self.dynamics.eval()
                with torch.no_grad():
                    obs = TensorDict({"history": history, "critic": joint_critic_observation(
                        current["state"], current["command"], self.wm_env.sim_context.normalized,
                        current["episode_step"], current["previous_action"], previous_previous, self.representation,
                        initial_command, self.heading_reference, self.heading_was_turning)},
                        batch_size=[self.config["num_envs"]])
                    action = self.policy(obs)
                    action = action + torch.randn_like(action) * self.config["exploration_noise"]
                packet = self.client.step(action.detach().cpu().numpy(), sequence)
                before, terminal, current = (self._snapshot(value) for value in (packet.before, packet.terminal, packet.current))
                applied = torch.as_tensor(packet.action, device=self.device)
                terminated = torch.as_tensor(packet.terminated, device=self.device)
                truncated = torch.as_tensor(packet.truncated, device=self.device)
                done = terminated | truncated
                with torch.no_grad():
                    if self.heading_parameters:
                        self._check_heading_command(before, self.heading_command)
                    reward, terms = joint_reward(before["state"], terminal["state"], applied,
                                                  before["previous_action"], previous_previous, before["command"],
                                                  terminated, self.task, self.weights)
                    actual_terms = torch.as_tensor(packet.reward_terms, device=self.device)
                    error = float((terms - actual_terms).abs().max())
                    self.reward_error_max = max(self.reward_error_max, error)
                    if not torch.allclose(terms, actual_terms, rtol=2e-5, atol=2e-6):
                        raise ValueError(f"联合奖励与真实原奖励不一致：{error}")
                    clean_before, clean_terminal = self._frame(before, False), self._frame(terminal, False)
                    record = {"state": before["state"], "action": applied, "prev_action": before["previous_action"],
                              "prev_prev_action": previous_previous, "sim_ctx": self.wm_env.sim_context.normalized,
                              "actor_obs": clean_before, "command": before["command"], "initial_command": initial_command,
                              "episode_step": before["episode_step"], "terminated": terminated, "truncated": truncated,
                              "velocity_target": self.task.normalization.normalize_root_linear_velocity(
                                  body_linear_velocity(before["state"], self.task)),
                              "next_proprio": torch.cat((clean_terminal[:, :6], clean_terminal[:, 9:19]), -1)}
                    if self.heading_parameters:
                        record.update(heading_reference=self.heading_reference[:, None],
                                      heading_was_turning=self.heading_was_turning)
                    self.replay_buffer.insert(TensorDict(record, batch_size=[self.config["num_envs"]]))
                    self.episode_return += reward
                    self.episode_length += 1
                    completed_return = self.episode_return[done]
                    self.counters["completed_episodes"] += int(done.sum())
                    self.episode_return[done], self.episode_length[done] = 0, 0
                    previous_previous = torch.where(done[:, None], torch.zeros_like(applied), before["previous_action"])
                    initial_command = torch.where(done[:, None], current["command"], initial_command)
                    if self.heading_parameters:
                        self._advance_heading(current, initial_command, done)
                    history = append_history(history, self._frame(current), done)
                self.world_model_learner.update_normalization(before["state"], applied)
                groups, model_seconds, policy_seconds = 0, 0., 0.
                if self.replay_buffer.num_transitions >= self.config["wm"]["horizon"]:
                    for _ in range(self.ratio(self.counters["control_steps"])):
                        if self.counters["actor_optimizations"] >= self.config["max_actor_updates"]:
                            break
                        tick = time.perf_counter()
                        batches = (self.replay_buffer.sample(self.config["wm"]["horizon"], self.config["wm"]["batch_size"])
                                   for _ in range(self.config["wm"]["num_batches"]))
                        model_metrics = self.world_model_learner.update(batches)
                        if self.device.type == "cuda":
                            torch.cuda.synchronize(self.device)
                        model_seconds += time.perf_counter() - tick
                        self.counters["world_model_optimizations"] += self.config["wm"]["num_batches"]
                        tick = time.perf_counter()
                        self.policy.prepare_auxiliary(auxiliary_batch_from_replay(self.replay_buffer, self.config["policy"]["batch_size"]))
                        policy_metrics = self.policy_learner.update()
                        if self.device.type == "cuda":
                            torch.cuda.synchronize(self.device)
                        policy_seconds += time.perf_counter() - tick
                        self.counters["actor_optimizations"] += 1
                        self.counters["critic_optimizations"] += 20
                        groups += 1
                        self.last_metrics = {key: float(value.detach()) for key, value in (model_metrics | policy_metrics).items()}
                self.counters["control_steps"] += 1
                self.counters["real_transitions"] += self.config["num_envs"]
                self.last_history = history.detach()
                command = terminal["command"]
                metrics = self.counters | self.last_metrics | {
                    "updates_this_step": groups, "mean_step_reward": float(reward.mean()),
                    "mean_completed_return": float(completed_return.mean()) if completed_return.numel() else None,
                    "physical_terminations": int(terminated.sum()), "time_truncations": int(truncated.sum()),
                    "mean_com_height": float(terminal["state"][:, 2].mean()), "action_abs_max": float(applied.abs().max()),
                    "reward_term_max_absolute_error": self.reward_error_max,
                    "Tracking/vx_rmse": float((body_linear_velocity(terminal["state"], self.task)[:, 0] - command[:, 0]).square().mean().sqrt()),
                    "Tracking/yaw_rmse": float((quat_apply_inverse(terminal["state"][:, 3:7], terminal["state"][:, 36:39])[:, 2] - command[:, 1]).square().mean().sqrt()),
                    "Tracking/height_rmse": float((terminal["state"][:, 2] - command[:, 2]).square().mean().sqrt()),
                    "world_model_seconds": model_seconds, "policy_seconds": policy_seconds,
                    "elapsed_seconds": time.perf_counter() - start_time,
                    "learning_peak_cuda_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0}
                metrics.update({"Reward/" + name: float(actual_terms[:, index].mean()) for index, name in enumerate(REWARD_TERM_NAMES)})
                if self.heading_parameters:
                    delta = self.heading_reference-heading_yaw(current["state"])
                    heading_error = torch.atan2(delta.sin(), delta.cos())
                    rate = quat_apply_inverse(current["state"][:, 3:7], current["state"][:, 36:39])[:, 2]
                    correction = self.heading_parameters["kp"]*heading_error-self.heading_parameters["kd"]*rate
                    metrics.update({"Heading/max_command_error": self.heading_command_error_max,
                                    "Heading/error_abs_rad": float(heading_error.abs().mean()),
                                    "Heading/saturation_fraction": float(((~self.heading_was_turning) &
                                        (correction.abs() > self.heading_parameters["max_yaw_rate"])).float().mean())})
                if any(isinstance(value, float) and not np.isfinite(value) for value in metrics.values()):
                    raise FloatingPointError("联合学习出现非有限指标")
                log.write(json.dumps(metrics, allow_nan=False) + "\n")
                if groups or self.counters["control_steps"] % 10 == 0:
                    print(json.dumps(metrics, allow_nan=False), flush=True)
                updates = self.counters["actor_optimizations"]
                interval = self.config["checkpoint_interval"]
                if updates // interval > (updates - groups) // interval:
                    save_checkpoint(self.run_dir / "checkpoints" / f"actor_{updates}.pt", self)
        if self.counters["actor_optimizations"] != self.config["max_actor_updates"]:
            raise RuntimeError("仿真步预算耗尽，未完成指定Actor更新次数")
        save_checkpoint(self.run_dir / "checkpoints/final.pt", self)
        write_json(self.run_dir / "completion.json", self.counters | {"elapsed_seconds": time.perf_counter() - start_time,
                                                                     "reward_term_max_absolute_error": self.reward_error_max})

    def verify(self):
        if (self.counters["world_model_optimizations"] != self.counters["actor_optimizations"] * 10
                or self.counters["critic_optimizations"] != self.counters["actor_optimizations"] * 20):
            raise AssertionError("官方优化组计数不一致")
        for module in (self.dynamics, self.representation, self.policy, self.critic):
            if any(value.is_floating_point() and not torch.isfinite(value).all() for value in module.state_dict().values()):
                raise FloatingPointError("联合验证权重包含非有限值")
        final_parameters = self._parameter_digests()
        if any(final_parameters[name] == value for name, value in self.initial_parameter_digests.items()):
            raise AssertionError("模型、Actor、CENet或Critic参数没有实际更新")
        for optimizers in (self.world_model_learner.optimizers, self.policy_learner.actor_optimizers,
                           self.policy_learner.critic_optimizers):
            if any(not optimizer.state for optimizer in optimizers):
                raise AssertionError("联合优化器没有实际状态")
        if self.device.type == "cuda" and (
            self.world_model_learner._captured_update._graph is None
            or self.policy_learner._captured_update._graph is None
        ):
            raise AssertionError("联合CUDA更新未完成捕获")
        result = {"engineering_pass": True, "quality_acceptance": False, "counters": self.counters,
                  "task_signature": self.metadata.task_signature, "sources": self.sources,
                  "training_contract": {key: value for key, value in self.config.items()
                                        if key not in ("max_steps", "max_actor_updates", "checkpoint_interval")},
                  "initial_parameters": self.initial_parameter_digests, "final_parameters": final_parameters,
                  "reward_term_max_absolute_error": self.reward_error_max,
                  "heading_command_max_absolute_error": self.heading_command_error_max,
                  "world_model_supervised_transitions": self.config["wm"]["horizon"]-1,
                  "critic_input_dim": 128 if self.heading_parameters else 125,
                  "policy_export": export_policy(self.run_dir / "deployment/actor.ts", self.policy, self.task,
                                                  self.last_history[:32].flatten(1))}
        model_path = self.run_dir / "deployment/world_model.pt"
        torch.save({"dynamics": self.dynamics.state_dict(), "representation": self.representation.state_dict(),
                    "task": asdict(self.metadata)}, model_path)
        restored = torch.load(model_path, map_location=self.device, weights_only=False)
        if any(not torch.equal(value, restored["dynamics"][name]) for name, value in self.dynamics.state_dict().items()):
            raise AssertionError("世界模型导出权重回读不一致")
        result["world_model_export"] = {"sha256": digest(model_path), "bytes": model_path.stat().st_size}
        write_json(self.run_dir / "verification.json", result)
        print(json.dumps(result, allow_nan=False), flush=True)
