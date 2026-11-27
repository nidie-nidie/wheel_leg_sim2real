from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from supermimic.learners.policy_learner import ActorCriticPolicyLearner, ActorCriticPolicyLearnerCfg
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.runners.supermimic_runner import Ratio
from supermimic_isaac import SCHEMA_VERSION
from supermimic_isaac.contracts import ACTION_PROCESSING
from supermimic_isaac.baseline701 import configured_leg_reference, profile_enabled
from supermimic_isaac.asset_profile import configured_asset_profile
from supermimic_isaac.control_profile import configured_control_profile, control_contract
from supermimic_isaac.pace_response import configured_actuator_profile
from supermimic_isaac.command_profile import command_contract
from supermimic_isaac.artifacts import WORKSPACE, digest, runtime_manifest, save_checkpoint, source_manifest, write_json
from supermimic_isaac.model_env import StandingModelEnv, StandingRepresentation, critic_observation
from supermimic_isaac.policy import DreamWaQPolicyAdapter, auxiliary_batch_from_replay
from supermimic_isaac.task import (
    ActionMap, TaskConfig, actor_observation, append_history, body_linear_velocity,
    initialize_history, standing_reward,
)


def replay_schema() -> dict[str, FieldSpec]:
    widths = {"state": 65, "action": 6, "prev_action": 6, "sim_ctx": 1, "actor_obs": 25,
              "command": 3, "velocity_target": 3, "next_proprio": 16}
    return {name: FieldSpec(width) for name, width in widths.items()} | {
        "episode_step": FieldSpec(dtype=torch.int64),
        "terminated": FieldSpec(dtype=torch.bool), "truncated": FieldSpec(dtype=torch.bool)}


def read_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if "commands" in config:
        raise ValueError("多指令配置请使用真实PPO入口")
    validate_config(config)
    return config


def validate_config(config: dict, world_model_horizon: int = 8) -> None:
    expected = {"schema_version", "num_envs", "seed", "device", "endpoint", "max_steps", "checkpoint_interval",
                "buffer_size", "replay_ratio", "exploration_noise", "dynamics_hidden_dims", "wm", "policy", "task"}
    if "commands" in config:
        expected.add("commands")
        if config["commands"] != command_contract()["version"] or config["task"]["episode_seconds"] != 10.:
            raise ValueError("多指令配置与400轮练习契约不符")
    if profile_enabled(config):
        expected.add("baseline701_profile")
        if "commands" not in config:
            raise ValueError("701配置要求多指令任务")
    if "leg_reference" in config:
        configured_leg_reference(config)
        expected.add("leg_reference")
    if "asset_profile" in config:
        configured_asset_profile(config)
        expected.add("asset_profile")
    if "control_profile" in config:
        configured_control_profile(config)
        expected.add("control_profile")
    if "actuator_profile" in config:
        configured_actuator_profile(config)
        expected.add("actuator_profile")
    if set(config) != expected or config["schema_version"] != SCHEMA_VERSION:
        raise ValueError("训练配置字段或版本错误")
    if config["num_envs"] <= 0 or config["max_steps"] <= 0 or config["checkpoint_interval"] <= 0:
        raise ValueError("训练数量必须为正")
    if config["wm"] != {"lr": 2e-4, "num_batches": 10, "batch_size": 2048, "horizon": world_model_horizon}:
        raise ValueError("必须使用约定的官方世界模型更新配置")
    if config["policy"]["num_batches"] != 1 or config["policy"]["horizon"] != 32:
        raise ValueError("必须使用约定的官方策略展开配置")
    if config["policy"]["noise"] != config["exploration_noise"]:
        raise ValueError("真实探索噪声与学习配置不同")


class TrainingRunner:
    def __init__(self, config: dict, simulation_client, run_dir: Path):
        self.config, self.client, self.run_dir = config, simulation_client, Path(run_dir)
        self.metadata = simulation_client.metadata
        if self.metadata.num_envs != config["num_envs"]:
            raise ValueError("服务并行数量与训练配置不同")
        self.device = torch.device(config["device"])
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA不可用")
        self.task = TaskConfig(self.metadata, self.device)
        leg_reference = configured_leg_reference(config)
        if leg_reference is not None:
            reference = self.task.q_reference.new_tensor(leg_reference)
            if (not torch.equal(self.task.control_reference, reference)
                    or not torch.equal(self.task.action_offset[:4], reference)):
                raise ValueError("配置腿参考与真实服务的关节或动作参考不同")
        self.action_map = ActionMap(self.task)
        self.sources = source_manifest(config)
        for relative, expected in self.metadata.source_sha256.items():
            path = (WORKSPACE / relative).resolve()
            if not path.is_relative_to(WORKSPACE.resolve()) or digest(path) != expected:
                raise ValueError(f"两进程来源不一致: {relative}")
        expected_physics = {"height_reference": "root_body_com", "target_com_height": config["task"]["height_target"],
                            "reset_com_height": config["task"]["reset_com_height"],
                            "height_error_threshold": config["task"]["height_threshold"],
                            "tilt_threshold": config["task"]["tilt_threshold"], "grace_steps": config["task"]["grace_steps"],
                            "episode_steps": round(config["task"]["episode_seconds"] / self.task.dt),
                            "action_processing": ACTION_PROCESSING}
        if profile_enabled(config):
            expected_physics.update(baseline701_profile=config["baseline701_profile"],
                                    min_base_height=.1, max_base_height=.4)
        if configured_asset_profile(config) is not None:
            expected_physics["asset_profile"] = config["asset_profile"]
        control_profile = configured_control_profile(config)
        expected_physics["control_profile"] = control_profile
        if control_profile is not None:
            expected_physics["control_mapping"] = control_contract(control_profile)
        if any(self.metadata.physics.get(key) != value for key, value in expected_physics.items()):
            raise ValueError("训练任务配置与真实服务不一致")
        expected_commands = command_contract() if "commands" in config else None
        if self.metadata.physics.get("commands") != expected_commands:
            raise ValueError("训练指令配置与真实服务不同")
        if expected_commands is not None and self.metadata.physics.get("control_frame") != "ControlFrameV1":
            raise ValueError("多指令任务必须使用原DreamWaQ控制坐标")
        self.representation = StandingRepresentation(self.task).to(self.device)
        self.dynamics = Dynamics(self.representation, 6, 1, self.task.action_scale,
                                 self.task.action_offset, tuple(config["dynamics_hidden_dims"])).to(self.device)
        self.replay_buffer = ReplayBuffer(replay_schema(), config["buffer_size"], config["num_envs"], str(self.device))
        self.wm_env = StandingModelEnv(self.dynamics, self.representation, self.task,
                                      self.replay_buffer, batch_size=config["policy"]["batch_size"])
        self.policy = DreamWaQPolicyAdapter(self.task, auxiliary_batch_size=config["policy"]["batch_size"]).to(self.device)
        self.critic = build_mlp(self.representation.rep_state_dim + 14, (256, 128), 1).to(self.device)
        self.world_model_learner = WorldModelLearner(self.dynamics, self.representation,
                                                    WorldModelLearnerCfg(**config["wm"]), str(self.device))
        self.policy_learner = self._make_policy_learner()
        self.ratio = Ratio(config["num_envs"] / config["wm"]["num_batches"] / config["wm"]["batch_size"]
                           / config["wm"]["horizon"] * config["replay_ratio"])
        self.counters = {"control_steps": 0, "real_transitions": 0, "world_model_optimizations": 0,
                         "actor_optimizations": 0, "critic_optimizations": 0, "completed_episodes": 0}
        self.episode_return = torch.zeros(config["num_envs"], device=self.device)
        self.episode_length = torch.zeros(config["num_envs"], device=self.device, dtype=torch.int64)
        self.resume_note = None
        self.last_metrics = {}
        self.last_history = None

    def _make_policy_learner(self):
        return ActorCriticPolicyLearner(self.policy, self.critic, self.wm_env,
                                       ActorCriticPolicyLearnerCfg(**self.config["policy"]), str(self.device))

    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, device=self.device)

    def _snapshot(self, snapshot):
        return {key: self._tensor(value) for key, value in asdict(snapshot).items()}

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def run(self) -> None:
        if self.run_dir.exists():
            raise FileExistsError(self.run_dir)
        self.run_dir.mkdir(parents=True)
        write_json(self.run_dir / "resolved_config.json", self.config)
        write_json(self.run_dir / "task.json", asdict(self.metadata))
        write_json(self.run_dir / "runtime.json", {"learning": runtime_manifest(), "simulation": self.metadata.runtime})
        write_json(self.run_dir / "sources.json", self.sources)
        if self.resume_note:
            write_json(self.run_dir / "resume.json", self.resume_note)
        current = self._snapshot(self.client.reset(self.config["seed"]))
        history = initialize_history(actor_observation(current["state"], current["command"], current["previous_action"], self.task))
        start_time = time.perf_counter()
        with (self.run_dir / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            for sequence in range(self.config["max_steps"] - self.counters["control_steps"]):
                step_start = time.perf_counter()
                self.policy.eval()
                self.dynamics.eval()
                with torch.no_grad():
                    sim_ctx = (current["friction"] - self.wm_env.sim_context.mean) / self.wm_env.sim_context.scale
                    obs = TensorDict({"history": history, "critic": critic_observation(
                        current["state"], current["command"], sim_ctx, current["episode_step"], self.representation)},
                        batch_size=[self.config["num_envs"]])
                    raw = self.policy(obs)
                    action = raw + torch.randn_like(raw) * self.config["exploration_noise"]
                    wire_action = action.cpu().numpy()
                collect_end = time.perf_counter()
                packet = self.client.step(wire_action, sequence)
                response_time = time.perf_counter()
                before, terminal, current = self._snapshot(packet.before), self._snapshot(packet.terminal), self._snapshot(packet.current)
                applied = self._tensor(packet.action)
                terminated, truncated = self._tensor(packet.terminated), self._tensor(packet.truncated)
                done = terminated | truncated
                with torch.no_grad():
                    reward = standing_reward(terminal["state"], applied, before["previous_action"], self.task)
                    actor_obs = actor_observation(before["state"], before["command"], before["previous_action"], self.task)
                    terminal_obs = actor_observation(terminal["state"], terminal["command"], applied, self.task)
                    record = {"state": before["state"], "action": applied, "prev_action": before["previous_action"],
                              "sim_ctx": (before["friction"] - self.wm_env.sim_context.mean) / self.wm_env.sim_context.scale, "actor_obs": actor_obs,
                              "command": before["command"], "episode_step": before["episode_step"],
                              "terminated": terminated, "truncated": truncated,
                              "velocity_target": self.task.normalization.normalize_root_linear_velocity(body_linear_velocity(before["state"])),
                              "next_proprio": torch.cat((terminal_obs[:, :6], terminal_obs[:, 9:19]), dim=-1)}
                    self.replay_buffer.insert(TensorDict(record, batch_size=[self.config["num_envs"]]))
                    self.episode_return += reward
                    self.episode_length += 1
                    completed_return = self.episode_return[done]
                    self.counters["completed_episodes"] += done.sum().item()
                    self.episode_return[done] = 0
                    self.episode_length[done] = 0
                    next_frame = actor_observation(current["state"], current["command"], current["previous_action"], self.task)
                    history = append_history(history, next_frame, done)
                self.world_model_learner.update_normalization(before["state"], applied)
                self._sync()
                transfer_end = time.perf_counter()
                wm_seconds, policy_seconds, groups = 0.0, 0.0, 0
                for _ in range(self.ratio(self.counters["control_steps"])):
                    if self.replay_buffer.num_transitions < self.config["wm"]["horizon"]:
                        continue
                    batches = (self.replay_buffer.sample(self.config["wm"]["horizon"], self.config["wm"]["batch_size"])
                               for _ in range(self.config["wm"]["num_batches"]))
                    tick = time.perf_counter()
                    wm_metrics = self.world_model_learner.update(batches)
                    self._sync()
                    wm_seconds += time.perf_counter() - tick
                    self.counters["world_model_optimizations"] += self.config["wm"]["num_batches"]
                    tick = time.perf_counter()
                    self.policy.prepare_auxiliary(auxiliary_batch_from_replay(self.replay_buffer, self.config["policy"]["batch_size"]))
                    policy_metrics = self.policy_learner.update()
                    self._sync()
                    policy_seconds += time.perf_counter() - tick
                    self.counters["actor_optimizations"] += 1
                    self.counters["critic_optimizations"] += 20
                    groups += 1
                    self.last_metrics = {name: value.detach().item() for name, value in (wm_metrics | policy_metrics).items()}
                    if not all(np.isfinite(value) for value in self.last_metrics.values()):
                        raise FloatingPointError(f"非有限学习指标: {self.last_metrics}")
                self.counters["control_steps"] += 1
                self.counters["real_transitions"] += self.config["num_envs"]
                self.last_history = history.detach()
                metrics = self.counters | self.last_metrics | {
                    "updates_this_step": groups, "mean_step_reward": reward.mean().item(),
                    "mean_completed_return": completed_return.mean().item() if completed_return.numel() else None,
                    "physical_terminations": terminated.sum().item(), "time_truncations": truncated.sum().item(),
                    "mean_com_height": terminal["state"][:, 2].mean().item(),
                    "action_abs_max": applied.abs().max().item(),
                    "action_outside_unit_fraction": (applied.abs() > 1.).float().mean().item(),
                    "collect_action_seconds": collect_end - step_start,
                    "simulation_roundtrip_seconds": response_time - collect_end,
                    "transfer_and_record_seconds": transfer_end - response_time,
                    "world_model_seconds": wm_seconds, "policy_seconds": policy_seconds,
                    "elapsed_seconds": time.perf_counter() - start_time,
                    "learning_peak_cuda_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0}
                log.write(json.dumps(metrics, allow_nan=False) + "\n")
                if self.counters["control_steps"] % 10 == 0:
                    print(json.dumps(metrics, allow_nan=False), flush=True)
                if self.counters["control_steps"] % self.config["checkpoint_interval"] == 0:
                    save_checkpoint(self.run_dir / "checkpoints" / f"iteration_{self.counters['control_steps']}.pt", self)
        save_checkpoint(self.run_dir / "checkpoints" / "final.pt", self)
        write_json(self.run_dir / "completion.json", self.counters | {"elapsed_seconds": time.perf_counter() - start_time})
