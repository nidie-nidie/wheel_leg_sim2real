from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from .artifacts import runtime_manifest, save_checkpoint, write_json
from .model_env import critic_observation
from .real_ppo import GaussianExploration, RealActor, RealCritic, RealPPO
from .contracts import REWARD_TERM_NAMES
from .baseline701 import profile_enabled, sample_actor_noise
from .dreamwaq_reward import reward_contract
from .pace_response import configured_actuator_profile, pace_contract
from .runner import TrainingRunner, validate_config
from .task import actor_observation, append_history, body_linear_velocity, initialize_history, quat_apply_inverse


PPO_CONFIG = {"rollout_steps": 24, "num_learning_epochs": 5, "num_mini_batches": 4,
              "learning_rate": .001, "clip_param": .2, "gamma": .99, "lam": .95,
              "entropy_coef": .01, "value_loss_coef": 1., "max_grad_norm": 1.,
              "desired_kl": .01, "init_noise_std": .1}


def read_real_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    expected = PPO_CONFIG | ({"num_mini_batches": 8, "init_noise_std": 1.} if profile_enabled(config) else {})
    if config.get("policy_update") != "real_ppo" or config.get("real_ppo") != expected:
        raise ValueError("真实PPO配置不符合接口")
    if type(config.get("train_world_model")) is not bool:
        raise ValueError("真实PPO配置必须明确指定train_world_model布尔开关")
    if profile_enabled(config) and config["train_world_model"]:
        raise ValueError("701配置必须关闭世界模型")
    configured_actuator_profile(config)
    validate_config({key: value for key, value in config.items()
                     if key not in ("policy_update", "real_ppo", "train_world_model")})
    return config


def timeout_rewards(reward, terminated, truncated, terminal_value, gamma):
    return reward + gamma * terminal_value.flatten() * (truncated & ~terminated)


class RealTrainingRunner(TrainingRunner):
    def _make_policy_learner(self):
        self.exploration = GaussianExploration(self.config["real_ppo"]["init_noise_std"], self.device)
        self.real_actor = RealActor(self.policy, self.exploration)
        self.real_critic = RealCritic(self.critic)
        observation = self._empty_observation()
        steps = min(self.config["real_ppo"]["rollout_steps"], self.config["max_steps"])
        storage = RolloutStorage("rl", self.config["num_envs"], steps, observation, [6], str(self.device))
        parameters = {key: value for key, value in self.config["real_ppo"].items()
                      if key not in ("rollout_steps", "init_noise_std")}
        return RealPPO(self.real_actor, self.real_critic, storage, schedule="adaptive", device=str(self.device),
                       **parameters)

    def __init__(self, config, simulation_client, run_dir):
        actuator_profile = configured_actuator_profile(config)
        physics = simulation_client.metadata.physics
        if (physics.get("actuator_profile") != actuator_profile
                or physics.get("pace_response") != (pace_contract(actuator_profile) if actuator_profile is not None else None)):
            raise ValueError("真实服务的PACE执行器与训练配置或固定模型不同")
        if simulation_client.metadata.physics.get("real_reward") != reward_contract(config.get("control_profile")):
            raise ValueError("真实服务的奖励与400轮来源不同")
        super().__init__(config, simulation_client, run_dir)
        randomization = self.metadata.physics.get("randomization")
        self.environment_reference = None
        if profile_enabled(config):
            if randomization is None or randomization["version"] != config["baseline701_profile"]:
                raise ValueError("真实服务缺少701逐环境随机化")
            self.environment_reference = torch.tensor(randomization["environment_leg_reference"], device=self.device)
            if self.environment_reference.shape != (self.config["num_envs"], 4):
                raise ValueError("逐环境参考形状错误")
        self.counters["ppo_updates"] = 0

    def _frame(self, snapshot, noisy=False):
        noise = sample_actor_noise(self.config["num_envs"], self.device) if noisy and self.environment_reference is not None else None
        return actor_observation(snapshot["state"], snapshot["command"], snapshot["previous_action"], self.task,
                                 reference=self.environment_reference, noise=noise)

    def _empty_observation(self):
        count = self.config["num_envs"]
        fields = {"history": (5, 25), "critic": (78,), "velocity_target": (3,),
                  "aux_action": (6,), "next_proprio": (16,)}
        observation = {key: torch.zeros((count, *shape), device=self.device) for key, shape in fields.items()}
        observation["reconstruction_mask"] = torch.zeros((count, 1), device=self.device, dtype=torch.bool)
        return TensorDict(observation, batch_size=[count], device=self.device)

    def _observation(self, snapshot, history):
        observation = self._empty_observation()
        context = (snapshot["friction"] - self.wm_env.sim_context.mean) / self.wm_env.sim_context.scale
        observation["history"] = history.detach().clone()
        observation["critic"] = critic_observation(snapshot["state"], snapshot["command"], context,
                                                   snapshot["episode_step"], self.representation).detach()
        observation["velocity_target"] = self.task.normalization.normalize_root_linear_velocity(
            body_linear_velocity(snapshot["state"], self.task)).detach()
        return observation

    def _prepare_storage(self, observation):
        remaining = self.config["max_steps"] - self.counters["control_steps"]
        steps = min(self.config["real_ppo"]["rollout_steps"], remaining)
        if steps <= 0:
            raise ValueError("恢复步数已经达到训练总步数")
        self.policy_learner.storage = RolloutStorage("rl", self.config["num_envs"], steps,
                                                    observation, [6], str(self.device))

    def run(self):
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
        history = initialize_history(self._frame(current, noisy=True))
        observation = self._observation(current, history)
        self._prepare_storage(observation)
        interval = self.config["checkpoint_interval"]
        next_checkpoint = (self.counters["control_steps"] // interval + 1) * interval
        start_time = time.perf_counter()
        with (self.run_dir / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            for sequence in range(self.config["max_steps"] - self.counters["control_steps"]):
                tick = time.perf_counter()
                self.policy.eval()
                self.critic.eval()
                self.dynamics.eval()
                with torch.no_grad():
                    raw = self.policy_learner.act(observation)
                collected = time.perf_counter()
                packet = self.client.step(raw.cpu().numpy(), sequence)
                received = time.perf_counter()
                before, terminal, current = (self._snapshot(value) for value in
                                              (packet.before, packet.terminal, packet.current))
                applied = self._tensor(packet.action)
                terminated, truncated = self._tensor(packet.terminated), self._tensor(packet.truncated)
                done = terminated | truncated
                with torch.no_grad():
                    reward = self._tensor(packet.reward)
                    terminal_frame = self._frame(terminal)
                    record = {"state": before["state"], "action": applied, "prev_action": before["previous_action"],
                              "sim_ctx": (before["friction"] - self.wm_env.sim_context.mean) / self.wm_env.sim_context.scale,
                              "actor_obs": actor_observation(before["state"], before["command"], before["previous_action"], self.task),
                              "command": before["command"], "episode_step": before["episode_step"],
                              "terminated": terminated, "truncated": truncated,
                              "velocity_target": observation["velocity_target"],
                              "next_proprio": torch.cat((terminal_frame[:, :6], terminal_frame[:, 9:19]), dim=-1)}
                    if self.config["train_world_model"]:
                        self.replay_buffer.insert(TensorDict(record, batch_size=[self.config["num_envs"]]))
                    transition_obs = self.policy_learner.transition.observations
                    transition_obs["aux_action"] = applied.detach()
                    transition_obs["next_proprio"] = record["next_proprio"].detach()
                    transition_obs["reconstruction_mask"] = (~done).unsqueeze(-1)
                    corrected_reward = reward
                    if (truncated & ~terminated).any():
                        terminal_history = append_history(history, self._frame(terminal, noisy=True))
                        terminal_observation = self._observation(terminal, terminal_history)
                        terminal_value = self.real_critic(terminal_observation)
                        corrected_reward = timeout_rewards(reward, terminated, truncated, terminal_value,
                                                           self.config["real_ppo"]["gamma"])
                    self.episode_return += reward
                    self.episode_length += 1
                    completed_return = self.episode_return[done]
                    self.counters["completed_episodes"] += done.sum().item()
                    self.episode_return[done] = 0
                    self.episode_length[done] = 0
                    following = self._frame(current, noisy=True)
                    history = append_history(history, following, done)
                    observation = self._observation(current, history)
                    self.policy_learner.process_env_step(observation, corrected_reward, done, {})
                if self.config["train_world_model"]:
                    self.world_model_learner.update_normalization(before["state"], applied)
                self._sync()
                transferred = time.perf_counter()
                wm_seconds, groups = 0., 0
                model_groups = self.ratio(self.counters["control_steps"]) if self.config["train_world_model"] else 0
                for _ in range(model_groups):
                    if self.replay_buffer.num_transitions < self.config["wm"]["horizon"]:
                        continue
                    batches = (self.replay_buffer.sample(self.config["wm"]["horizon"], self.config["wm"]["batch_size"])
                               for _ in range(self.config["wm"]["num_batches"]))
                    wm_start = time.perf_counter()
                    metrics = self.world_model_learner.update(batches)
                    self._sync()
                    wm_seconds += time.perf_counter() - wm_start
                    groups += 1
                    self.counters["world_model_optimizations"] += self.config["wm"]["num_batches"]
                    self.last_metrics.update({name: value.detach().item() for name, value in metrics.items()})
                self.counters["control_steps"] += 1
                self.counters["real_transitions"] += self.config["num_envs"]
                policy_seconds, ppo_updated = 0., 0
                storage = self.policy_learner.storage
                if storage.step == storage.num_transitions_per_env:
                    policy_start = time.perf_counter()
                    with torch.no_grad():
                        self.policy_learner.compute_returns(observation)
                    metrics = self.policy_learner.update()
                    self._sync()
                    policy_seconds = time.perf_counter() - policy_start
                    optimizations = self.config["real_ppo"]["num_learning_epochs"] * self.config["real_ppo"]["num_mini_batches"]
                    self.counters["actor_optimizations"] += optimizations
                    self.counters["critic_optimizations"] += optimizations
                    self.counters["ppo_updates"] += 1
                    self.last_metrics.update({"PPO/" + key: float(value) for key, value in metrics.items()})
                    ppo_updated = 1
                    if self.counters["control_steps"] >= next_checkpoint:
                        save_checkpoint(self.run_dir / "checkpoints" / f"iteration_{self.counters['control_steps']}.pt", self)
                        next_checkpoint = (self.counters["control_steps"] // interval + 1) * interval
                    if self.counters["control_steps"] < self.config["max_steps"]:
                        self._prepare_storage(observation)
                if not all(np.isfinite(value) for value in self.last_metrics.values()):
                    raise FloatingPointError(f"非有限学习指标: {self.last_metrics}")
                self.last_history = history.detach()
                metrics = self.counters | self.last_metrics | {
                    "updates_this_step": groups, "ppo_updated_this_step": ppo_updated,
                    "mean_step_reward": reward.mean().item(),
                    "mean_completed_return": completed_return.mean().item() if completed_return.numel() else None,
                    "physical_terminations": terminated.sum().item(), "time_truncations": truncated.sum().item(),
                    "mean_com_height": terminal["state"][:, 2].mean().item(),
                    "action_abs_max": applied.abs().max().item(),
                    "action_outside_unit_fraction": (applied.abs() > 1.).float().mean().item(),
                    "world_model_training_enabled": self.config["train_world_model"],
                    "collect_action_seconds": collected - tick, "simulation_roundtrip_seconds": received - collected,
                    "transfer_and_record_seconds": transferred - received, "world_model_seconds": wm_seconds,
                    "policy_seconds": policy_seconds, "elapsed_seconds": time.perf_counter() - start_time,
                    "learning_peak_cuda_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0}
                metrics.update({"Reward/" + name: float(packet.reward_terms[:, index].mean())
                                for index, name in enumerate(REWARD_TERM_NAMES)})
                command = terminal["command"]
                for index, name in enumerate(("vx", "yaw", "height")):
                    metrics["Command/" + name + "_min"] = command[:, index].min().item()
                    metrics["Command/" + name + "_max"] = command[:, index].max().item()
                metrics.update({"Command/forward_fraction": (command[:, 0] > 0).float().mean().item(),
                                "Command/backward_fraction": (command[:, 0] < 0).float().mean().item(),
                                "Command/turn_fraction": (command[:, 1] != 0).float().mean().item(),
                                "Tracking/vx_rmse": (body_linear_velocity(terminal["state"], self.task)[:, 0] - command[:, 0]).square().mean().sqrt().item(),
                                "Tracking/yaw_rmse": (quat_apply_inverse(terminal["state"][:, 3:7], terminal["state"][:, 36:39])[:, 2] - command[:, 1]).square().mean().sqrt().item(),
                                "Tracking/height_rmse": (terminal["state"][:, 2] - command[:, 2]).square().mean().sqrt().item()})
                log.write(json.dumps(metrics, allow_nan=False) + "\n")
                if self.counters["control_steps"] % 10 == 0 or ppo_updated:
                    print(json.dumps(metrics, allow_nan=False), flush=True)
        save_checkpoint(self.run_dir / "checkpoints" / "final.pt", self)
        write_json(self.run_dir / "completion.json", self.counters | {"elapsed_seconds": time.perf_counter() - start_time})
