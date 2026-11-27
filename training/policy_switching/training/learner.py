import argparse
import copy
import importlib.metadata
import json
import random
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import zmq
from tensordict import TensorDict
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from policy_switching.contracts import ROOT, WALKING_RUN, digest, write_json
from policy_switching.policies import FILES
from .config import load_config
from .sources import require_training_source, training_source_identity, use_training_sources

from rsl_rl.storage import RolloutStorage


def policy_dependencies(config=None):
    use_training_sources(config)
    import supermimic_isaac.policy as policy_module
    import supermimic_isaac.real_ppo as ppo_module
    import wheelleg_dreamwaq.algorithms.dreamwaq.cenet as cenet_module
    from supermimic.models import build_mlp

    for source_module in (policy_module, ppo_module, cenet_module):
        require_training_source(source_module)
    return SimpleNamespace(policy=policy_module, ppo=ppo_module, cenet=cenet_module, build_mlp=build_mlp)


SCHEMA = "common_walking_checkpoint_v1"
PROTOCOL = "common_walking_v1"
RESUME_SEMANTICS = "reset_physics_at_update_boundary"
SEED_TRAJECTORY = ROOT / "policy_switching/artifacts/isaac_all_8/transitions.npz"


@dataclass(frozen=True)
class PolicyDeviceContext:
    device: torch.device


class DeploymentActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.cenet = policy.cenet
        self.actor = policy.actor

    def forward(self, history):
        encoded = self.cenet.encoder(history)
        return self.actor(torch.cat((history[:, -25:], encoded[:, :3], encoded[:, 3:19]), dim=-1))


def require_finite(value, name):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"{name}包含非有限张量")
    elif isinstance(value, dict):
        for key, item in value.items():
            require_finite(item, f"{name}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            require_finite(item, f"{name}.{index}")
    elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
        raise FloatingPointError(f"{name}包含非有限数值")


def physical_metric_aggregation(name):
    if name.startswith("cumulative_") or name.endswith("_total") or name in {"control_steps", "physics_steps"}:
        return "last"
    if name.endswith("_terminations") or name in {"physics_failures", "environment_control_steps", "time_truncations"}:
        return "sum"
    if name.startswith("maximum_") or name == "action_abs_max":
        return "max"
    if name.startswith("minimum_"):
        return "min"
    return "mean"


def initialize_policy(device, fresh=False, config=None):
    dependencies = policy_dependencies(config)
    policy_module, ppo_module, cenet_module = dependencies.policy, dependencies.ppo, dependencies.cenet
    DreamWaQPolicyAdapter = policy_module.DreamWaQPolicyAdapter
    identity = training_source_identity(config)
    if fresh:
        # 新传动路径必须从随机初始化开始，避免把旧直驱策略带入映射训练。
        policy = DreamWaQPolicyAdapter(PolicyDeviceContext(device), auxiliary_batch_size=1).to(device)
        export_history = torch.zeros((64, 125), device=device, dtype=torch.float32)
        report = {"source_identity": identity, "loaded_parameter_names": [],
            "loaded_parameter_tensors": 0, "old_task_buffers_loaded": False,
            "initialization_kind": "fresh_mapped_control", "real_history_file": None,
            "real_history_count": 0,
            "frozen_modules": {module.__name__: {"path": str(Path(module.__file__).resolve()),
                "sha256": digest(module.__file__)} for module in (policy_module, ppo_module, cenet_module)}}
        return policy, export_history, report
    source_path = FILES["walking_checkpoint"][0]
    payload = torch.load(source_path, map_location="cpu", weights_only=False)
    if (payload["config"]["policy_update"] != "real_ppo" or payload["config"]["train_world_model"]
            or payload["counters"]["ppo_updates"] != 1000):
        raise ValueError("Actor初始化来源必须为指定的真实PPO行走final")
    source = payload["modules"]["policy"]
    parameters = {key: value for key, value in source.items() if key.startswith(("actor.", "cenet."))}
    # Adapter仅需要设备上下文，当前物理观测与奖励由真实服务创建。
    policy = DreamWaQPolicyAdapter(PolicyDeviceContext(device), auxiliary_batch_size=1).to(device)
    if len(parameters) != 20 or set(parameters) != set(policy.state_dict()):
        raise ValueError("Actor/CENet必须严格加载20个参数张量，不能携带旧task物理buffer")
    require_finite(parameters, "初始Actor/CENet")
    policy.load_state_dict(parameters, strict=True)
    with np.load(SEED_TRAJECTORY, allow_pickle=False) as archive:
        histories = archive["walking_input"].reshape(-1, 125).copy()
    if histories.shape != (3048, 125) or histories.dtype != np.float32 or not np.isfinite(histories).all():
        raise ValueError("原Actor核验必须使用3048条真实125维历史")
    history = torch.as_tensor(histories, device=device)
    reference_actor = torch.jit.load(str(FILES["walking"][0]), map_location=device).eval()
    policy.eval()
    with torch.no_grad():
        actual = policy(TensorDict({"history": history.reshape(-1, 5, 25)}, batch_size=[len(history)], device=device))
        expected = reference_actor(history)
        maximum_error = float((actual - expected).abs().max())
    if not np.isfinite(maximum_error) or maximum_error >= 1e-6:
        raise ValueError(f"原Actor/CENet与指定actor.ts真实历史核验误差过大：{maximum_error}")
    report = {"source_identity": identity, "loaded_parameter_names": sorted(parameters),
        "loaded_parameter_tensors": len(parameters), "old_task_buffers_loaded": False,
        "adapter_context": "device_only", "real_history_file": str(SEED_TRAJECTORY),
        "real_history_sha256": digest(SEED_TRAJECTORY), "real_history_count": len(history),
        "reference_actor_max_absolute_error": maximum_error,
        "frozen_modules": {module.__name__: {"path": str(Path(module.__file__).resolve()),
            "sha256": digest(module.__file__)} for module in (policy_module, ppo_module, cenet_module)}}
    return policy, history[:64].detach().clone(), report


class PhysicsClient:
    def __init__(self, config):
        self.config = config
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDTIMEO, config["timeout_ms"])
        self.socket.setsockopt(zmq.RCVTIMEO, config["timeout_ms"])
        self.socket.connect(config["endpoint"])
        self.sequence = 0

    def request(self, operation, payload=None):
        from .service import receive_message, send_message

        request = {"protocol": PROTOCOL, "seq": self.sequence, "op": operation,
            "ok": True, "payload": {} if payload is None else payload}
        send_message(self.socket, request)
        response = receive_message(self.socket)
        if (not isinstance(response, dict) or set(response) != {"protocol", "seq", "op", "ok", "payload"}
                or response.get("protocol") != PROTOCOL or type(response.get("seq")) is not int
                or response.get("seq") != self.sequence or response.get("op") != operation
                or type(response.get("ok")) is not bool or not isinstance(response.get("payload"), dict)):
            raise ValueError("物理服务响应协议、序号或操作不符")
        self.sequence += 1
        if not response["ok"]:
            raise RuntimeError(f"物理服务拒绝{operation}：{response['payload']}")
        return response["payload"]

    def close(self):
        self.socket.close(linger=0)
        self.context.term()


class CommonWalkingLearner:
    def __init__(self, config, run_dir, resume=None):
        self.config = config
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if any((self.run_dir / name).exists() for name in ("metrics.jsonl", "learner_completion.json", "checkpoints")):
            raise FileExistsError("学习器输出目录已经包含训练产物")
        self.device = torch.device(config["device"])
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("指定学习设备CUDA不可用")
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.set_float32_matmul_precision("highest")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
        fresh = self.config.get("motor_transmission", "none") != "none"
        dependencies = policy_dependencies(config)
        self.policy, self.export_history, self.initialization = initialize_policy(self.device, fresh=fresh, config=config)
        self.critic = dependencies.build_mlp(79, tuple(config["critic_hidden_dims"]), 1).to(self.device)
        self.exploration = dependencies.ppo.GaussianExploration(config["init_noise_std"], self.device)
        self.actor = dependencies.ppo.RealActor(self.policy, self.exploration)
        self.real_critic = dependencies.ppo.RealCritic(self.critic)
        empty = self.observation(torch.zeros((config["num_envs"], 5, 25), device=self.device), {
            "frame": np.zeros((config["num_envs"], 25), dtype=np.float32),
            "critic": np.zeros((config["num_envs"], 79), dtype=np.float32),
            "velocity_target": np.zeros((config["num_envs"], 3), dtype=np.float32)})
        storage = RolloutStorage("rl", config["num_envs"], config["rollout_steps"], empty, [6], str(self.device))
        self.algorithm = dependencies.ppo.RealPPO(self.actor, self.real_critic, storage,
            schedule="adaptive", device=str(self.device), **config["ppo"])
        if self.algorithm.optimizer.state:
            raise RuntimeError("新PPO优化器必须没有旧优化状态")
        self.client = PhysicsClient(config)
        self.metadata = self.client.request("metadata")
        expected_metadata = {"protocol": PROTOCOL, "num_envs": config["num_envs"], "dt": .02,
            "physics_dt": .005, "decimation": 4, "frame_dim": 25, "critic_dim": 79,
            "velocity_target_dim": 3, "action_dim": 6, "train_world_model": False,
            "motor_transmission": config["motor_transmission"],
            "physics_seed": config["seed"], "pose_seed": config["seed"] + 1,
            "command_seed": config["seed"] + 2, "resume_semantics": RESUME_SEMANTICS}
        if any(self.metadata.get(key) != value for key, value in expected_metadata.items()):
            raise ValueError("物理服务的数量、时序、观测维度、种子或纯真实PPO身份不符")
        if self.metadata["source"]["policies"] != self.initialization["source_identity"]:
            raise ValueError("两个进程核验的固定来源策略不同")
        self.physics_identity = self._physics_identity(self.metadata)
        self.sources = {"actor_initialization": copy.deepcopy(self.initialization),
            "physical_service_sources": copy.deepcopy(self.metadata["source"]),
            "motor_transmission": self.metadata["motor_transmission"],
            "transmission_geometry": copy.deepcopy(self.metadata["transmission_geometry"]),
            "learner_entry_sha256": digest(Path(__file__)), "config_module_sha256": digest(Path(__file__).with_name("config.py")),
            "world_model": False, "replay_buffer": False, "optimizer": "single_joint_adam"}
        self.counters = {"completed_updates": 0, "control_steps": 0, "real_transitions": 0, "completed_episodes": 0}
        self.resume_note = None
        if resume is not None:
            self.load(resume)
        self.initialization.update({"critic_input_dimension": 79, "critic_hidden_dims": config["critic_hidden_dims"],
            "critic_initialized_from_scratch": resume is None, "exploration_initial_std": config["init_noise_std"],
            "joint_adam_initialized_from_scratch": resume is None, "world_model": False, "replay_buffer": False})
        write_json(self.run_dir / "learner_initialization.json", self.initialization)
        write_json(self.run_dir / "learner_sources.json", self.sources)
        write_json(self.run_dir / "simulation_metadata.json", self.metadata)
        write_json(self.run_dir / "learner_runtime.json", {"python": sys.version, "torch": torch.__version__,
            "cuda": torch.version.cuda, "rsl_rl": importlib.metadata.version("rsl-rl-lib"),
            "tensordict": importlib.metadata.version("tensordict"), "device": str(self.device)})
        if self.resume_note is not None:
            write_json(self.run_dir / "learner_resume.json", self.resume_note)

    @staticmethod
    def _physics_identity(metadata):
        identity = metadata.get("parameters_sha256")
        if not isinstance(identity, str) or len(identity) != 64:
            raise ValueError("物理服务必须提供创建时参数SHA256身份")
        return identity

    def tensor(self, value, shape, name, boolean=False):
        array = np.asarray(value)
        if array.shape != shape or array.dtype != (np.bool_ if boolean else np.float32):
            raise ValueError(f"物理字段{name}必须为{'bool' if boolean else 'float32'}{shape}")
        if not np.isfinite(array).all():
            raise FloatingPointError(f"真实物理字段{name}包含非有限值")
        return torch.as_tensor(array, device=self.device).detach()

    def validate_observation(self, physical):
        if not isinstance(physical, dict) or set(physical) != {"frame", "critic", "velocity_target"}:
            raise ValueError("真实观测必须完整提供frame/critic/velocity_target")
        count = self.config["num_envs"]
        return {key: self.tensor(physical[key], (count, width), key)
            for key, width in (("frame", 25), ("critic", 79), ("velocity_target", 3))}

    def observation(self, history, physical):
        fields = self.validate_observation(physical)
        count = self.config["num_envs"]
        if history.shape != (count, 5, 25) or history.requires_grad:
            raise ValueError("PPO必须使用真实五帧25维历史")
        result = {"history": history.detach().clone(), "critic": fields["critic"].clone(),
            "velocity_target": fields["velocity_target"].clone(),
            "aux_action": torch.zeros((count, 6), device=self.device),
            "next_proprio": torch.zeros((count, 16), device=self.device),
            "reconstruction_mask": torch.zeros((count, 1), dtype=torch.bool, device=self.device)}
        return TensorDict(result, batch_size=[count], device=self.device)

    def export(self, label):
        destination = self.run_dir / f"export_{label}"
        destination.mkdir(parents=True, exist_ok=False)
        model = DeploymentActor(self.policy).eval()
        path = destination / "actor.ts"
        with torch.no_grad():
            expected = model(self.export_history)
            traced = torch.jit.trace(model, self.export_history, check_trace=True)
            traced.save(str(path))
            actual = torch.jit.load(str(path), map_location=self.device)(self.export_history)
            maximum_error = float((actual - expected).abs().max())
        if not np.isfinite(maximum_error) or maximum_error >= 1e-6:
            raise ValueError(f"导出Actor回读误差过大：{maximum_error}")
        report = {"actor_sha256": digest(path), "actor_bytes": path.stat().st_size,
            "max_absolute_error": maximum_error, "input_shape": ["N", 125], "output_shape": ["N", 6],
            "observation_reference": [.33367157, -.37150037, .33367112, .37148619],
            "action_processing": "unclipped_raw_action", "physics_identity_sha256": self.physics_identity,
            "completed_updates": self.counters["completed_updates"], "world_model": False}
        write_json(destination / "deployment.json", report)
        return report

    def save(self, label):
        if self.algorithm.storage.step != 0:
            raise RuntimeError("仅允许在完整PPO更新后保存检查点")
        modules = {"policy": self.policy.state_dict(), "critic": self.critic.state_dict(),
            "exploration": self.exploration.state_dict()}
        require_finite(modules, "检查点模型")
        optimizer = self.algorithm.optimizer.state_dict()
        require_finite(optimizer, "检查点Adam")
        payload = {"schema_version": SCHEMA, "protocol": PROTOCOL, "config": self.config,
            "sources": self.sources, "physics_identity_sha256": self.physics_identity,
            "metadata": self.metadata, "modules": modules, "optimizer": optimizer,
            "learning_rate": self.algorithm.learning_rate, "counters": dict(self.counters),
            "resume_semantics": RESUME_SEMANTICS, "pending_rollout_steps": 0,
            "world_model": False, "replay_saved": False,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}}
        path = self.run_dir / "checkpoints" / f"{label}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        partial = path.with_suffix(".pt.partial")
        torch.save(payload, partial)
        partial.replace(path)
        write_json(path.with_suffix(".sha256.json"), {"file": path.name, "bytes": path.stat().st_size, "sha256": digest(path)})
        return path

    def load(self, path):
        path = Path(path).resolve()
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if (payload["schema_version"] != SCHEMA or payload["protocol"] != PROTOCOL
                or payload["resume_semantics"] != RESUME_SEMANTICS or payload["pending_rollout_steps"] != 0
                or payload["world_model"] or payload["replay_saved"]):
            raise ValueError("恢复检查点必须属于共同物理纯真实PPO更新边界")
        excluded = {"updates", "checkpoint_interval_updates", "endpoint", "timeout_ms"}
        expected_config = {key: value for key, value in self.config.items() if key not in excluded}
        previous_config = {key: value for key, value in payload["config"].items() if key not in excluded}
        if (expected_config != previous_config or payload["sources"] != self.sources
                or payload["physics_identity_sha256"] != self.physics_identity):
            raise ValueError("恢复配置、代码来源或重新创建的实际物理参数不同")
        require_finite(payload["modules"], "恢复模型")
        require_finite(payload["optimizer"], "恢复Adam")
        for name, module in (("policy", self.policy), ("critic", self.critic), ("exploration", self.exploration)):
            module.load_state_dict(payload["modules"][name], strict=True)
        self.algorithm.optimizer.load_state_dict(payload["optimizer"])
        self.algorithm.learning_rate = float(payload["learning_rate"])
        if any(group["lr"] != self.algorithm.learning_rate for group in self.algorithm.optimizer.param_groups):
            raise ValueError("恢复Adam学习率与PPO自适应学习率不符")
        self.counters = dict(payload["counters"])
        if (self.counters["control_steps"] != self.counters["completed_updates"] * self.config["rollout_steps"]
                or self.counters["real_transitions"] != self.counters["control_steps"] * self.config["num_envs"]):
            raise ValueError("恢复PPO计数不在完整rollout边界")
        random.setstate(payload["rng"]["python"])
        np.random.set_state(payload["rng"]["numpy"])
        torch.set_rng_state(payload["rng"]["torch"].cpu())
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in payload["rng"]["cuda"]])
        self.resume_note = {"path": str(path), "sha256": digest(path), "resume_semantics": RESUME_SEMANTICS,
            "previous_completed_updates": self.counters["completed_updates"], "new_requested_updates": self.config["updates"],
            "physical_episodes_commands_pace_histories_reset": True, "bitwise_trajectory_continuation": False}

    def run(self):
        count = self.config["num_envs"]
        reset = self.client.request("reset")
        physical = reset["observation"]
        frame = self.validate_observation(physical)["frame"]
        history = frame.unsqueeze(1).repeat(1, 5, 1)
        observation = self.observation(history, physical)
        self.export("initial")
        episode_returns = torch.zeros(count, device=self.device)
        episode_lengths = torch.zeros(count, dtype=torch.long, device=self.device)
        initial_updates = self.counters["completed_updates"]
        target_updates = initial_updates + self.config["updates"]
        start_time = time.perf_counter()
        with SummaryWriter(str(self.run_dir / "tensorboard")) as writer, (self.run_dir / "metrics.jsonl").open(
                "w", encoding="utf-8", buffering=1) as log:
            while self.counters["completed_updates"] < target_updates:
                rollout_start = time.perf_counter()
                reward_sums, physical_sums = {}, {}
                completed_returns, completed_lengths = [], []
                reward_total = 0.
                terminations = truncations = 0
                outside_actions = action_max = 0.
                last_step_metrics = {}
                for _ in range(self.config["rollout_steps"]):
                    self.policy.eval()
                    self.critic.eval()
                    with torch.no_grad():
                        raw_action = self.algorithm.act(observation)
                    packet = self.client.request("step", {"action": raw_action.detach().cpu().numpy()})
                    executed = self.tensor(packet["action"], (count, 6), "action")
                    if not torch.equal(raw_action, executed):
                        raise ValueError("真实环境执行动作与原始Normal样本不同，禁止动作裁剪")
                    reward = self.tensor(packet["reward"], (count,), "reward")
                    terminated = self.tensor(packet["terminated"], (count,), "terminated", boolean=True)
                    truncated = self.tensor(packet["truncated"], (count,), "truncated", boolean=True)
                    done = terminated | truncated
                    terminal = self.validate_observation(packet["terminal"])
                    following = self.validate_observation(packet["observation"])
                    with torch.no_grad():
                        transition = self.algorithm.transition.observations
                        transition["aux_action"] = executed.clone()
                        transition["next_proprio"] = torch.cat((terminal["frame"][:, :6], terminal["frame"][:, 9:19]), dim=-1)
                        transition["reconstruction_mask"] = (~done).unsqueeze(-1)
                        corrected_reward = reward.clone()
                        timeout = truncated & ~terminated
                        if timeout.any():
                            terminal_history = torch.cat((history[:, 1:], terminal["frame"].unsqueeze(1)), dim=1)
                            terminal_observation = self.observation(terminal_history, packet["terminal"])
                            terminal_value = self.real_critic(terminal_observation).flatten()
                            corrected_reward += self.config["ppo"]["gamma"] * terminal_value * timeout
                        episode_returns += reward
                        episode_lengths += 1
                        if done.any():
                            completed_returns.extend(episode_returns[done].cpu().tolist())
                            completed_lengths.extend(episode_lengths[done].cpu().tolist())
                            self.counters["completed_episodes"] += int(done.sum())
                            episode_returns[done] = 0
                            episode_lengths[done] = 0
                        history = torch.cat((history[:, 1:], following["frame"].unsqueeze(1)), dim=1)
                        history = torch.where(done[:, None, None], following["frame"].unsqueeze(1).expand(-1, 5, -1), history)
                        observation = self.observation(history, packet["observation"])
                        self.algorithm.process_env_step(observation, corrected_reward, done, {})
                    self.counters["control_steps"] += 1
                    self.counters["real_transitions"] += count
                    reward_total += float(reward.mean())
                    terminations += int(terminated.sum())
                    truncations += int((truncated & ~terminated).sum())
                    outside_actions += float((executed.abs() > 1.).float().mean())
                    action_max = max(action_max, float(executed.abs().max()))
                    for name, values in packet["reward_terms"].items():
                        value = self.tensor(values, (count,), f"reward_terms.{name}")
                        reward_sums[name] = reward_sums.get(name, 0.) + float(value.mean())
                    if not isinstance(packet["metrics"], dict):
                        raise TypeError("物理统计必须为标量字典")
                    for name, value in packet["metrics"].items():
                        if type(value) not in (int, float, bool) or not np.isfinite(value):
                            raise ValueError(f"物理统计{name}必须为有限标量")
                        aggregation = physical_metric_aggregation(name)
                        if aggregation in {"sum", "mean"}:
                            physical_sums[name] = physical_sums.get(name, 0.) + float(value)
                        elif aggregation == "max":
                            physical_sums[name] = max(physical_sums.get(name, value), value)
                        elif aggregation == "min":
                            physical_sums[name] = min(physical_sums.get(name, value), value)
                        else:
                            physical_sums[name] = value
                    last_step_metrics = packet["metrics"]
                if self.algorithm.storage.step != self.config["rollout_steps"]:
                    raise RuntimeError("真实PPO必须恰好采集24个控制步")
                collection_seconds = time.perf_counter() - rollout_start
                update_start = time.perf_counter()
                with torch.no_grad():
                    self.algorithm.compute_returns(observation)
                updates = self.algorithm.update()
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                update_seconds = time.perf_counter() - update_start
                if updates["optimization_steps"] != 40 or updates["rollout_steps"] != 24:
                    raise RuntimeError("实际PPO优化未执行5个epoch和8个mini-batch")
                self.counters["completed_updates"] += 1
                divisor = self.config["rollout_steps"]
                row = dict(self.counters) | {"new_updates": self.counters["completed_updates"] - initial_updates,
                    "target_completed_updates": target_updates, "mean_step_reward": reward_total / divisor,
                    "mean_completed_return": float(np.mean(completed_returns)) if completed_returns else None,
                    "mean_completed_episode_length": float(np.mean(completed_lengths)) if completed_lengths else None,
                    "physical_terminations": terminations, "time_truncations": truncations,
                    "action_outside_unit_fraction": outside_actions / divisor, "action_abs_max": action_max,
                    "world_model_training_enabled": False, "replay_buffer_enabled": False,
                    "collection_seconds": collection_seconds, "optimization_seconds": update_seconds,
                    "elapsed_seconds": time.perf_counter() - start_time,
                    "learning_peak_cuda_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0,
                    **{"PPO/" + key: float(value) for key, value in updates.items()},
                    **{"Reward/" + key: value / divisor for key, value in reward_sums.items()},
                    **{"Physical/" + key: value / divisor if physical_metric_aggregation(key) == "mean" else value
                       for key, value in physical_sums.items()}}
                require_finite(row, "PPO指标")
                for name, value in row.items():
                    if type(value) in (int, float, bool):
                        writer.add_scalar(name, value, self.counters["completed_updates"])
                writer.flush()
                log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
                if self.counters["completed_updates"] % self.config["checkpoint_interval_updates"] == 0:
                    audit = self.client.request("audit")
                    if self._physics_identity(audit) != self.physics_identity:
                        raise ValueError("检查点阶段实际物理参数身份发生变化")
                    write_json(self.run_dir / f"physical_audit_update_{self.counters['completed_updates']:06d}.json", audit)
                    self.save(f"update_{self.counters['completed_updates']:06d}")
            audit = self.client.request("audit")
            if self._physics_identity(audit) != self.physics_identity:
                raise ValueError("训练结束时实际物理参数身份不同")
            write_json(self.run_dir / "physical_audit_final.json", audit)
            checkpoint = self.save("final")
            exported = self.export("final")
            result = dict(self.counters) | {"new_completed_updates": self.config["updates"],
                "elapsed_seconds": time.perf_counter() - start_time, "world_model": False,
                "physics_identity_sha256": self.physics_identity, "checkpoint": str(checkpoint),
                "checkpoint_sha256": digest(checkpoint), "export": exported,
                "last_step_physical_metrics": last_step_metrics, "resume_semantics": RESUME_SEMANTICS}
            write_json(self.run_dir / "learner_completion.json", result)
        self.client.request("close")
        return result


def main():
    parser = argparse.ArgumentParser(description="共同物理真实PPO行走学习器")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    learner = None
    try:
        learner = CommonWalkingLearner(config, args.run_dir, args.resume)
        learner.run()
    except BaseException as error:
        traceback.print_exc()
        write_json(args.run_dir / "learner_failure.json", {"exception": type(error).__name__, "message": str(error)})
        raise
    finally:
        if learner is not None:
            learner.client.close()


if __name__ == "__main__":
    main()
