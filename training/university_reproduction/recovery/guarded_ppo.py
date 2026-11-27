from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage

from policy_switching.training.sources import WORKSPACE_PROFILE, use_training_sources

use_training_sources({"source_profile": WORKSPACE_PROFILE})

from recovery.ppo_runner import RecoveryPPORunner


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(item) for item in value)
    return deepcopy(value)


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class GuardedRolloutStorage(RolloutStorage):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.training_type != "rl":
            raise ValueError("物理有效位只用于普通PPO")
        self.learning_valid = torch.zeros_like(self.dones, dtype=torch.bool)
        self.pending_learning_valid = None
        self.last_batch_indices = None

    def set_learning_valid(self, mask):
        if self.pending_learning_valid is not None:
            raise RuntimeError("上一个物理有效位尚未进入storage")
        if (not isinstance(mask, torch.Tensor) or mask.shape != (self.num_envs,)
                or mask.dtype != torch.bool or mask.device != self.rewards.device):
            raise ValueError("learning_valid必须为同device的bool[N]")
        self.pending_learning_valid = mask.clone()

    def add_transitions(self, transition):
        mask = self.pending_learning_valid
        if mask is None:
            raise RuntimeError("每个真实转移必须明确提供物理有效位")
        if ((~mask) & ~transition.dones.view(-1).bool()).any():
            raise ValueError("物理无效转移必须结束对应回合")
        step = self.step
        super().add_transitions(transition)
        self.learning_valid[step, :, 0].copy_(mask)
        self.pending_learning_valid = None

    def clear(self):
        if self.pending_learning_valid is not None:
            raise RuntimeError("有效位尚未消费时禁止清除storage")
        super().clear()
        self.learning_valid.zero_()
        self.last_batch_indices = None

    def compute_returns(self, last_values, gamma, lam, normalize_advantage=True):
        if self.step != self.num_transitions_per_env:
            raise RuntimeError("PPO必须完成真实rollout后计算returns")
        if self.learning_valid.all():
            super().compute_returns(last_values, gamma, lam, normalize_advantage)
            return
        advantage = torch.zeros_like(last_values)
        for step in reversed(range(self.num_transitions_per_env)):
            next_values = last_values if step == self.num_transitions_per_env - 1 else self.values[step + 1]
            continuing = 1. - self.dones[step].float()
            delta = self.rewards[step] + continuing * gamma * next_values - self.values[step]
            advantage = torch.where(self.learning_valid[step], delta + continuing * gamma * lam * advantage, 0.)
            self.returns[step] = advantage + self.values[step]
        self.advantages = self.returns - self.values
        if normalize_advantage:
            selected = self.advantages[self.learning_valid]
            if selected.numel() < 2:
                raise ValueError("有效样本不足以归一化优势")
            self.advantages[self.learning_valid] = (selected - selected.mean()) / (selected.std() + 1e-8)
        self.advantages[~self.learning_valid] = 0.

    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        if self.step != self.num_transitions_per_env:
            raise RuntimeError("PPO采样前rollout尚未完成")
        selected = self.learning_valid.flatten().nonzero().flatten()
        if selected.numel() < num_mini_batches:
            raise ValueError("有效样本少于mini-batch数量")
        # 全部有效时与原RSL保持相同的随机数调用和索引顺序。
        selected = selected[torch.randperm(selected.numel(), device=self.device)]
        batches = torch.tensor_split(selected, num_mini_batches)
        observations = self.observations.flatten(0, 1)
        tensors = [value.flatten(0, 1) for value in (self.actions, self.values, self.advantages,
            self.returns, self.actions_log_prob, self.mu, self.sigma)]
        for _ in range(num_epochs):
            for ids in batches:
                self.last_batch_indices = ids
                yield (observations[ids], *(value[ids] for value in tensors), (None, None), None)


class GuardedPPO(PPO):
    def __init__(self, *args, evidence_dir=None, evidence_identity=None, policy_config=None, **kwargs):
        if any(kwargs.get(name) is not None for name in ("rnd_cfg", "symmetry_cfg", "multi_gpu_cfg")):
            raise ValueError("当前物理有效位PPO要求单GPU普通ActorCritic")
        super().__init__(*args, **kwargs)
        if self.policy.is_recurrent:
            raise ValueError("当前物理有效位PPO只接受前馈网络")
        self.evidence_dir = None if evidence_dir is None else Path(evidence_dir)
        self.evidence_identity = deepcopy(evidence_identity)
        self.policy_config = deepcopy(policy_config)
        self._exported_categories = set()
        self._rollouts = 0
        self.last_learning_counts = {}
        self.learning_totals = {name: 0 for name in
            ("learning_valid_count", "learning_excluded_count", "learning_total_count")}

    def init_storage(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape):
        self.storage = GuardedRolloutStorage(training_type, num_envs, num_transitions_per_env,
            obs, actions_shape, self.device)

    def process_env_step(self, obs, rewards, dones, extras):
        if "learning_valid" not in extras:
            raise ValueError("SCUT物理PPO缺少extras.learning_valid")
        self.storage.set_learning_valid(extras["learning_valid"])
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs):
        last_values = self.policy.evaluate(obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam,
            normalize_advantage=not self.normalize_advantage_per_mini_batch)
        self._rollouts += 1
        valid = self.storage.learning_valid
        self.last_learning_counts = {"learning_valid_count": int(valid.sum()),
            "learning_excluded_count": int((~valid).sum()),
            "learning_total_count": valid.numel(),
            "learning_invalid_environment_count": int((~valid).any(dim=0).sum())}
        for name in self.learning_totals:
            self.learning_totals[name] += self.last_learning_counts[name]
        self._export_rollout(last_values)

    def _export_rollout(self, last_values):
        if self.evidence_dir is None:
            return
        valid = self.storage.learning_valid
        category = "all_valid" if bool(valid.all()) else "invalid"
        if category in self._exported_categories:
            return
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        path = self.evidence_dir / (category + ".pt")
        index = path.with_suffix(".json")
        if path.exists() or index.exists():
            if not path.is_file() or not index.is_file():
                raise ValueError("真实rollout封存文件不完整")
            record = json.loads(index.read_text(encoding="utf-8"))
            if (record["bytes"] != path.stat().st_size or record["sha256"] != _digest(path)
                    or record["identity"] != self.evidence_identity):
                raise ValueError("真实rollout封存摘要或配置身份改变")
            self._exported_categories.add(category)
            return
        failed = (~valid).any(dim=(0, 2))
        ids = torch.cat((failed.nonzero().flatten()[:16], (~failed).nonzero().flatten()[:16]))
        if ids.numel() == 0:
            raise RuntimeError("真实rollout没有可封存的环境")
        storage = self.storage
        sample = {name: _cpu(getattr(storage, name)[:, ids]) for name in
            ("actions", "rewards", "dones", "values", "actions_log_prob", "mu", "sigma",
             "returns", "advantages", "learning_valid")}
        sample["observations"] = {key: _cpu(value[:, ids]) for key, value in storage.observations.items()}
        sample["last_values"] = _cpu(last_values[ids])
        payload = {"schema": "UniversityGuardedRealRolloutV1", "category": category,
            "data_source": "production_rsl_storage_after_real_isaac_control_steps",
            "identity": deepcopy(self.evidence_identity), "source_rollout": self._rollouts,
            "source_environments": storage.num_envs, "source_counts": deepcopy(self.last_learning_counts),
            "environment_ids": _cpu(ids), "steps": storage.num_transitions_per_env,
            "gamma": self.gamma, "lam": self.lam,
            "normalize_advantage": not self.normalize_advantage_per_mini_batch,
            "policy_config": deepcopy(self.policy_config), "policy_state": _cpu(self.policy.state_dict()),
            "optimizer_state": _cpu(self.optimizer.state_dict()),
            "algorithm": {name: deepcopy(getattr(self, name)) for name in
                ("num_learning_epochs", "num_mini_batches", "clip_param", "gamma", "lam",
                 "value_loss_coef", "entropy_coef", "learning_rate", "max_grad_norm",
                 "use_clipped_value_loss", "schedule", "desired_kl", "normalize_advantage_per_mini_batch")},
            "sample": sample, "sample_is_full_training_rollout": ids.numel() == storage.num_envs}
        with path.open("xb") as stream:
            torch.save(payload, stream)
        record = {"schema": payload["schema"], "identity": deepcopy(self.evidence_identity),
            "path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": _digest(path),
            "source_counts": payload["source_counts"], "environment_ids": ids.detach().cpu().tolist()}
        with index.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        self._exported_categories.add(category)

    def update(self):
        counts = deepcopy(self.last_learning_counts)
        if counts.get("learning_valid_count", 0) < self.num_mini_batches:
            raise ValueError("真实有效样本不足以执行八份PPO更新")
        result = super().update()
        result.update(counts)
        result.update({name.replace("learning_", "learning_cumulative_"): value
            for name, value in self.learning_totals.items()})
        return result


class GuardedRecoveryPPORunner(RecoveryPPORunner):
    def __init__(self, env, resolved_config):
        super().__init__(env, resolved_config)
        if self.guided or env.unwrapped.comparison_config["arm"] not in ("scut", "fudan"):
            raise ValueError("物理有效位Runner仅用于当前两组普通起身任务")
        config = deepcopy(self.config["algorithm"])
        if config.pop("class_name", "PPO") != "PPO":
            raise ValueError("SCUT起身要求原PPO算法")
        identity = {"comparison_config": deepcopy(env.unwrapped.comparison_config),
            "backend": env.unwrapped.backend.metadata()}
        rng_before = torch.get_rng_state().clone()
        self.algorithm = GuardedPPO(self.policy, device=self.device,
            evidence_dir=Path(self.resolved_config["environment"]["run_dir"]) / "guarded_rollouts",
            evidence_identity=identity, policy_config=self.config["policy"], **config)
        self.algorithm.init_storage("rl", env.num_envs, self.num_steps_per_env, self._observation, [6])
        if not torch.equal(rng_before, torch.get_rng_state()):
            raise RuntimeError("有效位PPO构造改变了已初始化网络的随机数状态")

    def state_dict(self):
        state = super().state_dict()
        state["guarded_learning"] = {"schema": "UniversityGuardedLearningStateV1",
            "rollouts": self.algorithm._rollouts,
            "totals": deepcopy(self.algorithm.learning_totals),
            "last_counts": deepcopy(self.algorithm.last_learning_counts)}
        return state

    def load_state_dict(self, payload):
        state = payload["guarded_learning"]
        total = self.env.num_envs * self.num_steps_per_env * payload["completed_updates"]
        if (state["schema"] != "UniversityGuardedLearningStateV1"
                or state["rollouts"] != payload["completed_updates"]
                or set(state["totals"]) != set(self.algorithm.learning_totals)
                or any(type(value) is not int or value < 0 for value in state["totals"].values())
                or state["totals"]["learning_valid_count"] + state["totals"]["learning_excluded_count"]
                    != state["totals"]["learning_total_count"]
                or state["totals"]["learning_total_count"] != total
                or state["last_counts"].get("learning_valid_count", -1)
                    + state["last_counts"].get("learning_excluded_count", -1)
                    != self.env.num_envs * self.num_steps_per_env):
            raise ValueError("有效位PPO恢复计数或版本不一致")
        super().load_state_dict(payload)
        self.algorithm._rollouts = state["rollouts"]
        self.algorithm.learning_totals = deepcopy(state["totals"])
        self.algorithm.last_learning_counts = deepcopy(state["last_counts"])
