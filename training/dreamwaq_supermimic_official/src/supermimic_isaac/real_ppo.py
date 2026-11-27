from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.distributions import Normal
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage

from .policy import DreamWaQPolicyAdapter


def _require_finite(name: str, tensor: Tensor) -> None:
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"真实PPO的{name}包含非有限数值")


class GaussianExploration(nn.Module):
    def __init__(self, initial_std: float = .1, device: str | torch.device = "cpu"):
        super().__init__()
        if not math.isfinite(initial_std) or not 1e-4 <= initial_std <= 2.:
            raise ValueError("初始Gaussian标准差必须位于[1e-4,2]")
        self.log_std = nn.Parameter(torch.full((6,), math.log(initial_std), device=device))

    @property
    def std(self) -> Tensor:
        _require_finite("log_std", self.log_std)
        return self.log_std.clamp(math.log(1e-4), math.log(2.)).exp()


class RealActor(nn.Module):
    is_recurrent = False

    def __init__(self, policy: DreamWaQPolicyAdapter, exploration: GaussianExploration):
        super().__init__()
        self.policy = policy
        self.exploration = exploration
        self._distribution: Normal | None = None

    def forward(
        self, obs: TensorDict, stochastic_output: bool = False,
        masks: Tensor | None = None, hidden_state=None, **kwargs,
    ) -> Tensor:
        if masks is not None or hidden_state is not None or kwargs:
            raise ValueError("真实PPO Actor仅接受非递归观测")
        mean = self.policy(obs)
        _require_finite("动作均值", mean)
        standard_deviation = self.exploration.std.expand_as(mean)
        self._distribution = Normal(mean, standard_deviation)
        return self._distribution.sample() if stochastic_output else mean

    def _current_distribution(self) -> Normal:
        if self._distribution is None:
            raise RuntimeError("读取Gaussian参数前必须执行Actor.forward")
        return self._distribution

    @property
    def output_distribution_params(self) -> tuple[Tensor, Tensor]:
        distribution = self._current_distribution()
        return distribution.mean, distribution.stddev

    @property
    def output_mean(self) -> Tensor:
        return self._current_distribution().mean

    @property
    def output_std(self) -> Tensor:
        return self._current_distribution().stddev

    @property
    def output_entropy(self) -> Tensor:
        return self._current_distribution().entropy().sum(-1)

    def get_output_log_prob(self, raw_action: Tensor) -> Tensor:
        _require_finite("原始Gaussian动作", raw_action)
        return self._current_distribution().log_prob(raw_action).sum(-1)

    @staticmethod
    def get_kl_divergence(
        old_params: tuple[Tensor, Tensor], new_params: tuple[Tensor, Tensor],
    ) -> Tensor:
        old_mean, old_std = old_params
        new_mean, new_std = new_params
        return (
            torch.log(new_std / old_std)
            + (old_std.square() + (old_mean - new_mean).square()) / (2. * new_std.square())
            - .5
        ).sum(-1)

    def auxiliary_losses(self, obs: TensorDict, epsilon: Tensor | None = None) -> dict[str, Tensor]:
        history = obs["history"].flatten(1)
        velocity_target = obs["velocity_target"]
        applied_action = obs["aux_action"]
        next_proprio = obs["next_proprio"]
        reconstruction_mask = obs["reconstruction_mask"]
        count = history.shape[0]
        for name, value, shape in (
            ("history", history, (count, 125)),
            ("velocity_target", velocity_target, (count, 3)),
            ("aux_action", applied_action, (count, 6)),
            ("next_proprio", next_proprio, (count, 16)),
            ("reconstruction_mask", reconstruction_mask, (count, 1)),
        ):
            if value.shape != shape:
                raise ValueError(f"真实PPO辅助字段{name}形状必须为{shape}")
            if value.requires_grad:
                raise ValueError(f"真实PPO辅助字段{name}必须脱离真实采集计算图")
        if reconstruction_mask.dtype != torch.bool:
            raise TypeError("真实PPO重建掩码必须为bool")
        encoding = self.policy.cenet.encode(history)
        context = self.policy.cenet.sample_context(
            encoding.context_mu, encoding.context_logvar, epsilon,
        )
        reconstruction = self.policy.cenet.decode(context, encoding.estimated_velocity, applied_action)
        velocity_loss = (encoding.estimated_velocity - velocity_target).square().mean()
        reconstruction_loss = (
            (reconstruction - next_proprio).square() * reconstruction_mask
        ).sum() / (reconstruction_mask.sum() * 16).clamp_min(1)
        kl_loss = -.5 * (
            1. + encoding.context_logvar - encoding.context_mu.square() - encoding.context_logvar.exp()
        ).mean()
        return {"cenet_velocity": velocity_loss, "cenet_reconstruction": reconstruction_loss, "cenet_kl": kl_loss}

    def reset(self, dones: Tensor | None = None, hidden_state=None) -> None:
        del dones, hidden_state

    def get_hidden_state(self):
        return None

    def detach_hidden_state(self, dones: Tensor | None = None) -> None:
        del dones

    def update_normalization(self, obs: TensorDict) -> None:
        del obs


class RealCritic(nn.Module):
    is_recurrent = False

    def __init__(self, critic: nn.Module):
        super().__init__()
        self.critic = critic

    def forward(self, obs: TensorDict, masks: Tensor | None = None, hidden_state=None, **kwargs) -> Tensor:
        if masks is not None or hidden_state is not None or kwargs:
            raise ValueError("真实PPO Critic仅接受非递归观测")
        value = self.critic(obs["critic"])
        _require_finite("Critic价值", value)
        return value

    def reset(self, dones: Tensor | None = None, hidden_state=None) -> None:
        del dones, hidden_state

    def get_hidden_state(self):
        return None

    def detach_hidden_state(self, dones: Tensor | None = None) -> None:
        del dones

    def update_normalization(self, obs: TensorDict) -> None:
        del obs


class RealPPO(PPO):
    def __init__(self, actor: RealActor, critic: RealCritic, storage: RolloutStorage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        if (self.is_multi_gpu or self.rnd is not None or self.symmetry is not None
                or self.use_mixed_precision or actor.is_recurrent or critic.is_recurrent):
            raise ValueError("真实DreamWaQ PPO要求单GPU、float32、非递归模型")
        if not isinstance(self.optimizer, torch.optim.Adam):
            raise TypeError("真实PPO联合优化器必须为Adam")
        self.last_update = {}

    def update(self) -> dict[str, float]:
        if self.storage.step != self.storage.num_transitions_per_env:
            raise RuntimeError("PPO只能更新已完整填充的精确长度rollout")
        if self.storage.distribution_params is None:
            raise RuntimeError("PPO rollout缺少真实采样分布")
        self.train_mode()
        totals = {}
        updates = 0
        batch_sizes = set()
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
            observations = batch.observations
            batch_size = observations.batch_size[0]
            batch_sizes.add(batch_size)
            for name, value in observations.items():
                _require_finite(name, value)
                if value.requires_grad:
                    raise ValueError(f"PPO采集观测{name}包含计算图")
            for name in ("actions", "values", "advantages", "returns", "old_actions_log_prob"):
                _require_finite(name, getattr(batch, name))
            for value in batch.old_distribution_params:
                _require_finite("旧动作分布", value)
            if self.normalize_advantage_per_mini_batch and batch.advantages.numel() > 1:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            # 原始Normal样本用于概率比值，执行动作只参与真实辅助监督。
            self.actor(observations, stochastic_output=False)
            log_probability = self.actor.get_output_log_prob(batch.actions)
            entropy = self.actor.output_entropy
            values = self.critic(observations)
            with torch.no_grad():
                kl = self.actor.get_kl_divergence(batch.old_distribution_params, self.actor.output_distribution_params).mean()
                _require_finite("旧分布到新分布KL", kl)
                if self.desired_kl is not None and self.schedule == "adaptive":
                    if kl > self.desired_kl * 2.:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif 0. < kl < self.desired_kl / 2.:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for group in self.optimizer.param_groups:
                        group["lr"] = self.learning_rate

            ratio = torch.exp(log_probability - batch.old_actions_log_prob.squeeze(-1))
            _require_finite("动作概率比", ratio)
            advantages = batch.advantages.squeeze(-1)
            surrogate = -advantages * ratio
            surrogate_clipped = -advantages * ratio.clamp(1. - self.clip_param, 1. + self.clip_param)
            surrogate_loss = torch.maximum(surrogate, surrogate_clipped).mean()
            if self.use_clipped_value_loss:
                clipped_values = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_loss = torch.maximum((values - batch.returns).square(), (clipped_values - batch.returns).square()).mean()
            else:
                value_loss = (values - batch.returns).square().mean()
            auxiliary = self.actor.auxiliary_losses(observations)
            auxiliary_loss = sum(auxiliary.values())
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean() + auxiliary_loss
            _require_finite("联合损失", loss)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            actor_gradient = nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm, error_if_nonfinite=True)
            critic_gradient = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            for group in self.optimizer.param_groups:
                for parameter in group["params"]:
                    _require_finite("更新后参数", parameter)
            with torch.no_grad():
                measurements = {
                    "value": value_loss, "surrogate": surrogate_loss, "entropy": entropy.mean(),
                    "auxiliary": auxiliary_loss, "loss": loss, "kl": kl,
                    "clip_fraction": ((ratio - 1.).abs() > self.clip_param).float().mean(),
                    "std": self.actor.output_std.mean(), "actor_grad_norm": actor_gradient,
                    "critic_grad_norm": critic_gradient, **auxiliary,
                }
                for name, value in measurements.items():
                    _require_finite(name, value)
                    totals[name] = totals.get(name, 0.) + value.item()
            updates += 1
        expected_updates = self.num_learning_epochs * self.num_mini_batches
        if updates != expected_updates:
            raise AssertionError(f"PPO优化步数{updates}与契约{expected_updates}不一致")
        flat = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(flat)
        self.critic.update_normalization(flat)
        result = {name: value / updates for name, value in totals.items()}
        result.update({
            "learning_rate": float(self.learning_rate), "optimization_steps": updates,
            "minibatch_size_min": min(batch_sizes), "minibatch_size_max": max(batch_sizes),
            "rollout_steps": self.storage.num_transitions_per_env,
        })
        self.last_update = result
        self.storage.clear()
        return result
