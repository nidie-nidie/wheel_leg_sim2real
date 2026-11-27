from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn
from tensordict import TensorDict

from supermimic.replay_buffer import ReplayBuffer
from wheelleg_dreamwaq.algorithms.dreamwaq.actor_critic import _mlp
from wheelleg_dreamwaq.algorithms.dreamwaq.cenet import CENet

from .task import TaskConfig


@dataclass(frozen=True)
class AuxiliaryBatch:
    history: Tensor
    velocity_target: Tensor
    action: Tensor
    next_proprio: Tensor
    reconstruction_mask: Tensor
    epsilon: Tensor


def auxiliary_batch_from_replay(replay: ReplayBuffer, batch_size: int = 4096) -> AuxiliaryBatch:
    window, _ = replay.sample_causal(5, batch_size)
    current = window[:, -1]
    return AuxiliaryBatch(
        history=window["actor_obs"].flatten(1),
        velocity_target=current["velocity_target"],
        action=current["action"],
        next_proprio=current["next_proprio"],
        reconstruction_mask=(~(current["terminated"] | current["truncated"])).unsqueeze(-1),
        epsilon=torch.randn(batch_size, 16, device=window["actor_obs"].device),
    )


class DreamWaQPolicyAdapter(nn.Module):
    def __init__(self, task: TaskConfig, auxiliary_batch_size: int = 4096):
        super().__init__()
        self.task = task
        self.cenet = CENet()
        self.actor = _mlp(44, (256, 128, 64), 6)
        self.auxiliary_batch_size = auxiliary_batch_size
        self._auxiliary_ready = False
        self._auxiliary_graph: Tensor | None = None
        self._auxiliary_metrics: dict[str, Tensor] = {}
        dimensions = {
            "history": 125, "velocity_target": 3, "action": 6,
            "next_proprio": 16, "reconstruction_mask": 1, "epsilon": 16,
        }
        for name, width in dimensions.items():
            dtype = torch.bool if name == "reconstruction_mask" else torch.float32
            self.register_buffer(
                "_aux_" + name,
                torch.zeros(auxiliary_batch_size, width, dtype=dtype, device=task.device),
                persistent=False,
            )
        self.to(task.device)

    def forward(self, obs: TensorDict) -> Tensor:
        history = obs["history"].flatten(1)
        encoding = self.cenet.encode(history)
        actor_input = torch.cat(
            (history[:, -25:], encoding.estimated_velocity, encoding.context_mu), dim=-1
        )
        return self.actor(actor_input)

    def update_normalization(self, obs: TensorDict) -> None:
        del obs

    @torch.no_grad()
    def prepare_auxiliary(self, batch: AuxiliaryBatch) -> None:
        for field in fields(batch):
            source = getattr(batch, field.name)
            destination = getattr(self, "_aux_" + field.name)
            if source.shape != destination.shape or source.dtype != destination.dtype:
                raise ValueError(f"辅助监督{field.name}形状或dtype不一致")
            if source.device != destination.device or not torch.isfinite(source).all():
                raise ValueError(f"辅助监督{field.name}设备或数值不合法")
            destination.copy_(source.detach())
        self._auxiliary_graph = None
        self._auxiliary_metrics = {}
        self._auxiliary_ready = True

    def auxiliary_loss(self) -> Tensor:
        if not self._auxiliary_ready:
            raise RuntimeError("策略更新前必须准备本次真实辅助监督")
        if self._auxiliary_graph is None:
            encoding = self.cenet.encode(self._aux_history)
            z = self.cenet.sample_context(
                encoding.context_mu, encoding.context_logvar, self._aux_epsilon
            )
            reconstruction = self.cenet.decode(z, encoding.estimated_velocity, self._aux_action)
            velocity_loss = (encoding.estimated_velocity - self._aux_velocity_target).square().mean()
            mask = self._aux_reconstruction_mask
            reconstruction_loss = (
                (reconstruction - self._aux_next_proprio).square() * mask
            ).sum() / (mask.sum() * 16).clamp_min(1)
            kl_loss = -.5 * (
                1. + encoding.context_logvar - encoding.context_mu.square()
                - encoding.context_logvar.exp()
            ).mean()
            self._auxiliary_graph = velocity_loss + reconstruction_loss + kl_loss
            self._auxiliary_metrics = {
                "cenet_velocity": velocity_loss.detach(),
                "cenet_reconstruction": reconstruction_loss.detach(),
                "cenet_kl": kl_loss.detach(),
            }
        return self._auxiliary_graph / 32.

    def auxiliary_stats(self) -> dict[str, Tensor]:
        return self._auxiliary_metrics
