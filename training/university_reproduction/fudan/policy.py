from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from .contract import frozen_contract
from .upstream import actor_critic_class, training_config


def build_actor_critic(device="cpu"):
    cfg = training_config()["policy"]
    return actor_critic_class()(25, 144, 6, **cfg).to(device)


class EncoderActor(nn.Module):
    def __init__(self, actor_critic):
        super().__init__()
        self.encoder = actor_critic.encoder
        self.actor = actor_critic.actor

    def forward(self, observation, observation_history):
        latent = self.encoder(observation_history)
        return self.actor(torch.cat((observation, latent), dim=-1)), latent


def load_checkpoint(path: str | Path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise ValueError("复旦检查点缺少model_state_dict")
    model = build_actor_critic(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if not all(torch.isfinite(value).all().item() for value in model.state_dict().values()):
        raise ValueError("检查点存在非有限参数")
    model.eval()
    return model, checkpoint


def export_encoder_actor(model, destination: str | Path, contract=None):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = EncoderActor(model).eval()
    reference = next(model.parameters())
    obs = reference.new_zeros(1, 25)
    history = reference.new_zeros(1, 125)
    traced = torch.jit.trace(wrapper, (obs, history))
    traced.save(str(path))
    metadata = contract if contract is not None else frozen_contract()
    path.with_suffix(path.suffix + ".contract.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
