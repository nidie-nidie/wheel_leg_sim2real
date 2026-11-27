import json
from pathlib import Path

import torch
from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.commands import (
    CommandPracticeState, CommandRanges, command_contract_payload, sample_command_batch,
)

from .dreamwaq_reward import reward_contract


def command_ranges() -> CommandRanges:
    return CommandRanges(vx=(-1.5, 1.5), yaw_rate=(-1., 1.), base_height=(.16, .24),
                         mode_probabilities=(.2, .3, .2, .3), hold_for_episode=False,
                         practice_schedule="StopReverseCommandPracticeV1")


def command_contract() -> dict:
    path = Path(__file__).resolve().parents[2] / "configs/commands_model400.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    reward = reward_contract()
    expected = {"version": "dreamwaq_model400.v1",
                "source_checkpoint_sha256": reward["source_checkpoint_sha256"],
                "source_manifest_sha256": reward["source_manifest_sha256"],
                "commands": json.loads(json.dumps(command_contract_payload(command_ranges())))}
    if result != expected:
        raise ValueError("指令配置与model_400原始契约不同")
    return result


class CommandController:
    def __init__(self, num_envs: int, device: str | torch.device):
        command_contract()
        self.generator = torch.Generator(device=device)
        self.practice = CommandPracticeState(num_envs, device)
        self.modes = torch.zeros(num_envs, dtype=torch.int64, device=device)

    def seed(self, seed: int) -> None:
        self.generator.manual_seed(seed)

    def reset(self, ids: torch.Tensor) -> torch.Tensor:
        commands, modes = sample_command_batch(len(ids), device=self.modes.device,
                                              ranges=command_ranges(), generator=self.generator)
        self.practice.reset(ids, commands)
        self.modes[ids] = modes
        return self.current()

    def current(self) -> torch.Tensor:
        return self.practice.current_commands()

    def advance(self) -> torch.Tensor:
        return self.practice.advance()
