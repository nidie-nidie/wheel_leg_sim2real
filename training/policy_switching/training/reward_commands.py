from __future__ import annotations

from dataclasses import fields
import json
import math
from pathlib import Path

import torch

from policy_switching.contracts import ROOT, digest
from .sources import require_training_source
import supermimic_isaac.dreamwaq_reward as reward_source
import wheelleg_dreamwaq.tasks.direct.wheelleg_flat.commands as command_source
from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.rewards import (
    RawSplitStraightRewardWeights, reward_schema_version,
)


require_training_source(reward_source)
require_training_source(command_source)
DreamWaQRewardState = reward_source.DreamWaQRewardState
evaluate_reward = reward_source.evaluate_reward
ANCHOR_AUDIT = ROOT / "wheelleg_dreamwaq/artifacts/phase1_v4/usd-anchor-audit.json"
DEPENDENCIES = {
    ROOT / "dreamwaq_supermimic_official/configs/commands_model400.json":
        "f5c3cd3ddd49d2791f66f6f17a0b68775a3b0e58ac0320b691f5bbf048a7b8f3",
    ROOT / "dreamwaq_supermimic_official/configs/reward_model400.json":
        "6983dd7b7dc6cc1d789df8dffacdd104b1c938eea83cfd83d8a28d1a889c06b0",
    ANCHOR_AUDIT: "6231c16a830401b46516880821d3e8c4225bf8d2963367619d0f7fbc9d69bb5f",
}


def _read(path):
    if digest(path) != DEPENDENCIES[path]:
        raise ValueError(f"原行走配置或锚点SHA256不同：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def dependency_identity():
    for path in DEPENDENCIES:
        _read(path)
    return {"files": [{"path": str(path), "bytes": path.stat().st_size, "sha256": expected}
                      for path, expected in DEPENDENCIES.items()],
            "frozen_reward_module": {"path": reward_source.__file__, "sha256": digest(reward_source.__file__)},
            "frozen_command_module": {"path": command_source.__file__, "sha256": digest(command_source.__file__)}}


def reward_contract(control_profile=None):
    if control_profile not in (None, "serial_position.v1"):
        raise ValueError("共同训练奖励控制配置无效")
    value = _read(ROOT / "dreamwaq_supermimic_official/configs/reward_model400.json")
    if (value["version"] != "dreamwaq_model400.v1" or value["source_completed_updates"] != 401
            or value["raw_action_history"] != "unclipped_policy_sample"
            or set(value["weights"]) != {field.name for field in fields(RawSplitStraightRewardWeights)}
            or reward_schema_version(RawSplitStraightRewardWeights(**value["weights"])) != value["schema"]):
        raise ValueError("原model400奖励完整契约无效")
    if control_profile == "serial_position.v1":
        value["version"] = reward_source.SERIAL_REWARD_VERSION
        value["source_schema"] = value["schema"]
        value["schema"] = reward_source.SERIAL_REWARD_VERSION
        value["weights"]["dof_pos_limits"] = -10.
        value["joint_limit_penalty"] = {
            "version": reward_source.SERIAL_REWARD_VERSION, "joint_names": ["jOP", "jGH"],
            "controlled_joint_indices": [1, 3], "state_joint_indices": [6, 9],
            "hard_limits_rad": [[math.radians(-92.5), math.radians(3.)],
                                [math.radians(-3.), math.radians(92.5)]],
            "hard_limit_source": "physics.asset_readback.passive_joint_limits_rad",
            "buffer_width_deg": 5., "formula": "sum_normalized_squared_inward_buffer_penetration",
            "weight": -10., "control_dt": .02, "position_reference": "absolute_native_joint_angle",
            "cost_clip": None}
        from .nonwheel_support_penalty import CONFIG

        value["nonwheel_support_penalty"] = dict(CONFIG)
    return value


def command_ranges():
    return command_source.CommandRanges(vx=(-1.5, 1.5), yaw_rate=(-1., 1.), base_height=(.16, .24),
        mode_probabilities=(.2, .3, .2, .3), hold_for_episode=False,
        practice_schedule="StopReverseCommandPracticeV1")


def command_contract():
    value = _read(ROOT / "dreamwaq_supermimic_official/configs/commands_model400.json")
    reward = reward_contract()
    expected = {"version": "dreamwaq_model400.v1", "source_checkpoint_sha256": reward["source_checkpoint_sha256"],
        "source_manifest_sha256": reward["source_manifest_sha256"],
        "commands": json.loads(json.dumps(command_source.command_contract_payload(command_ranges())))}
    if value != expected:
        raise ValueError("原model400指令完整契约不同")
    return value


class CommandController:
    def __init__(self, num_envs, device):
        command_contract()
        self.generator = torch.Generator(device=device)
        self.practice = command_source.CommandPracticeState(num_envs, device)
        self.modes = torch.zeros(num_envs, dtype=torch.int64, device=device)

    def seed(self, seed):
        self.generator.manual_seed(seed)

    def reset(self, ids):
        commands, modes = command_source.sample_command_batch(len(ids), device=self.modes.device,
            ranges=command_ranges(), generator=self.generator)
        self.practice.reset(ids, commands)
        self.modes[ids] = modes
        return self.current()

    def current(self):
        return self.practice.current_commands()
