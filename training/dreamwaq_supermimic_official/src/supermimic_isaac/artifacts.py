from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from supermimic_isaac import SCHEMA_VERSION

PROJECT = Path(__file__).resolve().parents[2]
WORKSPACE = PROJECT.parent
PINS = {
    "supermimic": "abc124c1bd5976341034668af3d12c087f2f1f55",
    "mjlab_research": "dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    partial.replace(path)


def source_manifest(config: dict | None = None) -> dict:
    repositories = {}
    files = {}
    for name, expected in PINS.items():
        root = PROJECT / "vendor" / name
        actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True)
        if actual != expected or status:
            raise ValueError(f"官方来源发生变化: {name} {actual} {status}")
        repositories[name] = actual
        for path in sorted((root / "src").rglob("*.py")):
            files[str(path.relative_to(WORKSPACE)).replace("\\", "/")] = digest(path)
    original = WORKSPACE / "wheelleg_dreamwaq" / "training" / "wheelleg_dreamwaq"
    for relative in ("algorithms/dreamwaq/cenet.py", "algorithms/dreamwaq/actor_critic.py",
                     "assets/wheelleg.py",
                     "schemas/observation.py", "schemas/normalization.py", "schemas/action.py",
                     "schemas/frames.py", "kinematics/virtual_leg.py", "tasks/direct/wheelleg_flat/rewards.py",
                     "tasks/direct/wheelleg_flat/commands.py", "schemas/heading_control.py"):
        path = original / relative
        files[str(path.relative_to(WORKSPACE)).replace("\\", "/")] = digest(path)
    for relative in ("tasks/direct/wheelleg_flat/randomization.py", "tasks/direct/wheelleg_flat/observations.py",
                     "schemas/randomization.py"):
        path = original / relative
        files[str(path.relative_to(WORKSPACE)).replace("\\", "/")] = digest(path)
    for folder in (PROJECT / "src", PROJECT / "scripts"):
        for path in sorted(folder.rglob("*.py")):
            files[str(path.relative_to(WORKSPACE)).replace("\\", "/")] = digest(path)
    for path in (PROJECT / "pyproject.toml", PROJECT / "uv.lock"):
        files[str(path.relative_to(WORKSPACE)).replace("\\", "/")] = digest(path)
    for path in (PROJECT / "configs/reward_model400.json",
                 PROJECT / "configs/commands_model400.json",
                 WORKSPACE / "wheelleg_dreamwaq/artifacts/phase1_v4/usd-anchor-audit.json"):
        files[str(path.relative_to(WORKSPACE)).replace("\\", "/")] = digest(path)
    serial = WORKSPACE / "serial_leg_rl" / "source" / "serial_leg_rl" / "serial_leg_rl"
    for relative in ("tasks/standing/standing_env.py", "tasks/standing/standing_env_cfg.py",
                     "tasks/standing/terrain_cfg.py", "assets/local_terrain.py", "assets/wheel_leg_robot.py"):
        path = serial / relative
        files[str(path.relative_to(WORKSPACE)).replace("\\", "/")] = digest(path)
    if config is not None and config.get("actuator_profile") is not None:
        from .pace_response import configured_actuator_profile, pace_contract, pace_model_path

        pace_contract(configured_actuator_profile(config))
        path = pace_model_path()
        files[str(path.relative_to(WORKSPACE)).replace("\\", "/")] = digest(path)
    return {"repositories": repositories, "files": files}


def runtime_manifest() -> dict:
    import mujoco

    if mujoco.__version__ != "3.16.0":
        raise RuntimeError(f"MuJoCo实际导入版本不一致: {mujoco.__version__}")
    return {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "mujoco": mujoco.__version__, "rsl_rl": importlib.metadata.version("rsl-rl-lib"),
            "thread_settings": {key: os.environ.get(key) for key in
                                ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS")},
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}


def _optimizers(runner):
    if runner.config.get("policy_update") == "real_ppo":
        return {"world_model": runner.world_model_learner.optimizers, "ppo": [runner.policy_learner.optimizer]}
    return {"world_model": runner.world_model_learner.optimizers,
            "actor": runner.policy_learner.actor_optimizers,
            "critic": runner.policy_learner.critic_optimizers}


def save_checkpoint(path: Path, runner) -> None:
    real_ppo = runner.config.get("policy_update") == "real_ppo"
    names = ("dynamics", "representation", "policy", "critic") + (("exploration",) if real_ppo else ())
    modules = {name: getattr(runner, name).state_dict() for name in names}
    for name, state in modules.items():
        if any(t.is_floating_point() and not torch.isfinite(t).all().item() for t in state.values()):
            raise FloatingPointError(f"拒绝保存非有限权重: {name}")
    payload = {"schema_version": SCHEMA_VERSION, "task_signature": runner.metadata.task_signature,
               "metadata": asdict(runner.metadata), "sources": runner.sources, "config": runner.config,
               "modules": modules,
               "optimizers": {name: [opt.state_dict() for opt in opts] for name, opts in _optimizers(runner).items()},
               "counters": runner.counters, "ratio": {"ratio": runner.ratio._ratio, "prev": runner.ratio._prev},
               "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                       "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
               "episode_return": runner.episode_return, "episode_length": runner.episode_length,
               "replay_saved": False, "simulation_reset_on_resume": True}
    if real_ppo:
        payload["pending_rollout_steps"] = runner.policy_learner.storage.step
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, partial)
    partial.replace(path)
    write_json(path.with_suffix(".sha256.json"), {"file": path.name, "size": path.stat().st_size, "sha256": digest(path)})


def load_checkpoint(path: Path, runner) -> None:
    payload = torch.load(path, map_location=runner.device, weights_only=False)
    if payload["schema_version"] != SCHEMA_VERSION or payload["task_signature"] != runner.metadata.task_signature:
        raise ValueError("检查点任务或版本不同")
    if payload["sources"] != runner.sources:
        raise ValueError("检查点来源不同")
    if payload["config"].get("policy_update", "bptt") != runner.config.get("policy_update", "bptt"):
        raise ValueError("检查点策略更新模式不同")
    if payload["config"].get("commands") != runner.config.get("commands"):
        raise ValueError("检查点指令配置不同")
    if payload["config"].get("train_world_model") != runner.config.get("train_world_model"):
        raise ValueError("检查点世界模型拟合开关不同")
    if payload["config"].get("baseline701_profile") != runner.config.get("baseline701_profile"):
        raise ValueError("检查点701配置档不同")
    for key in ("control_profile", "asset_profile", "leg_reference", "actuator_profile"):
        if payload["config"].get(key) != runner.config.get(key):
            raise ValueError(f"检查点物理控制配置不同: {key}")
    for key in ("num_envs", "buffer_size", "replay_ratio", "wm", "policy", "dynamics_hidden_dims", "task"):
        if payload["config"][key] != runner.config[key]:
            raise ValueError(f"恢复配置不同: {key}")
    if payload["config"].get("heading_control") != runner.config.get("heading_control"):
        raise ValueError("恢复航向控制配置不同")
    real_ppo = runner.config.get("policy_update") == "real_ppo"
    if real_ppo and payload["config"]["real_ppo"] != runner.config["real_ppo"]:
        raise ValueError("恢复真实PPO配置不同")
    if runner.world_model_learner._captured_update._graph is not None or (
        not real_ppo and runner.policy_learner._captured_update._graph is not None
    ):
        raise RuntimeError("CUDA Graph捕获后不允许重新加载优化器")
    for name, state in payload["modules"].items():
        getattr(runner, name).load_state_dict(state, strict=True)
    for name, optimizers in _optimizers(runner).items():
        for opt, state in zip(optimizers, payload["optimizers"][name], strict=True):
            opt.load_state_dict(state)
    if real_ppo:
        runner.policy_learner.learning_rate = runner.policy_learner.optimizer.param_groups[0]["lr"]
    runner.counters.update(payload["counters"])
    runner.ratio._ratio, runner.ratio._prev = payload["ratio"]["ratio"], payload["ratio"]["prev"]
    random.setstate(payload["rng"]["python"])
    np.random.set_state(payload["rng"]["numpy"])
    torch.set_rng_state(payload["rng"]["torch"].cpu())
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in payload["rng"]["cuda"]])
    runner.resume_note = {"source": str(path), "step": runner.counters["control_steps"],
                          "replay_cleared": True, "episode_statistics_reset": True,
                          "bitwise_continuation": False}
    if real_ppo:
        runner.resume_note["dropped_rollout_steps"] = payload["pending_rollout_steps"]
        runner.resume_note["learning_rate"] = runner.policy_learner.learning_rate
        runner.resume_note["exploration_std"] = runner.exploration.std.detach().cpu().tolist()


class DeploymentPolicy(torch.nn.Module):
    def __init__(self, policy, task):
        super().__init__()
        self.cenet = policy.cenet
        self.actor = policy.actor

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        encoded = self.cenet.encoder(history)
        velocity, context = encoded[:, :3], encoded[:, 3:19]
        return self.actor(torch.cat((history[:, -25:], velocity, context), dim=-1))


def export_policy(path: Path, policy, task, example_history: torch.Tensor) -> dict:
    model = DeploymentPolicy(policy, task).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        expected = model(example_history)
        traced = torch.jit.trace(model, example_history, check_trace=True)
        traced.save(str(path))
        actual = torch.jit.load(str(path), map_location=example_history.device)(example_history)
        error = (actual - expected).abs().max().item()
    if error > 1e-6:
        raise AssertionError(f"策略导出误差 {error}")
    result = {"file": str(path), "sha256": digest(path), "max_absolute_error": error,
              "input": ["B", 125], "output": ["B", 6]}
    if task.metadata["physics"].get("heading_control") is not None:
        result["heading_control"] = task.metadata["physics"]["heading_control"]
    if task.metadata["physics"].get("actuator_profile") is not None:
        physics = task.metadata["physics"]
        result["actuator_profile"] = physics["actuator_profile"]
        result["pace_response"] = physics["pace_response"]
        result["control_mapping"] = physics["control_mapping"]
        result["task_signature"] = task.task_signature
        write_json(path.with_suffix(".json"), result)
    return result
