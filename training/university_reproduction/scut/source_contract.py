from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .roles import ACTIVE_AXES


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "external/scut_wheeled_legged_RL"
COMMIT = "1a26356d6f591734d4f6f666f5cead1a6925da67"
REMOTE = "https://github.com/scutrobotlab/wheeled-legged_RL.git"
TASK = "Robotics-Wheelbipe-V14-Flat-DreamWaQ-v0"
ASSET = Path(__file__).resolve().parent / "assets/training_closed_chain.usdc"
SEED = ROOT / "policy_switching/artifacts/isaac_all_8"
ALGORITHM_FILES = (
    "source/agent_rl/agent_rl/rsl_rl/algorithms/ppo_dreamwaq.py",
    "source/agent_rl/agent_rl/rsl_rl/runners/on_policy_runner_dreamwaq.py",
    "source/agent_rl/agent_rl/rsl_rl/modules/actor_critic_dreamwaq.py",
    "source/agent_rl/agent_rl/rsl_rl/storage/rollout_storage.py",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    def config_value(item):
        if isinstance(item, Path):
            return str(item)
        if callable(item) and hasattr(item, "__module__") and hasattr(item, "__qualname__"):
            return f"{item.__module__}:{item.__qualname__}"
        if isinstance(item, np.ndarray):
            return item.tolist()
        raise TypeError(f"无法序列化配置类型：{type(item)}")
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                                     default=config_value), encoding="utf-8")


def source_identity():
    head = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    remote = subprocess.check_output(["git", "-C", str(UPSTREAM), "remote", "get-url", "origin"], text=True).strip()
    if head != COMMIT or remote != REMOTE:
        raise ValueError(f"华工来源身份变化：{remote} {head}")
    algorithm = {name: sha256(UPSTREAM / name) for name in ALGORITHM_FILES}
    tracked = subprocess.check_output(["git", "-C", str(UPSTREAM), "ls-tree", "-r", "--name-only", "HEAD", "source/agent_rl"], text=True).splitlines()
    if len(tracked) != 38 or any(not (UPSTREAM / name).is_file() for name in tracked):
        raise ValueError("同提交公开的38份 agent_rl 文件必须完整展开")
    changes = subprocess.check_output(["git", "-C", str(UPSTREAM), "diff", "HEAD", "--", "source/agent_rl", "source/agent_tasks", "source/agent_world"], text=True)
    if changes:
        raise ValueError("官方任务或算法源码存在未声明修改")
    return {"remote": remote, "commit": head, "task": TASK,
            "algorithm_sha256": algorithm, "agent_rl_file_count": len(tracked)}


def activate_import_paths():
    source_identity()
    paths = [UPSTREAM, UPSTREAM / "source/agent_tasks", UPSTREAM / "source/agent_world",
             UPSTREAM / "source/agent_rl",
             ROOT / "wheelleg_dreamwaq/dependencies/IsaacLab-v2.3.2/source/isaaclab_tasks"]
    for path in paths:
        if not path.is_dir():
            raise FileNotFoundError(path)
    for path in reversed(paths):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    for package in ("agent_rl", "agent_tasks", "agent_world", "scripts"):
        module = sys.modules.get(package)
        if module is not None and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(UPSTREAM):
                raise ValueError(f"隔离导入被其他模块占用：{package}={module.__file__}")


def state_bank():
    initial = json.loads((SEED / "initial_state.json").read_text(encoding="utf-8"))
    manifest = json.loads((SEED / "manifest.json").read_text(encoding="utf-8"))
    joints, bodies = initial["joint_names"], initial["body_names"]
    if len(joints) != 26 or len(bodies) != 27 or not set(ACTIVE_AXES).issubset(joints):
        raise ValueError("初态记录必须包含本车完整26关节和27刚体")
    records = []
    with np.load(SEED / "transitions.npz", allow_pickle=False) as data:
        for column, source in enumerate(manifest["source_environment_ids"]):
            rows = np.flatnonzero((data["phase"][:, column] == 0) & (data["phase_after"][:, column] == 1))
            if len(rows) != 1 or not bool(data["ready"][rows[0], column]):
                raise ValueError("每个来源必须恰有一次真实就绪转换")
            row = int(rows[0])
            record = {"source_env_id": source, "source_row": row, "source_pose_id": manifest["pose_ids"][column]}
            for name in ("root_link_pose_w", "root_com_position_w", "joint_position", "body_link_pose_w", "origin_w"):
                value = np.asarray(data[name][row, column], dtype=float)
                if not np.isfinite(value).all():
                    raise ValueError(f"初态包含非有限值：{name}")
                record[name] = value.tolist()
            records.append(record)
    return {"schema": "SCUTOurClosedPoseBankV1", "joint_names": joints, "body_names": bodies,
            "family": "real_standing_ready", "records": records,
            "sources": {name: sha256(SEED / name) for name in ("initial_state.json", "manifest.json", "parameters.json", "transitions.npz")}}


def prepare(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    identity = source_identity()
    bank = state_bank()
    write_json(output / "initial_state_bank.json", bank)
    if not ASSET.is_file():
        raise FileNotFoundError(f"本车华工独立资产尚未生成：{ASSET}")
    identity.update({"asset": str(ASSET), "asset_sha256": sha256(ASSET),
                     "bank_sha256": sha256(output / "initial_state_bank.json"),
                     "actual_axis_order": list(ACTIVE_AXES), "training_started": False,
                     "isaac_started": False, "optimizer_created": False,
                     "pace_enabled": False, "dynamic_verification": "pending",
                     "adapter_sha256": {path.name: sha256(path) for path in Path(__file__).resolve().parent.glob("*.py")}})
    write_json(output / "prepare_report.json", identity)
    return identity
