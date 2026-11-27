from __future__ import annotations

import hashlib
import importlib
import json
import sys
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PLANE = ROOT / "fudan_rl_wheel_leg-main/fudan_rl_wheel_leg-main/plane"
PACKAGE = PLANE / "wheel_legged_gym"
BASE = PACKAGE / "envs/base"
MANIFEST = Path(__file__).with_name("upstream_sources.json")


def source_identity() -> dict:
    paths = sorted((PACKAGE / "rsl_rl").rglob("*.py"))
    paths += [
        BASE / "base_config.py",
        BASE / "legged_robot_config.py",
        BASE / "legged_robot.py",
        PACKAGE / "envs/wheel_legged/wheel_legged_config.py",
        PACKAGE / "scripts/train.py",
        PLANE / "export_onnx/export_onnx.py",
        PACKAGE / "__init__.py",
    ]
    if not paths or any(not path.is_file() for path in paths):
        raise FileNotFoundError("复旦原始训练依赖不完整")
    files = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in paths}
    aggregate = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"schema": "fudan-readonly-source-v1", "files": files, "aggregate_sha256": aggregate,
            "source_modified": False, "license": "BSD-3-Clause retained in original files"}


def verify_sources() -> dict:
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
    actual = source_identity()
    if actual != expected:
        raise RuntimeError("复旦原始源码身份改变，必须重新审查来源差异")
    return actual


def _bind_original_package() -> None:
    verify_sources()
    existing = sys.modules.get("wheel_legged_gym")
    if existing is not None and Path(existing.__file__).resolve() != PACKAGE / "__init__.py":
        raise RuntimeError("已经加载其他wheel_legged_gym包，拒绝混用")
    if str(PLANE) not in sys.path:
        sys.path.insert(0, str(PLANE))
    package = importlib.import_module("wheel_legged_gym")
    if Path(package.__file__).resolve() != PACKAGE / "__init__.py":
        raise RuntimeError("复旦原始包路径不匹配")
    for name, module in tuple(sys.modules.items()):
        if name.startswith("wheel_legged_gym.rsl_rl") and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(PACKAGE / "rsl_rl"):
                raise RuntimeError(f"上游RL模块混用: {name}")


def actor_critic_class():
    _bind_original_package()
    return importlib.import_module("wheel_legged_gym.rsl_rl.modules").ActorCriticSequence


def ppo_class():
    _bind_original_package()
    return importlib.import_module("wheel_legged_gym.rsl_rl.algorithms").PPO


def runner_class():
    _bind_original_package()
    return importlib.import_module("wheel_legged_gym.rsl_rl.runners").OnPolicyRunner


def original_config_module():
    _bind_original_package()
    # 原envs包初始化会创建Isaac Gym任务注册；配置读取只装载原目录命名空间。
    for name, path in (("wheel_legged_gym.envs", PACKAGE / "envs"),
                       ("wheel_legged_gym.envs.base", BASE),
                       ("wheel_legged_gym.envs.wheel_legged", PACKAGE / "envs/wheel_legged")):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(path)]
            sys.modules[name] = package
        elif Path(next(iter(sys.modules[name].__path__))).resolve() != path:
            raise RuntimeError(f"上游配置包路径不匹配: {name}")
    return importlib.import_module("wheel_legged_gym.envs.wheel_legged.wheel_legged_config")


def public_config(value):
    if isinstance(value, (str, int, float, bool, list, tuple, dict)) or value is None:
        return value
    return {name: public_config(getattr(value, name)) for name in dir(value)
            if not name.startswith("_") and not callable(getattr(value, name))}


def training_config() -> dict:
    cfg = original_config_module().WheelLeggedCfgPPO()
    result = public_config(cfg)
    result["runner"]["experiment_name"] = "fudan_own_serial"
    return result


def task_config() -> dict:
    return public_config(original_config_module().WheelLeggedCfg())
