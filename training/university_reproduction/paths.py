from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_ROOT = "e:/wheel_leg_rl-main/"
ORIGINAL_RUNS = "r:/wheel_leg_rl_runs/"


def project_path(value, *, parent=None):
    path = Path(value)
    if path.is_absolute() and path.is_relative_to(ROOT):
        return path.resolve()
    text = str(value).replace("\\", "/")
    if text.lower().startswith(ORIGINAL_ROOT):
        return (ROOT / text[len(ORIGINAL_ROOT):]).resolve()
    if text.lower().startswith(ORIGINAL_RUNS):
        return (ROOT / "archives/wheel_leg_rl_runs" / text[len(ORIGINAL_RUNS):]).resolve()
    return (path if path.is_absolute() else Path(parent or ROOT) / path).resolve()


def config_paths(value):
    if isinstance(value, dict):
        return {key: config_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [config_paths(item) for item in value]
    if isinstance(value, str) and value.replace("\\", "/").lower().startswith(ORIGINAL_ROOT):
        return str(project_path(value))
    return value


def read_config(path):
    return config_paths(json.loads(project_path(path).read_text(encoding="utf-8")))


def settings():
    path = project_path(os.environ.get("WHEELLEG_RUNTIME_CONFIG", "runtime.json"))
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def runtime_path(role):
    if role not in ("physics", "learner", "mujoco"):
        raise ValueError(f"未知 Python 运行角色：{role}")
    configured = os.environ.get("WHEELLEG_" + role.upper() + "_PYTHON") or settings().get(role + "_python")
    if configured:
        path = Path(configured)
        path = (path if path.is_absolute() else ROOT / path).absolute()
    elif os.name != "nt":
        path = Path(sys.executable).absolute()
    else:
        locations = {"physics": "wheelleg_dreamwaq/.venv/Scripts/python.exe",
                     "learner": "dreamwaq_supermimic_official/.venv/Scripts/python.exe",
                     "mujoco": "wheelleg_dreamwaq/sim2sim/mujoco/.venv/Scripts/python.exe"}
        path = ROOT / locations[role]
    if not path.is_file():
        raise FileNotFoundError(f"{role} Python 不存在：{path}；请配置 runtime.json 或 WHEELLEG_{role.upper()}_PYTHON")
    return path


@lru_cache(maxsize=1)
def physics_versions():
    names = ("torch", "rsl-rl-lib", "tensordict", "gymnasium", "isaaclab", "isaaclab-rl", "isaacsim")
    command = "import importlib.metadata as m,json,sys;print(json.dumps({n:m.version(n) for n in sys.argv[1:]}))"
    result = subprocess.run([str(runtime_path("physics")), "-B", "-c", command, *names],
                            check=True, capture_output=True, text=True, encoding="utf-8")
    return json.loads(result.stdout)


def configured_path(name, default):
    return project_path(settings().get(name, default))
