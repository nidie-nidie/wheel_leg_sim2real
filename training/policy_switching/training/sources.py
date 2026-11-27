import importlib
import json
from pathlib import Path
import sys

from policy_switching.bootstrap import require_frozen, use_frozen_sources
from policy_switching.contracts import ROOT, digest


WORKSPACE_PROFILE = "workspace_pace_20261124"
FROZEN_PROFILE = "frozen_20261122"
SOURCE_DIRECTORIES = ("dreamwaq_supermimic_official/src", "wheelleg_dreamwaq/training",
                      "dreamwaq_supermimic_official/vendor/supermimic/src")
_active_profile = None


def source_profile(config=None):
    profile = (config or {}).get("source_profile", FROZEN_PROFILE)
    if profile not in (FROZEN_PROFILE, WORKSPACE_PROFILE):
        raise ValueError(f"未知行走源码配置：{profile}")
    return profile


def _input(config, key):
    record = config["physics_source"][key]
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise ValueError(f"物理来源{key}必须提供路径和SHA256")
    relative = Path(record["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"物理来源{key}必须使用工作区内相对路径")
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT) or digest(path) != record["sha256"]:
        raise ValueError(f"物理来源{key}路径或SHA256不一致：{path}")
    return path


def validate_source_config(config):
    if source_profile(config) == FROZEN_PROFILE:
        return
    if config.get("motor_transmission", "none") == "none":
        raise ValueError("当前工作区源码配置仅用于全新mapped行走训练")
    if set(config.get("physics_source", {})) != {"config", "asset", "pose_bank"}:
        raise ValueError("当前工作区训练必须明确物理配置、资产和姿态库来源")
    for key in config["physics_source"]:
        _input(config, key)
    expected = config.get("pace_model_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("当前工作区训练必须明确PACE模型SHA256")


def use_training_sources(config=None):
    global _active_profile
    profile = source_profile(config)
    if _active_profile is not None and _active_profile != profile:
        raise ValueError("同一进程不能切换行走源码配置")
    if profile == FROZEN_PROFILE:
        use_frozen_sources()
    else:
        roots = tuple((ROOT / relative).resolve() for relative in SOURCE_DIRECTORIES)
        for root in roots:
            if not root.is_dir():
                raise FileNotFoundError(root)
        for name, module in tuple(sys.modules.items()):
            if name.split(".")[0] not in ("recovery", "supermimic_isaac", "wheelleg_dreamwaq", "supermimic"):
                continue
            filename = getattr(module, "__file__", None)
            if filename and not any(Path(filename).resolve().is_relative_to(root) for root in roots):
                raise ValueError(f"已经导入其他来源的训练模块：{name} {filename}")
        for root in reversed(roots):
            location = str(root)
            if location in sys.path:
                sys.path.remove(location)
            sys.path.insert(0, location)
        importlib.invalidate_caches()
    _active_profile = profile


def require_training_source(module):
    if _active_profile in (None, FROZEN_PROFILE):
        require_frozen(module)
        return
    filename = Path(module.__file__).resolve()
    if not any(filename.is_relative_to(ROOT / relative) for relative in SOURCE_DIRECTORIES):
        raise ValueError(f"依赖未来自当前工作区源码：{filename}")


def training_source_identity(config=None):
    if source_profile(config) == FROZEN_PROFILE:
        from policy_switching.policies import verify_identity

        return verify_identity()
    validate_source_config(config)
    use_training_sources(config)
    actual_response = config.get("mapped_response_profile", "legacy") == "actual_motor_proxy_20261124"
    mit_response = config.get("mapped_response_profile") == "actual_mit_velocity_20261124"
    pace = importlib.import_module("supermimic_isaac.mit_velocity_response" if mit_response else
                                   "supermimic_isaac.actual_motor_response" if actual_response
                                   else "supermimic_isaac.pace_response")
    require_training_source(pace)
    if pace.MODEL_SHA256 != config["pace_model_sha256"]:
        raise ValueError("实际导入的PACE适配器与配置模型摘要不同")
    if mit_response:
        pace.load_model()
        response_contract = pace.response_contract()
    elif actual_response:
        response_contract = pace.ActualMotorResponse(1).contract()
    else:
        pace.load_pace_model()
        response_contract = pace.pace_contract()
    files = {}
    for relative in SOURCE_DIRECTORIES:
        for path in sorted((ROOT / relative).rglob("*.py")):
            files[path.relative_to(ROOT).as_posix()] = digest(path)
    for path in sorted(Path(__file__).parent.glob("*.py")):
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    return {"schema_version": "CommonWalkingSourceV1", "source_profile": WORKSPACE_PROFILE,
            "source_files_sha256": files, "physics_inputs": config["physics_source"],
            "pace_model_sha256": pace.MODEL_SHA256, "response_profile": response_contract["version"],
            "historical_policy_parameters_loaded": False}


def load_training_physics_source(config):
    if source_profile(config) == FROZEN_PROFILE:
        from policy_switching.backends.isaac import _load_source

        original, _, identity = _load_source()
        return original, identity
    validate_source_config(config)
    path = _input(config, "config")
    original = json.loads(path.read_text(encoding="utf-8"))
    bank = _input(config, "pose_bank")
    records = json.loads(bank.read_text(encoding="utf-8"))["records"]
    record = next(row for row in records if row["id"] == "original")
    pose = (bank.parent / record["path"]).resolve()
    if not pose.is_relative_to(bank.parent) or digest(pose) != record["sha256"]:
        raise ValueError("原始姿态文件路径或SHA256不一致")
    original.update(asset_path=str(_input(config, "asset")), pose_path=str(pose),
                    initialization={"mode": "fresh", "source_updates": 0}, motor_transmission="none")
    if config.get("mapped_response_profile") == "actual_mit_velocity_20261124":
        original["mapped_response_profile"] = config["mapped_response_profile"]
        original["actuator_profile"] = config["mapped_response_profile"]
        original["contract"].update(leg_kp=19.902319902319903, leg_kd=.5995115995115995, wheel_kd=0.)
    original["multi_pose"] = {"bank_path": str(bank), "bank_sha256": digest(bank)}
    return original, {"source_profile": WORKSPACE_PROFILE, "physics_inputs": config["physics_source"],
                      "internal_motor_transmission": "none", "external_motor_transmission": config["motor_transmission"]}
