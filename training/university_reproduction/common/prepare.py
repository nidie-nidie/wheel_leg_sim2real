from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from university_reproduction.paths import project_path


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "university_reproduction"
ACCEPTED = ROOT / "policy_switching/artifacts/mit_velocity_adaptation_20261124_accepted/walking_config.json"
ARMS = {"fudan": ("fudan_training_serial", "university_fudan_serial",
                  ["jIO", "jOP", "jAG", "jGH", "jwheel_left", "jwheel_right"]),
        "scut": ("scut_training_closed_chain", "university_scut_closed_chain",
                 ["jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right"])}
SCHEMA = "UniversityCommonWalkingConfigV1"


def digest(path):
    return hashlib.sha256(project_path(path).read_bytes()).hexdigest()


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def record(path):
    path = project_path(path)
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}


def verified_file(item):
    if not isinstance(item, dict) or set(item) != {"path", "sha256"}:
        raise ValueError("来源文件必须提供工作区相对路径和SHA256")
    relative = Path(item["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("来源文件必须保持工作区内的相对路径")
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT) or digest(path) != item["sha256"]:
        raise ValueError(f"来源文件路径或摘要不符：{path}")
    return path


def implementation_identity():
    files = list((DIRECTORY / "common").glob("*.py"))
    files.extend(DIRECTORY / name for name in ("ARCHITECTURE.md", "INTERFACES.md", "IMPLEMENTATION_PLAN.md", "assets.py", "paths.py"))
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(files)}


def comparison_identity(config):
    from policy_switching.training.sources import training_source_identity

    manifest_path = verified_file(config["asset_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("static_verification_passed") or not manifest.get("source_layers_unchanged"):
        raise ValueError("大学独立资产清单未通过静态和来源检查")
    for item in manifest["source_layers"]:
        if digest(item["path"]) != item["sha256"]:
            raise ValueError(f"原始USD来源层改变：{item['path']}")
    asset = verified_file(config["backend_asset"])
    variant = manifest["variants"][ARMS[config["arm"]][0]]
    if project_path(variant["asset_path"]) != asset or variant["sha256"] != digest(asset):
        raise ValueError("本组资产与已审计清单不符")
    standing = ROOT / "policy_switching/artifacts/isaac_all_8"
    runtime_inputs = {
        "physics_config": record(ACCEPTED.with_name("recovery_config.json")),
        "standing_state_implementation": record(ROOT / "policy_switching/standalone_state.py"),
        "standing_state_files": {name: record(standing / name) for name in
                                 ("manifest.json", "parameters.json", "initial_state.json", "transitions.npz")},
    }
    return {"schema": "UniversityCommonWalkingIdentityV1", "arm": config["arm"],
            "implementation": implementation_identity(), "asset_manifest": config["asset_manifest"],
            "backend_asset": config["backend_asset"], "learning_sources": training_source_identity(config),
            "action_joint_names": ARMS[config["arm"]][2], "accepted_config": record(ACCEPTED),
            "runtime_inputs": runtime_inputs}


def validate_config(config):
    from policy_switching.training.config import PPO
    from policy_switching.training.sources import validate_source_config

    accepted = json.loads(ACCEPTED.read_text(encoding="utf-8"))
    if config.get("comparison_schema") != SCHEMA or config.get("arm") not in ARMS:
        raise ValueError("机构比较配置版本或实验组无效")
    arm = config["arm"]
    if config.get("university_arm") != arm or config.get("motor_transmission") != ARMS[arm][1]:
        raise ValueError("实验组与动作控制身份不符")
    changed = {"num_envs", "seed", "updates", "endpoint", "motor_transmission", "checkpoint_interval_updates",
               "mapped_gate", "mapped_gate_sha256", "comparison_schema", "arm", "university_arm",
               "backend_asset", "asset_manifest", "comparison_identity_sha256", "run_kind"}
    for key, value in accepted.items():
        if key not in changed and config.get(key) != value:
            raise ValueError(f"共同学习合同改变：{key}")
    if config["ppo"] != PPO or config["train_world_model"] or config["device"] != "cuda:0":
        raise ValueError("共用PPO必须保持原参数、关闭世界模型并使用本机CUDA")
    if type(config["num_envs"]) is not int or config["num_envs"] < 8 or config["num_envs"] % 8:
        raise ValueError("环境数必须至少8并能被8整除")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("随机种子必须为非负整数")
    if any(type(config[key]) is not int or config[key] < 1 for key in ("updates", "checkpoint_interval_updates", "timeout_ms")):
        raise ValueError("更新、存档间隔和通信期限必须为正整数")
    if config["run_kind"] not in ("preflight", "train") or not config["endpoint"].startswith("tcp://127.0.0.1:"):
        raise ValueError("运行身份或本机通信地址无效")
    validate_source_config(config)
    identity = comparison_identity(config)
    if config.get("comparison_identity_sha256") != stable_hash(identity):
        raise ValueError("共同任务、算法或后端实现摘要改变，必须重新准备配置")
    return config


def load_config(path):
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))


def make_config(arm, *, num_envs, updates, seed, run_kind, endpoint, save_interval=25):
    if arm not in ARMS:
        raise ValueError("未知机构比较组")
    config = deepcopy(json.loads(ACCEPTED.read_text(encoding="utf-8")))
    manifest_path = DIRECTORY / "asset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    asset = project_path(manifest["variants"][ARMS[arm][0]]["asset_path"])
    for name in ("mapped_gate", "mapped_gate_sha256"):
        config.pop(name, None)
    config.update(comparison_schema=SCHEMA, arm=arm, university_arm=arm,
                  motor_transmission=ARMS[arm][1], num_envs=num_envs, updates=updates, seed=seed,
                  endpoint=endpoint, run_kind=run_kind, asset_manifest=record(manifest_path),
                  backend_asset=record(asset), checkpoint_interval_updates=save_interval)
    config["comparison_identity_sha256"] = stable_hash(comparison_identity(config))
    return validate_config(config)


def prepare(output, *, arm=None, num_envs=8192, updates=1000, seed=42, preflight_envs=32,
            preflight_updates=22, save_interval=25):
    if preflight_updates < 22:
        raise ValueError("真实预检至少22次PPO更新，以覆盖528个控制步")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for name in (tuple(ARMS) if arm is None else (arm,)):
        configs = {}
        for kind, count, iterations in (("train", num_envs, updates), ("preflight", preflight_envs, preflight_updates)):
            config = make_config(name, num_envs=count, updates=iterations, seed=seed, run_kind=kind,
                                 endpoint=f"tcp://127.0.0.1:{5591 + tuple(ARMS).index(name)}", save_interval=save_interval)
            path = output / name / f"{kind}_config.json"
            write_json(path, config)
            configs[kind] = str(path)
        identity = comparison_identity(config)
        write_json(output / name / "comparison_identity.json", identity)
        reports[name] = {"configs": configs, "comparison_identity_sha256": stable_hash(identity),
                         "training_started": False, "physical_preflight_passed": False}
    result = {"schema": "UniversityCommonWalkingPreparationV1", "arms": reports, "training_started": False}
    write_json(output / "preparation.json", result)
    return result
