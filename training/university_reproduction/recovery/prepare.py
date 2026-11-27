from __future__ import annotations

from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path

from university_reproduction.common.prepare import (
    ARMS, DIRECTORY, ROOT, digest, record, stable_hash, verified_file, write_json,
)
from university_reproduction.common.physics_contract import contract_for_recovery
from university_reproduction.paths import project_path, physics_versions


ACCEPTED = ROOT / "policy_switching/artifacts/mit_velocity_adaptation_20261124_accepted/recovery_config.json"
SCHEMA = "UniversityRecoveryConfigV2"
TASK_VERSION = "university_recovery.v2"
TASK_FILES = ("contract", "ppo", "success", "physics", "randomization", "inertial_randomization",
              "limit_penalty", "nonwheel_support_penalty", "multi_pose", "pose_path")


def runtime_dependencies():
    return physics_versions()


def source_files():
    paths = []
    for relative in ("university_reproduction/recovery", "university_reproduction/common",
                     "wheelleg_dreamwaq/training/recovery", "policy_switching/training",
                     "dreamwaq_supermimic_official/src/supermimic_isaac"):
        paths.extend((ROOT / relative).glob("*.py"))
    for relative in ("policy_switching/motor_transmission", "wheelleg_dreamwaq/training/wheelleg_dreamwaq"):
        paths.extend((ROOT / relative).rglob("*.py"))
    paths.extend(ROOT / relative for relative in ("policy_switching/contracts.py", "policy_switching/bootstrap.py"))
    paths.extend(DIRECTORY / relative for relative in (
        "recovery/ARCHITECTURE.md", "recovery/INTERFACES.md", "recovery/TGS_RESET_DESIGN_20261125.md",
        "recovery/TGS_RESET_PLAN_20261125.md", "asset_manifest.json", "assets.py", "paths.py"))
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(set(paths))}


def input_files():
    source = json.loads(ACCEPTED.read_text(encoding="utf-8"))
    bank_path = project_path(source["multi_pose"]["bank_path"])
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    paths = [ACCEPTED, bank_path]
    names = [bank["validation_summary_path"], bank["verification_path"]]
    names.extend(row["path"] for row in bank["records"])
    for name in names:
        paths.append(project_path(name, parent=bank_path.parent))
    standing = ROOT / "policy_switching/artifacts/isaac_all_8"
    paths.extend(standing / name for name in ("manifest.json", "parameters.json", "initial_state.json", "transitions.npz"))
    paths.extend((ROOT / "policy_switching/standalone_state.py",
                  ROOT / "wheelleg_dreamwaq/artifacts/phase1_v4/usd-anchor-audit.json",
                  ROOT / "outputs/pace_audit_20261124/fitted_model/mit_velocity_model.json",
                  ROOT / "policy_switching/artifacts/switch_common_nonwheel60_mujoco_all8_20261123_a/models/environment_00/model.xml"))
    return [record(path) for path in paths]


def identity(config):
    manifest = json.loads(verified_file(config["asset_manifest"]).read_text(encoding="utf-8"))
    if not manifest["static_verification_passed"] or not manifest["source_layers_unchanged"]:
        raise ValueError("独立机构资产静态检查未通过")
    for row in manifest["source_layers"]:
        if digest(row["path"]) != row["sha256"]:
            raise ValueError("原USD来源摘要发生改变")
    variant = manifest["variants"][ARMS[config["arm"]][0]]
    asset = verified_file(config["backend_asset"])
    if asset != project_path(variant["asset_path"]) or digest(asset) != variant["sha256"]:
        raise ValueError("起身组资产与独立清单不一致")
    return {"schema": "UniversityRecoveryIdentityV2", "task_version": TASK_VERSION, "arm": config["arm"],
            "implementation": source_files(), "inputs": input_files(),
            "runtime_dependencies": runtime_dependencies(),
            "asset_manifest": config["asset_manifest"], "backend_asset": config["backend_asset"],
            "action_joint_names": ARMS[config["arm"]][2],
            "task": {key: config["legacy"][key] for key in TASK_FILES},
            "world_model": False, "actor_dim": 110, "critic_dim": 34,
            "initialization": "fresh", "source_profile": "workspace_pace_20261124",
            "physics_contract": config["physics_contract"]}


def validate_config(config):
    if config.get("schema") != SCHEMA or config.get("arm") not in ARMS:
        raise ValueError("起身机构配置版本或组无效")
    if set(config) != {"schema", "arm", "num_envs", "seed", "updates", "run_kind", "legacy",
                       "asset_manifest", "backend_asset", "identity_sha256", "physics_contract"}:
        raise ValueError("起身配置字段集合不符")
    expected_contract = contract_for_recovery(config["arm"])
    if (config["physics_contract"] != expected_contract
            or any(type(config["physics_contract"][key]) is not type(value)
                   for key, value in expected_contract.items())):
        raise ValueError("起身求解器或闭链故障处置合同与正式机构配置不同")
    if type(config["num_envs"]) is not int or config["num_envs"] < 8 or config["num_envs"] % 8:
        raise ValueError("起身环境数量必须至少8且可被8整除")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("起身随机种子必须为非负整数")
    if type(config["updates"]) is not int or config["updates"] < 1:
        raise ValueError("起身PPO更新数量必须为正整数")
    if config["run_kind"] not in ("preflight", "capacity", "train"):
        raise ValueError("起身运行身份无效")
    source = json.loads(ACCEPTED.read_text(encoding="utf-8"))
    legacy = config["legacy"]
    interval = legacy["ppo"]["save_interval"]
    if type(interval) is not int or interval < 1:
        raise ValueError("起身存档间隔必须为正整数")
    source["ppo"]["save_interval"] = interval
    if legacy != source or legacy["world_model"] is not False:
        raise ValueError("原起身算法、任务或来源配置发生改变")
    if legacy["initialization"] != {"mode": "fresh", "source_updates": 0}:
        raise ValueError("机构比较必须使用同一全新初始化语义")
    if digest(legacy["multi_pose"]["bank_path"]) != legacy["multi_pose"]["bank_sha256"]:
        raise ValueError("原八姿态文件与旧起身配置不一致")
    if config["identity_sha256"] != stable_hash(identity(config)):
        raise ValueError("起身源码、姿态、PACE或资产身份改变，必须重新准备配置")
    return config


def make_config(arm, *, num_envs=8192, updates=1000, seed=42, run_kind="train", save_interval=100):
    if arm not in ARMS:
        raise ValueError("未知起身机构")
    manifest_path = DIRECTORY / "asset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = {"schema": SCHEMA, "arm": arm, "num_envs": num_envs, "seed": seed,
              "updates": updates, "run_kind": run_kind,
              "legacy": deepcopy(json.loads(ACCEPTED.read_text(encoding="utf-8"))),
              "physics_contract": contract_for_recovery(arm),
              "asset_manifest": record(manifest_path),
              "backend_asset": record(manifest["variants"][ARMS[arm][0]]["asset_path"])}
    config["legacy"]["ppo"]["save_interval"] = save_interval
    config["identity_sha256"] = stable_hash(identity(config))
    return validate_config(config)


def load_config(path):
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))


def prepare(output, *, num_envs=8192, updates=1000, seed=42, save_interval=100):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    result = {"schema": "UniversityRecoveryPreparationV2", "task_version": TASK_VERSION,
              "formal_training_started": False, "arms": {}}
    for arm in ARMS:
        result["arms"][arm] = {}
        for name, count, amount, kind in (("train", num_envs, updates, "train"),
                                          ("preflight", 32, max(22, save_interval + 1), "preflight"),
                                          ("capacity", num_envs, 1, "capacity")):
            config = make_config(arm, num_envs=count, updates=amount, seed=seed, run_kind=kind,
                                 save_interval=save_interval)
            path = output / arm / f"{name}_config.json"
            write_json(path, config)
            result["arms"][arm][name] = record(path)
    write_json(output / "preparation.json", result)
    return result
