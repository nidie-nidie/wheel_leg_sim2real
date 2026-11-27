from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import pickle

import numpy as np
import torch
from torch import nn
from university_reproduction.paths import configured_path, project_path, settings


ROOT = Path(__file__).resolve().parents[2]
RUNS = configured_path("historical_runs", "archives/wheel_leg_rl_runs")
FINAL_SOURCE_EVIDENCE = RUNS / "scut_recovery_final_source_20261126_a/source_evidence.json"
SEQUENCE = RUNS / "university_comparison_20261124_4x1000/training"
RECOVERY = {
    "fudan": RUNS / "university_comparison_20261125_fudan_recovery_retrain_a/training/fudan_recovery",
    "scut": RUNS / "university_comparison_20261125_scut_tgs_reset_a/train",
}
IDENTITIES = {
    ("fudan", "walking"): "60006bcdb2ca1e1e9a8119ec8e1ea061f91a5fd4a353a83556e6aba49ac4c518",
    ("scut", "walking"): "e82d7f6c2be7a00dffff5fa5d2132bbd8d8088e72851e4de1b285791e670ff38",
    ("fudan", "recovery"): "a99653acd3e62519de377157b61044ec5139421d25b33e500fa0a88045c8a6bd",
    ("scut", "recovery"): "9e27dd78e0d75bed8b9fc1abc491ba39c8e493ff637636fb427c78a5f259ade2",
}
CHECKPOINT_HASHES = {
    ("fudan", "walking"): "8b54f4e0d0cc7d197ac9b94d2d72d3724b848f02679eab347fcc02c4a2b42687",
    ("scut", "walking"): "bd3ebab72e0be737f33b256ecd90ad8f6f649f20aa8402ef484517efc9b209ea",
    ("fudan", "recovery"): "df574e28a337664070f3799395b4a6ade83c75ce9a57cc01b91369919d68339a",
}
AXES = {
    "fudan": ["jIO", "jOP", "jAG", "jGH", "jwheel_left", "jwheel_right"],
    "scut": ["jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right"],
}
VIRTUAL_AXES = AXES["fudan"]
PACE_SHA256 = "eed84e538375a41239246503868b5398eb138e020079ce5c2a829d01a284e8b4"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _record(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _digest(path)}


def _equal(actual, expected, name):
    if actual != expected:
        raise ValueError(f"评测来源{name}不一致")


def _stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def _finite(value):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise FloatingPointError("来源检查点包含非有限Tensor")
    elif isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
        if not np.isfinite(value).all():
            raise FloatingPointError("来源检查点包含非有限数组")
    elif isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _finite(item)
    elif isinstance(value, (float, np.floating)) and not math.isfinite(value):
        raise FloatingPointError("来源检查点包含非有限标量")


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # 原行走检查点的NumPy 2 RNG数组需要在Isaac的NumPy 1运行时读取。
        if int(np.__version__.split(".")[0]) < 2 and module.startswith("numpy._core"):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


class _CheckpointPickle:
    Unpickler = _CheckpointUnpickler
    Pickler = pickle.Pickler
    load = staticmethod(pickle.load)
    loads = staticmethod(pickle.loads)
    dump = staticmethod(pickle.dump)
    dumps = staticmethod(pickle.dumps)


def _load_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=False,
                         pickle_module=_CheckpointPickle)
    _finite(payload)
    return payload


def _check_sealed(root, completion, path):
    path = Path(path).resolve(strict=True)
    rows = [row for row in completion["files"] if (root / row["path"]).resolve() == path]
    if len(rows) != 1:
        raise ValueError(f"实际完成记录未唯一封存来源文件：{path}")
    row = rows[0]
    actual = _record(path)
    _equal((actual["bytes"], actual["sha256"]), (row["bytes"], row["sha256"]), path.name)
    return actual


def _check_action(arm, action):
    _equal(action["axis_names"], AXES[arm], "实际动作轴")
    _equal(action["observation_axis_names"], VIRTUAL_AXES, "观测轴")
    _equal(action["target_types"], ["position_rad"] * 4 + ["velocity_rad_s"] * 2, "目标单位")
    _equal(action["wheel_signs"], [1.0, -1.0], "轮方向")
    for name, value in (("leg_action_scale_rad", .35), ("wheel_action_scale_rad_s", 25.),
                        ("raw_action_clipped", False), ("virtual_target_inverse", False),
                        ("jacobian_transpose_actuation", False)):
        _equal(action[name], value, name)
    schema = action["action_schema"]
    _equal(schema["joint_names"], AXES[arm], "动作schema轴")
    _equal(schema["reference_rad"], action["action_reference_rad"], "动作参考角")
    _equal(schema["scales"], [.35] * 4 + [25.] * 2, "动作尺度")
    if len(action["action_reference_rad"]) != 4 or len(action["observation_reference_rad"]) != 4:
        raise ValueError("动作或观测参考角必须为四轴")
    _finite(action)


def _check_backend(arm, config, backend, action):
    _check_action(arm, action)
    asset = _record(ROOT / config["backend_asset"]["path"])
    _equal(asset["sha256"], config["backend_asset"]["sha256"], "配置资产")
    _equal(asset["sha256"], backend["asset"]["sha256"], "物理资产")
    _equal(asset["sha256"], action["asset_sha256"], "动作资产")
    manifest = _record(ROOT / config["asset_manifest"]["path"])
    _equal(manifest["sha256"], config["asset_manifest"]["sha256"], "资产清单")
    pace_contract = backend["pace_contract"]
    pace = _record(ROOT / pace_contract["model_path"])
    _equal(pace["sha256"], PACE_SHA256, "冻结PACE")
    _equal(pace["sha256"], pace_contract["model_sha256"], "物理PACE")
    solver = backend["solver"]
    expected_solver = "TGS" if arm == "scut" and config.get("schema") == "UniversityRecoveryConfigV2" else "PGS"
    _equal((solver["solver"], solver["position_iterations"], solver["velocity_iterations"],
            solver["checked_environments"]), (expected_solver, 96, 4, 8192), "实际求解器")
    _equal((backend["physics_dt"], backend["dt"], backend["decimation"]), (.005, .02, 4), "物理控制时序")
    _equal((backend["geometry"]["body_count"], backend["geometry"]["loop_count"]),
           (7, 0) if arm == "fudan" else (27, 4), "机构几何")
    return asset, manifest, pace, solver


def _metadata(arm, task, require_complete):
    if settings().get("evaluation_source_mode", "published") == "published":
        return _published_metadata(arm, task)
    if (arm, task) not in IDENTITIES:
        raise ValueError("评测来源仅接受fudan/scut与walking/recovery")
    identity = IDENTITIES[arm, task]
    walking = task == "walking"
    root = SEQUENCE / ("01_fudan_walking" if arm == "fudan" else "02_scut_walking") if walking else RECOVERY[arm]
    checkpoint = root / "learner/checkpoints/final.pt" if walking else root / "checkpoint_001000.pt"
    completion_path = root / "learner/learner_completion.json" if walking else root / "completion.json"
    independent_final = ((arm, task) == ("scut", "recovery")
                         and not completion_path.exists() and FINAL_SOURCE_EVIDENCE.exists())
    if independent_final:
        completion_path = FINAL_SOURCE_EVIDENCE
    if not completion_path.is_file() or not checkpoint.is_file():
        if (arm, task) != ("scut", "recovery") or require_complete:
            raise FileNotFoundError(f"最终1000次模型及实际完工记录尚未齐全：{root}")
        manifest = _read(root / "manifest.json")
        _equal(manifest["config"]["identity_sha256"], identity, "待完成训练身份")
        return {"schema": "UniversityEvaluationSourceV1", "arm": arm, "task": task,
                "checkpoint": {"path": str(checkpoint), "bytes": None, "sha256": None},
                "config": manifest["config"], "training_identity_sha256": identity,
                "training_solver": "TGS", "action_reference_rad": None,
                "action_contract": None, "export": None, "verified": False,
                "still_pending": True, "pending_reason": "等待正式1000次检查点及完成记录"}
    completion = _read(completion_path)
    sidecar_path = checkpoint.with_suffix(".sha256.json" if walking else ".json")
    sidecar = _read(sidecar_path)
    checkpoint_record = _record(checkpoint)
    _equal((sidecar["file"], sidecar["bytes"], sidecar["sha256"]),
           (checkpoint.name, checkpoint_record["bytes"], checkpoint_record["sha256"]), "检查点摘要")
    if (arm, task) in CHECKPOINT_HASHES:
        _equal(checkpoint_record["sha256"], CHECKPOINT_HASHES[arm, task], "既有最终检查点")
    records = [_record(completion_path), _record(sidecar_path)]
    if walking:
        execution_path = root / "execution.json"
        execution = _read(execution_path)
        _equal((execution["completed"], execution["physics_exit_code"], execution["learner_exit_code"]),
               (True, 0, 0), "行走进程完成")
        _equal(execution["completion"], completion, "行走完成引用")
        _equal((completion["completed_updates"], completion["new_completed_updates"], completion["world_model"]),
               (1000, 1000, False), "行走完成计数")
        _equal(completion["control_steps"], 24000, "行走控制步数")
        _equal(Path(completion["checkpoint"]).resolve(), checkpoint.resolve(), "行走最终模型引用")
        _equal(completion["checkpoint_sha256"], checkpoint_record["sha256"], "行走最终模型SHA")
        metadata_path = root / "physics/ready.json"
        metadata = _read(metadata_path)["metadata"]
        _equal((metadata["frame_dim"], metadata["critic_dim"], metadata["action_dim"],
                metadata["train_world_model"]), (25, 79, 6, False), "行走物理观测接口")
        config_path = ROOT / f"university_reproduction/runs/sequence_configs_20261124/walking/{arm}/train_config.json"
        config = _read(config_path)
        backend = metadata["backend_identity"]
        action = backend["action_contract"]
        deployment_root = root / "learner/export_final"
        original_schema = "common_walking_checkpoint_v1"
        records.extend(_record(path) for path in (execution_path, metadata_path, config_path))
    else:
        version = 1 if arm == "fudan" else 2
        manifest_path = root / "manifest.json"
        manifest = _read(manifest_path)
        config = manifest["config"]
        _equal(manifest["schema"], f"UniversityRecoveryRunV{version}", "起身运行版本")
        _equal(config["schema"], f"UniversityRecoveryConfigV{version}", "起身配置版本")
        _equal(_stable_hash(manifest["identity"]), identity, "历史来源身份")
        expected_schema = "UniversityRecoveryFinalSourceEvidenceV1" if independent_final else f"UniversityRecoveryCompletionV{version}"
        _equal((completion["schema"], completion["completed"], completion["start_updates"],
                completion["completed_updates"], completion["new_updates"]),
               (expected_schema, True, 0, 1000, 1000), "起身最终来源记录")
        if independent_final:
            _equal((completion["training_updates_complete"], completion["training_completion_present"],
                    completion["original_export_gate_passed"], completion["same_device_export_verified"]),
                   (True, False, False, True), "独立后处理状态")
            failure_path = root / "failure.json"
            _equal(_read(failure_path), completion["original_failure"], "原导出失败证据")
            records.append(_check_sealed(root, completion, failure_path))
            records.extend(_check_sealed(root, completion, row["path"]) for row in completion["files"])
        _equal((completion["arm"], completion["identity_sha256"], completion["num_envs"],
                completion["mode"], completion["finite_losses"], completion["formal_training_started"]),
               (arm, identity, 8192, "train", True, True), "起身正式完成身份")
        matching = [row for row in completion["checkpoints"] if row["file"] == checkpoint.name]
        _equal(matching, [sidecar], "起身最终检查点引用")
        _equal((sidecar["updates"], sidecar["arm"], sidecar["identity_sha256"]), (1000, arm, identity), "起身摘要身份")
        metadata_path = root / "environment/service_metadata.json"
        metadata = _read(metadata_path)
        _equal((metadata["actor_input_dim"], metadata["frame_dim"], metadata["critic_dim"],
                metadata["action_dim"], metadata["history_length"]), (110, 22, 34, 6, 5), "起身观测接口")
        backend = metadata["backend"]
        action = metadata["action_contract"]
        _equal(action, completion["action_contract"] if independent_final else completion["final_audit"]["action_contract"], "起身最终动作合同")
        _equal(config["legacy"]["world_model"], False, "起身世界模型")
        _equal(metadata["train_world_model"], False, "起身物理世界模型")
        if version == 2:
            _equal(sidecar["schema"], "UniversityRecoveryCheckpointRecordV2", "起身摘要版本")
            _equal(sidecar["physics_contract"], config["physics_contract"], "起身摘要物理合同")
            _equal(completion["physics_contract"], config["physics_contract"], "起身完成物理合同")
            _equal(completion["task_version"], "university_recovery.v2", "起身任务版本")
        deployment_root = Path(completion["export_directory"]) if independent_final else root / "export"
        original_schema = f"UniversityRecoveryCheckpointV{version}"
        records.extend(_check_sealed(root, completion, path) for path in (manifest_path, metadata_path, checkpoint, sidecar_path))
    _equal((config["arm"], config["num_envs"], config["seed"], config["updates"]), (arm, 8192, 42, 1000), "训练配置")
    _equal(config["run_kind"], "train", "正式运行配置")
    _equal(config["comparison_identity_sha256"] if walking else config["identity_sha256"], identity, "训练身份")
    _equal(metadata["comparison_identity_sha256"] if walking else metadata["identity_sha256"], identity, "物理身份")
    _equal(completion["real_transitions"], 8192 * 24 * 1000, "真实转移计数")
    asset, asset_manifest, pace, solver = _check_backend(arm, config, backend, action)
    records.extend((asset, asset_manifest, pace))
    deployment_path = deployment_root / "deployment.json"
    deployment = _read(deployment_path)
    _equal(deployment["comparison_identity_sha256"] if walking else deployment["identity_sha256"], identity, "导出身份")
    _equal(deployment["university_arm"] if walking else deployment["arm"], arm, "导出机构")
    if walking:
        _equal(deployment, completion["export"], "行走完成导出引用")
        _equal(deployment["completed_updates"], 1000, "导出更新计数")
        _equal(deployment["action_schema"], action["action_schema"], "导出动作")
        _equal(deployment["observation_reference"], action["observation_reference_rad"], "导出观测参考")
        actor_path = deployment_root / "actor.ts"
        history_path = deployment_root / deployment["validation_input"]["file"]
        history_sha = deployment["validation_input"]["sha256"]
        _equal((deployment["validation_input"]["source"], deployment["validation_input"]["shape"]),
               ("latest_real_physics_five_frame_history", [64, 125]), "行走真实历史来源")
        observation_contract = {"input_dim": 125, "frame_dim": 25, "history_length": 5,
                                "layout": "frame_major", "cenet_velocity_source": "same_checkpoint"}
    else:
        _equal(deployment["action_contract"], action, "导出动作")
        _equal(deployment["observation_contract"], config["legacy"]["contract"], "导出观测")
        _equal((deployment["input_dim"], deployment["output_dim"], deployment["critic_required"],
                deployment["world_model_required"]), (110, 6, False, False), "起身导出接口")
        actor_path, history_path = deployment_root / "actor.pt", deployment_root / "history.npy"
        history_sha = deployment["history_sha256"]
        observation_contract = deepcopy(config["legacy"]["contract"])
    actor_record, history_record = _record(actor_path), _record(history_path)
    _equal(actor_record["sha256"], deployment["actor_sha256"], "导出模型SHA")
    _equal(history_record["sha256"], history_sha, "真实历史SHA")
    export_records = [_record(deployment_path), actor_record, history_record]
    if not walking:
        for row in export_records:
            _check_sealed(root, completion, row["path"])
    records.extend(export_records)
    return {"schema": "UniversityEvaluationSourceV1", "arm": arm, "task": task,
            "checkpoint": checkpoint_record, "config": config, "training_identity_sha256": identity,
            "training_solver": solver["solver"], "training_solver_readback": solver,
            "original_schema": original_schema, "action_reference_rad": action["action_reference_rad"],
            "action_contract": action, "observation_contract": observation_contract,
            "training_backend_identity": backend, "asset": asset, "pace": pace,
            "export": {"actor": actor_record, "history": history_record,
                       "deployment": export_records[0], "contract": deployment},
            "metadata_records": records, "verified": False, "still_pending": False,
            "source_verification": "independent_final_checkpoint_original_export_gate_failed" if independent_final else "original_completion"}


def _published_metadata(arm, task):
    if (arm, task) not in IDENTITIES:
        raise ValueError("未知封存策略组")
    index = configured_path("evaluation_sources", "provenance/evaluation_inputs/sources.json")
    locations_path = configured_path("evaluation_artifact_locations", "provenance/evaluation_inputs/artifact_locations.json")
    document, locations = _read(index), _read(locations_path)
    _equal(document["schema"], "H723ModelSourcesV1", "封存来源索引")
    _equal(locations["schema"], "H723ArtifactLocationsV1", "封存定位表")
    rows = [row for row in document["models"] if (row["family"], row["task"]) == (arm, task)]
    if len(rows) != 1 or rows[0]["kind"] != "compatible_checkpoint":
        raise ValueError("封存来源必须唯一指定 compatible_checkpoint")
    envelope_path = project_path(rows[0]["source_file"], parent=index.parent)
    envelope = _read(envelope_path)
    _equal((envelope["schema"], envelope["completed_updates"]),
           ("H723CompatibleCheckpointSourceV1", 1000), "封存来源版本与更新")
    source = deepcopy(envelope["source"])
    mapping = {}
    for row in locations["files"]:
        key = row["original_path"].replace("\\", "/").casefold()
        if key in mapping:
            raise ValueError("封存定位表重复原路径")
        mapping[key] = row

    def resolve(record):
        key = record["path"].replace("\\", "/").casefold()
        row = mapping.get(key)
        if row is None:
            raise FileNotFoundError(f"封存定位表缺少实际依赖：{record['path']}")
        actual = _record(project_path(row["published_path"], parent=locations_path.parent))
        _equal((actual["bytes"], actual["sha256"]), (row["bytes"], row["sha256"]), "封存定位摘要")
        _equal(actual["sha256"], record["sha256"], "原来源SHA")
        if "bytes" in record:
            _equal(actual["bytes"], record["bytes"], "原来源大小")
        return actual

    for name in ("checkpoint", "asset", "pace"):
        source[name] = resolve(source[name])
    historical = {row["original_path"].replace("\\", "/").casefold(): row
                  for row in locations.get("historical_references_not_published", [])}
    metadata, omitted = [], []
    for row in source["metadata_records"]:
        key = row["path"].replace("\\", "/").casefold()
        if key in historical:
            reference = historical[key]
            _equal((row["bytes"], row["sha256"]),
                   (reference["bytes"], reference["sha256"]), "未发布历史摘要")
            if reference["reason"] != "historical_intermediate_weight_not_published":
                raise ValueError("不允许忽略实际评测依赖")
            omitted.append(deepcopy(row))
        else:
            metadata.append(resolve(row))
    source["metadata_records"] = metadata
    source["historical_metadata_references_not_loaded"] = omitted
    source["publication_verification_scope"] = "required_original_evaluation_evidence_and_four_final_weights_not_full_training_closure"
    for name in ("actor", "history", "deployment"):
        source["export"][name] = resolve(source["export"][name])
    _equal((source["schema"], source["arm"], source["task"], source["still_pending"]),
           ("UniversityEvaluationSourceV1", arm, task, False), "封存来源角色")
    _equal(source["training_identity_sha256"], IDENTITIES[arm, task], "历史训练身份")
    expected_checkpoint = CHECKPOINT_HASHES.get((arm, task),
        "0893242eecd989c5e8d5b44dad1ce58edcc1e37cc2200fdf59cf051f57edbbab")
    _equal(source["checkpoint"]["sha256"], expected_checkpoint, "四份冻结最终权重")
    config, backend, action = source["config"], source["training_backend_identity"], source["action_contract"]
    _equal((config["arm"], config["num_envs"], config["seed"], config["updates"], config["run_kind"]),
           (arm, 8192, 42, 1000, "train"), "原正式配置")
    asset, manifest, pace, solver = _check_backend(arm, config, backend, action)
    _equal((source["asset"]["sha256"], source["pace"]["sha256"]),
           (asset["sha256"], pace["sha256"]), "原配置资产与PACE")

    def sealed(name):
        matches = list({row["path"]: row for row in source["metadata_records"]
                        if Path(row["path"]).name == name}.values())
        if len(matches) != 1:
            raise ValueError(f"封存来源必须唯一包含{name}")
        return _read(matches[0]["path"])

    if task == "walking":
        complete = sealed("learner_completion.json")
        execution = sealed("execution.json")
        _equal((execution["completed"], execution["physics_exit_code"], execution["learner_exit_code"]),
               (True, 0, 0), "原行走真实进程完成")
        _equal(execution["completion"], complete, "原行走完成记录")
        _equal((complete["completed_updates"], complete["new_completed_updates"], complete["control_steps"], complete["world_model"]),
               (1000, 1000, 24000, False), "原行走完成计数")
        _equal(complete["checkpoint_sha256"], source["checkpoint"]["sha256"], "原行走完成模型SHA")
        metadata = sealed("ready.json")["metadata"]
        _equal(metadata["backend_identity"], backend, "原行走后端")
    else:
        original = sealed("manifest.json")
        _equal(original["config"], config, "原起身配置")
        _equal(_stable_hash(original["identity"]), source["training_identity_sha256"], "原起身身份清单")
        independent = source["source_verification"] == "independent_final_checkpoint_original_export_gate_failed"
        complete = sealed("source_evidence.json" if independent else "completion.json")
        _equal((complete["completed"], complete["start_updates"], complete["completed_updates"], complete["new_updates"],
                complete["num_envs"], complete["mode"], complete["finite_losses"], complete["formal_training_started"]),
               (True, 0, 1000, 1000, 8192, "train", True, True), "原起身完成事实")
        if independent:
            _equal((complete["training_updates_complete"], complete["training_completion_present"],
                    complete["original_export_gate_passed"], complete["same_device_export_verified"]),
                   (True, False, False, True), "原独立后处理事实")
            _equal(sealed("failure.json"), complete["original_failure"], "原导出失败记录")
        metadata = sealed("service_metadata.json")
        _equal(metadata["backend"], backend, "原起身后端")
        _equal(metadata["action_contract"], action, "原起身动作")
    _equal(complete["real_transitions"], 8192 * 24 * 1000, "原真实采样量")
    deployment = _read(source["export"]["deployment"]["path"])
    _equal(deployment, source["export"]["contract"], "原导出合同")
    _equal(deployment["actor_sha256"], source["export"]["actor"]["sha256"], "原导出ActorSHA")
    _equal(deployment["validation_input"]["sha256"] if task == "walking" else deployment["history_sha256"],
           source["export"]["history"]["sha256"], "原真实历史SHA")
    source["verified"] = False
    source.pop("model_verification", None)
    source["published_source_index"] = _record(index)
    source["published_source_envelope"] = _record(envelope_path)
    source["published_artifact_locations"] = _record(locations_path)
    return source


def _mlp(widths):
    layers = []
    for index, (input_dim, output_dim) in enumerate(zip(widths[:-1], widths[1:])):
        layers.append(nn.Linear(input_dim, output_dim))
        if index < len(widths) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class _FrozenPolicy(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task
        self.input_dim = 125 if task == "walking" else 110
        if task == "walking":
            self.cenet = nn.Module()
            self.cenet.encoder = _mlp((125, 128, 64, 35))
            self.cenet.decoder = _mlp((25, 64, 128, 16))
            self.actor = _mlp((44, 256, 128, 64, 6))
        else:
            self.log_std = nn.Parameter(torch.zeros(6))
            self.actor = _mlp((110, 256, 128, 64, 6))
            self.critic = _mlp((34, 256, 128, 64, 1))

    @torch.inference_mode()
    def forward(self, history):
        if (history.ndim != 2 or history.shape[1] != self.input_dim or history.dtype != torch.float32
                or not torch.isfinite(history).all()):
            raise ValueError(f"评测策略输入必须为有限float32[N,{self.input_dim}]")
        if self.task == "walking":
            encoded = self.cenet.encoder(history)
            action = self.actor(torch.cat((history[:, -25:], encoded[:, :19]), dim=-1))
        else:
            action = self.actor(history)
        if not torch.isfinite(action).all():
            raise FloatingPointError("评测策略输出非有限")
        return action


def _policy(source, device):
    payload = _load_checkpoint(source["checkpoint"]["path"])
    task, arm = source["task"], source["arm"]
    config, identity = source["config"], source["training_identity_sha256"]
    if task == "walking":
        _equal((payload["schema_version"], payload["protocol"], payload["world_model"],
                payload["pending_rollout_steps"], payload["replay_saved"]),
               (source["original_schema"], "common_walking_v1", False, 0, False), "行走payload")
        _equal(payload["config"], config, "检查点原配置")
        _equal(payload["counters"]["completed_updates"], 1000, "检查点行走更新计数")
        _equal(payload["metadata"]["comparison_identity_sha256"], identity, "检查点行走身份")
        _equal(payload["metadata"]["backend_identity"], source["training_backend_identity"], "检查点物理合同")
        parameters = payload["modules"]["policy"]
    else:
        _equal((payload["schema"], payload["arm"], payload["identity_sha256"], payload["num_envs"],
                payload["seed"], payload["runner"]["completed_updates"]),
               (source["original_schema"], arm, identity, 8192, 42, 1000), "起身payload")
        if source["original_schema"].endswith("V2"):
            _equal(payload["task_version"], "university_recovery.v2", "起身payload任务")
            _equal(payload["physics_contract"], config["physics_contract"], "起身payload物理合同")
            guarded = payload["runner"]["guarded_learning"]
            _equal(guarded["rollouts"], 1000, "过滤学习更新数")
            totals = guarded["totals"]
            _equal(totals["learning_valid_count"] + totals["learning_excluded_count"], 196608000, "过滤学习总数")
        parameters = payload["runner"]["model_state_dict"]
        sidecar = _read(Path(source["checkpoint"]["path"]).with_suffix(".json"))
        model_hash = hashlib.sha256()
        for name, tensor in sorted(parameters.items()):
            model_hash.update(name.encode("utf-8"))
            model_hash.update(tensor.cpu().contiguous().numpy().tobytes())
        _equal(model_hash.hexdigest(), sidecar["model_sha256"], "起身参数摘要")
    if any(tensor.dtype != torch.float32 for tensor in parameters.values()):
        raise TypeError("来源网络参数必须保持float32")
    model = _FrozenPolicy(task)
    model.load_state_dict(parameters, strict=True)
    model.requires_grad_(False).eval().to(device)
    history = np.load(source["export"]["history"]["path"], allow_pickle=False)
    if history.shape != (64, model.input_dim) or history.dtype != np.float32 or not np.isfinite(history).all():
        raise ValueError("导出验证历史必须为64条实际有限float32五帧历史")
    exported = torch.jit.load(source["export"]["actor"]["path"], map_location=device).eval()
    inputs = torch.as_tensor(history, device=device)
    with torch.inference_mode():
        expected, actual = exported(inputs), model(inputs)
    if expected.shape != (64, 6) or expected.dtype != torch.float32 or not torch.isfinite(expected).all():
        raise ValueError("封存导出输出合同不符")
    error = float((expected - actual).abs().max())
    if error > 1e-6:
        raise ValueError(f"检查点网络与封存导出真实历史推理差异{error}超过1e-6")
    report = {"strict_parameter_load": True, "finite_checkpoint": True,
              "parameter_tensors": len(parameters), "real_history_samples": len(history),
              "checkpoint_export_max_abs_error": error, "device": str(device),
              "numpy_runtime": np.__version__, "torch_runtime": torch.__version__,
              "numpy_pickle_compatibility": "explicit_numpy_core_namespace_mapping"}
    return model, report


def prepare_source(arm, task, require_complete=True):
    source = _metadata(arm, task, require_complete)
    if source["still_pending"]:
        return source
    _, verification = _policy(source, "cpu")
    source.update(verified=True, model_verification=verification)
    return source


def load_policy(source, device="cpu"):
    if source.get("verified") is not True or source.get("still_pending") is not False:
        raise ValueError("策略加载需要已完成且独立核验的最终来源")
    actual = _metadata(source["arm"], source["task"], True)
    for name, value in actual.items():
        if name != "verified":
            _equal(source.get(name), value, "已准备来源" + name)
    model, _ = _policy(actual, device)
    return model


def main():
    parser = argparse.ArgumentParser(description="只读核对大学对照实验最终模型")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sources = [prepare_source(arm, task, require_complete=False)
               for arm in ("fudan", "scut") for task in ("walking", "recovery")]
    for source in sources:
        if source["verified"]:
            load_policy(source)
    report = {"schema": "UniversityEvaluationSourceVerificationV1", "sources": sources,
              "verified": sum(source["verified"] for source in sources),
              "pending": sum(source["still_pending"] for source in sources),
              "isaac_started": False, "training_modified": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("schema", "verified", "pending", "isaac_started")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
