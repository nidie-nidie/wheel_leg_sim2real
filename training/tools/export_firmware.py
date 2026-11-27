import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch


TRAINING_ROOT = Path(__file__).resolve().parents[1]
TOOLS_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_ROOT))
SPECIFICATION = importlib.util.spec_from_file_location("training_h723_export_bundle", TOOLS_ROOT / "export_bundle.py")
exporter = importlib.util.module_from_spec(SPECIFICATION)
SPECIFICATION.loader.exec_module(exporter)
ROLES = {(family, task) for family in exporter.FAMILIES for task in exporter.TASKS}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_path(value, base):
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve(strict=True)


def path_key(value):
    return str(value).replace("\\", "/").casefold()


class ArtifactLocations:
    def __init__(self, path=None):
        self.mapping = {}
        self.used = {}
        self.source = None
        if path is not None:
            path = path.resolve(strict=True)
            document = load_json(path)
            exporter.require_equal(document["schema"], "H723ArtifactLocationsV1", "artifact locations schema")
            self.source = exporter.file_record(path)
            for row in document["files"]:
                key = path_key(row["original_path"])
                if key in self.mapping:
                    raise ValueError("Duplicate artifact original path: " + row["original_path"])
                location = resolve_path(row["published_path"], path.parent)
                actual = exporter.file_record(location)
                exporter.require_equal((actual["bytes"], actual["sha256"]), (row["bytes"], row["sha256"]), "published artifact identity")
                self.mapping[key] = (row, actual)

    def record(self, record, base=TRAINING_ROOT):
        key = path_key(record["path"])
        if key in self.mapping:
            original, actual = self.mapping[key]
            exporter.require_equal(actual["sha256"], record["sha256"], "mapped artifact SHA256")
            if "bytes" in record:
                exporter.require_equal(actual["bytes"], record["bytes"], "mapped artifact bytes")
            self.used[key] = {"original_path": original["original_path"], "resolved": actual}
            return deepcopy(actual)
        actual = exporter.file_record(resolve_path(record["path"], base))
        exporter.require_equal(actual["sha256"], record["sha256"], "artifact SHA256")
        if "bytes" in record:
            exporter.require_equal(actual["bytes"], record["bytes"], "artifact bytes")
        return actual

    def resource(self, record):
        return self.record(record, TRAINING_ROOT)


def relocate_source(source, locations, base):
    result = deepcopy(source)
    for name in ("checkpoint", "asset", "pace"):
        result[name] = locations.record(result[name], base)
    result["metadata_records"] = [locations.record(row, base) for row in result["metadata_records"]]
    for name in ("actor", "history", "deployment"):
        result["export"][name] = locations.record(result["export"][name], base)
    return result


def checkpoint_updates(source):
    payload = exporter.frozen_sources._load_checkpoint(source["checkpoint"]["path"])
    value = payload["counters"]["completed_updates"] if source["task"] == "walking" else payload["runner"]["completed_updates"]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("Checkpoint update count must be a positive integer")
    return value


def publication_git():
    root = TRAINING_ROOT.parent
    if not (root / ".git").exists():
        return {"head": None, "dirty": None, "reason": "publication Git metadata is absent in this archive", "historical_training_commit": False}
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=30).stdout.strip()
    status = subprocess.run(["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=normal"], capture_output=True, text=True, check=True, timeout=30).stdout
    return {"head": head, "dirty": bool(status.strip()), "status": status.splitlines(), "historical_training_commit": False}


def imported_source(entry, base, locations):
    if entry["kind"] == "compatible_checkpoint":
        path = resolve_path(entry["source_file"], base)
        envelope = load_json(path)
        exporter.require_equal(envelope["schema"], "H723CompatibleCheckpointSourceV1", "input envelope")
        source = envelope["source"]
        updates = envelope["completed_updates"]
    elif entry["kind"] == "sealed_export":
        path = resolve_path(entry["export_file"], base)
        report = load_json(path)
        exporter.require_equal(report["schema"], "H723ModelExportV1", "sealed export source")
        source = report["source"]
        updates = checkpoint_updates(relocate_source(source, locations, path.parent))
    else:
        raise ValueError("Publication inputs require compatible_checkpoint or sealed_export")
    source = relocate_source(source, locations, path.parent)
    exporter.require_equal((source["arm"], source["task"]), (entry["family"], entry["task"]), "input role")
    return source, updates, exporter.file_record(path)


def unique_records(records):
    result = {}
    for row in records:
        if row["path"] in result:
            exporter.require_equal(result[row["path"]], row, "duplicate source record")
        result[row["path"]] = row
    return list(result.values())


def verify_source_assets(source):
    asset = exporter.verify_record(source["asset"])
    exporter.require_equal(asset["sha256"], source["config"]["backend_asset"]["sha256"], "explicit source asset identity")
    expected = source["config"]["asset_manifest"]
    matches = [row for row in source["metadata_records"] if row["sha256"] == expected["sha256"] and Path(row["path"]).name == Path(expected["path"]).name]
    if not matches:
        raise ValueError("Source requires a sealed configured asset manifest")
    for row in matches:
        manifest = load_json(exporter.verify_record(row)["path"])
        variant = "fudan_training_serial" if source["arm"] == "fudan" else "scut_training_closed_chain"
        exporter.require_equal(manifest["variants"][variant]["sha256"], asset["sha256"], "manifest model asset identity")


def prepare_run(entry, base, directory, locations):
    family, task = entry["family"], entry["task"]
    checkpoint = resolve_path(entry["checkpoint"], base)
    run = resolve_path(entry["run_directory"], base)
    original_export = resolve_path(entry["export_directory"], base)
    payload = exporter.frozen_sources._load_checkpoint(checkpoint)
    checkpoint_record = exporter.file_record(checkpoint)
    sidecar_path = checkpoint.with_suffix(".sha256.json" if task == "walking" else ".json")
    sidecar = load_json(sidecar_path)
    exporter.require_equal((sidecar["file"], sidecar["bytes"], sidecar["sha256"]), (checkpoint.name, checkpoint_record["bytes"], checkpoint_record["sha256"]), "checkpoint sidecar")
    records = [checkpoint_record, exporter.file_record(sidecar_path)]
    if task == "walking":
        exporter.require_equal(payload["schema_version"], "common_walking_checkpoint_v1", "walking checkpoint schema")
        config = deepcopy(payload["config"])
        backend = deepcopy(payload["metadata"]["backend_identity"])
        identity = payload["metadata"]["comparison_identity_sha256"]
        observation = {"input_dim": 125, "frame_dim": 25, "history_length": 5, "layout": "frame_major", "cenet_velocity_source": "same_checkpoint"}
        parameters = payload["modules"]["policy"]
        updates = payload["counters"]["completed_updates"]
    else:
        manifest_path = run / "manifest.json"
        metadata_path = run / "environment/service_metadata.json"
        manifest, metadata = load_json(manifest_path), load_json(metadata_path)
        config = deepcopy(manifest["config"])
        backend = deepcopy(metadata["backend"])
        identity = payload["identity_sha256"]
        exporter.require_equal(exporter.frozen_sources._stable_hash(manifest["identity"]), identity, "recovery manifest identity")
        exporter.require_equal(metadata["identity_sha256"], identity, "recovery service identity")
        observation = deepcopy(config["legacy"]["contract"])
        parameters = payload["runner"]["model_state_dict"]
        updates = payload["runner"]["completed_updates"]
        records.extend(exporter.file_record(path) for path in (manifest_path, metadata_path))
    exporter.require_equal(config["arm"], family, "checkpoint family")
    action = deepcopy(backend["action_contract"])
    asset = locations.resource(config["backend_asset"])
    manifest_record = locations.resource(config["asset_manifest"])
    pace_contract = backend["pace_contract"]
    pace = locations.resource({"path": pace_contract["model_path"], "sha256": pace_contract["model_sha256"]})
    records.extend((asset, manifest_record, pace))
    original_deployment_path = original_export / "deployment.json"
    original_deployment = load_json(original_deployment_path)
    if task == "walking":
        original_history = resolve_path(original_deployment["validation_input"]["file"], original_export)
        expected_history_sha = original_deployment["validation_input"]["sha256"]
        exporter.require_equal(original_deployment["comparison_identity_sha256"], identity, "history training identity")
        exporter.require_equal(original_deployment["action_schema"], action["action_schema"], "history action contract")
    else:
        original_history = resolve_path(entry.get("history_file", "history.npy"), original_export)
        expected_history_sha = original_deployment["history_sha256"]
        exporter.require_equal(original_deployment["identity_sha256"], identity, "history training identity")
        exporter.require_equal(original_deployment["action_contract"], action, "history action contract")
    original_history_record = exporter.file_record(original_history)
    exporter.require_equal(original_history_record["sha256"], expected_history_sha, "real history source SHA256")
    history = np.load(original_history, allow_pickle=False)
    input_dim = 125 if task == "walking" else 110
    if history.shape != (64, input_dim) or history.dtype != np.float32 or not np.isfinite(history).all():
        raise ValueError("Expected sealed real float32 history [64,input_dim]")
    if any(value.dtype != torch.float32 or not torch.isfinite(value).all() for value in parameters.values()):
        raise ValueError("Checkpoint parameters must be finite float32")
    model = exporter.frozen_sources._FrozenPolicy(task).eval().requires_grad_(False)
    model.load_state_dict(parameters, strict=True)
    source = {"schema": "UniversityEvaluationSourceV1", "arm": family, "task": task,
              "checkpoint": checkpoint_record, "config": config, "training_identity_sha256": identity,
              "training_solver": backend["solver"]["solver"], "training_solver_readback": deepcopy(backend["solver"]),
              "original_schema": payload.get("schema_version", payload.get("schema")),
              "action_reference_rad": deepcopy(action["action_reference_rad"]), "action_contract": action,
              "observation_contract": observation, "training_backend_identity": backend,
              "asset": asset, "pace": pace, "metadata_records": [], "verified": False, "still_pending": False,
              "source_verification": "training_checkpoint_and_sealed_real_history", "hardware_verified": False}
    exporter.validate_action(source)
    directory.mkdir(parents=True, exist_ok=False)
    history_path = directory / "history.npy"
    shutil.copyfile(original_history, history_path)
    graph = exporter.InferenceGraph(model, task).eval().requires_grad_(False)
    exporter.require_equal(np.array_equal(exporter.run_rows(model, history), exporter.run_rows(graph, history)), True, "checkpoint inference graph")
    actor_path = directory / "actor.ts"
    torch.jit.trace(graph, torch.from_numpy(history[:1].copy()), check_trace=True).save(str(actor_path))
    actor_record, history_record = exporter.file_record(actor_path), exporter.file_record(history_path)
    origin_checkpoint = original_deployment.get("checkpoint")
    origin_checkpoint_sha = original_deployment.get("checkpoint_sha256")
    if isinstance(origin_checkpoint, dict):
        origin_checkpoint_sha = origin_checkpoint.get("sha256", origin_checkpoint_sha)
    deployment = {"schema": "TrainingCheckpointDeterministicExportV1", "arm": family, "university_arm": family,
                  "completed_updates": updates, "identity_sha256": identity, "comparison_identity_sha256": identity,
                  "checkpoint": checkpoint_record, "actor_sha256": actor_record["sha256"],
                  "observation_reference": action["observation_reference_rad"], "action_schema": action["action_schema"],
                  "action_contract": action, "observation_contract": observation, "history_sha256": history_record["sha256"],
                  "validation_input": {"file": history_path.name, "sha256": history_record["sha256"], "shape": list(history.shape),
                                       "source": "sealed_real_history_from_explicit_run_export"},
                  "history_origin": {"history": original_history_record, "deployment": exporter.file_record(original_deployment_path)},
                  "history_same_checkpoint_confirmed": origin_checkpoint_sha == checkpoint_record["sha256"],
                  "hardware_verified": False}
    deployment_path = directory / "deployment.json"
    exporter.write_json(deployment_path, deployment)
    deployment_record = exporter.file_record(deployment_path)
    source["export"] = {"actor": actor_record, "history": history_record, "deployment": deployment_record, "contract": deployment}
    records.extend((exporter.file_record(original_deployment_path), original_history_record, actor_record, history_record, deployment_record))
    source["metadata_records"] = unique_records(records)
    return source, updates, {"checkpoint": checkpoint_record, "run_directory": str(run), "history_origin": deployment["history_origin"]}


def export_request(args):
    specification_path = (args.request or args.sources).resolve(strict=True)
    specification = load_json(specification_path)
    expected_schema = "H723TrainingFirmwareExportRequestV1" if args.request else "H723ModelSourcesV1"
    exporter.require_equal(specification["schema"], expected_schema, "input specification schema")
    entries = specification["models"]
    roles = [(row["family"], row["task"]) for row in entries]
    if len(roles) != 4 or set(roles) != ROLES:
        raise ValueError("Expected exactly four unique family/task roles")
    locations = ArtifactLocations(args.path_map)
    output = args.output.resolve()
    firmware_root = TRAINING_ROOT.parent / "sim2real_h723"
    if output == firmware_root or output.is_relative_to(firmware_root):
        raise ValueError("Training exports must use an independent output directory")
    output.mkdir(parents=True, exist_ok=False)
    models, provenance = [], []
    for entry in entries:
        role = entry["family"] + "/" + entry["task"]
        directory = output / "sources" / entry["family"] / entry["task"]
        if args.request:
            source, updates, origin = prepare_run(entry, specification_path.parent, directory, locations)
        else:
            source, updates, origin = imported_source(entry, specification_path.parent, locations)
            directory.mkdir(parents=True, exist_ok=False)
        envelope_path = directory / "source.json"
        exporter.write_json(envelope_path, {"schema": "H723CompatibleCheckpointSourceV1", "completed_updates": updates, "source": source})
        verify_source_assets(source)
        verified, _ = exporter.load_compatible_source(envelope_path)
        models.append({"family": entry["family"], "task": entry["task"], "kind": "compatible_checkpoint", "source_file": str(envelope_path)})
        provenance.append({"role": role, "checkpoint": verified["checkpoint"], "completed_updates": updates, "origin": origin,
                           "envelope": exporter.file_record(envelope_path), "historical_training_git_commit": None,
                           "historical_training_git_commit_status": "not_recorded_in_original_checkpoint_source",
                           "training_identity_sha256": verified["training_identity_sha256"]})
    sources_path = output / "sources.json"
    exporter.write_json(sources_path, {"schema": "H723ModelSourcesV1", "models": models})
    bundle = exporter.export_bundle(sources_path, output / "models", args.previous)
    report = {"schema": "H723TrainingFirmwareExportResultV1", "input": exporter.file_record(specification_path),
              "training_root": str(TRAINING_ROOT), "implementation": exporter.file_record(Path(__file__)),
              "strict_exporter": exporter.file_record(TOOLS_ROOT / "export_bundle.py"), "models": provenance,
              "publication_git": publication_git(),
              "artifact_locations": locations.source, "relocated_artifacts": list(locations.used.values()),
              "bundle": exporter.file_record(output / "models/export_bundle.json"),
              "st_verified": False, "firmware_rebuilt": False, "hardware_verified": False}
    exporter.write_json(output / "training_export.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description="从真实大学训练检查点导出独立 H723 模型包，保留控制合同和来源摘要检查")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--request", type=Path, help="H723TrainingFirmwareExportRequestV1，明确四个 checkpoint/run/export 来源")
    group.add_argument("--sources", type=Path, help="H723ModelSourcesV1，四个 compatible_checkpoint 或 sealed_export 来源")
    parser.add_argument("--path-map", type=Path, help="H723ArtifactLocationsV1，仅调整原文件定位且严格核验 bytes/SHA256")
    parser.add_argument("--output", type=Path, required=True, help="全新独立目录")
    parser.add_argument("--previous", type=Path, help="可选：严格核对单个模型替换")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = export_request(args)
    print(json.dumps({"bundle": report["bundle"], "models": [{"role": row["role"], "completed_updates": row["completed_updates"]} for row in report["models"]], "st_verified": False, "hardware_verified": False}, indent=2))


if __name__ == "__main__":
    main()
