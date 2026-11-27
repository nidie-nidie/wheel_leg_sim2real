import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil


TRAINING_ROOT = Path(__file__).resolve().parents[1]
ROLES = (("fudan", "walking"), ("fudan", "recovery"), ("scut", "walking"), ("scut", "recovery"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(path):
    path = path.resolve(strict=True)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def published_record(path, base):
    result = record(path)
    result["path"] = Path(os.path.relpath(path, base)).as_posix()
    return result


def pack(exports, output, checkpoints):
    output.mkdir(parents=True, exist_ok=False)
    locations, receipts, sources = {}, [], []
    reusable = {}

    def add(original, preferred=None, alias=None):
        path = Path(original["path"]).resolve(strict=True)
        actual = record(path)
        if (actual["bytes"], actual["sha256"]) != (original["bytes"], original["sha256"]):
            raise ValueError("Original sealed artifact changed: " + str(path))
        destination = preferred or reusable.get(actual["sha256"]) or output / "files" / actual["sha256"] / path.name
        if preferred is None and actual["sha256"] not in reusable:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copyfile(path, destination)
        copied = record(destination)
        if (copied["bytes"], copied["sha256"]) != (actual["bytes"], actual["sha256"]):
            raise ValueError("Published artifact differs: " + str(destination))
        row = {"original_path": alias or original["path"], "published_path": Path(os.path.relpath(destination, output)).as_posix(),
               "bytes": actual["bytes"], "sha256": actual["sha256"]}
        key = row["original_path"].replace("\\", "/").casefold()
        if key in locations and locations[key] != row:
            raise ValueError("Ambiguous artifact location: " + row["original_path"])
        locations[key] = row
        return copied

    for family, task in ROLES:
        export_path = exports / family / task / "export.json"
        exported = read_json(export_path)
        if (exported["schema"], exported["family"], exported["task"]) != ("H723ModelExportV1", family, task):
            raise ValueError("Export role identity differs")
        source = deepcopy(exported["source"])
        for item in (source["config"]["backend_asset"], source["config"]["asset_manifest"],
                     {"path": source["training_backend_identity"]["pace_contract"]["model_path"], "sha256": source["pace"]["sha256"]}):
            candidate = TRAINING_ROOT / item["path"]
            if candidate.is_file() and digest(candidate) == item["sha256"]:
                reusable[item["sha256"]] = candidate
        original_checkpoint = Path(source["checkpoint"]["path"])
        checkpoint = checkpoints / family / task / original_checkpoint.name
        add(source["checkpoint"], checkpoint)
        suffix = ".sha256.json" if task == "walking" else ".json"
        original_sidecar = original_checkpoint.with_suffix(suffix)
        sidecar = checkpoint.with_suffix(suffix)
        add(record(original_sidecar), sidecar)
        sealed = [source["asset"], source["pace"], *source["metadata_records"]]
        sealed.extend(source["export"][name] for name in ("actor", "history", "deployment"))
        for item in sealed:
            original = Path(item["path"])
            preferred = checkpoint if original.resolve() == original_checkpoint.resolve() else sidecar if original.resolve() == original_sidecar.resolve() else None
            add(item, preferred)
        for input_record in (source["config"]["asset_manifest"], source["config"]["backend_asset"],
                             {"path": source["training_backend_identity"]["pace_contract"]["model_path"], "sha256": source["pace"]["sha256"]}):
            matches = [row for row in sealed if row["sha256"] == input_record["sha256"]]
            if not matches:
                raise ValueError("Missing declared model asset: " + input_record["path"])
            add(matches[0], alias=input_record["path"])
        envelope_path = output / family / task / "source.json"
        updates = source.get("deployment_import", {}).get("completed_updates", source["export"]["contract"].get("completed_updates", 1000))
        if updates != 1000:
            raise ValueError("Frozen publication source must explicitly identify 1000 completed updates")
        write_json(envelope_path, {"schema": "H723CompatibleCheckpointSourceV1", "completed_updates": updates, "source": source})
        sources.append({"family": family, "task": task, "kind": "compatible_checkpoint", "source_file": envelope_path.relative_to(output).as_posix()})
        receipts.append({"family": family, "task": task, "original_export": record(export_path), "checkpoint": published_record(checkpoint, output),
                         "envelope": published_record(envelope_path, output), "history_origin": source["export"]["history"], "hardware_verified": False})
    write_json(output / "artifact_locations.json", {"schema": "H723ArtifactLocationsV1", "files": list(locations.values())})
    write_json(output / "sources.json", {"schema": "H723ModelSourcesV1", "models": sources})
    write_json(output / "pack_manifest.json", {"schema": "H723PublishedExportInputsV1", "models": receipts,
                                             "path_base": "manifest_directory", "artifact_count": len(locations), "published_locations": published_record(output / "artifact_locations.json", output),
                                             "sources": published_record(output / "sources.json", output), "source_files_preserved": True,
                                             "hardware_verified": False, "implementation": published_record(Path(__file__), output)})
    return len(locations)


def main():
    parser = argparse.ArgumentParser(description="按原字节封存四模型导出输入；检查点与原basename sidecar需已保存")
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, default=TRAINING_ROOT / "checkpoints/frozen_20261127")
    args = parser.parse_args()
    count = pack(args.exports.resolve(strict=True), args.output.resolve(), args.checkpoints.resolve(strict=True))
    print(json.dumps({"artifact_count": count, "output": str(args.output.resolve())}))


if __name__ == "__main__":
    main()
