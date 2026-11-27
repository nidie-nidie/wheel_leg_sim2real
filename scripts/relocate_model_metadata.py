import argparse
import hashlib
import json
from pathlib import Path


CURRENT_MODELS = (Path("models/export_20261127_d"), Path("models/st_build_20261127_c"))
IDENTITY_NAMES = {"ai_manifest.json", "export_bundle.json", "bundle.json", "build.json", "export.json"}


def file_record(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class MetadataRelocator:
    def __init__(self, source, project):
        self.source = source.resolve(strict=True)
        self.project = project.resolve(strict=True)
        if self.project == self.source or self.project.is_relative_to(self.source):
            raise ValueError("Publication project must be separate from the source project")
        if self.project.name != "sim2real_h723":
            raise ValueError("Keep the sim2real_h723 directory name for workspace-relative paths")
        self.before = {}
        self.active = set()
        self.finished = set()
        self.relocated = 0
        self.historical = set()
        self.changed = []

    def local_path(self, value):
        if not isinstance(value, str):
            return None
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = self.source.parent / candidate
        candidate = candidate.resolve()
        if not candidate.is_relative_to(self.source):
            return None
        return self.project / candidate.relative_to(self.source)

    def required(self, path):
        relative = path.relative_to(self.project)
        return any(relative.is_relative_to(folder) for folder in CURRENT_MODELS)

    def original_record(self, path):
        if path not in self.before:
            self.before[path] = file_record(path)
        return self.before[path]

    def validate_original(self, path, record):
        actual = self.original_record(path)
        if record["bytes"] != actual["bytes"] or record["sha256"] != actual["sha256"]:
            raise ValueError("Copied dependency does not match its sealed identity: " + str(path))

    def identity(self, path):
        return path.suffix.lower() == ".json" and path.name in IDENTITY_NAMES

    def transform(self, value):
        if isinstance(value, list):
            return [self.transform(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {name: self.transform(item) for name, item in value.items()}
        if {"path", "bytes", "sha256"}.issubset(result) and isinstance(result["path"], str):
            local = self.local_path(result["path"])
            if local is None or not local.is_file():
                if local is not None and self.required(local):
                    raise FileNotFoundError("Missing current model dependency: " + str(local))
                self.historical.add(result["path"])
                return result
            self.validate_original(local, result)
            if self.identity(local):
                self.process(local)
            result.update(path=local.relative_to(self.project.parent).as_posix(), **file_record(local))
            self.relocated += 1
        # AI 清单的文件摘要使用路径作字典键，内容与普通文件记录一致检查。
        if isinstance(result.get("sha256"), dict):
            hashes = {}
            for name, digest in result["sha256"].items():
                local = self.local_path(name)
                if local is None or not local.is_file():
                    raise FileNotFoundError("Missing sealed AI runtime/source dependency: " + name)
                if self.original_record(local)["sha256"] != digest:
                    raise ValueError("Copied AI runtime/source identity mismatch: " + name)
                if self.identity(local):
                    self.process(local)
                hashes[local.relative_to(self.project.parent).as_posix()] = file_record(local)["sha256"]
            result["sha256"] = hashes
        return result

    def process(self, path):
        path = path.resolve(strict=True)
        if path in self.finished:
            return
        if path in self.active:
            raise ValueError("Cyclic sealed JSON dependency: " + str(path))
        if not path.is_relative_to(self.project) or not self.identity(path):
            raise ValueError("Refusing to modify a file outside publication model metadata: " + str(path))
        self.active.add(path)
        original = self.original_record(path)
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        transformed = self.transform(data)
        encoded = (json.dumps(transformed, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        if encoded != path.read_bytes():
            path.write_bytes(encoded)
            self.changed.append({"path": path.relative_to(self.project.parent).as_posix(),
                                 "before": original, "after": file_record(path)})
        self.active.remove(path)
        self.finished.add(path)


def main():
    parser = argparse.ArgumentParser(description="Relocate copied model identity JSON without changing firmware or network bytes")
    parser.add_argument("--source-project", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1] / "sim2real_h723")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    relocator = MetadataRelocator(args.source_project, args.project)
    metadata = [path for root in CURRENT_MODELS for path in (relocator.project / root).rglob("*.json")
                if relocator.identity(path)]
    if not metadata:
        raise ValueError("Copy the current model metadata into the publication project first")
    for path in sorted(metadata):
        relocator.process(path)
    report = {"schema": "H723PublicationMetadataRelocationV1", "cycle_detected": False,
              "relocated_records": relocator.relocated,
              "changed_metadata": relocator.changed,
              "historical_references_not_revalidated": sorted(relocator.historical),
              "firmware_and_network_bytes_modified": False}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"processed_identity_files": len(relocator.finished),
                      "changed_identity_files": len(relocator.changed),
                      "relocated_records": relocator.relocated,
                      "report": str(args.report.resolve())}, indent=2))


if __name__ == "__main__":
    main()
