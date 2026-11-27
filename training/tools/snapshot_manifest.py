import argparse
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent
DESTINATION = ROOT / "provenance/source_manifest.json"


def git(*arguments):
    return subprocess.check_output(["git", "-C", str(REPOSITORY), *arguments], text=True, encoding="utf-8")


def build():
    names = sorted(set(git("ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "training").split("\0")) - {""})
    files = []
    for name in names:
        path = (REPOSITORY / name).resolve(strict=True)
        if not path.is_relative_to(ROOT):
            raise ValueError(f"发布范围超出 training：{path}")
        if path == DESTINATION:
            continue
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        files.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                      "sha256": checksum})
    if not files:
        raise ValueError("发布文件集合为空")
    return {"schema": "TrainingPublicationSnapshotV1", "path_base": "training",
            "snapshot_semantics": "current_publication_not_historical_training_commit",
            "firmware_base_commit": "33fd92f2a110fdd210e6a4bc3fdb8e293b41747a",
            "git_commit": "resolve_with_git_rev_parse_HEAD",
            "manifest_self_excluded": True, "files": files}


def main():
    parser = argparse.ArgumentParser(description="从 Git 发布范围生成文件大小与 SHA256 清单")
    parser.add_argument("--write", action="store_true", help="写入 provenance/source_manifest.json")
    args = parser.parse_args()
    document = build()
    if args.write:
        DESTINATION.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(document["files"]), "bytes": sum(row["bytes"] for row in document["files"]),
                      "written": args.write}, ensure_ascii=False))


if __name__ == "__main__":
    main()
