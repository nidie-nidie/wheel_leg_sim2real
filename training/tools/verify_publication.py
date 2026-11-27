import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def checked_file(base, record):
    relative = Path(record["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"清单包含外部路径：{relative}")
    path = (base / relative).resolve(strict=True)
    if not path.is_relative_to(base):
        raise ValueError(f"清单路径超出发布目录：{relative}")
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"文件大小或 SHA256 不符：{relative}")
    return path


def verify(manifest):
    document = json.loads(manifest.read_text(encoding="utf-8"))
    if document["schema"] != "TrainingPublicationSnapshotV1":
        raise ValueError("不支持的发布清单版本")
    names = [record["path"] for record in document["files"]]
    if not names or len(names) != len(set(names)):
        raise ValueError("发布清单必须包含唯一且非空的文件集合")
    for record in document["files"]:
        checked_file(ROOT, record)
    models = json.loads((ROOT / "provenance/deployment_models.json").read_text(encoding="utf-8"))
    if len(models["models"]) != 4:
        raise ValueError("部署模型必须包含四个唯一角色")
    roles = set()
    for model in models["models"]:
        roles.add((model["family"], model["task"]))
        checkpoint = checked_file(REPOSITORY, model["checkpoint"])
        sidecar_path = checked_file(REPOSITORY, model["checkpoint_sidecar"])
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if sidecar["file"] != checkpoint.name or sidecar["sha256"] != model["checkpoint"]["sha256"]:
            raise ValueError(f"检查点 sidecar 与权重不一致：{checkpoint}")
        if sidecar["bytes"] != checkpoint.stat().st_size:
            raise ValueError(f"检查点 sidecar 文件大小不一致：{checkpoint}")
        if model["historical_git_training_commit_verified"]:
            raise ValueError("历史训练提交缺失，禁止将发布提交追认为训练提交")
    if roles != {(family, task) for family in ("fudan", "scut") for task in ("walking", "recovery")}:
        raise ValueError("四组部署模型来源不完整")
    return {"verified_files": len(document["files"]), "verified_checkpoints": len(roles),
            "historical_training_commit_verified": False, "passed": True}


def main():
    parser = argparse.ArgumentParser(description="验证发布快照与四组部署检查点的原始 SHA256")
    parser.add_argument("--manifest", type=Path, default=ROOT / "provenance/source_manifest.json")
    args = parser.parse_args()
    print(json.dumps(verify(args.manifest), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
