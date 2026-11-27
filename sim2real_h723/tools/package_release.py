import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("fudan_auto", "fudan_manual", "scut_auto", "scut_manual")


def record(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Release output already exists")
    evidence = args.evidence.resolve()
    if not evidence.is_dir() or not any(evidence.iterdir()):
        raise ValueError("Release evidence directory is missing or empty")
    selected = set()
    for name in ("README.md", "ARCHITECTURE.md", "INTERFACES.md", "IMPLEMENTATION_REPORT.md", "models/sources.json", "requirements.txt"):
        selected.add(ROOT / name)
    for name in ("src", "include", "assets", "tools", "docs", "firmware", "tests"):
        selected.update(p for p in (ROOT / name).rglob("*") if p.is_file() and
            "__pycache__" not in p.parts and p.suffix.lower() not in (".pyc", ".uvgui", ".uvguix", ".dep", ".o"))
    for name in ("models/export_20261127_d", "models/st_build_20261127_c"):
        selected.update(p for p in (ROOT / name).rglob("*") if p.is_file())
    runtime = ROOT / "toolchain/STEdgeAI/4.1/Middlewares/ST/AI"
    selected.update(p for p in (runtime / "Inc").rglob("*") if p.is_file())
    selected.add(runtime / "Lib/MDK/STM32H7/NetworkRuntime1210_CM7_Keil.lib")
    selected.add(ROOT / "toolchain/STEdgeAI/Licenses/Package_license.txt")
    selected.add(ROOT / "toolchain/packages/Keil.STM32H7xx_DFP.4.1.3/Keil.STM32H7xx_DFP.pdsc")
    selected.add(ROOT / "toolchain/packages/Keil.STM32H7xx_DFP.4.1.3/CMSIS/Flash/STM32H72x-73x_1024.FLM")
    provenance = json.loads((ROOT / "firmware/generated-assets/provenance.json").read_text(encoding="utf-8-sig"))
    for name, digest in provenance["sources"].items():
        if record(ROOT / name)["sha256"] != digest:
            raise ValueError("Current firmware source identity changed: " + name)
    for variant in VARIANTS:
        folder = ROOT / "build/keil" / variant
        result = json.loads((folder / "build_result.json").read_text(encoding="utf-8-sig"))
        if not result["completed"] or not result["linked"] or result["exit_code"] != 0:
            raise ValueError("Target has no successful build: " + variant)
        for item in result["build_inputs"]:
            path = Path(item["path"])
            if record(path) != {"bytes": item["bytes"], "sha256": item["sha256"]}:
                raise ValueError("Build input changed: " + str(path))
        item = result["embedded_manifest"]
        path = Path(item["path"])
        expected_path = ROOT / "firmware/generated-assets" / variant / "manifest.json"
        if path.resolve() != expected_path.resolve() or record(path) != {
                "bytes": item["bytes"], "sha256": item["sha256"]}:
            raise ValueError("Embedded manifest identity changed: " + variant)
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        ai_manifest = ROOT / "models/st_build_20261127_c/ai_manifest.json"
        if manifest["variant"] != variant or manifest["source_tree_sha256"] != provenance["source_tree_sha256"]:
            raise ValueError("Embedded manifest does not match current source: " + variant)
        if manifest["ai_manifest_sha256"] != record(ai_manifest)["sha256"] or record(path)["sha256"] != provenance[
                "variants"][variant]["files"]["manifest.json"]:
            raise ValueError("Embedded model manifest does not match current inputs: " + variant)
        for item in result["artifacts"]:
            path = Path(item["path"])
            if record(path) != {"bytes": item["bytes"], "sha256": item["sha256"]}:
                raise ValueError("Build artifact changed: " + str(path))
            selected.add(path)
            selected.add(Path(str(path) + ".sha256.json"))
        selected.add(folder / "build_result.json")
        selected.add(folder / "keil_build.log")
    files = {"sim2real_h723/" + p.relative_to(ROOT).as_posix(): p for p in selected}
    files.update({"evidence/" + p.relative_to(evidence).as_posix(): p for p in evidence.rglob("*")
        if p.is_file() and p.suffix.lower() in (".json", ".md", ".log", ".py", ".c", ".stdout", ".stderr", ".diff")})
    manifest = {"schema": "H723DevControlReleaseV1", "variants": VARIANTS,
        "reference_dev_commit": "55a063a0cbca567c79ca5727e6186cf9ab62a035",
        "startup": "dev_INS_then_auto_enable; START_controls_policy",
        "source_tree_sha256": provenance["source_tree_sha256"],
        "hardware_programmed": False, "files": {name: record(path) for name, path in sorted(files.items())}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.writestr("release_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    with zipfile.ZipFile(args.output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC check failed")
        for name, item in manifest["files"].items():
            data = archive.read(name)
            if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError("Archived file differs: " + name)
    output = {"path": str(args.output.resolve()), **record(args.output), "files": len(files) + 1,
        "verified": True, "source_tree_sha256": provenance["source_tree_sha256"]}
    args.output.with_suffix(".zip.sha256.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
