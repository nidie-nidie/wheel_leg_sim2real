from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
from generate_keil import read_ai, ai_path

ROOT = Path(__file__).resolve().parents[1]
MDK = ROOT / "firmware/MDK-ARM"
OUTPUT = ROOT / "firmware/generated-assets"
VARIANTS = ("fudan_auto", "fudan_manual", "scut_auto", "scut_manual")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoded(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("ascii")


def source_identity() -> dict[str, str]:
    files = []
    for directory in ("src", "include", "firmware/App", "firmware/board"):
        files.extend(p for p in (ROOT / directory).rglob("*") if p.suffix.lower() in (".c", ".h", ".s"))
    files.extend(MDK / name for name in ("startup_stm32h723xx.s", "sim2real_h723.sct"))
    files.extend(ROOT / "tools" / name for name in ("prepare_firmware_assets.py", "prepare_numeric_assets.py"))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(set(files))}


def required_assets(bundle_root: Path) -> tuple[dict, dict, dict]:
    export = json.loads((bundle_root / "export_bundle.json").read_text(encoding="utf-8-sig"))
    if export["schema"] != "H723ModelBundleExportV1":
        raise ValueError("Unsupported export bundle")
    families = {}
    for family in ("fudan", "scut"):
        sealed = export["families"][family]
        path = bundle_root / family / "bundle.json"
        if digest(path) != sealed["sha256"]:
            raise ValueError(f"Family identity mismatch: {family}")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        for task in ("recovery", "walking"):
            model = data["models"][task]
            if digest(bundle_root / family / task / "network.onnx") != model["network"]["sha256"]:
                raise ValueError(f"Network identity mismatch: {family}/{task}")
        families[family] = data
        contract = export["contracts"][family]
        if digest(bundle_root / family / "h723_model_contract.h") != contract["sha256"]:
            raise ValueError(f"Generated task contract mismatch: {family}")
    geometry = json.loads((ROOT / "assets/sensor_geometry.json").read_text(encoding="utf-8-sig"))
    # 工具的资产描述必须与实际binary及冻结几何一致。
    binary_sha = digest(ROOT / "assets/sensor_geometry.bin")
    if binary_sha != geometry["sha256"]:
        raise ValueError("Sensor binary does not match source descriptor")
    for data in families.values():
        if data["geometry"]["sha256"] != geometry["geometry_sha256"]:
            raise ValueError("Sensor/control geometry mismatch")
    return export, families, {"binary_sha256": binary_sha, "geometry_sha256": geometry["geometry_sha256"],
        "task_com_source_sha256": geometry["task_com_source_sha256"]}


def prepare(bundle_root: Path, check: bool, ai_manifest: Path | None = None) -> dict:
    export, families, geometry = required_assets(bundle_root)
    ai = read_ai(ai_manifest)
    if ai is not None and ai_path(ai["bundle"]["path"]) != bundle_root / "export_bundle.json":
        raise ValueError("ST artifacts belong to a different selected model bundle")
    ai_identity = digest(ai_manifest) if ai_manifest is not None else None
    sources = source_identity()
    tree_sha = hashlib.sha256(encoded(sources)).hexdigest()
    report = {"schema": "H723FirmwareAssetSetV1", "source_tree_sha256": tree_sha,
        "sources": sources, "model_export_sha256": digest(bundle_root / "export_bundle.json"),
        "ai_manifest_sha256": ai_identity, "variants": {}}
    for variant in VARIANTS:
        family, mode = variant.split("_")
        data = families[family]
        folder = OUTPUT / variant
        manifest = {"schema": "H723FirmwareSessionV1", "variant": variant, "family": family,
            "switch_mode": mode, "model_bundle_sha256": export["families"][family]["sha256"],
            "models": {t: {"checkpoint_sha256": data["models"][t]["checkpoint"]["sha256"],
                "onnx_sha256": data["models"][t]["network"]["sha256"]} for t in ("recovery", "walking")},
            "control_sha256": hashlib.sha256(json.dumps(data["common_control"], sort_keys=True,
                separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest(),
            "model_contract_sha256": export["contracts"][family]["sha256"],
            "source_tree_sha256": tree_sha, "sensor_geometry": geometry,
            "pace_sha256": data["common_control"]["pace_sha256"],
            "axis_order": ["jIO", "jIJ", "jAG", "jAB", "left_wheel", "right_wheel"],
            "timing_us": {"policy": 20000, "response": 5000, "ins_delay": 1000, "remote_delay": 10000,
                "per_side_interframe_delay": 1000, "per_axis_nominal_send": 3000},
            "control_runtime": "rm_test_dev_control_replacement",
            "reference_commit": "55a063a0cbca567c79ca5727e6186cf9ab62a035",
            "startup": {"board_init": "main_after_DWT_once", "usb_init": "log_task_once",
                "enable_condition": "INS.ins_flag", "per_motor_enable_count": 10,
                "enable_delay_us": 1000, "start_initially_running": False,
                "paused_output": "DM_five_zero_LK_A1_zero"},
            "sensor_frame": "base_IMU_native_wheels_actor_Rz90_right_wheel_negative",
            "hardware_configuration_source_sha256": sources["firmware/App/h723_hardware.c"],
            "ai_manifest_sha256": ai_identity,
            "verification": {"st_generated_c": ai is not None, "final_link": False, "hardware": False},
            "calibration_status": "NOT_INDEPENDENTLY_MEASURED",
            "calibration_is_runtime_gate": False,
            "current_limit": {"source": "user_reported", "value": 0.5, "unit": None, "register": None,
                "firmware_overwrites": False},
            "log": {"format": "SensorSnapshotV1", "period_us": 5000, "bytes": 120,
                "complete_CAN_event_stream": False}}
        payload = encoded(manifest)
        if len(payload) > 4096:
            raise ValueError(f"Manifest too large: {variant}: {len(payload)}")
        relative_geometry = os.path.relpath(ROOT / "assets/sensor_geometry.bin", MDK).replace("\\", "/")
        relative_manifest = os.path.relpath(folder / "manifest.json", MDK).replace("\\", "/")
        assembly = ("        AREA |.rodata.h723_assets|, DATA, READONLY, ALIGN=2\n"
            "        EXPORT H723_SensorGeometryStart\n        EXPORT H723_SensorGeometryEnd\n"
            "        EXPORT H723_ManifestStart\n        EXPORT H723_ManifestEnd\n"
            "H723_SensorGeometryStart\n"
            f"        INCBIN {relative_geometry}\n"
            "H723_SensorGeometryEnd\n        ALIGN 4\nH723_ManifestStart\n"
            f"        INCBIN {relative_manifest}\n"
            "H723_ManifestEnd\n        END\n").encode("ascii")
        files = {"manifest.json": payload, "h723_assets.s": assembly}
        for name, content in files.items():
            path = folder / name
            if check:
                if not path.is_file() or path.read_bytes() != content:
                    raise ValueError(f"Stale or missing firmware asset: {path}")
            else:
                folder.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        report["variants"][variant] = {"manifest_bytes": len(payload),
            "files": {n: hashlib.sha256(v).hexdigest() for n, v in files.items()}}
    provenance = OUTPUT / "provenance.json"
    if check:
        if not provenance.is_file() or provenance.read_bytes() != encoded(report):
            raise ValueError("Firmware asset provenance is stale")
    else:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        provenance.write_bytes(encoded(report))
    return {"verified": check, "source_tree_sha256": tree_sha, "variants": report["variants"],
        "hardware_verified": False, "linked": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=ROOT / "models/export_20261127_d")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--ai-manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.bundle.resolve(), args.check,
        args.ai_manifest.resolve() if args.ai_manifest is not None else None), indent=2))


if __name__ == "__main__":
    main()
