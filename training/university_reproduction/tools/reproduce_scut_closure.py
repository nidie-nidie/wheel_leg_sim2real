from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from types import SimpleNamespace
import traceback

import numpy as np
import torch

from university_reproduction.recovery.prepare import identity, load_config, runtime_dependencies
from university_reproduction.recovery.run import validate_readiness
from university_reproduction.tools.acceleration_trace import seal, write_json
from university_reproduction.tools.scut_closure_trace import SCUTClosureTrace, compare_tree, observe_worker


EXPECTED_IDENTITY = "0c4fb431da618963d7f534c05b2bc19aee2e3876a176586fb116154c4ab0726f"
EXPECTED_FAULT_SHA = "208dac4cea8d0f7c5885cee0facc9f099f64104a883ec405ddc12017cc739b1f"
EXPECTED_ERROR = "真实机构物理保护停止：physics_step=222，current_control_step=56，failures={'loop_closure': 1}"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_initial_evidence(actual, expected, output):
    evidence = {}
    actual, expected = deepcopy(actual), deepcopy(expected)
    actual_audit, expected_audit = actual["audit"], expected["audit"]
    actual_npz = Path(actual_audit["inertial_validation"]["initial_readback_evidence_path"])
    expected_npz = Path(expected_audit["inertial_validation"]["initial_readback_evidence_path"])
    with np.load(actual_npz, allow_pickle=False) as new, np.load(expected_npz, allow_pickle=False) as old:
        if set(new.files) != set(old.files):
            raise ValueError("真实惯量回读NPZ字段不同")
        arrays = {}
        for key in new.files:
            first, second = new[key], old[key]
            if key == "metadata_json":
                first, second = json.loads(str(first)), json.loads(str(second))
                times = {"actual": first.pop("captured_at_utc"), "source": second.pop("captured_at_utc")}
                compare_tree(first, second, "inertia_npz/metadata")
                evidence["capture_times_utc"] = times
            else:
                if first.dtype != second.dtype or first.shape != second.shape or not np.array_equal(first, second):
                    raise ValueError("真实惯量回读NPZ数组不同：" + key)
                arrays[key] = {"shape": list(first.shape), "dtype": str(first.dtype),
                    "sha256": hashlib.sha256(first.tobytes()).hexdigest()}
    evidence["arrays"] = arrays
    evidence["inertia_npz"] = {"actual": seal(actual_npz), "source": seal(expected_npz)}
    for label, audit in (("actual", actual_audit), ("source", expected_audit)):
        physical_path = Path(audit["readback_path"])
        physical = read(physical_path)
        parameter_hash = hashlib.sha256(json.dumps(physical["parameters"], sort_keys=True,
            ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if parameter_hash != audit["parameters_sha256"] or physical["parameters_sha256"] != parameter_hash:
            raise ValueError("真实物理回读参数内容与摘要不一致：" + label)
        compare_tree(physical["inertial_validation"], audit["inertial_validation"], label + "/readback_inertial")
        evidence[label + "_physical_readback"] = seal(physical_path)
        audit["readback_path"] = "verified_parameters_content:" + parameter_hash
        audit["inertial_validation"]["initial_readback_evidence_path"] = "verified_exact_npz_arrays_and_metadata"
    compare_tree(actual, expected, "initial_validation")
    write_json(output / "initial_evidence_comparison.json", evidence)


def check_inputs(args):
    config = load_config(args.config)
    validate_readiness(config, args.preflight_report, args.capacity_report)
    if (config["identity_sha256"] != EXPECTED_IDENTITY or config["run_kind"] != "train"
            or config["arm"] != "scut" or config["num_envs"] != 8192
            or config["seed"] != 42 or config["updates"] != 1000):
        raise ValueError("诊断要求保持原SCUT8192环境、seed42、1000更新预算")
    if any(importlib.metadata.version(name) != version for name, version in runtime_dependencies().items()):
        raise ValueError("诊断运行时与原worker依赖版本不同")
    source = args.source_run.resolve()
    manifest = read(source / "manifest.json")
    metadata = read(source / "environment/service_metadata.json")
    compare_tree(manifest["config"], config, "manifest/config")
    compare_tree(manifest["identity"], identity(config), "manifest/identity")
    if manifest["initialization"] != "fresh" or manifest["start_updates"] != 0:
        raise ValueError("来源没有从零初始化")
    fault_path = source / "environment/physics/first_loop_closure_failure.pt"
    if seal(fault_path)["sha256"] != EXPECTED_FAULT_SHA:
        raise ValueError("原始故障SHA256不同")
    fault = torch.load(fault_path, map_location="cpu", weights_only=False)
    if (fault["failure"] != "loop_closure" or fault["physics_step"] != 222
            or fault["control_step"] != 55 or fault["environment_ids"].tolist() != [6610]):
        raise ValueError("原始故障身份或时钟不同")
    updates = [json.loads(line) for line in (source / "learner/updates.jsonl").read_text().splitlines() if line]
    if [row["completed_updates"] for row in updates] != [1, 2]:
        raise ValueError("正式来源必须恰好包含两次PPO更新")
    paths = [args.config, args.preflight_report, args.capacity_report, source / "manifest.json",
        source / "environment/service_metadata.json", source / "learner/updates.jsonl", fault_path]
    initial_audit = manifest["initial_validation"]["audit"]
    paths.extend((Path(initial_audit["readback_path"]),
                  Path(initial_audit["inertial_validation"]["initial_readback_evidence_path"])))
    records = [seal(path) for path in paths]
    if not args.output.resolve().is_relative_to(source.parent.parent / "diagnostics"):
        raise ValueError("观察输出必须位于原实验根目录的diagnostics下")
    if args.output.exists():
        raise FileExistsError(args.output)
    return config, manifest, metadata, fault, updates, records


def main():
    parser = argparse.ArgumentParser(description="真实SCUT闭链原前缀有界诊断")
    for name in ("config", "source-run", "preflight-report", "capacity-report", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    config, manifest, metadata, fault, updates, sources = check_inputs(args)
    if args.check_inputs:
        print(json.dumps({"schema": "SCUTClosureDiagnosticInputsV1", "inputs_verified": True,
            "identity_sha256": config["identity_sha256"], "num_envs": config["num_envs"],
            "original_update_budget": config["updates"], "physics_step_limit": 223,
            "isaac_started": False, "sources": sources}, ensure_ascii=False), flush=True)
        return
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    write_json(args.output / "diagnostic_inputs.json", {"schema": "SCUTClosureDiagnosticInputsV1",
        "sources": sources, "diagnostic_code": [seal(Path(__file__)),
            seal(Path(__file__).with_name("scut_closure_trace.py"))],
        "formal_training_started": False, "original_worker_mode": "train",
        "original_update_budget": config["updates"], "physics_step_limit": 223})
    trace = SCUTClosureTrace(args.output / "trace", manifest, metadata)
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    from isaaclab.app import AppLauncher

    launch_args = {"headless": True, "device": "cuda:0", "livestream": -1, "enable_cameras": False}
    launcher = AppLauncher(launch_args)
    failure = None
    failure_traceback = None
    try:
        from university_reproduction.recovery.worker import execute

        worker_args = SimpleNamespace(output=args.output, mode="train", resume=None)
        try:
            with observe_worker(trace):
                execute(worker_args, config)
        except BaseException as error:
            failure, failure_traceback = error, traceback.format_exc()
        write_json(args.output / "original_exception.json", {"error": type(failure).__name__,
            "message": str(failure), "traceback": failure_traceback})
        trace.save()
        if type(failure) is not RuntimeError or str(failure) != EXPECTED_ERROR:
            raise RuntimeError("诊断没有触发来源第222子步闭链保护：" + repr(failure)) from failure
        if trace.observer_errors:
            raise RuntimeError("原闭链保护已触发，同时存在观察器错误") from failure
        if (len(trace.rows) != 222 or trace.counts["compute"] != 222
                or trace.counts["guard"] != 222 or trace.counts["update"] != 2):
            raise ValueError("完整222物理子步或两次PPO观察记录缺失")
        verify_initial_evidence(read(args.output / "manifest.json")["initial_validation"],
                                manifest["initial_validation"], args.output)
        for actual, expected in zip(trace.updates, updates, strict=True):
            compare_tree(actual["losses"], expected["losses"], "ppo_loss")
        actual_fault_path = args.output / "environment/physics/first_loop_closure_failure.pt"
        compare_tree(torch.load(actual_fault_path, map_location="cpu", weights_only=False), fault, "fault")
        for record in sources:
            compare_tree(seal(record["path"]), record, "source_unchanged")
        compare_tree(identity(config), manifest["identity"], "production_identity_unchanged")
        result = {"schema": "SCUTClosureDiagnosticResultV1", "expected_original_failure_reproduced": True,
            "exact_source_losses": True, "exact_source_fault_tensors": True, "sources_unchanged": True,
            "initial_model_sha256": manifest["initial_model_sha256"],
            "parameters_sha256": metadata["parameters_sha256"], "recorded_physics_steps": len(trace.rows),
            "ppo_updates": trace.updates, "fault_file": seal(actual_fault_path),
            "formal_training_started": False, "quality_acceptance": False,
            "evidence_scope": "exact_failed_training_prefix_and_complete_focus_environment_physics_intervals"}
        write_json(args.output / "result.json", result)
        print("SCUT_CLOSURE_BASELINE_REPRODUCED " + json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException as error:
        write_json(args.output / "diagnostic_failure.json", {"error": type(error).__name__,
            "message": str(error), "traceback": traceback.format_exc()})
        import omni.kit.app

        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
