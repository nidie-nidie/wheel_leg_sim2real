from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import traceback


MAX_UPDATES = 221
OLD_IDENTITY = "745632c94952ce4a904f98c09f3cea04c7b9d6c2a4d88ac48bb56eea97c191e1"
NEW_IDENTITY = "a99653acd3e62519de377157b61044ec5139421d25b33e500fa0a88045c8a6bd"
BACKEND = "university_reproduction/common/backend.py"
OLD_BACKEND = "ce0d47953d8561aca1a689fcead1e7245bb8b0f7c14a1364cdc4c661cbe8fe72"
NEW_BACKEND = "c701b10963e8a9dbe0e1e2818c9b0b08e23dbd7956c9ec9a2aa159476a64e7e9"
FAULT_SHA = "26af2fef496fb92b3073b24c26f58caa625c356279475d36c22ca3866ab0a807"
PARAMETERS_SHA = "b9b2627b50ee55c994244bb03c8264e062d5bea8e144b9200abeba0082b38f37"


def arguments():
    parser = argparse.ArgumentParser(description="原复旦起身216至220准确权重与217至220 PPO优势诊断")
    for name in ("config", "source-run", "trace-run", "preflight-report", "capacity-report", "overspeed-report", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check-inputs", action="store_true", help="仅用CPU核验封存来源和显式身份迁移，不启动Isaac")
    return parser.parse_args()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_absolute(record):
    from university_reproduction.tools.acceleration_trace import seal

    path = Path(record["path"])
    if not path.is_absolute() or seal(path) != record:
        raise ValueError("绝对来源文件封存不符：" + str(path))


def pinned(path, expected_sha):
    from university_reproduction.tools.acceleration_trace import seal

    result = seal(path)
    if result["sha256"] != expected_sha:
        raise ValueError("固定来源摘要不符：" + str(path))
    return result


def evidence_records(value):
    if isinstance(value, dict):
        if set(value) == {"path", "bytes", "sha256"}:
            return [value]
        return [record for item in value.values() for record in evidence_records(item)]
    if isinstance(value, list):
        return [record for item in value for record in evidence_records(item)]
    return []


def original_readiness(config, preflight, capacity):
    from university_reproduction.recovery.run import verify_files

    checks = []
    for path, schema in ((preflight, "UniversityRecoveryPreflightV1"), (capacity, "UniversityRecoveryCapacityV1")):
        report = read(path)
        expected = {"schema": schema, "passed": True, "arm": config["arm"], "seed": config["seed"],
                    "identity_sha256": OLD_IDENTITY, "formal_training_started": False}
        if any(report.get(key) != value for key, value in expected.items()):
            raise ValueError("原身份预检/容量报告合同不同")
        verify_files(path.parent, report["files"])
        parts = (report["fresh"], report["resumed"]) if schema == "UniversityRecoveryPreflightV1" else (report["result"],)
        for index, result in enumerate(parts):
            root = path.parent / (("fresh", "resumed")[index]) if len(parts) == 2 else path.parent
            if read(root / "completion.json") != result:
                raise ValueError("原准备报告与实际封存completion不同")
            verify_files(root, result["files"])
            if (not result["completed"] or not result["finite_losses"] or not result["initial_validation"]["passed"]
                    or result["identity_sha256"] != OLD_IDENTITY or result["arm"] != "fudan"
                    or result["optimization"]["steps"] != result["new_updates"] * 40):
                raise ValueError("原真实准备结果未通过")
        if len(parts) == 2:
            if report["fresh_updates"] < 22 or report["resume_updates"] != 1 or report["preflight_num_envs"] < 32:
                raise ValueError("原预检真实覆盖不足")
            for result in parts:
                failures = result["physics_statistics"]["failure_counts"]
                if failures["loop_closure"] or failures["excess_velocity"]:
                    raise ValueError("原预检含闭链/异常速度失败")
        elif report["num_envs"] != 8192 or parts[0]["real_transitions"] != 8192 * 24 or parts[0]["new_updates"] != 1:
            raise ValueError("原容量没有真实8192×24覆盖")
        checks.append({"schema": schema, "original_identity": OLD_IDENTITY, "all_original_files_verified": True,
                       "nested_completion_exact": True, "current_identity_readiness_claim": False})
    return checks


def checked_inputs(args):
    from university_reproduction.recovery.prepare import identity, make_config, runtime_dependencies, stable_hash
    from university_reproduction.tools.acceleration_trace import seal
    from university_reproduction.tools.analyze_acceleration_feedback import load_controls

    source_manifest = pinned(args.source_run / "manifest.json", "de98b46c3a20335315efa518dfa2096468aaaeef6eaa9f9d53c4f4be8313d935")
    source_config = pinned(args.config, "1f9e4134441168e2fe7813b48dbccea744826f4b53387c3d869d44e970583cbc")
    manifest, original = read(args.source_run / "manifest.json"), read(args.config)
    if manifest["config"] != original or stable_hash(manifest["identity"]) != OLD_IDENTITY or original["identity_sha256"] != OLD_IDENTITY:
        raise ValueError("原配置或manifest身份不符")
    expected = {"arm": "fudan", "num_envs": 8192, "seed": 42, "updates": 1000, "run_kind": "train"}
    if any(original.get(key) != value for key, value in expected.items()) or original["legacy"]["ppo"]["save_interval"] != 25:
        raise ValueError("要求原seed42/8192/1000预算与25存档配置")
    config = make_config("fudan", num_envs=8192, updates=MAX_UPDATES, seed=42, run_kind="train", save_interval=25)
    current = identity(config)
    if config["identity_sha256"] != NEW_IDENTITY:
        raise ValueError("当前身份未按已审核版本冻结")
    old, new = deepcopy(manifest["identity"]), deepcopy(current)
    old_implementation, new_implementation = old.pop("implementation"), new.pop("implementation")
    changed = {name for name in old_implementation.keys() | new_implementation.keys()
               if old_implementation.get(name) != new_implementation.get(name)}
    allowed = {BACKEND, "university_reproduction/recovery/ARCHITECTURE.md", "university_reproduction/recovery/INTERFACES.md"}
    if (old != new or changed != allowed or old_implementation[BACKEND] != OLD_BACKEND
            or new_implementation[BACKEND] != NEW_BACKEND):
        raise ValueError("原版到有限超速回合重置版本的身份变化超出允许名单")
    restored = deepcopy(config)
    restored.update(updates=original["updates"], identity_sha256=OLD_IDENTITY)
    if restored != original:
        raise ValueError("配置存在预算和显式身份迁移以外的变化")
    versions = {name: importlib.metadata.version(name) for name in runtime_dependencies()}
    if versions != runtime_dependencies() or versions != manifest["identity"]["runtime_dependencies"]:
        raise ValueError("实际依赖版本与冻结来源不同")
    preflight = pinned(args.preflight_report, "812d3f32ce6107e3282f703d1d3a56162f6f1865883e3c6b31fbce5bdf716807")
    capacity = pinned(args.capacity_report, "263ec11bd1896a4fca145e4e3d09e8456fa656a30f71630988a284294b34f7e3")
    readiness = original_readiness(original, args.preflight_report, args.capacity_report)
    overspeed = pinned(args.overspeed_report, "1be557376f0fbe05d7d212d71738e257e395931c0f4e56bc967b76b18385a296")
    reset = read(args.overspeed_report)
    reset_expected = {"schema": "RealOverspeedEpisodeResetVerificationV1", "passed": True, "num_envs": 8192,
                      "seed": 42, "identity_sha256": NEW_IDENTITY, "parameters_sha256": PARAMETERS_SHA,
                      "real_recorded_state_restored": True, "synthetic_velocity_injection": False,
                      "next_real_steps_completed": 2}
    if any(reset.get(key) != value for key, value in reset_expected.items()):
        raise ValueError("新版实际超速重置证据不符")
    reset_files = evidence_records(reset)
    if len(reset_files) != 14:
        raise ValueError("真实超速重置证据没有完整14份封存来源和产物")
    for record in reset_files:
        verify_absolute(record)
    trace_manifest = read(args.trace_run / "diagnostic_manifest.json")
    for key, expected_record in (("source_manifest", source_manifest), ("source_config", source_config),
                                 ("preflight_report", preflight), ("capacity_report", capacity)):
        if trace_manifest[key] != expected_record:
            raise ValueError("原连续录制来源不同：" + key)
    checkpoints = []
    for number in range(25, 201, 25):
        path = args.source_run / f"checkpoint_{number:06d}.pt"
        record = read(path.with_suffix(".json"))
        actual = seal(path)
        if (actual["bytes"] != record["bytes"] or actual["sha256"] != record["sha256"]
                or record["updates"] != number or record["identity_sha256"] != OLD_IDENTITY):
            raise ValueError("原25至200检查点封存不符")
        checkpoints.extend((actual, seal(path.with_suffix(".json"))))
    values, clocks, focus_validation, focus_sources = load_controls(args.trace_run)
    if focus_validation["controls"] != 5295:
        raise ValueError("原focus控制输入没有完整5295步")
    fault = pinned(args.source_run / "environment/physics/first_excess_velocity_failure.pt", FAULT_SHA)
    pinned(args.trace_run / "environment/physics/first_excess_velocity_failure.pt", FAULT_SHA)
    source_metadata = read(args.source_run / "environment/service_metadata.json")
    if (source_metadata["parameters_sha256"] != PARAMETERS_SHA
            or manifest["initial_model_sha256"] != "34a09f41245a3eb146235d4377c05baa0e3b56de9a229cd225888ce89e5c237b"):
        raise ValueError("原模型初始化或实际随机物理参数来源不同")
    sources = [source_manifest, source_config, preflight, capacity, overspeed, fault,
               seal(args.trace_run / "diagnostic_manifest.json"), seal(args.source_run / "environment/service_metadata.json")]
    sources += checkpoints + focus_sources + reset_files
    return config, manifest, values, clocks, sources, {
        "schema": "ExactPPODiagnosticInputVerificationV1", "passed": True, "diagnostic_only": True,
        "original_identity_sha256": OLD_IDENTITY, "current_identity_sha256": NEW_IDENTITY,
        "identity_changes": {name: {"source": old_implementation[name], "current": new_implementation[name]} for name in sorted(changed)},
        "original_readiness": readiness, "current_readiness_claim": False, "overspeed_real_verification_passed": True,
        "focus_validation": focus_validation, "runtime_dependencies": versions,
        "source_initial_model_sha256": manifest["initial_model_sha256"], "source_parameters_sha256": PARAMETERS_SHA,
        "source_files": sources}


def execute(args):
    import torch

    from university_reproduction.tools.acceleration_trace import seal, write_json
    from university_reproduction.tools.exact_ppo_observer import ExactPPOObserver, observe_worker
    from university_reproduction.recovery.prepare import identity

    for name in ("config", "source_run", "trace_run", "preflight_report", "capacity_report", "overspeed_report", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.output.parent != (args.source_run.parent.parent / "diagnostics").resolve():
        raise ValueError("输出必须位于原四任务目录的diagnostics下")
    config, source_manifest, values, clocks, sources, verification = checked_inputs(args)
    if args.check_inputs:
        print(json.dumps({key: value for key, value in verification.items() if key != "source_files"}, ensure_ascii=False, indent=2))
        return
    if shutil.disk_usage(args.output.parent).free < 10 * 1024 ** 3:
        raise ValueError("诊断输出磁盘剩余空间不足10GiB")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or "5070 Ti" not in torch.cuda.get_device_name(0):
        raise ValueError("诊断要求本机唯一可见CUDA5070 Ti")
    args.output.mkdir()
    write_json(args.output / "input_verification.json", verification)
    write_json(args.output / "diagnostic_config.json", config)
    production_before = identity(config)
    write_json(args.output / "diagnostic_manifest.json", {
        "schema": "ExactPolicyPPOReproductionV1", "diagnostic_only": True, "acceptance_run": False,
        "max_updates": MAX_UPDATES, "initialization": "fresh", "resume_checkpoint": None,
        "original_worker_mode": "train", "production_train_fields_preserved": True,
        "current_identity_sha256": NEW_IDENTITY, "original_identity_sha256": OLD_IDENTITY,
        "explicit_identity_migration": verification["identity_changes"], "original_readiness_verified": True,
        "current_readiness_claim": False, "source_files": sources,
        "observer_sources": [seal(Path(__file__)), seal(Path(__file__).with_name("exact_ppo_observer.py")),
                             seal(Path(__file__).with_name("acceleration_trace.py"))],
        "protocol": seal(Path(__file__).resolve().parents[1] / "runs/diagnostics_20261125/EXACT_POLICY_PPO_REPRODUCTION.md"),
        "production_identity_before": production_before})
    observer = ExactPPOObserver(args.output / "exact_ppo", args.source_run, values, clocks, sources)
    # CPU检查及帮助入口均在AppLauncher导入之前结束。
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(add_help=False)
    AppLauncher.add_app_launcher_args(parser)
    launch_args = parser.parse_args(["--headless", "--device", "cuda:0"])
    launch_args.output, launch_args.mode, launch_args.resume = args.output, "train", None
    launcher = AppLauncher(launch_args)
    original_error, finalization_error, outcome = None, None, "not_started"
    try:
        from university_reproduction.recovery import worker

        with observe_worker(observer, source_manifest["initial_model_sha256"]):
            outcome = "running"
            worker.execute(launch_args, config)
            outcome = "completed"
    except BaseException as error:
        original_error, outcome = error, "failed"
        traceback.print_exc()
        write_json(args.output / "failure.json", {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
    finally:
        try:
            observer_report = observer.finalize(outcome)
            if identity(config) != production_before:
                raise ValueError("运行期间生产身份改变")
            for record in sources:
                verify_absolute(record)
            fault_record = None
            if outcome == "completed":
                fault_record = pinned(args.output / "environment/physics/first_excess_velocity_failure.pt", FAULT_SHA)
                completion = read(args.output / "completion.json")
                if (not completion["completed"] or completion["new_updates"] != MAX_UPDATES
                        or completion["optimization"]["steps"] != MAX_UPDATES * 40):
                    raise ValueError("原worker实际预算未完成")
            write_json(args.output / "diagnostic_result.json", {
                "schema": "ExactPolicyPPOReproductionResultV1", "outcome": outcome, "acceptance_run": False,
                "production_identity_unchanged": True, "original_files_unchanged": True,
                "exact_source_controls": observer_report["exact_source_controls"],
                "matched_original_updates": observer_report["matched_original_updates"], "first_fault": fault_record,
                "exact_trace_comparison_claim_ends_at_control": 5295,
                "post_overspeed_trajectory_matches_old_run": False})
        except BaseException as error:
            finalization_error = error
            write_json(args.output / "finalization_failure.json", {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
        finally:
            if original_error is not None or finalization_error is not None:
                import omni.kit.app

                omni.kit.app.get_app().post_quit(1)
            launcher.app.close()
    if original_error is not None:
        raise original_error
    if finalization_error is not None:
        raise finalization_error


def main():
    args = arguments()
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    execute(args)


if __name__ == "__main__":
    main()
