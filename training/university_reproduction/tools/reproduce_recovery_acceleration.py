from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.metadata
import json
import os
from pathlib import Path
import traceback


MAX_UPDATES = 300


def arguments():
    parser = argparse.ArgumentParser(description="原复旦起身8192环境的独立5ms加速复现；不改变生产源码")
    parser.add_argument("--config", type=Path, required=True, help="原1000更新正式train配置")
    parser.add_argument("--preflight-report", type=Path, required=True)
    parser.add_argument("--capacity-report", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True, help="原03_fudan_recovery封存目录")
    parser.add_argument("--output", type=Path, required=True, help="R盘diagnostics下不存在的新目录")
    return parser.parse_args()


def checked_config(args):
    from university_reproduction.recovery.prepare import load_config, runtime_dependencies, validate_config
    from university_reproduction.recovery.run import validate_readiness

    original = load_config(args.config)
    source_manifest = json.loads((args.source_run / "manifest.json").read_text(encoding="utf-8"))
    if original != source_manifest["config"]:
        raise ValueError("复现输入配置与原封存manifest不完全相同")
    expected = {"arm": "fudan", "num_envs": 8192, "seed": 42, "updates": 1000, "run_kind": "train"}
    if any(original.get(key) != value for key, value in expected.items()):
        raise ValueError("复现必须为原seed42/8192/1000更新复旦train配置")
    if original["legacy"]["ppo"]["save_interval"] != 25:
        raise ValueError("原25次PPO存档间隔不得改变")
    actual = {name: importlib.metadata.version(name) for name in runtime_dependencies()}
    if actual != runtime_dependencies():
        raise ValueError("诊断运行时版本与原冻结依赖不同")
    validate_readiness(original, args.preflight_report, args.capacity_report)
    config = deepcopy(original)
    config["updates"] = MAX_UPDATES
    validate_config(config)
    restored = deepcopy(config)
    restored["updates"] = original["updates"]
    if restored != original or config["identity_sha256"] != original["identity_sha256"]:
        raise ValueError("诊断配置存在预算以外的差异")
    return config, source_manifest, actual


def execute(args):
    import torch

    from university_reproduction.tools.acceleration_trace import observe_worker, seal, write_json
    from university_reproduction.recovery import worker
    from university_reproduction.recovery.prepare import identity

    args.config = args.config.resolve()
    args.source_run = args.source_run.resolve()
    args.preflight_report = args.preflight_report.resolve()
    args.capacity_report = args.capacity_report.resolve()
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    required_parent = args.source_run.parent.parent / "diagnostics"
    if args.output.parent != required_parent.resolve():
        raise ValueError("诊断输出必须是原四任务目录diagnostics下的新子目录")
    config, source_manifest, versions = checked_config(args)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("复现要求本机唯一可见CUDA设备5070 Ti")
    gpu = torch.cuda.get_device_name(0)
    if "5070 Ti" not in gpu:
        raise ValueError("诊断指定5070 Ti，实际设备为" + gpu)
    args.output.mkdir(parents=True)
    trace_output = args.output / "acceleration_trace"
    config_path = args.output / "diagnostic_config.json"
    write_json(config_path, config)
    write_json(args.output / "diagnostic_manifest.json", {
        "schema": "RecoveryAccelerationReproductionV1", "purpose": "acceleration_reproduction",
        "acceptance_run": False, "source_run": str(args.source_run),
        "source_manifest": seal(args.source_run / "manifest.json"), "source_config": seal(args.config),
        "diagnostic_config": seal(config_path), "preflight_report": seal(args.preflight_report),
        "capacity_report": seal(args.capacity_report), "identity_sha256": config["identity_sha256"],
        "only_configuration_difference": {"updates": {"source": 1000, "diagnostic": MAX_UPDATES}},
        "initialization": "fresh", "resume_checkpoint": None, "mode_passed_to_original_worker": "train",
        "runtime_dependencies": versions, "gpu": gpu, "source_initial_model_sha256": source_manifest["initial_model_sha256"],
        "observer_sources": [seal(Path(__file__)), seal(Path(__file__).with_name("acceleration_trace.py"))],
        "protocol": seal(Path(__file__).resolve().parents[1] / "runs/diagnostics_20261125/ACCELERATION_REPRODUCTION.md"),
        "production_identity_before": identity(config),
        "reproduction_claim": "same seed is not proof of identical PhysX/PPO trajectory; compare real initialization and checkpoints",
        "production_formal_training_started_field": "preserved; train path performs real PPO updates; diagnostic acceptance_run remains false"})
    # --help在导入AppLauncher之前结束，不创建Isaac应用或场景。
    from isaaclab.app import AppLauncher

    launch_parser = argparse.ArgumentParser(add_help=False)
    AppLauncher.add_app_launcher_args(launch_parser)
    launch_args = launch_parser.parse_args(["--headless", "--device", "cuda:0"])
    launch_args.output = args.output
    launch_args.mode = "train"
    launch_args.resume = None
    launcher = AppLauncher(launch_args)
    traces = []
    original_error = None
    observer_error = None
    outcome = "not_started"
    try:
        with observe_worker(trace_output) as traces:
            outcome = "running"
            worker.execute(launch_args, config)
            outcome = "budget_reached_without_guard_failure"
    except BaseException as error:
        original_error = error
        outcome = "original_worker_or_observer_failure"
        traceback.print_exc()
        write_json(args.output / "failure.json", {"error": type(error).__name__, "message": str(error),
                                                 "traceback": traceback.format_exc()})
    finally:
        try:
            if len(traces) > 1:
                raise RuntimeError("诊断创建了多个原训练环境")
            if traces:
                traces[0].finalize(outcome)
            if identity(config) != source_manifest["identity"]:
                raise RuntimeError("诊断结束时生产源码或输入身份发生改变")
            write_json(args.output / "diagnostic_result.json", {
                "schema": "RecoveryAccelerationDiagnosticResultV1", "outcome": outcome,
                "acceptance_run": False, "production_identity_unchanged": True,
                "observer_installed": bool(traces), "max_updates": MAX_UPDATES,
                "original_exception": None if original_error is None else
                    {"type": type(original_error).__name__, "message": str(original_error)},
                "trajectory_exactly_reproduced": None,
                "comparison_status": "requires independent initial-model, physical-parameter and checkpoint comparison"})
        except BaseException as error:
            observer_error = error
            if original_error is not None:
                original_error.add_note("封存观察记录时出错：" + repr(error))
            else:
                traceback.print_exc()
        finally:
            if original_error is not None or observer_error is not None:
                import omni.kit.app

                omni.kit.app.get_app().post_quit(1)
            launcher.app.close()
    if original_error is not None:
        raise original_error
    if observer_error is not None:
        raise observer_error


def main():
    args = arguments()
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    execute(args)


if __name__ == "__main__":
    main()
