from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import traceback

import torch

from university_reproduction.recovery.prepare import identity
from university_reproduction.tools.acceleration_trace import seal, write_json
from university_reproduction.tools.reproduce_scut_closure import check_inputs, read, verify_initial_evidence
from university_reproduction.tools.scut_closure_trace import (
    DiagnosticBoundaryReached, SCUTClosureTrace, compare_tree, observe_worker,
)


OVERRIDE = {"scope": "diagnostic_process_only_before_SimulationContext_creation",
    "field": "cfg.sim.physx.solver_type", "source_value": 0, "diagnostic_value": 1,
    "source_solver": "PGS", "diagnostic_solver": "TGS",
    "position_iterations": 96, "velocity_iterations": 4,
    "formal_training_contract_validated": False}


def parameter_hash(parameters):
    return hashlib.sha256(json.dumps(parameters, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def compare_physical_parameters(actual_path, source_path, normalized_source_path=None):
    actual, source = read(actual_path), read(source_path)
    for label, row in (("actual", actual), ("source", source)):
        if parameter_hash(row["parameters"]) != row["parameters_sha256"]:
            raise ValueError("真实物理参数内容与摘要不同：" + label)
    actual_solver, source_solver = actual["parameters"]["solver"], source["parameters"]["solver"]
    if source_solver["solver"] != "PGS" or actual_solver["solver"] != "TGS":
        raise ValueError("诊断必须比较来源PGS与实际TGS")
    normalized_solver = {**source_solver, "solver": "TGS"}
    compare_tree(actual_solver, normalized_solver, "solver_only_change")
    # 仅允许完整物理参数中的求解器名称变化。
    source["parameters"]["solver"] = normalized_solver
    compare_tree(actual["parameters"], source["parameters"], "all_physical_parameters_except_solver_name")
    result = {"source": seal(source_path), "actual": seal(actual_path),
        "source_parameters_sha256": source["parameters_sha256"],
        "actual_parameters_sha256": actual["parameters_sha256"],
        "source_solver": source_solver, "actual_solver": actual_solver,
        "all_other_physical_parameters_exact": True}
    if normalized_source_path is not None:
        source["parameters_sha256"] = parameter_hash(source["parameters"])
        write_json(normalized_source_path, source)
        result["derived_source_readback_for_comparison"] = seal(normalized_source_path)
        result["derived_source_semantics"] = "source_readback_with_only_solver_name_and_its_parameter_hash_changed"
    return result


def compare_initial_tgs(actual, source, output):
    actual_audit, source_audit = actual["audit"], source["audit"]
    derived_path = output / "derived_source_readback_with_tgs_solver.json"
    proof = compare_physical_parameters(actual_audit["readback_path"], source_audit["readback_path"], derived_path)
    if (actual_audit["parameters_sha256"] != proof["actual_parameters_sha256"]
            or source_audit["parameters_sha256"] != proof["source_parameters_sha256"]):
        raise ValueError("初始化audit摘要没有对应真实物理回读")
    expected = deepcopy(source)
    # 参数差异已在两份原始回读之间逐项验证；复用原核验检查NPZ及其余完整audit。
    expected["audit"]["parameters_sha256"] = actual_audit["parameters_sha256"]
    expected["audit"]["readback_path"] = str(derived_path)
    verify_initial_evidence(actual, expected, output)
    write_json(output / "solver_only_initial_parameters.json", proof)
    return proof


class TGSClosureTrace(SCUTClosureTrace):
    def __init__(self, output, source_manifest, source_metadata, facts):
        super().__init__(output, source_manifest, source_metadata)
        self.facts = facts
        self.initial_parameters = None

    def attach_environment(self, direct):
        actual_path = direct._run_dir / "physics/physical_readback_00000000.json"
        source_path = self.source_manifest["initial_validation"]["audit"]["readback_path"]
        self.initial_parameters = compare_physical_parameters(actual_path, source_path)
        metadata = direct.metadata()
        if metadata["parameters_sha256"] != self.initial_parameters["actual_parameters_sha256"]:
            raise ValueError("TGS服务元数据没有使用实际物理参数摘要")
        self.source_metadata = {**self.source_metadata, "parameters_sha256": metadata["parameters_sha256"]}
        super().attach_environment(direct)
        path = self.output / "layout.json"
        layout = read(path)
        layout.update(scene_solver_creation_override=OVERRIDE,
            solver_intervention="TGS_selected_before_scene_creation; no_runtime_iteration_mutation",
            actual_solver_readback=direct.backend._solver_readback,
            physical_parameters_comparison=self.initial_parameters,
            comparison_scope="same_initial_parameters_except_solver; later_prefixes_can_diverge")
        with path.open("w", encoding="utf-8") as stream:
            json.dump(layout, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        write_json(self.output / "tgs_initial_metadata.json", {
            "actual_environment_metadata": metadata, "override": OVERRIDE,
            "source_identity_is_reference_only": True, "formal_training_contract_validated": False})


@contextmanager
def tgs_scene_override(facts):
    from policy_switching.training.sources import WORKSPACE_PROFILE, use_training_sources

    use_training_sources({"source_profile": WORKSPACE_PROFILE})
    import recovery.randomized_multi_pose_env as configuration
    import supermimic_isaac.asset_profile as asset_profile
    from isaaclab.sim import SimulationContext
    from pxr import PhysxSchema, UsdPhysics

    original_build, original_readback = configuration.build_randomized_multi_pose_cfg, asset_profile.solver_readback
    if SimulationContext.instance() is not None:
        raise RuntimeError("TGS配置必须在SimulationContext创建之前安装")

    def build(config):
        if SimulationContext.instance() is not None or facts["configuration_calls"] != 0:
            raise RuntimeError("TGS诊断只允许一次创建前配置")
        cfg = original_build(config)
        if cfg.sim.physx.solver_type != 0:
            raise ValueError("来源配置没有采用PGS")
        cfg.sim.physx.solver_type = 1
        facts["configuration_calls"] += 1
        facts["configured_solver_type"] = cfg.sim.physx.solver_type
        return cfg

    def solver_readback(env):
        stage = env.sim.stage
        scenes = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
        if len(scenes) != 1:
            raise ValueError("TGS诊断必须只有一个实际PhysicsScene")
        solver = PhysxSchema.PhysxSceneAPI(scenes[0]).GetSolverTypeAttr().Get()
        if solver != "TGS":
            raise ValueError("实际场景没有采用TGS：" + str(solver))
        paths = list(env.robot.root_physx_view.prim_paths)
        if len(paths) != 8192 or env.num_envs != 8192:
            raise ValueError("TGS实际articulation没有覆盖8192环境")
        for path in paths:
            api = PhysxSchema.PhysxArticulationAPI(stage.GetPrimAtPath(path))
            position = api.GetSolverPositionIterationCountAttr().Get()
            velocity = api.GetSolverVelocityIterationCountAttr().Get()
            if (position, velocity) != (96, 4):
                raise ValueError(f"TGS实际articulation迭代不同：{path}, {position}/{velocity}")
        result = {"scene_path": str(scenes[0].GetPath()), "solver": solver,
            "position_iterations": 96, "velocity_iterations": 4, "checked_environments": len(paths),
            "source": "stage.PhysxSceneAPI/PhysxArticulationAPI"}
        facts["solver_readback_calls"] += 1
        facts["actual_solver_readback"] = result
        return result

    configuration.build_randomized_multi_pose_cfg, asset_profile.solver_readback = build, solver_readback
    try:
        yield
    finally:
        configuration.build_randomized_multi_pose_cfg, asset_profile.solver_readback = original_build, original_readback
        facts["temporary_functions_restored"] = True


def main():
    parser = argparse.ArgumentParser(description="SCUT闭链TGS有界诊断，保持生产文件与保护")
    for name in ("config", "source-run", "preflight-report", "capacity-report", "output", "pgs-baseline"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    config, manifest, metadata, _, _, sources = check_inputs(args)
    baseline_result = read(args.pgs_baseline / "result.json")
    if (baseline_result.get("expected_original_failure_reproduced") is not True
            or baseline_result.get("exact_source_losses") is not True
            or baseline_result.get("exact_source_fault_tensors") is not True
            or baseline_result["parameters_sha256"] != metadata["parameters_sha256"]
            or baseline_result["initial_model_sha256"] != manifest["initial_model_sha256"]):
        raise ValueError("TGS比较要求已经精确复现的PGS基线")
    sources.extend(seal(args.pgs_baseline / name) for name in
                   ("result.json", "trace/physics_steps.pt", "trace/ppo_updates.json", "trace/layout.json"))
    if args.check_inputs:
        print(json.dumps({"schema": "SCUTTGSDiagnosticInputsV1", "inputs_verified": True,
            "override": OVERRIDE, "identity_is_production_reference_only": True,
            "isaac_started": False, "physics_step_limit": 223, "sources": sources}, ensure_ascii=False), flush=True)
        return
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    facts = {"configuration_calls": 0, "solver_readback_calls": 0, "temporary_functions_restored": False}
    write_json(args.output / "diagnostic_inputs.json", {"schema": "SCUTTGSDiagnosticInputsV1",
        "sources": sources, "diagnostic_code": [seal(Path(__file__)),
            seal(Path(__file__).with_name("reproduce_scut_closure.py")),
            seal(Path(__file__).with_name("scut_closure_trace.py"))],
        "override": OVERRIDE, "original_worker_mode": "train", "original_update_budget": config["updates"],
        "formal_training_started": False, "physics_step_limit": 223})
    trace = TGSClosureTrace(args.output / "trace", manifest, metadata, facts)
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    from isaaclab.app import AppLauncher

    launcher = AppLauncher({"headless": True, "device": "cuda:0", "livestream": -1, "enable_cameras": False})
    failure = failure_traceback = None
    try:
        from university_reproduction.recovery.worker import execute

        try:
            with tgs_scene_override(facts), observe_worker(trace):
                execute(SimpleNamespace(output=args.output, mode="train", resume=None), config)
        except BaseException as error:
            failure, failure_traceback = error, traceback.format_exc()
        write_json(args.output / "original_exception.json", {"error": type(failure).__name__,
            "message": str(failure), "traceback": failure_traceback})
        trace.save()
        if trace.observer_errors:
            raise RuntimeError("TGS诊断存在观察器错误") from failure
        boundary = type(failure) is DiagnosticBoundaryReached and len(trace.rows) == 223
        physical_guard = type(failure) is RuntimeError and str(failure).startswith("真实机构物理保护停止：physics_step=")
        fault_path = args.output / "environment/physics/first_loop_closure_failure.pt"
        if physical_guard:
            fault = torch.load(fault_path, map_location="cpu", weights_only=False)
            if fault["failure"] != "loop_closure" or fault["physics_step"] != len(trace.rows):
                raise ValueError("TGS原闭链保护没有对应的真实故障记录")
        if not (boundary or physical_guard):
            raise RuntimeError("TGS诊断出现预期之外的错误：" + repr(failure)) from failure
        if (not 1 <= len(trace.rows) <= 223 or trace.counts["compute"] != len(trace.rows)
                or trace.counts["guard"] != len(trace.rows) or facts["configuration_calls"] != 1
                or facts["solver_readback_calls"] < 1 or not facts["temporary_functions_restored"]):
            raise ValueError("TGS有界物理计数或实际求解器回读缺失")
        current_manifest = read(args.output / "manifest.json")
        comparison = compare_initial_tgs(current_manifest["initial_validation"], manifest["initial_validation"], args.output)
        compare_tree(current_manifest["initial_model_sha256"], manifest["initial_model_sha256"], "initial_model")
        for record in sources:
            compare_tree(seal(record["path"]), record, "source_unchanged")
        compare_tree(identity(config), manifest["identity"], "production_identity_unchanged")
        result = {"schema": "SCUTTGSDiagnosticResultV1", "diagnostic_completed": True,
            "outcome": "original_loop_closure_guard" if physical_guard else "bounded_prefix_completed",
            "recorded_physics_steps": len(trace.rows), "ppo_updates": trace.updates,
            "maximum_loop_error_m": max(row["global_maximum_loop_error_m"] for row in trace.rows),
            "override": OVERRIDE, "actual_solver": facts, "initial_parameters_comparison": comparison,
            "sources_unchanged": True, "production_identity_reference": config["identity_sha256"],
            "production_contract_validated_for_tgs": False, "formal_training_started": False,
            "quality_acceptance": False, "same_state_single_interval_causality": False,
            "comparison_scope": "full_prefixes_from_same_initialization_with_different_scene_solvers",
            "fault_file": seal(fault_path) if physical_guard else None}
        write_json(args.output / "diagnostic_manifest.json", {"original_worker_manifest": seal(args.output / "manifest.json"),
            "production_identity_is_reference_only": True, "actual_solver": facts["actual_solver_readback"],
            "override": OVERRIDE, "physical_parameters_sha256": comparison["actual_parameters_sha256"]})
        write_json(args.output / "result.json", result)
        print("SCUT_TGS_DIAGNOSTIC_COMPLETE " + json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException as error:
        write_json(args.output / "diagnostic_failure.json", {"error": type(error).__name__,
            "message": str(error), "traceback": traceback.format_exc(), "actual_solver_facts": facts})
        import omni.kit.app

        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
