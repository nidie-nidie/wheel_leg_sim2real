from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback
import hashlib

import numpy as np
import torch

from policy_switching.contracts import write_json
from mujoco_sim2sim.worker import RowPolicy, array, check_records, sealed
from university_reproduction.evaluation.controller import Controller, Phase
from university_reproduction.evaluation.metrics import summarize
from university_reproduction.evaluation.observations import Observations


def compare_video(case, trace, results, output):
    source = Path(case["quantitative_case"])
    if case["engine"] != "mujoco":
        report = {"quantitative_subset": False, "independent_eight_pose_session": True,
                  "reason": "Isaac_creation_randomization_depends_on_environment_count",
                  "quantitative_case": str(source)}
    else:
        expected_results = json.loads((source / "results.json").read_text(encoding="utf-8"))
        checked = 0
        with np.load(source / "trajectory.npz", allow_pickle=False) as expected:
            for index, result in enumerate(results):
                for name in ("reason", "success", "recovery_success", "entered_walking", "walk_steps",
                             "recovery_steps", "elapsed_control_steps", "first_failure_control_step"):
                    if result[name] != expected_results[index][name]:
                        raise ValueError(f"录像子集终点不同：{index}.{name}")
                end = result["elapsed_control_steps"]
                for name, values in trace.items():
                    actual, wanted = values[:end, index], expected[name][:end, index]
                    equal = (np.array_equal(actual, wanted, equal_nan=True)
                             if np.issubdtype(actual.dtype, np.floating) else np.array_equal(actual, wanted))
                    if not equal:
                        raise ValueError(f"录像真实前缀不同：{index}.{name}")
                    checked += actual.size
        report = {"quantitative_subset": True, "exact_prefix": True,
                  "checked_scalar_values": checked, "environment_indices": list(range(8))}
    write_json(output / "video_replay.json", report)
    return report


@torch.inference_mode()
def evaluate(case, output, smoke_steps=None):
    backend = recorder = None
    records, events = [], []
    try:
        for source in case["sources"].values():
            check_records([source["checkpoint"]])
        if case["engine"] == "isaac":
            from .isaac_backend import IsaacBackend

            backend = IsaacBackend(case, output)
        else:
            from .mujoco_backend import MuJoCoBackend

            backend = MuJoCoBackend(case, output)
        first_audit = backend.audit()
        sources = case["sources"]
        policies = {task: RowPolicy(source) for task, source in sources.items()}
        references = {task: sources[task]["action_reference_rad"] if task in sources else backend.action_reference_rad
                      for task in ("recovery", "walking")}
        observation_refs = {task: sources[task]["action_contract"]["observation_reference_rad"] if task in sources
                            else backend.observation_reference_rad for task in references}
        observations = Observations(backend.count, references["recovery"], references["walking"], "cpu",
            recovery_observation_reference=observation_refs["recovery"],
            walking_observation_reference=observation_refs["walking"])
        controller = Controller(backend.count, "cpu", backend.action_reference_rad,
            references["recovery"], references["walking"], recovery_policy=policies.get("recovery"),
            walking_policy=policies.get("walking"), mode="combined" if case["task"] == "switch" else case["task"])
        state, measured = backend.measurements()
        np.savez_compressed(output / "initial.npz", **{f"state_{key}": array(value) for key, value in state.items()})
        write_json(output / "initial.json", {"case": case, "parameters": first_audit,
                   "policy_source_is_separate_from_mechanism": True})
        if case["video"]:
            if case["engine"] == "isaac":
                from university_reproduction.evaluation.recording import EvaluationRecording

                recorder = EvaluationRecording(backend.backend, output, case["name"])
                recorder.warmup()
            else:
                from mujoco_sim2sim.recording import Recording

                recorder = Recording(backend, output, case["name"])
            recorder.capture(0., array(controller.phase), {key: array(value) for key, value in measured.items()},
                             controller.failure_reasons, initial=True)
        preceding = None
        failure_steps = [None] * backend.count
        recovery_steps = np.zeros(backend.count, dtype=np.int64)
        maximum = {"recovery": 400, "walking": 1250, "switch": 1675}[case["task"]]
        limit = maximum if smoke_steps is None else min(maximum, smoke_steps)
        for frame in range(limit):
            if controller.done.all():
                break
            inputs = observations.observe(frame, backend.state(), controller.command(), preceding)
            decision = controller.act(inputs)
            live = ~controller.done.clone()
            phase_step = controller.phase_steps.clone() + 1
            physical = backend.step(decision.backend_action, live)
            _, measured = backend.measurements()
            failed = torch.stack(tuple(physical["failures"].values())).any(0)
            reasons = ["+".join(backend.evaluation_terminal[index]["reasons"])
                       if bool(live[index] & failed[index]) else "" for index in range(backend.count)]
            step = backend.control_steps
            if step != frame + 1 or backend.physics_steps != step * backend.solver_substeps:
                raise RuntimeError("闭链回放实际时钟与调度不符")
            row = {key: array(value) for key, value in measured.items()}
            row.update(phase=array(decision.phase), step=array(phase_step), active=array(live & ~failed),
                global_control_step=np.full(backend.count, step, dtype=np.int64), command=array(decision.command),
                raw_recovery_action=array(decision.recovery_action), raw_walking_action=array(decision.walking_action),
                recovery_targets=array(decision.recovery_targets), walking_targets=array(decision.walking_targets),
                applied_targets=array(decision.applied_targets), backend_action=array(decision.backend_action),
                recovery_history=array(inputs.recovery), walking_history=array(inputs.walking),
                previous_recovery=array(inputs.previous_recovery), previous_walking=array(inputs.previous_walking),
                transfer_weight=array(decision.weight),
                virtual_position_residual_rad=array(backend.state()["virtual_position_residual_rad"]),
                virtual_velocity_residual_rad_s=array(backend.state()["virtual_velocity_residual_rad_s"]))
            row.update({key: array(value) for key, value in physical.items() if isinstance(value, torch.Tensor)})
            records.append(row)
            recovery_steps += array(live & (decision.phase == Phase.RECOVERY)).astype(np.int64)
            committed = controller.commit(measured["height_m"], measured["tilt_rad"], measured["ready"], reasons)
            events.extend(committed["events"])
            for index, reason in enumerate(controller.failure_reasons):
                if reason and failure_steps[index] is None:
                    failure_steps[index] = step
            if recorder and (step % 2 == 0 or bool(committed["newly_done"].any()) or controller.done.all()):
                recorder.capture(step * .02, array(controller.phase), row, controller.failure_reasons,
                                 write_video=step % 2 == 0)
            preceding = decision.applied_targets.clone()
            if step % 50 == 0 or controller.done.all():
                progress = {"control_step": step, "active": int((~controller.done).sum()),
                            "success": int(controller.success.sum())}
                write_json(output / "status.json", progress)
                print("REPLAY_PROGRESS " + json.dumps(progress), flush=True)
        if smoke_steps is None and not controller.done.all():
            raise RuntimeError("正式回放达到全部期限仍有未终止试次")
        trace = {key: np.stack([row[key] for row in records]) for key in records[0]}
        np.savez_compressed(output / "trajectory.npz", **trace)
        results = [{"environment": index, "source_environment": case["env_indices"][index],
            "initial_pose": case["env_indices"][index] % 8, "reason": controller.failure_reasons[index],
            "success": bool(controller.success[index]), "recovery_success": bool(controller.recovery_success[index]),
            "entered_walking": bool(controller.entered_walking[index]), "walk_steps": int(controller.walk_steps[index]),
            "recovery_steps": int(recovery_steps[index]), "elapsed_control_steps": int(controller.elapsed_steps[index]),
            "first_failure_control_step": failure_steps[index], "guard_evidence": backend.evaluation_terminal.get(index)}
            for index in range(backend.count)]
        write_json(output / "results.json", results)
        write_json(output / "stage_events.json", events)
        last_audit = backend.audit()
        if first_audit["parameters_sha256"] != last_audit["parameters_sha256"]:
            raise ValueError("回放过程中物理参数改变")
        if recorder:
            recorder.close()
            recorder = None
        video_check = compare_video(case, trace, results, output) if case["video"] and smoke_steps is None else None
        summary = summarize(trace, results, case["task"])
        summary.update(completed=smoke_steps is None and bool(controller.done.all()), tool_completed=True,
            smoke_only=smoke_steps is not None, case=case, engine=case["engine"], policy_arm=case["policy_arm"],
            mechanism="scut", world_model=False, training_physics_equivalent=False, hardware_verified=False,
            gate_observations="truth", actor_privileged=False, inference_batch_rows=1,
            initial_audit=first_audit, final_audit=last_audit, video_replay=video_check,
            actual_control_steps=backend.control_steps, actual_physics_steps=backend.physics_steps,
            case_identity_sha256=hashlib.sha256(json.dumps(case, sort_keys=True,
                separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest())
        summary["acceptance_eligible"] = not case.get("is_shard", False) and not case["video"] and smoke_steps is None
        if not summary["acceptance_eligible"]:
            summary.update(accepted=False, accepted_fixed_samples=False)
        backend.close()
        backend = None
        summary["files"] = [sealed(path) for path in sorted(output.rglob("*")) if path.is_file()]
        write_json(output / "summary.json", summary)
        write_json(output / "completion.json", {"completed": summary["completed"],
                   "tool_completed": True, "summary": sealed(output / "summary.json")})
        return summary
    except BaseException as error:
        write_json(output / "failure.json", {"error": type(error).__name__, "message": str(error),
                   "traceback": traceback.format_exc()})
        if backend is not None:
            from .response import MappedResponse

            responses = backend.backend.response if case["engine"] == "isaac" else backend.response
            responses = responses if isinstance(responses, list) else [responses]
            faults = [{"environment_or_batch": index,
                       "compute_stage": getattr(response, "compute_stage", "not_started"),
                       "inputs": getattr(response, "fault_inputs", {}),
                       "completed_substeps": response.records}
                      for index, response in enumerate(responses) if isinstance(response, MappedResponse)]
            torch.save({"mapping": faults, "case": case,
                        "physical_state": backend.backend._physics_values() if case["engine"] == "isaac"
                            else backend._physical()}, output / "tool_failure_state.pt")
        if records:
            np.savez_compressed(output / "partial_trajectory.npz", **{key: np.stack([row[key] for row in records])
                                                                   for key in records[0]})
        raise
    finally:
        if recorder:
            recorder.writer.close()
        if backend is not None:
            backend.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-steps", type=int)
    args = parser.parse_args()
    document = json.loads(args.plan.read_text(encoding="utf-8"))
    check_records(document["implementation_records"])
    case = next(item for item in document["cases"] if item["name"] == args.case)
    check_records(case["physical_case"]["source_records"])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "case.json", case)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    launcher = None
    if case["engine"] == "isaac":
        from isaaclab.app import AppLauncher

        launcher = AppLauncher(headless=True, device="cuda:0", enable_cameras=case["video"])
    try:
        evaluate(case, args.output, args.smoke_steps)
    finally:
        if launcher:
            launcher.app.close()


if __name__ == "__main__":
    main()
