from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from policy_switching.contracts import digest, write_json
from university_reproduction.evaluation.controller import Controller, Phase
from university_reproduction.evaluation.metrics import summarize
from university_reproduction.evaluation.observations import Observations
from university_reproduction.evaluation.sources import load_policy, prepare_source


def array(value):
    if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
        raise TypeError("MuJoCo评测记录必须来自CPU Tensor")
    return value.detach().numpy().copy()


def sealed(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def check_records(records):
    for row in records:
        if sealed(row["path"]) != row:
            raise ValueError(f"封存来源改变：{row['path']}")


class RowPolicy:
    def __init__(self, source):
        self.model = load_policy(source, device="cpu")

    @torch.inference_mode()
    def __call__(self, history):
        if history.device.type != "cpu" or not len(history):
            raise ValueError("确定性逐环境推理要求非空CPU历史")
        return torch.cat([self.model(row[None]) for row in history], dim=0)


def compare_replay(case, trace, results, output):
    source = Path(case["quantitative_case"])
    expected_results = json.loads((source / "results.json").read_text(encoding="utf-8"))
    expected = np.load(source / "trajectory.npz", allow_pickle=False)
    indices = case["env_indices"]
    if indices != list(range(8)):
        raise ValueError("组合录像必须重放量化会话前八条试次")
    checked, maximum = 0, 0.
    for local, original in enumerate(indices):
        result, reference = results[local], expected_results[original]
        for key in ("initial_pose", "reason", "success", "recovery_success", "entered_walking",
                    "walk_steps", "recovery_steps", "elapsed_control_steps", "first_failure_control_step"):
            if result[key] != reference[key]:
                raise ValueError(f"录像子集结果改变：环境{local}.{key}")
        end = result["elapsed_control_steps"]
        for name in trace:
            if name not in expected:
                raise ValueError(f"量化轨迹缺少录像字段{name}")
            actual, wanted = trace[name][:end, local], expected[name][:end, original]
            if actual.shape != wanted.shape or actual.dtype != wanted.dtype or not np.array_equal(actual, wanted):
                if np.issubdtype(actual.dtype, np.floating) and actual.shape == wanted.shape:
                    maximum = max(maximum, float(np.max(np.abs(actual - wanted))))
                raise ValueError(f"录像子集真实轨迹改变：环境{local}.{name}，最大差{maximum}")
            checked += int(actual.size)
    report = {"schema": "MuJoCoQuantitativeSubsetReplayV1", "passed": True,
              "quantitative_case": str(source.resolve()), "environment_indices": indices,
              "exact_control_trajectory": True, "exact_terminal_results": True,
              "checked_scalar_values": checked, "maximum_absolute_difference": maximum,
              "quantitative_trajectory": sealed(source / "trajectory.npz"),
              "quantitative_results": sealed(source / "results.json")}
    write_json(output / "subset_replay.json", report)
    return report


@torch.inference_mode()
def evaluate(case, output, *, max_control_steps=None):
    from .backend import Backend
    from .recording import Recording

    if max_control_steps is not None and (type(max_control_steps) is not int or max_control_steps <= 0):
        raise ValueError("短物理检查的控制步数必须为正整数")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    backend = recorder = None
    primary_error = None
    trajectory, events = [], []
    try:
        check_records(case["source_records"])
        backend = Backend(case, output)
        if backend.device != torch.device("cpu"):
            raise ValueError("当前MuJoCo测试要求CPU推理和物理状态")
        initial_audit = backend.audit()
        sources = case["sources"]
        policies = {task: RowPolicy(source) for task, source in sources.items()}
        references = {task: sources[task]["action_reference_rad"] if task in sources else backend.action_reference_rad
                      for task in ("recovery", "walking")}
        observation_refs = {task: sources[task]["action_contract"]["observation_reference_rad"] if task in sources
                            else backend.observation_reference_rad for task in ("recovery", "walking")}
        observations = Observations(backend.count, references["recovery"], references["walking"], "cpu",
            recovery_observation_reference=observation_refs["recovery"],
            walking_observation_reference=observation_refs["walking"])
        controller = Controller(backend.count, "cpu", backend.action_reference_rad,
            references["recovery"], references["walking"], recovery_policy=policies.get("recovery"),
            walking_policy=policies.get("walking"), mode="combined" if case["task"] == "switch" else case["task"])
        initial_state, initial_measured = backend.measurements()
        np.savez_compressed(output / "initial.npz", **{f"state_{key}": array(value)
                            for key, value in initial_state.items()})
        write_json(output / "initial.json", {"schema": "MuJoCoPairedInitialV1", "source_case": case["source_case"],
            "environment_indices": case["env_indices"], "source_records": case["source_records"],
            "parameters": initial_audit, "inference_batch_rows": 1})
        if case["video"]:
            recorder = Recording(backend, output, case["name"])
            recorder.capture(0., array(controller.phase), {key: array(value) for key, value in initial_measured.items()},
                             controller.failure_reasons, initial=True)
        preceding = None
        failure_steps = [None] * backend.count
        recovery_steps = np.zeros(backend.count, dtype=np.int64)
        expected_max = {"recovery": 400, "walking": 1250, "switch": 1675}[case["task"]]
        limit = expected_max if max_control_steps is None else min(expected_max, max_control_steps)
        for frame_id in range(limit):
            if controller.done.all():
                break
            inputs = observations.observe(frame_id, backend.state(), controller.command(), preceding)
            decision = controller.act(inputs)
            live = ~controller.done.clone()
            phase_step = controller.phase_steps.clone() + 1
            physical = backend.step(decision.backend_action, live)
            _, measured = backend.measurements()
            failed = torch.stack(tuple(physical["failures"].values())).any(0)
            active = live & ~failed
            reasons = ["+".join(backend.evaluation_terminal[index]["reasons"])
                       if bool(live[index] & failed[index]) else "" for index in range(backend.count)]
            current_step = backend.control_steps
            if current_step != frame_id + 1 or backend.physics_steps != current_step * 20:
                raise RuntimeError("MuJoCo控制与1ms物理调度计数不一致")
            record = {key: array(value) for key, value in measured.items()}
            record.update(phase=array(decision.phase), step=array(phase_step), active=array(active),
                global_control_step=np.full(backend.count, current_step, dtype=np.int64),
                command=array(decision.command), raw_recovery_action=array(decision.recovery_action),
                raw_walking_action=array(decision.walking_action), recovery_targets=array(decision.recovery_targets),
                walking_targets=array(decision.walking_targets), applied_targets=array(decision.applied_targets),
                backend_action=array(decision.backend_action), recovery_history=array(inputs.recovery),
                walking_history=array(inputs.walking), previous_recovery=array(inputs.previous_recovery),
                previous_walking=array(inputs.previous_walking), transfer_weight=array(decision.weight))
            record.update({key: array(value) for key, value in physical.items()
                           if key not in ("failures", "first_failure_evidence")})
            trajectory.append(record)
            recovery_steps += array(live & (decision.phase == Phase.RECOVERY)).astype(np.int64)
            committed = controller.commit(measured["height_m"], measured["tilt_rad"], measured["ready"], reasons)
            events.extend(committed["events"])
            for index, reason in enumerate(controller.failure_reasons):
                if reason and failure_steps[index] is None:
                    failure_steps[index] = current_step
            if recorder and (current_step % 2 == 0 or bool(committed["newly_done"].any()) or bool(controller.done.all())):
                recorder.capture(current_step * .02, array(controller.phase), record, controller.failure_reasons,
                                 write_video=current_step % 2 == 0)
            preceding = decision.applied_targets.clone()
            if current_step % 100 == 0 or bool(controller.done.all()) or current_step == limit:
                status = {"case": case["name"], "control_step": current_step,
                          "active": int((~controller.done).sum()), "success": int(controller.success.sum()),
                          "failed": sum(bool(reason) for reason in controller.failure_reasons)}
                write_json(output / "status.json", status)
                print("MUJOCO_EVALUATION_PROGRESS " + json.dumps(status), flush=True)
        smoke = max_control_steps is not None
        if not controller.done.all() and not smoke:
            raise RuntimeError("MuJoCo正式评测达到阶段期限仍有未终止试次")
        trace = {name: np.stack([row[name] for row in trajectory]) for name in trajectory[0]}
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
        final_audit = backend.audit()
        if initial_audit["parameters_sha256"] != final_audit["parameters_sha256"]:
            raise ValueError("MuJoCo参数在控制期间改变")
        closing_recorder, recorder = recorder, None
        recording = closing_recorder.close() if closing_recorder else None
        replay = compare_replay(case, trace, results, output) if case["video"] and not smoke else None
        summary = summarize(trace, results, case["task"])
        summary.update(completed=bool(controller.done.all()) and not smoke, tool_completed=True,
            smoke_only=smoke, acceptance_eligible=not (smoke or case.get("is_shard", False)), case=case, simulator="MuJoCo",
            world_model=False, actor_privileged=False, gate_observations="truth", inference_batch_rows=1,
            torch_threads=1, initial_audit=initial_audit, final_audit=final_audit,
            source_checkpoint_verifications={task: source["model_verification"] for task, source in sources.items()},
            source_Isaac_checkpoint_verifications=case["source_Isaac_checkpoint_verifications"],
            source_verification_status={task: source["source_verification"] for task, source in sources.items()},
            actual_control_steps=backend.control_steps, actual_physics_steps=backend.physics_steps,
            physics_step_scope="global_1ms_schedule_ticks_per_environment_counts_in_audit",
            subset_replay=replay, video=sealed(output / "video.mp4") if case["video"] else None,
            recording=recording, first_failure_evidence=backend.evaluation_terminal)
        if smoke or case.get("is_shard", False):
            summary.update(accepted=False, accepted_fixed_samples=False)
        backend.close()
        backend = None
        summary["files"] = [sealed(path) for path in sorted(output.rglob("*")) if path.is_file()]
        write_json(output / "summary.json", summary)
        return summary
    except BaseException as error:
        primary_error = error
        write_json(output / "failure.json", {"error": type(error).__name__, "message": str(error),
            "traceback": traceback.format_exc(), "saved_before_cleanup": True})
        traceback.clear_frames(error.__traceback__)
        if trajectory:
            np.savez_compressed(output / "partial_trajectory.npz", **{name: np.stack([row[name] for row in trajectory])
                                  for name in trajectory[0]})
        write_json(output / "partial_stage_events.json", events)
        raise
    finally:
        cleanup_errors = []
        if recorder is not None:
            try:
                recorder.close()
            except BaseException as error:
                cleanup_errors.append(error)
        if backend is not None:
            try:
                backend.close()
            except BaseException as error:
                cleanup_errors.append(error)
        if cleanup_errors:
            write_json(output / "cleanup_failure.json", {"primary_error_preserved": primary_error is not None,
                "errors": [{"error": type(error).__name__, "message": str(error)} for error in cleanup_errors]})
            if primary_error is None:
                raise RuntimeError("MuJoCo评测资源关闭失败，见cleanup_failure.json") from cleanup_errors[0]


def main():
    parser = argparse.ArgumentParser(description="四最终策略MuJoCo独立物理评测")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-control-steps", type=int)
    args = parser.parse_args()
    document = json.loads(args.plan.read_text(encoding="utf-8"))
    check_records(document["implementation_records"])
    matches = [case for case in document["cases"] if case["name"] == args.case]
    if len(matches) != 1:
        raise ValueError("MuJoCo任务须在冻结plan中唯一存在")
    case = matches[0]
    for task, source in case["sources"].items():
        if prepare_source(case["arm"], task) != source:
            raise ValueError("MuJoCo冻结checkpoint来源改变")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "case.json", case)
    summary = evaluate(case, args.output, max_control_steps=args.max_control_steps)
    print("MUJOCO_EVALUATION_COMPLETE " + json.dumps({"case": case["name"], "completed": summary["completed"],
          "smoke_only": summary["smoke_only"], "accepted": summary["accepted"]}), flush=True)


if __name__ == "__main__":
    main()
