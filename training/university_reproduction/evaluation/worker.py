from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from policy_switching.contracts import digest, write_json
from .run import assert_identity, read
from .sources import prepare_source, load_policy


def array(value):
    return value.detach().cpu().numpy().copy()


def sealed(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def quarantine(backend, retired):
    healthy = torch.ones(backend.count, dtype=torch.bool, device=backend.device)
    healthy[retired] = False

    def snapshot():
        return {"joint_position": backend.robot.data.joint_pos[healthy].clone(),
                "joint_velocity": backend.robot.data.joint_vel[healthy].clone(),
                "root": backend.robot.data.root_link_state_w[healthy].clone(),
                "body_position": backend.robot.data.body_link_pos_w[healthy].clone(),
                "body_quaternion": backend.robot.data.body_link_quat_w[healthy].clone(),
                "body_velocity": backend.robot.data.body_com_vel_w[healthy].clone(),
                "contacts": backend.contact_forces[healthy].clone(),
                "actual_force": backend.robot.root_physx_view.get_dof_actuation_forces()[healthy].clone(),
                "reset_generation": backend._reset_generation[healthy].clone(),
                "pace_history": backend.response.history[:, healthy].clone(),
                "pace_wheel": backend.response.wheel_state[healthy].clone(),
                "pace_steps": backend.response.steps[healthy].clone()}

    before = snapshot()
    reset = backend.reset(retired, retired.remainder(8))
    after = snapshot()
    if reset.get("strict_passed") is not True or any(not torch.equal(before[name], after[name]) for name in before):
        torch.save({"retired": retired.cpu(), "before": before, "after": after},
                   backend.run_dir / "evaluation_quarantine_changed_live.pt")
        raise RuntimeError("技术隔离重置失败或改变了存活试次的状态/PACE")


@torch.inference_mode()
def evaluate(case, output, device):
    from .backend import create_backend
    from .controller import Controller, Phase
    from .metrics import summarize
    from .observations import Observations
    from .recording import EvaluationRecording

    backend = recorder = None
    trajectory, events = [], []
    try:
        backend = create_backend(case, device, output)
        initial_audit = backend.audit()
        sources = case["sources"]
        policies = {task: load_policy(source, device=device) for task, source in sources.items()}
        references = {task: sources[task]["action_reference_rad"] if task in sources
                      else backend.action_reference_rad for task in ("recovery", "walking")}
        obs_references = {task: sources[task]["action_contract"]["observation_reference_rad"]
                          if task in sources else backend.observation_reference_rad
                          for task in ("recovery", "walking")}
        observations = Observations(backend.count, references["recovery"], references["walking"], device,
            recovery_observation_reference=obs_references["recovery"],
            walking_observation_reference=obs_references["walking"])
        controller = Controller(backend.count, device, backend.action_reference_rad,
            references["recovery"], references["walking"], recovery_policy=policies.get("recovery"),
            walking_policy=policies.get("walking"), mode="combined" if case["task"] == "switch" else case["task"])
        if case["video"]:
            recorder = EvaluationRecording(backend, output, case["name"])
            recorder.warmup()
            _, initial_measurements = backend.measurements()
            recorder.capture(0., array(controller.phase), {key: array(value)
                for key, value in initial_measurements.items()}, controller.failure_reasons, initial=True)
        initial = {"schema": "FourPolicyEvaluationInitialV1", "pose_indices": list(range(8)),
                   "environment_pose_indices": [index % 8 for index in range(backend.count)],
                   "parameters": initial_audit, "seed": case["seed"],
                   "state": {key: array(value) for key, value in backend.state().items()},
                   "joint_position": array(backend.robot.data.joint_pos),
                   "root_link_state_w": array(backend.robot.data.root_link_state_w)}
        np.savez_compressed(output / "initial.npz", **{key: value for key, value in initial.items()
            if isinstance(value, np.ndarray)}, **{f"state_{key}": value for key, value in initial["state"].items()})
        write_json(output / "initial.json", {key: value for key, value in initial.items()
                   if key not in ("state", "joint_position", "root_link_state_w")})
        applied_targets = None
        start_step = int(backend.sim.current_time_step_index)
        start_time = float(backend.sim.current_time)
        first_failure = [None] * backend.count
        recovery_steps = np.zeros(backend.count, dtype=np.int64)
        expected_max = {"recovery": 400, "walking": 1250, "switch": 1675}[case["task"]]
        for frame_id in range(expected_max):
            if controller.done.all():
                break
            state = backend.state()
            inputs = observations.observe(frame_id, state, controller.command(), applied_targets)
            decision = controller.act(inputs)
            active_before = ~controller.done.clone()
            phase_step = controller.phase_steps.clone() + 1
            backend.evaluation_live.copy_(active_before)
            result = backend.step(decision.backend_action)
            _, measured = backend.measurements()
            physical_failed = torch.stack(tuple(result["failures"].values())).any(0)
            failures = ["+".join(backend.evaluation_terminal[index]["reasons"])
                        if bool(active_before[index] & physical_failed[index]) else ""
                        for index in range(backend.count)]
            active = active_before & ~physical_failed
            current_step = backend.control_steps
            elapsed = float(backend.sim.current_time) - start_time
            tolerance = max(1e-6, np.finfo(np.float32).eps * max(1., elapsed))
            if (int(backend.sim.current_time_step_index) != start_step + current_step * 4
                    or abs(elapsed - current_step * .02) > tolerance):
                raise RuntimeError("评测控制时钟与真实物理子步不一致")
            record = {key: array(value) for key, value in measured.items()}
            record.update(phase=array(decision.phase), step=array(phase_step), active=array(active),
                global_control_step=np.full(backend.count, current_step, dtype=np.int64),
                command=array(decision.command), raw_recovery_action=array(decision.recovery_action),
                raw_walking_action=array(decision.walking_action),
                recovery_targets=array(decision.recovery_targets), walking_targets=array(decision.walking_targets),
                applied_targets=array(decision.applied_targets), backend_action=array(decision.backend_action),
                recovery_history=array(inputs.recovery), walking_history=array(inputs.walking),
                previous_recovery=array(inputs.previous_recovery), previous_walking=array(inputs.previous_walking),
                transfer_weight=array(decision.weight), loop_error_m=array(backend.evaluation_loop),
                collider_minimum_height_m=array(backend.evaluation_minimum),
                motor_saturation_fraction=array(backend.evaluation_saturation),
                torque_nm=array(backend.last_effort), unclipped_torque_nm=array(backend.last_unclipped_effort),
                joint_position=array(backend.robot.data.joint_pos), joint_velocity=array(backend.robot.data.joint_vel))
            record.update({key: array(value) for key, value in backend.evaluation_peaks.items()})
            trajectory.append(record)
            recovery_steps += array(active_before & (decision.phase == Phase.RECOVERY)).astype(np.int64)
            commit = controller.commit(measured["height_m"], measured["tilt_rad"], measured["ready"], failures)
            events.extend(commit["events"])
            for index, reason in enumerate(controller.failure_reasons):
                if reason and first_failure[index] is None:
                    first_failure[index] = current_step
            if recorder and (current_step % 2 == 0 or bool(commit["newly_done"].any()) or bool(controller.done.all())):
                recorder.capture(current_step * .02, array(controller.phase), record, controller.failure_reasons,
                                 write_video=current_step % 2 == 0)
            applied_targets = decision.applied_targets.clone()
            if current_step % 100 == 0 or bool(controller.done.all()):
                status = {"control_step": current_step, "active": int((~controller.done).sum()),
                          "success": int(controller.success.sum()),
                          "failed": sum(bool(value) for value in controller.failure_reasons)}
                write_json(output / "status.json", status)
                print("EVALUATION_PROGRESS " + json.dumps(status), flush=True)
            # 已终止试次只作技术隔离；这些行不再进入任何成功或状态质量统计。
            retired = controller.done.nonzero().flatten()
            if len(retired) and not controller.done.all():
                quarantine(backend, retired)
        if not controller.done.all():
            raise RuntimeError("评测达到全部阶段期限后仍有未终止试次")
        trace = {name: np.stack([row[name] for row in trajectory]) for name in trajectory[0]}
        np.savez_compressed(output / "trajectory.npz", **trace)
        final = []
        for index in range(backend.count):
            reason = controller.failure_reasons[index]
            final.append({"environment": index, "initial_pose": index % 8,
                "reason": reason, "success": bool(controller.success[index]),
                "recovery_success": bool(controller.recovery_success[index]),
                "entered_walking": bool(controller.entered_walking[index]),
                "walk_steps": int(controller.walk_steps[index]), "recovery_steps": int(recovery_steps[index]),
                "elapsed_control_steps": int(controller.elapsed_steps[index]),
                "first_failure_control_step": first_failure[index],
                "guard_evidence": backend.evaluation_terminal.get(index)})
        write_json(output / "results.json", final)
        write_json(output / "stage_events.json", events)
        final_audit = backend.audit()
        if initial_audit["parameters_sha256"] != final_audit["parameters_sha256"]:
            raise ValueError("评测期间实际物理参数发生变化")
        if recorder:
            recorder.close()
            recorder = None
        summary = summarize(trace, final, case["task"])
        summary.update(completed=True, case=case, gate_observations="truth",
            training_critic_privileged=True, actor_privileged=False,
            initial_audit=initial_audit, final_audit=final_audit,
            continuous_parameters_unchanged=True, world_model=False,
            actual_control_steps=backend.control_steps, actual_physics_steps=backend.physics_steps,
            source_checkpoint_verifications={key: value["model_verification"] for key, value in sources.items()},
            video=sealed(output / "video.mp4") if case["video"] else None,
            first_failure_evidence=backend.evaluation_terminal)
        summary["files"] = [sealed(path) for path in sorted(output.rglob("*")) if path.is_file()]
        write_json(output / "summary.json", summary)
        return summary
    except BaseException as error:
        write_json(output / "failure.json", {"error": type(error).__name__, "message": str(error),
            "traceback": traceback.format_exc(), "saved_before_cleanup": True})
        traceback.clear_frames(error.__traceback__)
        if trajectory:
            np.savez_compressed(output / "partial_trajectory.npz", **{name: np.stack(
                [row[name] for row in trajectory]) for name in trajectory[0]})
        write_json(output / "partial_stage_events.json", events)
        raise
    finally:
        if recorder is not None:
            recorder.writer.close()
        if backend is not None:
            backend.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="四份最终策略单项与连续切换真实评测")
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    document = read(args.plan)
    assert_identity(document["evaluation_implementation"])
    matches = [item for item in document["cases"] if item["name"] == args.case]
    if len(matches) != 1:
        raise ValueError("评测任务必须在冻结plan中唯一存在")
    case = matches[0]
    if case["video"] != bool(args.enable_cameras):
        raise ValueError("评测录像与相机请求不同")
    for task, expected in case["sources"].items():
        actual = prepare_source(case["arm"], task)
        if actual != expected:
            raise ValueError("评测模型来源与冻结plan不同")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "case.json", case)
    launcher = AppLauncher(args)
    try:
        summary = evaluate(case, args.output, args.device)
        print("EVALUATION_COMPLETE " + json.dumps({"case": args.case, "accepted": summary["accepted"]}), flush=True)
    except BaseException as error:
        import omni.kit.app

        destination = args.output / ("failure_exit.json" if (args.output / "failure.json").exists() else "failure.json")
        write_json(destination, {"error": type(error).__name__, "message": str(error),
            "traceback": traceback.format_exc()})
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
