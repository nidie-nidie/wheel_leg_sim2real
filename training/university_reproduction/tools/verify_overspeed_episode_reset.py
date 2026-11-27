from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.metadata
import json
import os
from pathlib import Path
import random
import traceback
from types import MethodType

import numpy as np
import torch

from university_reproduction.recovery.prepare import digest, load_config, runtime_dependencies, write_json


FOCUS = 523


def evidence(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu(item) for item in value)
    return deepcopy(value)


def equal(actual, expected, name, tolerance=0.):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("核验形状或类型不同：" + name)
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise FloatingPointError("核验包含非有限值：" + name)
    error = float((actual != expected).any()) if actual.dtype == torch.bool else float((actual - expected).abs().max())
    if error > tolerance:
        raise ValueError(f"{name}误差{error}超过{tolerance}")
    return error


def sealed(record, root):
    path = Path(record["path"]).resolve()
    if not path.is_relative_to(root.resolve()) or evidence(path) != record:
        raise ValueError("真实录制封存大小或SHA256改变：" + str(path))
    return path


def source_inputs(args):
    config = load_config(args.config)
    if any(config[key] != value for key, value in {
        "arm": "fudan", "num_envs": 8192, "seed": 42, "run_kind": "preflight"}.items()):
        raise ValueError("失败处理验证要求当前身份的复旦8192环境seed42预检配置")
    source = read(args.source_run / "manifest.json")
    if source["config"]["legacy"] != config["legacy"]:
        raise ValueError("源任务与诊断配置的旧任务合同不同")
    versions = {name: importlib.metadata.version(name) for name in runtime_dependencies()}
    if versions != source["identity"]["runtime_dependencies"] or versions != runtime_dependencies():
        raise ValueError("真实依赖版本与源运行不同")
    trace = args.trace_run / "acceleration_trace"
    diagnostic = read(args.trace_run / "diagnostic_manifest.json")
    if evidence(args.source_run / "manifest.json") != diagnostic["source_manifest"]:
        raise ValueError("真实连续录制的原始训练身份不符")
    completion = read(trace / "observer_completion.json")
    if completion["failure_environment_ids"] != [FOCUS] or completion["failure_physics_step"] != 21178:
        raise ValueError("真实录制故障编号或物理步不同")
    terminal_path = sealed(completion["terminal_window"], trace)
    terminal = torch.load(terminal_path, map_location="cpu", weights_only=False)
    if terminal["schema"] != "RecoveryAccelerationTerminalWindowV1" or FOCUS not in terminal["environment_ids"]:
        raise ValueError("真实末端窗口版本或环境编号不同")
    position = terminal["environment_ids"].index(FOCUS)
    if int(terminal["clock"]["physics_step"][-1]) != 21178:
        raise ValueError("真实末端窗口没有包含故障子步")
    row = {key: value[-1, position].clone() for key, value in terminal["values"].items()}
    clock = {key: int(value[-1]) for key, value in terminal["clock"].items()}
    fault_path = args.source_run / "environment/physics/first_excess_velocity_failure.pt"
    repeated_path = args.trace_run / "environment/physics/first_excess_velocity_failure.pt"
    if digest(fault_path) != digest(repeated_path):
        raise ValueError("原始故障与真实复现故障文件不同")
    fault = torch.load(fault_path, map_location="cpu", weights_only=False)
    if (fault["schema"] != "CommonMechanismFirstGuardFailureV2"
            or fault["environment_ids"].tolist() != [FOCUS] or fault["physics_step"] != clock["physics_step"]):
        raise ValueError("完整故障现场的版本、环境或时钟不同")
    equal(fault["joint_position"][0], row["post_joint_position"], "真实故障位置与末端窗口")
    equal(fault["joint_velocity"][0], row["post_joint_velocity"], "真实故障速度与末端窗口")
    equal(fault["interval_input"]["action"][0], row["action"], "真实故障动作")
    layout = read(trace / "layout.json")
    if list(fault["joint_names"]) != layout["joint_names"] or list(fault["actual_axis_names"]) != layout["actual_axis_names"]:
        raise ValueError("完整故障现场与录制轴顺序不同")
    parameters_sha = read(args.source_run / "environment/service_metadata.json")["parameters_sha256"]
    focus_path = sealed(completion["focus_blocks"][-1], trace)
    focus = torch.load(focus_path, map_location="cpu", weights_only=False)
    if int(focus["clock"]["physics_step"][-1]) != clock["physics_step"]:
        raise ValueError("最后focus块没有对应同一故障子步")
    history = focus["values"]["actor_input_history"][-1].reshape(5, 22).clone()
    files = [evidence(path) for path in (Path(__file__), args.config, args.source_run / "manifest.json", fault_path,
        repeated_path, trace / "observer_completion.json", terminal_path, focus_path, trace / "layout.json")]
    return config, fault, row, clock, layout, parameters_sha, history, files


def snapshot(direct):
    backend, response = direct.backend, direct.backend.response
    result = {"q": direct.robot.data.joint_pos, "dq": direct.robot.data.joint_vel,
        "root": direct.robot.data.root_link_state_w, "history": direct._history.frames(),
        "action": direct._action, "raw_action": direct._raw_action,
        "previous_action": direct._previous_action, "previous_previous_action": direct._previous_previous_action,
        "pace_history": response.history.permute(1, 0, 2), "pace_arx": response.wheel_state,
        "pace_steps": response.steps, "pace_primed": response.primed,
        "last_effort": backend.last_effort, "last_unclipped_effort": backend.last_unclipped_effort,
        "generation": backend._reset_generation, "episode_steps": direct.episode_length_buf}
    return {key: value.clone() for key, value in result.items()}


class ResetObserver:
    def __init__(self, direct, output):
        self.direct, self.output, self.records = direct, output, []
        self.original = direct._reset_idx

    def call(self, env_ids):
        direct, response = self.direct, self.direct.backend.response
        before = snapshot(direct)
        ids = env_ids.clone()
        report = self.original(env_ids)
        after = snapshot(direct)
        unaffected = torch.ones(direct.num_envs, device=direct.device, dtype=torch.bool)
        unaffected[ids] = False
        errors = {name: equal(after[name][unaffected], value[unaffected], "非终止环境保持" + name)
                  for name, value in before.items() if unaffected.any()}
        if ids.numel():
            if report.get("strict_passed") is not True or report["environments"] != len(ids):
                raise ValueError("终止环境没有严格FK重置证据")
            equal(after["generation"][ids], before["generation"][ids] + 1, "终止环境重置代数")
            for name in ("action", "raw_action", "previous_action", "previous_previous_action", "pace_arx",
                         "pace_steps", "last_effort", "last_unclipped_effort", "episode_steps"):
                equal(after[name][ids], torch.zeros_like(after[name][ids]), "终止环境清零" + name)
            if not after["pace_primed"][ids].all():
                raise ValueError("重置后的PACE没有prime")
            q = direct.robot.data.joint_pos[:, direct.backend.active_ids]
            target = q.clone()
            target[:, 4:] = 0.
            target = response.quantize_targets(target)
            expected_history = target[ids, None].expand(-1, response.history.shape[0], -1)
            equal(after["pace_history"][ids], expected_history, "PACE重置目标历史")
            frames = after["history"][ids]
            equal(frames, frames[:, -1:].expand_as(frames), "重置五帧重填")
            equal(frames[..., 16:22], torch.zeros_like(frames[..., 16:22]), "重置历史前动作清零")
        path = self.output / f"reset_{len(self.records):02d}.pt"
        torch.save(cpu({"environment_ids": ids, "before": before, "after": after, "report": report}), path)
        self.records.append({"environment_ids": ids.cpu().tolist(), "unaffected_count": int(unaffected.sum()),
            "unaffected_max_errors": errors, "strict_report": report, "evidence": evidence(path)})
        return report


@torch.inference_mode()
def restore_real_failure(direct, fault, row, clock, layout, source_history):
    from recovery.observations import build_actor_frame

    backend, response = direct.backend, direct.backend.response
    if list(backend.joint_names) != list(fault["joint_names"]) or list(backend.active_names) != list(fault["actual_axis_names"]):
        raise ValueError("实际Isaac轴顺序与原始现场不同")
    if list(backend.body_names) != list(fault["body_names"]):
        raise ValueError("实际Isaac刚体顺序与原始现场不同")
    ids = torch.tensor([FOCUS], device=direct.device, dtype=torch.long)
    root = fault["root_link_state_w"].to(direct.device)
    q, dq = (fault[name].to(direct.device) for name in ("joint_position", "joint_velocity"))
    healthy_before = snapshot(direct)
    direct.robot.reset(ids)
    direct.robot.write_root_pose_to_sim(root[:, :7], env_ids=ids)
    direct.robot.write_root_link_velocity_to_sim(root[:, 7:], env_ids=ids)
    direct.robot.write_joint_state_to_sim(q, dq, env_ids=ids)
    direct.robot.write_data_to_sim()
    direct.sim.forward()
    backend._invalidate()
    direct.contacts.reset(ids)
    errors = {"joint_position_rad": equal(direct.robot.data.joint_pos[ids], q, "现场关节位置回读", 1e-4),
        "joint_velocity_rad_s": equal(direct.robot.data.joint_vel[ids], dq, "现场关节速度回读", 1e-4),
        "root_link_state": equal(direct.robot.data.root_link_state_w[ids], root, "现场根link位姿速度回读", 1e-4),
        "body_position_m": equal(direct.robot.data.body_link_pos_w[ids], fault["body_link_position_w"].to(direct.device), "现场完整FK位置", 1e-4),
        "body_quaternion": equal(direct.robot.data.body_link_quat_w[ids], fault["body_link_quaternion_wxyz"].to(direct.device), "现场完整FK朝向", 1e-4)}
    measured_velocity = direct.robot.data.body_com_vel_w[ids].clone()
    source_velocity = fault["body_com_velocity_w"].to(direct.device)
    if measured_velocity.shape != source_velocity.shape or not torch.isfinite(measured_velocity).all():
        raise ValueError("现场恢复后的逐体速度形状或数值无效")
    velocity_difference = (measured_velocity - source_velocity).abs()[0]
    velocity_errors = {name: {"linear_max_abs_m_s": float(velocity_difference[index, :3].max()),
        "angular_max_abs_rad_s": float(velocity_difference[index, 3:].max())}
        for index, name in enumerate(backend.body_names)}
    comparison_path = direct._run_dir.parent / "restoration_comparison.pt"
    torch.save(cpu({"source": fault, "measured_joint_position": direct.robot.data.joint_pos[ids],
        "measured_joint_velocity": direct.robot.data.joint_vel[ids],
        "measured_root_link_state_w": direct.robot.data.root_link_state_w[ids],
        "measured_body_position_w": direct.robot.data.body_link_pos_w[ids],
        "measured_body_quaternion_wxyz": direct.robot.data.body_link_quat_w[ids],
        "measured_body_com_velocity_w": measured_velocity}), comparison_path)
    history = row["pace_target_history_before"].to(direct.device).clone()
    if history.shape != (response.history.shape[0], 6):
        raise ValueError("原始PACE目标历史形状不同")
    history[clock["pace_pointer_after"]] = row["quantized_target"].to(direct.device)
    response.pointer = clock["pace_pointer_after"]
    response.history[:, ids] = history[:, None]
    response.wheel_state[ids] = row["arx_new_state_nm"].to(direct.device)
    response.steps[ids] = row["pace_steps_after"].to(direct.device)
    response.primed[ids] = True
    response.last_delayed_targets[ids] = row["delayed_target"].to(direct.device)
    response.last_quantized_targets[ids] = row["quantized_target"].to(direct.device)
    response.computed_effort[ids] = row["pace_response_effort_nm"].to(direct.device)
    backend.last_effort[ids] = fault["effort_nm"].to(direct.device)
    backend.last_unclipped_effort[ids] = fault["unclipped_effort_nm"].to(direct.device)
    backend._last_action[ids] = row["action"].to(direct.device)
    backend._last_targets[ids] = row["target"].to(direct.device)
    backend._last_input_valid[ids] = True
    backend._reset_generation[ids] = row["reset_generation"].to(direct.device)
    backend._bank_selection[ids] = row["pose_id"].to(direct.device)
    direct.pose_ids[ids] = row["pose_id"].to(direct.device)
    direct._action[ids] = row["action"].to(direct.device)
    direct._raw_action[ids] = direct._action[ids]
    direct._previous_action[ids] = source_history[-1, 16:22].to(direct.device)
    direct._previous_previous_action[ids] = source_history[-2, 16:22].to(direct.device)
    measured = direct._read_state()
    frame = build_actor_frame(measured["angular_velocity"][ids], measured["projected_gravity"][ids],
        measured["joint_position"][ids], measured["joint_velocity"][ids], direct._action[ids], direct._q_reference[ids])
    frames = torch.cat((source_history[None, 1:].to(direct.device), frame[:, None]), dim=1)
    direct._history.reset(ids, frames)
    direct._observation_cache = None
    direct._get_observations()
    unaffected = torch.arange(direct.num_envs, device=direct.device) != FOCUS
    after = snapshot(direct)
    for name, value in healthy_before.items():
        equal(after[name][unaffected], value[unaffected], "现场安装不改变其他环境" + name)
    selected_body_speed = direct.robot.data.body_com_vel_w[FOCUS, :, 3:].norm(dim=-1).max()
    if selected_body_speed <= 200.:
        raise ValueError("真实恢复后的现场没有保留原始超速")
    return {"environment_id": FOCUS, "source_physics_step": clock["physics_step"],
        "source_substep": clock["substep"], "actual_body_angular_speed_rad_s": float(selected_body_speed),
        "restore_errors": errors, "pace_pointer_after": response.pointer,
        "body_velocity_differences": velocity_errors, "restoration_evidence": evidence(comparison_path),
        "pace_steps": int(response.steps[FOCUS]), "pace_state_restored_from_recorded_after": True,
        "source_was_already_above_threshold": True, "continuous_resume": False,
        "diagnostic_episode_counters_preserved_at_fresh_zero": True,
        "scope": "真实越限后的广义状态严格恢复，当前PhysX仍实际超速；验证失败处理与局部重置，不声称逐体速度连续恢复、重新跨阈值或恢复PhysX接触缓存"}


def execute(args, inputs):
    from policy_switching.training.sources import use_training_sources, WORKSPACE_PROFILE

    use_training_sources({"source_profile": WORKSPACE_PROFILE})
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from university_reproduction.recovery.environment import ComparisonRecoveryEnvironment
    from university_reproduction.recovery.verification import _check_transition

    config, fault, row, clock, layout, parameter_sha, history, sources = inputs
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    direct = None
    try:
        direct = ComparisonRecoveryEnvironment(config, args.output / "environment")
        wrapped = RslRlVecEnvWrapper(direct, clip_actions=None)
        audit = direct.audit()
        if audit["parameters_sha256"] != parameter_sha:
            raise ValueError("本次8192真实随机物理参数与原始训练不同")
        restoration = restore_real_failure(direct, fault, row, clock, layout, history)
        torch.save(cpu(direct.readback_state(tensors=True)), args.output / "restored_state.pt")
        observer = ResetObserver(direct, args.output)
        direct._reset_idx = MethodType(lambda owner, ids: observer.call(ids), direct)
        action = torch.zeros((8192, 6), device=direct.device)
        action[FOCUS] = row["action"].to(direct.device)
        steps = []
        for index in range(3):
            hold = direct._hold_steps.clone()
            generation = direct.backend._reset_generation.clone()
            before_physics, before_control = direct.backend.physics_steps, direct.backend.control_steps
            if index == 1:
                observation, reward, terminated, truncated, extras = direct.step(action)
            else:
                observation, reward, done, extras = wrapped.step(action)
                transition = direct.last_transition_validation
                terminated, truncated = transition["terminated"], transition["truncated"]
                equal(done.bool(), terminated | truncated, "RSL真实done")
            transition = direct.last_transition_validation
            checks = _check_transition(direct, transition, extras, hold)
            if direct.backend.physics_steps != before_physics + 4 or direct.backend.control_steps != before_control + 1:
                raise ValueError("普通失败后的真实控制时钟没有完整推进")
            if "time_outs" in extras or truncated.any():
                raise ValueError("失败被改成截断或RSL timeout bootstrap")
            done = terminated | truncated
            delta = direct.backend._reset_generation - generation
            equal(delta, done.long(), "真实终止与逐环境代次变化")
            if not (~done).any():
                raise ValueError("没有健康环境可用于继续运行证明")
            if index == 0:
                if not transition["physical_failure_masks"]["excess_velocity"][FOCUS]:
                    raise RuntimeError("真实重新执行未保留超速，失败处理分支未覆盖")
                if not terminated[FOCUS] or truncated[FOCUS] or not (int(extras["failure_reasons"][FOCUS]) & 8):
                    raise ValueError("实际超速没有进入failure bit3与真实terminated")
                if float(extras["reward_terms"]["failure"][FOCUS]) != -10.:
                    raise ValueError("实际超速没有获得原始-10失败奖励分项")
            path = args.output / f"transition_{index + 1:02d}.pt"
            torch.save(cpu(transition), path)
            steps.append({"step": index + 1, "wrapper": "direct" if index == 1 else "RslRlVecEnvWrapper",
                "control_step": direct.backend.control_steps, "physics_step": direct.backend.physics_steps,
                "terminated_environment_ids": done.nonzero().flatten().cpu().tolist(),
                "healthy_environment_count": int((~done).sum()), "failure_reason_focus": int(extras["failure_reasons"][FOCUS]),
                "focus_failure_reward_term": float(extras["reward_terms"]["failure"][FOCUS]),
                "focus_total_reward": float(reward[FOCUS]), "time_outs_present": False,
                "transition_equivalence_errors": checks, "evidence": evidence(path)})
            action.zero_()
        final_audit = direct.audit()
        if final_audit["parameters_sha256"] != parameter_sha:
            raise ValueError("实际失败重置改变了真实物理参数")
        report = {"schema": "RealOverspeedEpisodeResetVerificationV1", "passed": True,
            "acceptance_run": False, "formal_training_started": False, "num_envs": 8192, "seed": 42,
            "identity_sha256": config["identity_sha256"], "parameters_sha256": parameter_sha,
            "source_evidence": sources, "restoration": restoration, "steps": steps,
            "reset_observations": observer.records, "final_audit": final_audit,
            "source_motion_recreated": False, "synthetic_velocity_injection": False,
            "real_recorded_state_restored": True, "next_real_steps_completed": 2,
            "limitation": "仅验证真实录制的已越限状态在当前失败处理路径下终止、局部重置及继续；未复现从阈值下方到上方的原始过程"}
        write_json(args.output / "verification.json", report)
        print(json.dumps({"passed": True, "output": str(args.output), "steps": steps}, ensure_ascii=False))
    except BaseException as error:
        write_json(args.output / "failure.json", {"passed": False, "error": type(error).__name__,
            "message": str(error), "traceback": traceback.format_exc()})
        traceback.print_exc()
        raise
    finally:
        if direct is not None:
            direct.close()


def main():
    parser = argparse.ArgumentParser(description="恢复真实越限后现场，验证原失败奖励、逐环境reset和继续；不训练")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--trace-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-inputs", action="store_true", help="仅CPU核对真实来源，不创建Isaac")
    args = parser.parse_args()
    for name in ("config", "source_run", "trace_run", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.exists():
        raise FileExistsError(args.output)
    inputs = source_inputs(args)
    if args.check_inputs:
        print(json.dumps({"source_verified": True, "parameters_sha256": inputs[5], "files": inputs[-1]}, ensure_ascii=False))
        return
    args.output.mkdir(parents=True)
    write_json(args.output / "diagnostic_config.json", inputs[0])
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    launch_parser = argparse.ArgumentParser(add_help=False)
    AppLauncher.add_app_launcher_args(launch_parser)
    launch_args = launch_parser.parse_args(["--headless", "--device", "cuda:0"])
    launcher = AppLauncher(launch_args)
    try:
        if not torch.cuda.is_available() or "5070 Ti" not in torch.cuda.get_device_name(0):
            raise ValueError("本次真实失败重置验证只允许5070 Ti")
        execute(args, inputs)
    except BaseException as error:
        write_json(args.output / "failure.json", {"passed": False, "error": type(error).__name__,
            "message": str(error), "traceback": traceback.format_exc()})
        traceback.print_exc()
        import omni.kit.app

        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
