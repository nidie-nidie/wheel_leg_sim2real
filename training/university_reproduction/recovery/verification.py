from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .prepare import TASK_VERSION, digest, write_json


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu(item) for item in value)
    return deepcopy(value)


def _finite(value):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise FloatingPointError("独立复核发现非有限Tensor")
    elif isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _finite(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError("独立复核发现非有限标量")


def _error(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("复核Tensor形状或类型不一致")
    _finite(actual)
    _finite(expected)
    if actual.dtype == torch.bool:
        return float((actual != expected).any())
    return float((actual - expected).abs().amax()) if actual.numel() else 0.


def _equal(actual, expected, label, tolerance=1e-6):
    error = _error(actual, expected)
    if error > tolerance:
        raise ValueError(f"{label}误差{error}超过{tolerance}")
    return error


def _frame(state, action, reference):
    from recovery.observations import build_actor_frame

    return build_actor_frame(state["angular_velocity"], state["projected_gravity"],
        state["joint_position"], state["joint_velocity"], action, reference)


def _observations(direct):
    from recovery.observations import build_critic_frame

    state = direct._read_state()
    before = direct._history.flattened().clone()
    observation = direct._get_observations()
    reread = direct._get_observations()
    if set(observation) != {"policy", "critic"}:
        raise ValueError("旧起身观测分组错误")
    if observation["policy"].shape != (direct.num_envs, 110) or observation["critic"].shape != (direct.num_envs, 34):
        raise ValueError("旧起身Actor/Critic维度错误")
    frame = _frame(state, direct._action, direct._q_reference)
    critic = build_critic_frame(frame, state["linear_velocity"], state["height"], state["torque"],
        direct._hold_steps.float() / 50., (400 - direct.episode_length_buf).clamp_min(0).float() / 400.)
    errors = {
        "latest_frame": _equal(observation["policy"][:, -22:], frame, "实际Actor当前帧"),
        "critic": _equal(observation["critic"], critic, "实际Critic构造"),
        "history_read_only": _equal(direct._history.flattened(), before, "观测重复读取的历史", 0.),
    }
    for key in observation:
        _equal(observation[key], reread[key], "重复读取" + key, 0.)
    changed = {name: value.clone() for name, value in state.items()}
    for name in ("height", "linear_velocity", "torque"):
        changed[name] += 1.
    errors["actor_privileged_isolation"] = _equal(_frame(changed, direct._action, direct._q_reference),
        frame, "真实状态副本改变特权字段后的Actor", 0.)
    return errors


def _check_transition(direct, transition, extras, previous_hold):
    from recovery.observations import build_critic_frame
    from recovery.rewards import compute_reward
    from recovery.single_pose_rewards import compute_nonwheel_support_penalty

    data = transition
    state = data["state"]
    reward, terms = compute_reward(state["projected_gravity"], state["joint_position"],
        state["joint_velocity"], state["angular_velocity"], state["height"], state["torque"],
        data["effort_limits"], data["action"], data["previous_action"], data["previous_previous_action"],
        data["previous_potential"], data["success"], data["failure"], data["prior_count"] >= 3,
        q_nominal=direct._q_reference, contract=direct.contract)
    width = math.radians(5.)
    lower = ((data["knee_bounds"][..., 0] + width - data["knee_q"]) / width).clamp_min(0.)
    upper = ((data["knee_q"] - data["knee_bounds"][..., 1] + width) / width).clamp_min(0.)
    terms["joint_limit_buffer"] = -.02 * 10. * (lower.square() + upper.square()).sum(-1)
    force = data["contact_forces_w"][..., 2].clamp_min(0.)[:, direct._nonwheel_contact_ids].sum(-1)
    terms["nonwheel_support"], _, _ = compute_nonwheel_support_penalty(force, data["weight"], state["height"],
        control_dt_s=direct.contract.control_dt_s, **direct.config["nonwheel_support_penalty"])
    expected_reward = reward + terms["joint_limit_buffer"] + terms["nonwheel_support"]
    errors = {"reward": _equal(data["reward"], expected_reward, "真实转移奖励复算")}
    if set(terms) != set(data["reward_terms"]):
        raise ValueError("原起身奖励项集合不同")
    errors["reward_terms"] = max(_equal(data["reward_terms"][name], value, "奖励项" + name)
                                for name, value in terms.items())
    frame = _frame(state, data["action"], direct._q_reference)
    critic = build_critic_frame(frame, state["linear_velocity"], state["height"], state["torque"],
        data["hold_steps"].float() / 50., (400 - data["episode_steps"]).clamp_min(0).float() / 400.)
    expected_valid = (~data["physical_failure_masks"]["loop_closure"]
                      if direct.comparison_config["physics_contract"]["learning_invalid_on_loop"]
                      else torch.ones(direct.num_envs, device=direct.device, dtype=torch.bool))
    for name in ("learning_valid", "terminal_observation_valid"):
        value = extras[name]
        if value.dtype != torch.bool or value.shape != (direct.num_envs,):
            raise ValueError(f"真实转移{name}形状或类型无效")
        _equal(value, expected_valid, "闭链学习有效位" + name, 0.)
    errors["terminal_frame"] = _equal(data["terminal_observations"]["policy"][expected_valid, -22:],
                                     frame[expected_valid], "有效重置前Actor帧")
    errors["terminal_critic"] = _equal(data["terminal_observations"]["critic"][expected_valid],
                                      critic[expected_valid], "有效重置前Critic")
    _equal(extras["terminal_observations"]["policy"], data["terminal_observations"]["policy"], "终态历史", 0.)
    if data["truncated"].any() or "time_outs" in extras:
        raise ValueError("起身真实失败期限被改成timeout bootstrap")
    reasons = data["failure_reasons"]
    expected_reasons = torch.zeros_like(reasons)
    for bit, name in enumerate(("loop_closure", "penetration", "joint_limit", "excess_velocity")):
        expected_reasons |= data["physical_failure_masks"][name].long() << bit
    expected_reasons |= (data["episode_steps"] >= 400).long() << 4
    _equal(reasons, expected_reasons, "终止位与真实物理及400步期限", 0.)
    _equal(data["failure"], reasons != 0, "失败归属", 0.)
    upward = data["contact_forces_w"][..., 2].clamp_min(0.)
    wheel_support = (upward[:, direct._wheel_contact_ids] >= 1.).all(-1)
    other_support = upward[:, direct._nonwheel_contact_ids].sum(-1)
    tilt = torch.acos((-state["projected_gravity"][:, 2]).clamp(-1., 1.))
    physical_ready = ((state["height"] - .2).abs() <= .02) & (tilt <= math.radians(10.))
    physical_ready &= (state["task_com_velocity_w"][:, :2].norm(dim=-1) <= .1)
    physical_ready &= (state["angular_velocity"].norm(dim=-1) <= .5) & wheel_support
    physical_ready &= (other_support <= .05 * data["weight"]) & ~data["failure"]
    hold = torch.where(physical_ready, previous_hold + 1, 0)
    _equal(data["hold_steps"], hold, "真实成功保持连续步数", 0.)
    _equal(data["success"], (hold >= 50) & ~data["failure"], "真实成功判断", 0.)
    done = data["success"] | data["failure"]
    _equal(data["terminated"], done, "原任务真实终态", 0.)
    physical = torch.stack(tuple(data["physical_failure_masks"].values())).any(0)
    if (physical & ~done).any() or int(physical.sum()) != extras["physical_guard_reset_count"]:
        raise ValueError("真实物理失败和保护重置数量不对应")
    reset = extras["reset_report"]
    if done.any():
        if reset is None or reset.get("strict_passed") is not True or reset["environments"] != int(done.sum()):
            raise ValueError("终态未完成对应数量的严格真实FK重置")
    elif reset is not None:
        raise ValueError("非终态出现未声明重置")
    return errors


def _reset_evidence(direct, first_control, last_control, expected):
    path = direct.backend.run_dir / "recovery_reset_events.jsonl"
    counts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if (event["phase"] != "recovery_runtime" or not first_control < event["control_step"] <= last_control):
            continue
        if (event["pose_bank_identity_sha256"] != direct.pose_bank_identity["bank_identity_sha256"]
                or event["validation"].get("strict_passed") is not True):
            raise ValueError("真实重置证据的姿态库或FK状态无效")
        for environment in event["environment_ids"]:
            key = (event["control_step"], environment)
            if key in counts:
                raise ValueError("预检控制步内同一环境重复重置")
            counts[key] = True
    missing = sorted(set(expected) - set(counts))
    if missing:
        raise ValueError(f"{len(missing)}个保护或任务终态缺少真实重置文件证据")
    return {"file": str(path), "sha256": digest(path), "completed_terminal_resets": len(expected),
            "matched_reset_events": len(expected), "physical_guard_resets_verified": True}


@torch.inference_mode()
def verify_initial(direct, output):
    from recovery.multi_pose_env import MultiPoseRecoveryEnv
    from recovery.single_pose_env import SinglePoseRecoveryEnv

    if direct.backend.control_steps != 0 or direct.backend.physics_steps != 0:
        raise ValueError("正式起身初始化核验不得在额外控制步之后执行")
    for name, owner in (("_get_rewards", SinglePoseRecoveryEnv), ("_get_observations", SinglePoseRecoveryEnv),
                        ("_get_dones", MultiPoseRecoveryEnv), ("rollout_barrier", MultiPoseRecoveryEnv)):
        if getattr(type(direct), name) is not getattr(owner, name):
            raise ValueError("正式起身方法身份改变：" + name)
    initial = deepcopy(direct.backend.initial_recovery_pose_validation)
    if (initial.get("strict_passed") is not True or initial["environments"] != direct.num_envs
            or set(initial["source_indices"]) != set(range(8))):
        raise ValueError("正式起身初始化未覆盖八姿态真实FK")
    report = {"schema": "UniversityRecoveryInitialVerificationV2", "task_version": TASK_VERSION,
              "physics_contract": deepcopy(direct.comparison_config["physics_contract"]),
              "arm": direct.comparison_config["arm"],
              "identity_sha256": direct.comparison_config["identity_sha256"], "passed": True,
              "initial_pose_validation": initial, "observation_errors": _observations(direct),
              "audit": direct.audit(), "validation_control_steps": 0, "validation_transitions": 0,
              "additional_reset_performed": False, "phase": "initial_read_only_validation"}
    write_json(Path(output) / "verification/initial.json", report)
    return report


@torch.inference_mode()
def verify_live(direct, output, *, exercise_deadline):
    from recovery.multi_pose_env import MultiPoseRecoveryEnv
    from recovery.single_pose_env import SinglePoseRecoveryEnv

    if type(exercise_deadline) is not bool or direct.comparison_config["run_kind"] == "train":
        raise ValueError("实时验证只用于明确的预检或容量运行")
    output = Path(output).resolve() / "verification"
    output.mkdir(parents=True, exist_ok=True)
    report = {"schema": "UniversityRecoveryLiveVerificationV2", "task_version": TASK_VERSION,
              "physics_contract": deepcopy(direct.comparison_config["physics_contract"]),
              "arm": direct.comparison_config["arm"],
              "identity_sha256": direct.comparison_config["identity_sha256"], "num_envs": direct.num_envs,
              "phase": "pre_training_validation", "exercise_deadline": exercise_deadline,
              "formal_training_started": False, "passed": False}
    write_json(output / "live.json", report)
    for name, owner in (("_get_rewards", SinglePoseRecoveryEnv), ("_get_observations", SinglePoseRecoveryEnv),
                        ("_get_dones", MultiPoseRecoveryEnv), ("rollout_barrier", MultiPoseRecoveryEnv)):
        if getattr(type(direct), name) is not getattr(owner, name):
            raise ValueError(f"原起身{name}方法身份发生改变")
    initial = deepcopy(direct.backend.initial_recovery_pose_validation)
    if initial.get("strict_passed") is not True or initial["environments"] != direct.num_envs:
        raise ValueError("全部环境的八初态真实FK检查未通过")
    if set(initial["source_indices"]) != set(range(8)):
        raise ValueError("真实起身初态没有覆盖全部八姿态")
    report["initial_pose_validation"] = initial
    report["method_identity_verified"] = True
    report["observation_errors"] = _observations(direct)
    history = direct._history.flattened().clone()
    actions = {name: getattr(direct, name).clone() for name in
               ("_action", "_raw_action", "_previous_action", "_previous_previous_action")}
    ids = torch.tensor([0], device=direct.device, dtype=torch.long)
    following = (direct.pose_ids[ids] + 1).remainder(8)
    partial = direct.reset_to_pose_ids(ids, following)
    direct._get_observations()
    _equal(direct._history.flattened()[1:], history[1:], "局部重置的其他环境五帧", 0.)
    for name, value in actions.items():
        _equal(getattr(direct, name)[1:], value[1:], "局部重置的其他环境" + name, 0.)
    measured = direct._read_state()
    frame = _frame(measured, direct._action, direct._q_reference)
    expected_partial = frame[ids, None].expand(-1, 5, -1)
    _equal(direct._history.frames()[ids], expected_partial, "局部重置的真实历史填充", 0.)
    report["partial_reset"] = {"validation": partial, "unaffected_environments": direct.num_envs - 1,
                                "history_and_actions_unchanged": True}
    torch.save({"history_before": _cpu(history), "history_after": _cpu(direct._history.flattened()),
                "actions_before": _cpu(actions), "actions_after": _cpu({name: getattr(direct, name) for name in actions}),
                "reset_environment_ids": _cpu(ids), "reset_pose_ids": _cpu(following), "validation": partial},
               output / "partial_reset.pt")
    first_control = direct.backend.control_steps
    first_physics = direct.backend.physics_steps
    errors, expected_resets, deadline_events = {}, [], []
    physical_resets = 0
    if exercise_deadline:
        before_failure_counts = deepcopy(direct.physics_statistics["failure_counts"])
        zero = torch.zeros((direct.num_envs, 6), device=direct.device, dtype=torch.float32)
        with (output / "live_steps.jsonl").open("x", encoding="utf-8") as stream:
            for index in range(512):
                previous_hold = direct._hold_steps.clone()
                previous_length = direct.episode_length_buf.clone()
                previous_potential = (1. - direct._read_state()["projected_gravity"][:, 2]) * .5
                _, reward, terminated, truncated, extras = direct.step(zero)
                transition = direct.last_transition_validation
                if transition is None:
                    raise ValueError("预检缺少真实重置前转移证据")
                current = _check_transition(direct, transition, extras, previous_hold)
                _equal(transition["episode_steps"], previous_length + 1, "实际回合步数", 0.)
                _equal(transition["previous_potential"], previous_potential, "物理执行前势函数", 0.)
                _equal(reward, transition["reward"], "实际step奖励", 0.)
                _equal(terminated, transition["terminated"], "实际step终态", 0.)
                _equal(truncated, transition["truncated"], "实际step截断", 0.)
                for name, value in current.items():
                    errors[name] = max(errors.get(name, 0.), value)
                control = direct.backend.control_steps
                done_ids = (terminated | truncated).nonzero().flatten().cpu().tolist()
                expected_resets.extend((control, environment) for environment in done_ids)
                physical_resets += extras["physical_guard_reset_count"]
                deadline_ids = ((transition["failure_reasons"] & 16) != 0).nonzero().flatten()
                if deadline_ids.numel():
                    if (transition["episode_steps"][deadline_ids] != 400).any():
                        raise ValueError("期限终态没有恰好发生在真实第400控制步")
                    event = {"control_step": control, "physics_step": direct.backend.physics_steps,
                             "environment_ids": deadline_ids.cpu().tolist(),
                             "episode_steps": transition["episode_steps"][deadline_ids].cpu().tolist(),
                             "failure_reasons": transition["failure_reasons"][deadline_ids].cpu().tolist()}
                    deadline_events.append(event)
                    if len(deadline_events) == 1:
                        torch.save(_cpu(transition), output / "first_real_deadline.pt")
                stream.write(json.dumps({"control_step": control, "physics_step": direct.backend.physics_steps,
                    "validation_step": index + 1, "terminal_environment_ids": done_ids,
                    "physical_guard_resets": extras["physical_guard_reset_count"],
                    "deadline_environments": int(deadline_ids.numel()), "equivalence_errors": current},
                    ensure_ascii=False, allow_nan=False) + "\n")
        if direct.backend.control_steps - first_control != 512 or direct.backend.physics_steps - first_physics != 2048:
            raise ValueError("真实预检时序未严格覆盖512控制步和2048物理步")
        report["reset_evidence"] = _reset_evidence(direct, first_control, direct.backend.control_steps, expected_resets)
        report["deadline_events"] = deadline_events
        report["deadline_covered"] = bool(deadline_events)
        report["transition_equivalence_errors"] = errors
        report["physical_guard_resets"] = physical_resets
        report["zero_action_physical_failure_counts"] = {
            name: value - before_failure_counts[name]
            for name, value in direct.physics_statistics["failure_counts"].items()}
        report["validation_control_steps"] = 512
        report["validation_physics_steps"] = 2048
        report["validation_transitions"] = direct.num_envs * 512
        write_json(output / "live.json", report)
        if any(report["zero_action_physical_failure_counts"][name]
               for name in ("loop_closure", "excess_velocity")):
            raise RuntimeError("八初态零动作物理预检出现闭链或异常速度，不能通过安全物理检查")
        if not deadline_events:
            torch.save(direct.readback_state(tensors=True), output / "deadline_not_covered.pt")
            raise RuntimeError("512个真实控制步中未覆盖400步期限；可能全部提前终止，须检查实际物理现场")
    else:
        report.update(deadline_covered=False, deadline_not_requested=True, validation_control_steps=0,
                      validation_physics_steps=0, validation_transitions=0)
    all_ids = torch.arange(direct.num_envs, device=direct.device)
    final_reset = direct.reset_to_pose_ids(all_ids, all_ids.remainder(8))
    direct._get_observations()
    _equal(direct.pose_ids, torch.arange(direct.num_envs, device=direct.device).remainder(8), "验证结束八初态", 0.)
    report["final_paired_reset"] = final_reset
    report["final_observation_errors"] = _observations(direct)
    report["start_control_step"] = first_control
    report["end_control_step"] = direct.backend.control_steps
    report["statistics_preserved"] = True
    report["passed"] = True
    write_json(output / "live.json", report)
    return report


def _network(input_dim, output_dim, hidden_dims):
    dimensions = [input_dim, *hidden_dims, output_dim]
    modules = []
    for index, (before, after) in enumerate(zip(dimensions[:-1], dimensions[1:])):
        modules.append(torch.nn.Linear(before, after))
        if index < len(dimensions) - 2:
            modules.append(torch.nn.ELU())
    return torch.nn.Sequential(*modules).eval()


class _IndependentPolicy(torch.nn.Module):
    def __init__(self, policy_config):
        super().__init__()
        self.actor = _network(110, 6, policy_config["actor_hidden_dims"])
        self.critic = _network(34, 1, policy_config["critic_hidden_dims"])
        self.log_std = torch.nn.Parameter(torch.zeros(6))


def _checkpoint(path, config):
    sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (sidecar.get("schema") != "UniversityRecoveryCheckpointRecordV2"
            or sidecar.get("task_version") != TASK_VERSION
            or sidecar.get("physics_contract") != config["physics_contract"]):
        raise ValueError("独立检查点sidecar版本或物理合同不同")
    if sidecar["file"] != path.name or path.stat().st_size != sidecar["bytes"] or digest(path) != sidecar["sha256"]:
        raise ValueError("独立检查点大小或SHA256核验失败")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (payload["schema"] != "UniversityRecoveryCheckpointV2" or payload["task_version"] != TASK_VERSION
            or payload["physics_contract"] != config["physics_contract"] or payload["arm"] != config["arm"]
            or payload["identity_sha256"] != config["identity_sha256"]
            or payload["num_envs"] != config["num_envs"] or payload["seed"] != config["seed"]
            or sidecar["arm"] != config["arm"] or sidecar["identity_sha256"] != config["identity_sha256"]):
        raise ValueError("独立检查点任务或机构身份不同")
    runner = payload["runner"]
    _finite(runner)
    if runner["completed_updates"] < 1 or runner["completed_updates"] != sidecar["updates"]:
        raise ValueError("独立检查点更新计数无效")
    guarded = runner["guarded_learning"]
    if (guarded["schema"] != "UniversityGuardedLearningStateV1"
            or guarded["rollouts"] != runner["completed_updates"]
            or guarded["totals"]["learning_total_count"]
            != config["num_envs"] * 24 * runner["completed_updates"]
            or guarded["totals"]["learning_total_count"]
            != guarded["totals"]["learning_valid_count"] + guarded["totals"]["learning_excluded_count"]):
        raise ValueError("独立检查点有效学习样本累计数量或版本无效")
    policy_config = config["legacy"]["ppo"]["policy"]
    if (policy_config["activation"] != "elu" or policy_config["noise_std_type"] != "log"
            or policy_config["state_dependent_std"] or policy_config["actor_obs_normalization"]
            or policy_config["critic_obs_normalization"]):
        raise ValueError("独立网络复核仅接受冻结的旧起身结构")
    independent = _IndependentPolicy(policy_config)
    independent.load_state_dict(runner["model_state_dict"], strict=True)
    model_hash = hashlib.sha256()
    for name, tensor in sorted(independent.state_dict().items()):
        model_hash.update(name.encode("utf-8"))
        model_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    if model_hash.hexdigest() != sidecar["model_sha256"]:
        raise ValueError("独立重建的网络参数摘要与检查点sidecar不同")
    if not torch.isfinite(independent.log_std.exp()).all() or (independent.log_std.exp() <= 0).any():
        raise ValueError("检查点探索标准差无效")
    optimizer = torch.optim.Adam(independent.parameters(), lr=runner["learning_rate"])
    optimizer.load_state_dict(runner["optimizer_state_dict"])
    if len(optimizer.state) != len(list(independent.parameters())):
        raise ValueError("检查点没有全部Actor/Critic/标准差参数的Adam状态")
    for parameter, state in optimizer.state.items():
        if (set(state) != {"step", "exp_avg", "exp_avg_sq"} or float(state["step"]) <= 0
                or state["exp_avg"].shape != parameter.shape or state["exp_avg_sq"].shape != parameter.shape
                or (state["exp_avg_sq"] < 0).any()):
            raise ValueError("检查点Adam状态形状、步数或二阶矩无效")
    _finite(optimizer.state_dict())
    from .worker import read_checkpoint

    wrong_arm = deepcopy(config)
    wrong_arm["arm"] = "scut" if config["arm"] == "fudan" else "fudan"
    try:
        read_checkpoint(path, wrong_arm)
    except ValueError as error:
        rejection = str(error)
    else:
        raise ValueError("实际检查点入口接受了其他机构配置")
    from university_reproduction.common.physics_contract import contract_for_recovery

    wrong_physics = deepcopy(config)
    wrong_physics["physics_contract"] = contract_for_recovery(wrong_arm["arm"])
    try:
        read_checkpoint(path, wrong_physics)
    except ValueError as error:
        physics_rejection = str(error)
    else:
        raise ValueError("实际检查点入口接受了不同求解器或闭链处置合同")
    return independent, {"path": path.name, "updates": runner["completed_updates"],
                         "network_strict_cpu_reload": True, "actor_dim": 110, "critic_dim": 34,
                         "adam_parameter_states": len(optimizer.state), "finite": True,
                         "cross_arm_restore_rejected": True, "rejection_message": rejection,
                         "cross_physics_restore_rejected": True, "physics_rejection_message": physics_rejection,
                         "guarded_learning": guarded}


def verify_sealed_files(output):
    output = Path(output).resolve()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    completion = json.loads((output / "completion.json").read_text(encoding="utf-8"))
    if (manifest.get("schema") != "UniversityRecoveryRunV2" or manifest.get("task_version") != TASK_VERSION
            or manifest.get("physics_contract") != config["physics_contract"]
            or completion.get("schema") != "UniversityRecoveryCompletionV2"
            or completion.get("task_version") != TASK_VERSION
            or completion.get("physics_contract") != config["physics_contract"]
            or completion["arm"] != config["arm"] or completion["identity_sha256"] != config["identity_sha256"]):
        raise ValueError("独立完工报告身份不同")
    checkpoints = sorted(output.glob("checkpoint_*.pt"))
    if not checkpoints:
        raise ValueError("封存目录没有实际检查点")
    checkpoint_reports = []
    latest = None
    for path in checkpoints:
        latest, report = _checkpoint(path, config)
        checkpoint_reports.append(report)
    if checkpoint_reports[-1]["updates"] != completion["completed_updates"]:
        raise ValueError("最终检查点和已完成更新计数不同")
    exported = output / "export"
    deployment = json.loads((exported / "deployment.json").read_text(encoding="utf-8"))
    metadata = json.loads((output / "environment/service_metadata.json").read_text(encoding="utf-8"))
    expected_axes = (["jIO", "jOP", "jAG", "jGH", "jwheel_left", "jwheel_right"]
                     if config["arm"] == "fudan" else ["jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right"])
    if (deployment["schema"] != "UniversityRecoveryExportV2" or deployment["task_version"] != TASK_VERSION
            or deployment["physics_contract"] != config["physics_contract"]
            or metadata["physics_contract"] != config["physics_contract"] or metadata["version"] != TASK_VERSION
            or deployment["arm"] != config["arm"]
            or deployment["identity_sha256"] != config["identity_sha256"]
            or metadata["arm"] != config["arm"] or metadata["identity_sha256"] != config["identity_sha256"]
            or deployment["input_dim"] != 110 or deployment["output_dim"] != 6
            or deployment["critic_required"] or deployment["world_model_required"]
            or deployment["actor_hidden_dims"] != config["legacy"]["ppo"]["policy"]["actor_hidden_dims"]
            or deployment["observation_contract"] != config["legacy"]["contract"]
            or deployment["history_source"] != "real_PhysX_five_frame_history"
            or deployment["action_contract"] != metadata["action_contract"]
            or deployment["action_contract"]["action_schema"]["joint_names"] != expected_axes):
        raise ValueError("独立Actor部署身份、维度或动作坐标无效")
    if digest(exported / "actor.pt") != deployment["actor_sha256"] or digest(exported / "history.npy") != deployment["history_sha256"]:
        raise ValueError("导出模型或真实历史SHA256不同")
    history_array = np.load(exported / "history.npy", allow_pickle=False)
    if (history_array.dtype != np.float32 or history_array.ndim != 2 or history_array.shape[1] != 110
            or not 8 <= len(history_array) <= 64 or not np.isfinite(history_array).all()
            or deployment["validation_samples"] != len(history_array)):
        raise ValueError("独立导出复核需要有限真实110维五帧历史")
    history = torch.from_numpy(history_array)
    actor = _network(110, 6, config["legacy"]["ppo"]["policy"]["actor_hidden_dims"])
    actor.load_state_dict(torch.load(exported / "actor_state_dict.pt", map_location="cpu", weights_only=True), strict=True)
    exported_model = torch.jit.load(str(exported / "actor.pt"), map_location="cpu").eval()
    with torch.inference_mode():
        from_checkpoint = latest.actor(history)
        from_state = actor(history)
        from_export = exported_model(history)
        export_error = _equal(from_export, from_checkpoint, "独立CPU检查点与导出Actor")
        state_error = _equal(from_state, from_checkpoint, "独立CPU导出state与检查点Actor", 0.)
    write_json(output / "verification/independent_cpu.json", {
        "schema": "UniversityRecoveryIndependentCpuV2", "task_version": TASK_VERSION,
        "physics_contract": deepcopy(config["physics_contract"]), "arm": config["arm"],
        "identity_sha256": config["identity_sha256"], "checkpoints": checkpoint_reports,
        "real_history_samples": len(history), "export_max_abs_error": export_error,
        "state_max_abs_error": state_error, "actor_dim": 110, "critic_dim": 34, "passed": True})
    records = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path != output / "completion.json" and path.suffix.lower() != ".log":
            before = path.stat().st_size
            sha = digest(path)
            if path.stat().st_size != before:
                raise RuntimeError("封存核验期间文件仍在变化：" + str(path))
            records.append({"path": path.relative_to(output).as_posix(), "bytes": before, "sha256": sha})
    return records
