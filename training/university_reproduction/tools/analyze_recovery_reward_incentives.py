from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evidence(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def stats(value):
    value = value.detach().double().flatten()
    if not value.numel() or not torch.isfinite(value).all():
        raise ValueError("真实检查点统计包含空值或非有限数值")
    return {"count": value.numel(), "minimum": float(value.min()), "maximum": float(value.max()),
            "mean": float(value.mean()), "p50": float(value.quantile(.5)),
            "p95": float(value.quantile(.95)), "p99": float(value.quantile(.99))}


def aggregate(rows, first, last):
    selected = [row for row in rows if first <= row["rollout"] <= last]
    if len(selected) != last - first + 1:
        raise ValueError("指定真实rollout范围缺少记录")
    transitions = sum(row["transitions"] for row in selected)
    keys = selected[0]["means"].keys()
    if any(row["means"].keys() != keys for row in selected):
        raise ValueError("rollout统计字段发生变化")
    means = {key: sum(row["means"][key] * row["transitions"] for row in selected) / transitions
             for key in keys}
    counts = {key: sum(row[key] for row in selected)
              for key in ("completed_episodes", "successes", "failures")}
    failures = {key: sum(row["failure_counts"][key] for row in selected)
                for key in selected[0]["failure_counts"]}
    denominator = counts["completed_episodes"]
    episode_reward = sum(row["mean_episode_reward"] * row["completed_episodes"] for row in selected) / denominator
    episode_length = sum(row["mean_episode_length"] * row["completed_episodes"] for row in selected) / denominator
    return {"rollouts": [first, last], "transitions": transitions, **counts, "means": means,
            "failure_counts": failures, "mean_completed_episode_reward": episode_reward,
            "mean_completed_episode_length": episode_length,
            "reward_sum_check": sum(value for key, value in means.items() if key.startswith("reward/"))
            - means["mean_step_reward"]}


def checkpoint_snapshot(path, manifest):
    record = read(path.with_suffix(".json"))
    identity = evidence(path)
    if identity["bytes"] != record["bytes"] or identity["sha256"] != record["sha256"]:
        raise ValueError("原始检查点大小或SHA256不符")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["identity_sha256"] != manifest["config"]["identity_sha256"]:
        raise ValueError("检查点实验身份不符")
    runner = payload["runner"]
    environment = runner["environment_state"]
    physical = environment["physical_state"]
    contract = manifest["config"]["legacy"]["contract"]
    if environment["num_envs"] != 8192 or environment["history"].shape != (8192, 110):
        raise ValueError("检查点环境数量或历史形状不符")
    frame = environment["history"].reshape(-1, 5, 22)[:, -1]
    q = physical["virtual_joint_positions"]
    dq = physical["virtual_joint_velocities"]
    if not torch.equal(frame[:, 16:22], environment["actions"]):
        raise ValueError("检查点最后一帧previous_action与实际保存动作不同")
    if not torch.equal(frame[:, 10:16], (dq * contract["joint_velocity_scale"]).clamp(
            -contract["joint_velocity_clip"], contract["joint_velocity_clip"])):
        raise ValueError("保存历史中的速度与真实检查点状态不一致")
    gate = (-frame[:, 5]).clamp(-1, 1).acos() < contract["reward_gate_tilt_rad"]
    pose = ((q[:, :4] - q.new_tensor(contract["q_nominal"])) / contract["pose_sigma_rad"]).square().mean(-1)
    # 旋转保持范数；原奖励使用控制坐标的底盘角速度平方和。
    angular = (physical["root_state_wxyz"][:, 10:13] / contract["angular_sigma_rad_s"]).square().sum(-1)
    wheel = (dq[:, 4:] / contract["wheel_sigma_rad_s"]).square().mean(-1)
    scale = contract["control_dt_s"] * contract["stable_weight"]
    stable = scale * gate * torch.exp(-pose - angular - wheel)
    held_state_zero_wheels = scale * gate * torch.exp(-pose - angular)
    held_state_zero_pose = scale * gate * torch.exp(-angular - wheel)
    held_state_zero_angular = scale * gate * torch.exp(-pose - wheel)
    actual_tilt = (-frame[:, 5]).clamp(-1, 1).acos()
    groups = {}
    for name, mask in {
        "all_saved_states": torch.ones_like(physical["episode_steps"], dtype=torch.bool),
        "ongoing_episode_states": physical["episode_steps"] > 0,
        "ongoing_height_and_tilt_within_success_threshold": (physical["episode_steps"] > 0)
            & ((physical["com_height_m"] - .2).abs() <= .02) & (actual_tilt <= math.radians(10.)),
    }.items():
        if not mask.any():
            groups[name] = {"count": 0}
            continue
        groups[name] = {"count": int(mask.sum()), "actual_stable_bonus": stats(stable[mask]),
            "pose_exponent": stats(pose[mask]), "angular_exponent": stats(angular[mask]),
            "wheel_exponent": stats(wheel[mask]),
            "fraction_each_exponent_is_largest": {
                key: float((torch.stack((pose, angular, wheel), dim=-1)[mask].argmax(-1) == index).float().mean())
                for index, key in enumerate(("pose", "angular", "wheel"))},
            "held_state_bonus_recovered": {
                "zero_pose_error": stats((held_state_zero_pose - stable)[mask]),
                "zero_angular_velocity": stats((held_state_zero_angular - stable)[mask]),
                "zero_wheel_velocity": stats((held_state_zero_wheels - stable)[mask])},
            "leg_position_per_virtual_axis": [{"joint": joint,
                "reference_rad": contract["q_nominal"][index], "position_rad": stats(q[mask, index]),
                "error_rad": stats(q[mask, index] - contract["q_nominal"][index]),
                "absolute_error_deg": stats((q[mask, index] - contract["q_nominal"][index]).abs() * (180 / math.pi))}
                for index, joint in enumerate(("jIO", "jOP", "jAG", "jGH"))]}
    old = environment["previous_action"]
    oldold = environment["previous_previous_action"]
    difference = environment["actions"] - 2 * old + oldold
    eligible = physical["episode_steps"] >= 3
    wheel_smooth = -contract["control_dt_s"] * contract["wheel_smooth_weight"] * difference[:, 4:].square().mean(-1)
    wheel_smooth *= eligible
    return {"evidence": identity, "completed_updates": runner["completed_updates"],
            "snapshot_semantics": "真实保存状态的奖励公式评价；未重建物理轨迹，不代表增加或减少轮速后的真实下一状态",
            "post_reset_snapshots": int((physical["episode_steps"] == 0).sum()),
            "reward_exponent_groups": groups,
            "gate_pass_fraction": float(gate.float().mean()),
            "actual_stable_bonus": stats(stable),
            "stable_bonus_below_1e_6_fraction": float((stable < 1e-6).float().mean()),
            "pose_exponent": stats(pose), "angular_exponent": stats(angular), "wheel_exponent": stats(wheel),
            "held_state_zero_wheel_speed_bonus": stats(held_state_zero_wheels),
            "held_state_bonus_recovered_by_zeroing_wheels": stats(held_state_zero_wheels - stable),
            "saved_wheel_smooth_penalty": stats(wheel_smooth),
            "raw_wheel_action_magnitude": stats(environment["actions"][:, 4:].abs()),
            "actual_wheel_speed_magnitude_rad_s": stats(dq[:, 4:].abs()),
            "interpretation_limit": "代数敏感性仅固定同一真实状态的其他分量，不能证明空转在动力学上有利，不能估计策略因果效应"}


def mathematical_limits(config):
    c = config["legacy"]["contract"]
    dt = c["control_dt_s"]
    cap = dt * c["torque_weight"]
    upright = dt * c["upright_weight"]
    height = dt * c["height_weight"]
    stable = dt * c["stable_weight"]
    progress_stationary_upright = c["potential_weight"] * (c["gamma"] - 1)
    time = -dt * c["time_weight"]
    stable_speed = []
    for speed in (0., 2., 4., 6., 10., 20., 100., 200.):
        exponent = (speed / c["wheel_sigma_rad_s"]) ** 2
        bonus = stable * math.exp(-exponent)
        slope = -2 * speed / c["wheel_sigma_rad_s"] ** 2 * bonus
        stable_speed.append({"both_wheel_speed_magnitude_rad_s": speed,
                             "maximum_bonus_at_zero_other_exponents": bonus,
                             "bonus_derivative_when_both_magnitudes_change_together": slope})
    return {"control_dt_s": dt, "upright_positive_max": upright, "height_positive_max": height,
            "stable_positive_max": stable, "time_each_control": time,
            "all_six_torque_axes_at_actual_cap_penalty": -cap,
            "single_wheel_at_actual_cap_penalty": -cap / 6,
            "both_wheels_at_actual_cap_penalty": -cap * 2 / 6,
            "height_max_to_both_wheel_cap_cost_ratio": height / (cap * 2 / 6),
            "height_max_to_all_axis_cap_cost_ratio": height / cap,
            "torque_penalty_uses_capped_actual_torque": True,
            "raw_action_amplitude_penalty_present": False,
            "wheel_target_amplitude_penalty_present": False,
            "wheel_speed_unbounded_cost_present": False,
            "mechanical_power_cost_present": False,
            "saturation_indicator_cost_present": False,
            "first_action_difference_cost_present": False,
            "smoothness_definition": "-dt*weight*mean((a_t-2*a_t_minus_1+a_t_minus_2)^2)，同一回合前两个控制步不计算",
            "constant_action_or_constant_slope_ramp_second_difference": 0.,
            "wheel_stability_bonus_at_representative_speeds": stable_speed,
            "held_state_algebraic_examples": {
                "assumptions": "完全直立、目标高度、参考关节姿态、底盘角速度零、无接触或限位惩罚、非终止；固定状态代数评价，不保证物理可达",
                "stationary_upright_progress_each_control": progress_stationary_upright,
                "zero_wheel_speed_zero_torque_total": upright + height + stable + progress_stationary_upright + time,
                "stable_bonus_zero_both_wheels_at_cap_total": upright + height + progress_stationary_upright + time - cap * 2 / 6},
            "discounting": {"gamma": c["gamma"], "inverse_one_minus_gamma_controls": 1 / (1 - c["gamma"]),
                "inverse_one_minus_gamma_seconds": dt / (1 - c["gamma"]),
                "timeout_steps": c["max_recovery_steps"],
                "failure_cost_discounted_from_step_1_if_only_at_step_400": c["failure_reward"] * c["gamma"] ** (c["max_recovery_steps"] - 1),
                "potential_shaping": "F=weight*(gamma*Phi_next-Phi_previous)，终止Phi_next=0；负的静止progress本身不能证明奖励实现错误"}}


def markdown(report):
    first, last = report["rollout_windows"][0], report["rollout_windows"][-1]
    limits = report["mathematical_limits"]
    rows = []
    for name in ("mean_step_reward", "reward/height", "reward/stable", "reward/torque", "reward/wheel_smooth",
                 "reward/joint_limit_buffer", "reward/nonwheel_support", "height_error_m", "xy_speed_m_s", "physical_pass_fraction"):
        rows.append(f"| {name} | {first['means'][name]:.9g} | {last['means'][name]:.9g} |")
    return "\n".join([
        "现有奖励没有直接惩罚轮速目标幅值，也没有随轮速持续增大的负项。实际限幅力矩惩罚有界，稳定奖励随轮速指数衰减，能够约束低轮速附近的行为，但高轮速下继续变化的奖励差别接近零。",
        "", "| 真实统计 | 更新1—25 | 更新196—220 |", "| --- | ---: | ---: |", *rows, "",
        f"前220次完整更新成功回合为 {report['completed_updates']['last_logging']['successful_episodes']}，失败回合为 {report['completed_updates']['last_logging']['failed_episodes']}。回报上升证明部分密集指标得到改善，当前成功门槛仍未达到。",
        "", f"两个轮子均达到各自实际力矩上限时，每控制步力矩惩罚最多 {limits['both_wheels_at_actual_cap_penalty']:.9g}；高度奖励上限 {limits['height_positive_max']:.9g}，两者量级相差 {limits['height_max_to_both_wheel_cap_cost_ratio']:.0f} 倍。",
        "", "轮速影响 stable 正奖励，其全部范围为0至0.02。两轮速度幅值均为10 rad/s时，即便关节姿态和底盘角速度完全理想，stable也只有约2.78e-13。腿部姿态和底盘角速度偏差会进一步减小这个奖励。二阶动作差分惩罚无法限制恒定的大动作，也无法持续限制匀速增大的动作。",
        "", "这些证据说明现有奖励对大轮速目标和持续饱和输出的约束不足，尚不能证明奖励直接鼓励空转。确认具体行为的因果来源还需要保持初始化、PPO和物理一致，分别改变轮速幅值成本或控制能力边界进行实验；本报告没有进行这些实验。",
        "", "potential进度项采用正确的折扣势函数差分形式，终止势函数清零；静止状态下该项为负，不能单独据此认定实现错误。400步超时的−10处罚通过折扣传回早期时明显变小，真实成功仍需要连续50控制步满足完整物理条件。",
        "", "代码与真实数据身份、转矩限幅、符号顺序、PPO保存和history检查需与独立复核共同阅读；本报告只进行CPU分析，没有创建仿真环境或更改训练配置。", ""])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError("独立奖励分析不能覆盖既有证据")
    manifest_path = run / "manifest.json"
    manifest = read(manifest_path)
    config = manifest["config"]
    if config["arm"] != "fudan" or config["num_envs"] != 8192 or config["seed"] != 42:
        raise ValueError("本分析仅针对真实复旦8192环境seed42实验")
    sources = []
    for relative, expected in manifest["identity"]["implementation"].items():
        actual = digest(ROOT / relative)
        if actual != expected:
            raise ValueError("冻结生产源码发生变化：" + relative)
        sources.append({"path": relative, "sha256": actual})
    updates_path, metrics_path = run / "learner/updates.jsonl", run / "environment/single_pose_metrics.jsonl"
    updates, metrics = lines(updates_path), lines(metrics_path)
    if [row["completed_updates"] for row in updates] != list(range(1, 221)):
        raise ValueError("真实完整PPO更新记录不连续")
    if [row["rollout"] for row in metrics] != list(range(1, 222)):
        raise ValueError("真实rollout记录不连续")
    if any(row["transitions"] != 8192 * 24 for row in metrics[:220]):
        raise ValueError("完整rollout采样数量不符")
    for row, metric in zip(updates, metrics[:220]):
        if abs(row["mean_step_reward"] - metric["means"]["mean_step_reward"]) > 1e-7:
            raise ValueError("PPO记录与原奖励分项不一致")
    windows = [aggregate(metrics, first, last) for first, last in ((1, 25), (26, 50), (76, 100), (126, 150), (176, 200), (196, 220))]
    if any(abs(row["reward_sum_check"]) > 1e-7 for row in windows):
        raise ValueError("真实奖励分项不能还原总奖励")
    snapshots = [checkpoint_snapshot(run / f"checkpoint_{update:06d}.pt", manifest) for update in range(25, 201, 25)]
    report = {"schema": "IndependentRecoveryRewardIncentivesV1", "read_only_cpu_analysis": True,
        "run": str(run), "identity_sha256": config["identity_sha256"],
        "evidence": [evidence(manifest_path), evidence(updates_path), evidence(metrics_path)],
        "frozen_source_count": len(sources), "frozen_source_identity": sources,
        "actual_contract": config["legacy"]["contract"], "actual_ppo": config["legacy"]["ppo"],
        "actual_success_contract": config["legacy"]["success"],
        "additional_reward_parameters": {key: config["legacy"][key] for key in ("limit_penalty", "nonwheel_support_penalty")},
        "completed_updates": {"count": len(updates), "last_logging": updates[-1]["logging"],
            "last_losses": updates[-1]["losses"], "last_learning_rate": updates[-1]["learning_rate"]},
        "rollout_windows": windows, "partial_rollout_after_update_220": metrics[-1],
        "mathematical_limits": mathematical_limits(config), "checkpoint_reward_snapshots": snapshots,
        "confirmed": ["原始12个奖励分项在真实rollout上与总奖励一致；此前220次PPO均使用该奖励。",
            "reward/stable中的轮速平方用于指数正奖励，轮速升高后正奖励趋近零；没有无界轮速负项。",
            "torque项采用实际限幅转矩除以实际力矩上限，因此限制更大命令时该成本不能继续增大。",
            "轮部smooth仅惩罚动作二阶差分；恒定大动作和恒定斜率动作的二阶差分均为零。",
            "完整220次更新成功回合为零；高度、非轮承重和限位等密集指标同时改善，仍未满足完整成功条件。"],
        "not_established": ["没有通过奖励消融证明哪项收益造成特定轮部动作，不能宣称已经证明奖励鼓励空转。",
            "held_state代数评价不能推导真实机器人在修改轮速或力矩后的状态、回报或可达性。",
            "reward趋势与策略输出相关，无法仅凭相关关系区分探索噪声、状态分布、训练激励和模型外推的因果贡献。",
            "保护异常发生在未完成控制步内部，该控制步未返回奖励；整个训练停止，不能把该异常当作已存入PPO的失败转移。"]}
    output.mkdir(parents=True)
    analysis_path = output / "analysis.json"
    analysis_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "REPORT.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"analysis": evidence(analysis_path), "sources": len(sources),
        "updates": len(updates), "last_completed_logging": updates[-1]["logging"],
        "first_window": windows[0], "last_window": windows[-1],
        "checkpoint_200": snapshots[-1]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
