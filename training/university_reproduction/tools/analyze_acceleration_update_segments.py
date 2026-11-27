from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from university_reproduction.tools.analyze_acceleration_feedback import load_controls
from university_reproduction.tools.analyze_acceleration_trace import evidence


def analyze(run):
    values, clocks, validation, sources = load_controls(run)
    generation = values["reset_generation"][-1]
    selected = torch.where(values["reset_generation"] == generation)[0]
    if not torch.equal(selected, torch.arange(int(selected[0]), len(clocks["current_control_step"]))):
        raise ValueError("末回合控制输入不连续")
    controls = clocks["current_control_step"][selected]
    versions = (controls - 1) // 24
    if not torch.equal(controls, torch.arange(int(controls[0]), int(controls[-1]) + 1)):
        raise ValueError("末回合真实控制序号不连续")
    if int(values["episode_steps_before"][selected[0]]) != 0:
        raise ValueError("缺少末回合首个真实控制输入")
    if not torch.equal(values["episode_steps_before"][selected], torch.arange(len(selected))):
        raise ValueError("末回合回合计数与控制输入不一致")
    mean = -25. * values["actor_mean"][selected, 5].double()
    sample = -25. * values["action"][selected, 5].double()
    standard_deviation = 25. * values["actor_std"][selected, 5].double()
    history = values["actor_input_history"][selected].reshape(-1, 5, 22).double()
    raw_order = validation["raw_joint_names"].index("jwheel_right")
    velocity = values["pre_joint_velocity"][selected, raw_order].double()
    residual = sample - mean
    physical_epsilon = residual / standard_deviation
    means_all = values["actor_mean"][selected].double()
    std_all = values["actor_std"][selected].double()
    actions_all = values["action"][selected].double()
    log_prob = (-.5 * ((actions_all - means_all) / std_all).square()
                - std_all.log() - .5 * math.log(2. * math.pi)).sum(-1)
    if not torch.isfinite(log_prob).all() or (standard_deviation <= 0).any():
        raise ValueError("真实Gaussian分布参数无效")

    def row(index):
        return {"control_step": int(controls[index]),
                "physics_step": int(clocks["physics_step"][selected[index]]),
                "policy_updates_before_action": int(versions[index]),
                "episode_steps_before": int(values["episode_steps_before"][selected[index]]),
                "physical_right_velocity_rad_s": float(velocity[index]),
                "right_mean_target_rad_s": float(mean[index]),
                "right_sample_target_rad_s": float(sample[index]),
                "right_distribution_std_rad_s": float(standard_deviation[index]),
                "physical_sample_epsilon": float(physical_epsilon[index]),
                "reconstructed_joint_action_log_prob": float(log_prob[index]),
                "clipped_right_history_frames": int((history[index, :, 15].abs() >= 5.).sum())}

    segments = []
    for version in versions.unique_consecutive():
        indices = torch.where(versions == version)[0]
        first, last = int(indices[0]), int(indices[-1])
        change = mean[first + 1:last + 1] - mean[first:last]
        segments.append({"policy_updates_before_action": int(version), "controls": len(indices),
            "first": row(first), "last": row(last),
            "fixed_policy_mean_target_change_rad_s": float(mean[last] - mean[first]),
            "sum_positive_changes_rad_s": float(change[change > 0].sum()),
            "sum_negative_changes_rad_s": float(change[change < 0].sum()),
            "mean_target_range_rad_s": [float(mean[indices].min()), float(mean[indices].max())],
            "physical_velocity_range_rad_s": [float(velocity[indices].min()), float(velocity[indices].max())],
            "distribution_std_range_rad_s": [float(standard_deviation[indices].min()),
                                              float(standard_deviation[indices].max())]})
    boundaries = []
    for next_index in (torch.where(versions[1:] != versions[:-1])[0] + 1).tolist():
        previous = next_index - 1
        if versions[next_index] != versions[previous] + 1:
            raise ValueError("实际网络版本未按单次PPO递增")
        boundaries.append({"completed_ppo_update": int(versions[next_index]),
            "before": row(previous), "after": row(next_index),
            "observed_mean_target_jump_rad_s": float(mean[next_index] - mean[previous]),
            "physical_velocity_change_rad_s": float(velocity[next_index] - velocity[previous]),
            "history_input_l2_change": float((history[next_index] - history[previous]).norm()),
            "scope": "两个真实输入和网络同时变化；没有准确网络四角值时不能分配给状态或权重"})
    deltas = mean[1:] - mean[:-1]
    same_version = versions[1:] == versions[:-1]
    same_network_change = float(deltas[same_version].sum())
    boundary_change = float(deltas[~same_version].sum())
    total_change = float(mean[-1] - mean[0])
    sum_error = same_network_change + boundary_change - total_change
    sample_change = float(sample[-1] - sample[0])
    residual_change = float(residual[-1] - residual[0])
    sample_sum_error = total_change + residual_change - sample_change
    if abs(sum_error) > 1e-9 or abs(sample_sum_error) > 1e-9:
        raise ValueError("真实均值或采样差分求和不一致")
    above = torch.where(mean > 100.)[0]
    clipped = torch.where(history[:, -1, 15].abs() >= 5.)[0]
    return {"schema": "ActualAccelerationPPOVersionSegmentsV1", "cpu_only": True,
        "sources": sources, "history_and_coordinate_validation": validation,
        "focus_environment": 523, "reset_generation": int(generation), "controls": len(selected),
        "first": row(0), "last": row(len(selected) - 1),
        "policy_versions": versions.unique_consecutive().tolist(), "segments": segments,
        "update_boundaries": boundaries,
        "telescoping_mean_decomposition": {
            "total_mean_target_change_rad_s": total_change,
            "sum_changes_with_fixed_actual_policy_rad_s": same_network_change,
            "sum_observed_update_boundary_changes_rad_s": boundary_change,
            "sum_error_rad_s": sum_error,
            "total_sample_target_change_rad_s": sample_change,
            "sample_residual_endpoint_change_rad_s": residual_change,
            "sample_sum_error_rad_s": sample_sum_error},
        "first_mean_above_100": row(int(above[0])) if len(above) else None,
        "first_latest_velocity_observation_saturation": row(int(clipped[0])) if len(clipped) else None,
        "actual_control_rows": [row(index) for index in range(len(selected))],
        "semantics": {
            "physical_right_target": "-25*action[5] or -25*actor_mean[5], rad/s",
            "policy_version": "floor((control_step-1)/24), actual completed PPO updates at inference",
            "fixed_policy_segment": "实际网络参数保持不变，联合真实输入随物理响应、前动作和历史发生改变",
            "log_prob": "按真实mean/std重建六维Gaussian联合log-prob；没有原storage值可作独立等式对照",
            "epsilon": "physical_sample_epsilon=(sample_target-mean_target)/(25*raw_action_std)，右轮与原action epsilon符号相反"},
        "limitations": ["此分析直接使用实际217至220推理输出，没有用checkpoint200替代这些网络",
            "更新边界上的观测跳变混合状态和参数变化；不能把该差值全部归为PPO更新效果",
            "固定网络区间内的输出变化无法仅凭时序分配给轮速、腿姿态、IMU或previousaction",
            "focus未保存实际advantages/values/old_log_prob/全8192环境rollout，不能事后还原PPO更新方向或奖励来源",
            "网络输入条件导数及Gaussian采样残差均不能代替真实闭环因果实验"]}


def markdown(report):
    lines = ["读取原封存环境523完整focus记录，按真实PPO版本分段。", "",
        "| 实际网络更新次数 | 控制步 | 固定权重期间均值目标变化rad/s | 首末均值rad/s |",
        "| ---: | --- | ---: | --- |"]
    for segment in report["segments"]:
        first, last = segment["first"], segment["last"]
        lines.append(f"| {segment['policy_updates_before_action']} | {first['control_step']}–{last['control_step']} | "
                     f"{segment['fixed_policy_mean_target_change_rad_s']:.9g} | "
                     f"{first['right_mean_target_rad_s']:.9g} → {last['right_mean_target_rad_s']:.9g} |")
    lines.extend(["", "更新边界实际观察到的变化，同时包含状态和权重变化：", "",
                  "| 完成更新 | 控制边界 | 实际目标变化rad/s |", "| ---: | --- | ---: |"])
    for item in report["update_boundaries"]:
        lines.append(f"| {item['completed_ppo_update']} | {item['before']['control_step']} → "
                     f"{item['after']['control_step']} | {item['observed_mean_target_jump_rad_s']:.9g} |")
    lines.extend(["", "逐项求和核对：", ""])
    for key, value in report["telescoping_mean_decomposition"].items():
        lines.append(f"- {key}: {value:.12g}")
    lines.extend(["", *report["limitations"], ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="实际Actor版本区间内与PPO更新边界的轮目标变化CPU分析")
    parser.add_argument("--trace-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    report = analyze(args.trace_run.resolve())
    report["analyzer"] = evidence(Path(__file__))
    output.mkdir(parents=True)
    (output / "analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "REPORT.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"output": str(output), "decomposition": report["telescoping_mean_decomposition"],
                      "segments": report["segments"], "boundaries": report["update_boundaries"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
