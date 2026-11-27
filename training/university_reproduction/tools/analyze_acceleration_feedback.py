from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from university_reproduction.tools.analyze_acceleration_policy import actor_from_state
from university_reproduction.tools.analyze_acceleration_trace import digest, evidence, read, sealed


FOCUS = 523
AXES = ("jIO", "jOP", "jAG", "jGH", "jwheel_left", "jwheel_right")
SIGNS = torch.tensor([1., 1., 1., 1., 1., -1.])
GROUPS = {
    "body_angular_velocity": list(range(3)),
    "projected_gravity": list(range(3, 6)),
    "leg_position_error": list(range(6, 10)),
    "leg_joint_velocity": list(range(10, 14)),
    "left_wheel_velocity": [14],
    "right_wheel_velocity": [15],
    "previous_leg_actions": list(range(16, 20)),
    "previous_left_wheel_action": [20],
    "previous_right_wheel_action": [21],
}


def maximum_error(actual, expected, name, tolerance=0.):
    if actual.shape != expected.shape or not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("分析张量形状或数值无效：" + name)
    error = float((actual - expected).abs().max())
    if error > tolerance:
        raise ValueError(f"{name}误差{error}超过{tolerance}")
    return error


def load_controls(run):
    trace = run / "acceleration_trace"
    completion = read(trace / "observer_completion.json")
    layout = read(trace / "layout.json")
    if (layout["focus_environment"] != FOCUS or layout["environments"] != 8192
            or layout["actual_axis_names"] != list(AXES)):
        raise ValueError("真实录制的环境或动作顺序不同")
    names = ("actor_input_history", "actor_mean", "actor_std", "actor_distribution_valid", "action",
             "target", "pre_joint_velocity", "reset_generation", "episode_steps_before", "pose_id")
    values = {name: [] for name in names}
    clocks = {name: [] for name in ("physics_step", "current_control_step", "substep")}
    sources = [evidence(trace / "observer_completion.json"), evidence(trace / "layout.json")]
    for record in completion["focus_blocks"]:
        path = sealed(record, trace)
        block = torch.load(path, map_location="cpu", weights_only=False)
        for name in names:
            values[name].append(block["values"][name])
        for name in clocks:
            clocks[name].append(block["clock"][name])
        sources.append(evidence(path))
    values = {name: torch.cat(items) for name, items in values.items()}
    clocks = {name: torch.cat(items) for name, items in clocks.items()}
    if not torch.equal(clocks["physics_step"], torch.arange(1, len(clocks["physics_step"]) + 1)):
        raise ValueError("真实物理步不连续")
    selected = clocks["substep"] == 1
    values = {name: value[selected] for name, value in values.items()}
    clocks = {name: value[selected] for name, value in clocks.items()}
    if not torch.equal(clocks["current_control_step"], torch.arange(1, len(selected.nonzero()) + 1)):
        raise ValueError("真实控制步不连续")
    if not values["actor_distribution_valid"].all():
        raise ValueError("真实Actor输入或分布缺失")
    history = values["actor_input_history"].reshape(-1, 5, 22)
    order = [layout["joint_names"].index(name) for name in AXES]
    encoded_velocity = (values["pre_joint_velocity"][:, order] * SIGNS * .05).clamp(-5., 5.)
    same = values["reset_generation"][1:] == values["reset_generation"][:-1]
    validation = {
        "controls": len(history), "continuous_same_generation_pairs": int(same.sum()),
        "latest_velocity_vs_real_feedback_max_abs": maximum_error(history[:, -1, 10:16], encoded_velocity,
            "Actor速度与真实反馈坐标转换"),
        "previous_action_vs_previous_sample_max_abs": maximum_error(history[1:, -1, 16:22][same],
            values["action"][:-1][same], "Actor前动作与上一真实动作"),
        "history_shift_max_abs": maximum_error(history[1:, :-1][same], history[:-1, 1:][same], "五帧真实历史滚动"),
        "wheel_target_vs_sample_action_max_abs": maximum_error(values["target"][:, 4:],
            25. * values["action"][:, 4:] * SIGNS[4:], "轮目标与采样动作"),
        "raw_joint_names": layout["joint_names"], "policy_axis_names": list(AXES), "policy_indices": order,
        "wheel_feedback_signs": [1., -1.], "wheel_target_signs": [1., -1.],
    }
    return values, clocks, validation, sources


def target(actor, inputs):
    return actor(inputs)[:, 4:] * torch.tensor([25., -25.])


def local_derivative(actor, inputs):
    differentiated = inputs.detach().clone().requires_grad_(True)
    goals = target(actor, differentiated)
    result = {}
    for column, name in enumerate(("left", "right")):
        gradient, = torch.autograd.grad(goals[:, column].sum(), differentiated, retain_graph=column == 0)
        gradient = gradient.reshape(-1, 5, 22)
        frames = inputs.reshape(-1, 5, 22)
        wheel = {}
        for side, component, sign, action_component in (("left", 14, 1., 20), ("right", 15, -1., 21)):
            encoded_gradient = gradient[..., component]
            effective = encoded_gradient * sign * .05 * (frames[..., component].abs() < 5.)
            wheel[side] = {
                "d_target_d_encoded_velocity_per_history_frame": encoded_gradient.tolist(),
                "d_target_d_physical_velocity_per_history_frame_below_clip": effective.tolist(),
                "d_target_d_uniform_physical_velocity_shift": effective.sum(-1).tolist(),
                "d_target_d_latest_physical_velocity": effective[:, -1].tolist(),
                "encoded_velocity_clipped_per_history_frame": (frames[..., component].abs() >= 5.).tolist(),
                "d_target_d_previous_physical_target_per_history_frame": (gradient[..., action_component] / (25. * sign)).tolist(),
            }
        result[name] = {"physical_mean_target_rad_s": goals[:, column].detach().tolist(),
                        "wheel_feedback_derivatives": wheel}
    return result


def event(values, clocks, index):
    frame = values["actor_input_history"][index].reshape(5, 22)
    return {"control_step": int(clocks["current_control_step"][index]),
        "physics_step": int(clocks["physics_step"][index]),
        "policy_updates_before_action": (int(clocks["current_control_step"][index]) - 1) // 24,
        "reset_generation": int(values["reset_generation"][index]),
        "episode_steps_before": int(values["episode_steps_before"][index]),
        "right_real_velocity_rad_s": float(values["pre_joint_velocity"][index, 5]),
        "recorded_right_mean_target_rad_s": float(-25 * values["actor_mean"][index, 5]),
        "recorded_right_sample_target_rad_s": float(values["target"][index, 5]),
        "recorded_right_action_std": float(values["actor_std"][index, 5]),
        "right_encoded_velocity_history": frame[:, 15].tolist(),
        "right_previous_action_history": frame[:, 21].tolist()}


def scans(actor, history):
    result = {}
    speeds = [-200., -150., -100., -75., -50., -25., 0., 10., 20., 40., 60., 80., 100., 120., 150., 200.]
    for mode in ("latest_frame_only", "all_five_frames"):
        inputs = history.expand(len(speeds), -1).clone().reshape(-1, 5, 22)
        encoded = torch.tensor(speeds).mul(-.05).clamp(-5., 5.)
        if mode == "latest_frame_only":
            inputs[:, -1, 15] = encoded
        else:
            inputs[:, :, 15] = encoded[:, None]
        with torch.inference_mode():
            outputs = target(actor, inputs.flatten(1))
        result[mode] = [{"physical_right_velocity_rad_s": speed,
            "encoded_input": float(encoded[index]),
            "left_mean_target_rad_s": float(outputs[index, 0]),
            "right_mean_target_rad_s": float(outputs[index, 1])} for index, speed in enumerate(speeds)]
    return result


def integrated_contributions(actor, start, end):
    baseline, endpoint = start.reshape(1, 110), end.reshape(1, 110)
    difference = endpoint - baseline
    result = []
    previous = None
    for intervals in (256, 512):
        fractions = (torch.arange(intervals, dtype=torch.float32) + .5) / intervals
        inputs = (baseline + fractions[:, None] * difference).requires_grad_(True)
        goals = target(actor, inputs)[:, 1]
        gradient, = torch.autograd.grad(goals.sum(), inputs)
        attribution = (gradient.mean(0) * difference[0]).reshape(5, 22)
        with torch.inference_mode():
            observed_delta = float(target(actor, endpoint)[0, 1] - target(actor, baseline)[0, 1])
        result.append({"midpoint_intervals": intervals, "endpoint_target_difference_rad_s": observed_delta,
            "contribution_sum_rad_s": float(attribution.sum()),
            "completeness_error_rad_s": float(attribution.sum()) - observed_delta,
            "group_contributions_rad_s": {name: float(attribution[:, columns].sum()) for name, columns in GROUPS.items()},
            "per_frame_group_contributions_rad_s": {name: attribution[:, columns].sum(-1).tolist() for name, columns in GROUPS.items()},
            "difference_from_previous_resolution_max_abs": None if previous is None else float((attribution - previous).abs().max())})
        previous = attribution
    if abs(result[-1]["completeness_error_rad_s"]) > .02:
        raise ValueError("积分梯度完备误差超过0.02rad/s")
    return {"baseline": "本环境最后一个回合的第一个真实Actor输入", "endpoint": "本环境最后一个真实Actor输入",
        "network_updates": 200, "results": result,
        "limitation": "直线连接两份真实输入；中间混合输入没有物理可达性证明，贡献取决于路径与基线，不能解释奖励或闭环因果"}


def analyze(trace_run, original):
    values, clocks, validation, sources = load_controls(trace_run)
    history = values["actor_input_history"]
    right_means = -25. * values["actor_mean"][:, 5]
    final_generation = values["reset_generation"][-1]
    indices = {"last_episode_first_action": int(torch.where(values["reset_generation"] == final_generation)[0][0]),
        "first_mean_abs_above_100": int(torch.where(right_means.abs() > 100.)[0][0]),
        "first_latest_right_velocity_clip": int(torch.where(history.reshape(-1, 5, 22)[:, -1, 15].abs() >= 5.)[0][0]),
        "final_action": len(history) - 1}
    event_inputs = torch.stack([history[index] for index in indices.values()])
    checkpoint_reports = []
    for update in range(25, 201, 25):
        path = original / f"checkpoint_{update:06d}.pt"
        sidecar = read(path.with_suffix(".json"))
        if digest(path) != sidecar["sha256"] or path.stat().st_size != sidecar["bytes"]:
            raise ValueError("原始检查点大小或SHA256不符")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        runner = checkpoint["runner"]
        if runner["completed_updates"] != update:
            raise ValueError("原始检查点更新次数不同")
        actor = actor_from_state(runner["model_state_dict"])
        actor.requires_grad_(False)
        next_index = int(torch.where(clocks["current_control_step"] == update * 24 + 1)[0][0])
        with torch.inference_mode():
            replay = actor(history[next_index:next_index + 1])[0]
        replay_error = maximum_error(replay, values["actor_mean"][next_index], "同版本下一真实动作均值", 2e-5)
        local = local_derivative(actor, history[next_index:next_index + 1])
        checkpoint_reports.append({"checkpoint_updates": update, "checkpoint": evidence(path),
            "same_version_real_input_event": event(values, clocks, next_index), "replay_max_abs_error": replay_error,
            "same_version_local_derivatives": local,
            "fixed_event_input_derivatives": {name: value for name, value in zip(indices, [
                local_derivative(actor, event_inputs[row:row + 1]) for row in range(len(indices))])}})
        sources.append(evidence(path))
    final_actor = actor
    scans_by_event = {name: scans(final_actor, history[index:index + 1]) for name, index in indices.items()}
    contributions = integrated_contributions(final_actor, history[indices["last_episode_first_action"]], history[-1])
    return {"schema": "IndependentAccelerationFeedbackAnalysisV1", "cpu_only": True, "focus_environment": FOCUS,
        "sources": sources, "history_and_coordinate_validation": validation,
        "events": {name: event(values, clocks, index) for name, index in indices.items()},
        "checkpoint_reports": checkpoint_reports, "conditional_velocity_scans_checkpoint200": scans_by_event,
        "history_path_contributions_checkpoint200": contributions,
        "derivative_semantics": {
            "physical_target": "left=25*mean[4], right=-25*mean[5], units rad/s",
            "encoded_wheel_feedback": "left=clamp(+0.05*dq_left,-5,5), right=clamp(-0.05*dq_right,-5,5)",
            "velocity_saturation": "真实速度幅值严格超过100rad/s后，当前对应观测对继续增大的速度导数为0；正好位于边界存在单侧导数差异",
            "history_derivative": "逐帧偏导固定其余输入；五帧统一变化的偏导相加，不能视为真实时间反馈增益",
            "previous_physical_target": "将历史前动作换算为25*sign*previous_action，保持其他输入固定",
            "positive_derivative": "物理轮速增加时同方向物理目标增加；它是网络条件响应，不足以证明闭环不稳定",
            "clipped_derivative_reporting": "encoded绝对值>=5的帧按饱和区导数0列示；边界精确100rad/s不据此解释"},
        "limitations": ["最终可用封存网络为200次更新，实际末端输入来自220次更新；同版本局部导数只针对各检查点下一真实控制输入",
            "env523连续记录不能代表8192环境总体；原始完整动作前后顺序另以既有轨迹审计为证",
            "条件扫描改变的历史未通过仿真，不保持关节速度、IMU、接触、前动作与动力学之间的联合约束",
            "积分贡献依赖固定网络、所选基线和插值路径，不能确定某奖励项导致该网络或实际加速",
            "Actor映射的局部导数不包括PACE延迟/ARX、机械惯量、接触和策略采样；不能单独证明闭环增益"]}


def markdown(report):
    final = report["checkpoint_reports"][-1]
    lines = ["本分析只读取真实录制与原始检查点，全部计算在CPU进行。", "",
        "真实输入一致性检查：", "", "| 检查 | 最大误差 |", "| --- | ---: |"]
    for name, value in report["history_and_coordinate_validation"].items():
        if name.endswith("max_abs"):
            lines.append(f"| {name} | {value} |")
    lines.extend(["", "checkpoint200对各真实输入的条件导数：", "",
        "| 输入事件 | 物理目标 rad/s | 最新右轮反馈导数 | 五帧右轮统一变化导数 |",
        "| --- | ---: | ---: | ---: |"])
    for name, item in final["fixed_event_input_derivatives"].items():
        right = item["right"]
        wheel = right["wheel_feedback_derivatives"]["right"]
        lines.append(f"| {name} | {right['physical_mean_target_rad_s'][0]:.9g} | {wheel['d_target_d_latest_physical_velocity'][0]:.9g} | {wheel['d_target_d_uniform_physical_velocity_shift'][0]:.9g} |")
    lines.extend(["", "末端history固定其他输入、只改变右轮反馈：", "",
        "| 五帧统一物理轮速 rad/s | 网络右轮目标 rad/s |", "| ---: | ---: |"])
    for item in report["conditional_velocity_scans_checkpoint200"]["final_action"]["all_five_frames"]:
        lines.append(f"| {item['physical_right_velocity_rad_s']:.9g} | {item['right_mean_target_rad_s']:.9g} |")
    lines.extend(["", "从最后回合首个输入到末端输入，固定checkpoint200的积分梯度贡献：", "",
        "| 输入分组 | 对右轮目标变化的贡献 rad/s |", "| --- | ---: |"])
    for name, value in report["history_path_contributions_checkpoint200"]["results"][-1]["group_contributions_rad_s"].items():
        lines.append(f"| {name} | {value:.9g} |")
    lines.extend(["", *report["limitations"], ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="真实Actor输入、轮反馈符号与条件导数的独立CPU分析")
    parser.add_argument("--trace-run", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    report = analyze(args.trace_run.resolve(), args.original.resolve())
    report["analyzer"] = evidence(Path(__file__))
    output.mkdir(parents=True)
    (output / "analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "REPORT.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"output": str(output), "validation": report["history_and_coordinate_validation"],
        "events": report["events"], "contributions": report["history_path_contributions_checkpoint200"]["results"][-1]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
