from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from university_reproduction.tools.analyze_acceleration_feedback import GROUPS, load_controls, maximum_error
from university_reproduction.tools.analyze_acceleration_policy import actor_from_state
from university_reproduction.tools.analyze_acceleration_trace import evidence, read, sealed


WHEEL_SIGNS = torch.tensor([1., -1.])


def goals(actor, inputs):
    return actor(inputs)[:, 4:6] * (25. * WHEEL_SIGNS)


def wheel_jacobians(actor, inputs):
    values = inputs.detach().clone().requires_grad_(True)
    output = goals(actor, values)
    derivatives = []
    for component in range(2):
        gradient, = torch.autograd.grad(output[:, component].sum(), values, retain_graph=component == 0)
        derivatives.append(gradient.reshape(-1, 5, 22)[:, :, 14:16])
    # 维度依次为样本、物理目标轮、历史帧、反馈轮。
    encoded = torch.stack(derivatives, dim=1)
    chain = encoded * (.05 * WHEEL_SIGNS)
    histories = inputs.reshape(-1, 5, 22)[:, :, 14:16]
    saturated = histories.abs() >= 5.
    effective = chain.masked_fill(saturated[:, None], 0.)
    return {"physical_mean_targets_rad_s": output.detach(),
            "d_target_d_encoded_feedback": encoded.detach(),
            "d_target_d_physical_velocity_before_clip_chain": chain.detach(),
            "d_target_d_physical_velocity_effective": effective.detach(),
            "d_target_d_uniform_five_frame_velocity_shift": effective.sum(2).detach(),
            "d_target_d_latest_frame_velocity": effective[:, :, -1].detach(),
            "saturated_or_boundary_frame_mask": saturated}


def tensor_lists(value):
    if torch.is_tensor(value):
        if not torch.isfinite(value).all():
            raise ValueError("准确网络分析包含非有限数值")
        return value.tolist()
    if isinstance(value, dict):
        return {key: tensor_lists(item) for key, item in value.items()}
    if isinstance(value, list):
        return [tensor_lists(item) for item in value]
    return value


def load_exact(exact_run, trace_run):
    exact = exact_run / "exact_ppo"
    result = read(exact_run / "diagnostic_result.json")
    if (result.get("outcome") != "completed" or result.get("exact_source_controls") != 5295
            or result.get("matched_original_updates") != list(range(25, 201, 25))
            or not result.get("production_identity_unchanged") or not result.get("original_files_unchanged")
            or result.get("exact_trace_comparison_claim_ends_at_control") != 5295):
        raise ValueError("真实诊断尚未正常封存或原轨迹比较不完整")
    completion = read(exact / "observer_completion.json")
    expected = {"schema": "ExactPPOObserverCompletionV1", "outcome": "completed", "diagnostic_only": True,
                "exact_source_controls": 5295, "matched_original_updates": list(range(25, 201, 25)),
                "completed_updates": 221}
    if any(completion.get(key) != value for key, value in expected.items()):
        raise ValueError("真实准确权重观察器的完成合同不符")
    if any(completion["calls"][name] != 160 for name in ("yield", "optimizer_pre", "optimizer_post")):
        raise ValueError("原160次Adam证据不完整")
    paths, sources = {}, [evidence(exact_run / "diagnostic_result.json"),
                          evidence(exact / "observer_completion.json")]
    for record in completion["files"]:
        path = sealed(record, exact)
        relative = path.relative_to(exact).as_posix()
        if relative in paths:
            raise ValueError("观察器重复封存同一产物")
        paths[relative] = path
        sources.append(record)
    policy_paths = {name for name in paths if name.startswith("policies/") and name.endswith(".pt")}
    rollout_paths = {name for name in paths if name.startswith("updates/") and name.endswith("/rollout.pt")}
    if (policy_paths != {f"policies/update_{number:06d}.pt" for number in range(216, 221)}
            or rollout_paths != {f"updates/{number:06d}/rollout.pt" for number in range(217, 221)}):
        raise ValueError("已封存产物没有准确五份网络和四份原rollout")
    rollout_validation = []
    for number in range(217, 221):
        payload = torch.load(paths[f"updates/{number:06d}/rollout.pt"], map_location="cpu", weights_only=False)
        if (payload["schema"] != "ExactPPORolloutV1" or payload["update"] != number
                or payload["source_policy_updates"] != number - 1 or payload["layout"] != "time_then_environment"
                or payload["actions"].shape != (24, 8192, 6)
                or payload["observations"]["policy"].shape != (24, 8192, 110)
                or payload["observations"]["critic"].shape != (24, 8192, 34)):
            raise ValueError("已封存原rollout的实际编号、来源网络或形状不符")
        before = torch.load(paths[f"updates/{number:06d}/before.pt"], map_location="cpu", weights_only=False)
        after = torch.load(paths[f"updates/{number:06d}/after.pt"], map_location="cpu", weights_only=False)
        for state in (before, after):
            if (state["completed_updates"] != number - 1 or state["control_step"] != number * 24
                    or state["physics_step"] != number * 96):
                raise ValueError("已封存原PPO前后状态的真实编号或时钟不符")
        if after["completed_update_after_original_update"] != number:
            raise ValueError("已封存原PPO后状态的显式完成更新编号不符")
        rollout_validation.append({"update": number, "source_network_updates": number - 1,
                                   "real_control_step": number * 24, "real_physics_step": number * 96})
        del payload, before, after
    old_values, old_clocks, old_validation, old_sources = load_controls(trace_run)
    old_validation = {**old_validation, "sealed_actual_rollout_validation": rollout_validation,
                      "sealed_actual_policy_updates": list(range(216, 221))}
    sources.extend(old_sources)
    rows = []
    for name in sorted(paths):
        if name.startswith("focus/") and name.endswith(".pt"):
            block = torch.load(paths[name], map_location="cpu", weights_only=False)
            if block["schema"] != "ExactPolicyControlInputsV1":
                raise ValueError("准确策略focus的schema不符")
            rows.extend(block["rows"])
    if len(rows) != 221 * 24 or [row["control_step"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("准确策略focus没有完整221×24连续控制输入")
    for index in range(5295):
        row = rows[index]
        if row["physics_step"] != int(old_clocks["physics_step"][index]):
            raise ValueError("准确策略focus的真实物理时钟不同")
        for name, values in old_values.items():
            if name != "actor_distribution_valid":
                actual, expected_value = row[name], values[index]
                if actual.dtype != expected_value.dtype:
                    raise ValueError("准确策略focus的dtype不同：" + name)
                maximum_error(actual, expected_value, "准确策略focus与原记录：" + name)
    actors, replay = {}, []
    controls = old_clocks["current_control_step"]
    versions = (controls - 1) // 24
    for update in range(216, 221):
        payload = torch.load(paths[f"policies/update_{update:06d}.pt"], map_location="cpu", weights_only=False)
        if (payload["completed_update_after_original_update"] != update
                or payload["completed_updates"] != update - 1
                or payload["control_step"] != update * 24 or payload["physics_step"] != update * 96):
            raise ValueError("保存网络的原更新编号或真实时钟不符")
        actor = actor_from_state(payload["policy"])
        actor.requires_grad_(False)
        actors[update] = actor
        indices = torch.where(versions == update)[0]
        if not len(indices):
            raise ValueError("准确网络缺少同版本的原真实输入")
        with torch.inference_mode():
            mean = actor(old_values["actor_input_history"][indices])
            error = maximum_error(mean, old_values["actor_mean"][indices], "准确网络与同版本原均值", 2e-5)
            sigma = payload["policy"]["log_std"].exp().expand(len(indices), -1)
            std_error = maximum_error(sigma, old_values["actor_std"][indices], "准确网络与同版本原标准差", 2e-6)
        replay.append({"network_updates": update, "controls": len(indices),
                       "control_range": [int(controls[indices[0]]), int(controls[indices[-1]])],
                       "mean_action_cpu_replay_max_abs_error": error,
                       "std_cpu_replay_max_abs_error": std_error,
                       "artifact_clock_semantics": "原algorithm.update返回后、runner.completed_updates递增之前保存；显式completed_update_after_original_update给出权重版本"})
    return actors, old_values, old_clocks, old_validation, replay, sources


def four_corners(previous_actor, current_actor, before, after):
    with torch.inference_mode():
        f00 = goals(previous_actor, before)[0].double()
        f01 = goals(previous_actor, after)[0].double()
        f10 = goals(current_actor, before)[0].double()
        f11 = goals(current_actor, after)[0].double()
    state = .5 * ((f01 - f00) + (f11 - f10))
    weight = .5 * ((f10 - f00) + (f11 - f01))
    interaction = f11 - f10 - f01 + f00
    error = float((state + weight - (f11 - f00)).abs().max())
    if error > 1e-10:
        raise ValueError("四角分解未恢复准确网络的首末目标变化")
    return tensor_lists({"f00_old_network_before_history_rad_s": f00,
        "f01_old_network_after_history_rad_s": f01,
        "f10_new_network_before_history_rad_s": f10,
        "f11_new_network_after_history_rad_s": f11,
        "symmetric_state_contribution_rad_s": state,
        "symmetric_weight_contribution_rad_s": weight,
        "interaction_already_split_between_state_and_weight_rad_s": interaction,
        "total_change_rad_s": f11 - f00, "sum_error_rad_s": error})


def integrated_groups(actor, before, after):
    start, end = before.reshape(1, 110), after.reshape(1, 110)
    difference = end - start
    previous, results = None, []
    with torch.inference_mode():
        endpoint_delta = (goals(actor, end) - goals(actor, start))[0]
    for resolution in (256, 512, 1024, 2048, 4096):
        fractions = (torch.arange(resolution, dtype=torch.float32) + .5) / resolution
        inputs = (start + fractions[:, None] * difference).requires_grad_(True)
        output = goals(actor, inputs)
        contributions = []
        for component in range(2):
            gradient, = torch.autograd.grad(output[:, component].sum(), inputs, retain_graph=component == 0)
            contributions.append((gradient.mean(0) * difference[0]).reshape(5, 22))
        values = torch.stack(contributions)
        error = values.sum((1, 2)) - endpoint_delta
        change = None if previous is None else float((values - previous).abs().max())
        results.append(tensor_lists({"midpoint_intervals": resolution,
            "endpoint_target_change_rad_s": endpoint_delta,
            "sum_contributions_rad_s": values.sum((1, 2)), "completeness_error_rad_s": error,
            "max_per_channel_change_from_previous_resolution_rad_s": change,
            "group_contributions_rad_s": {name: values[:, :, columns].sum((1, 2)) for name, columns in GROUPS.items()},
            "per_frame_group_contributions_rad_s": {name: values[:, :, columns].sum(2) for name, columns in GROUPS.items()}}))
        if previous is not None and float(error.abs().max()) <= .02 and change <= .01:
            break
        previous = values
    else:
        raise ValueError("双目标积分梯度未达到0.02rad/s完备误差与0.01rad/s通道收敛条件")
    return {"output_order": ["left", "right"], "results": results,
            "scope": "同一准确网络在其真实区间首末输入间的直线条件积分；中间输入没有物理可达性证明，贡献依赖路径与基线"}


def analyze(exact_run, trace_run):
    actors, values, clocks, validation, replay, sources = load_exact(exact_run, trace_run)
    ids = torch.where(values["reset_generation"] == values["reset_generation"][-1])[0]
    if len(ids) != 75 or not torch.equal(ids, torch.arange(int(ids[0]), 5295)):
        raise ValueError("原故障前最后回合没有完整75个控制输入")
    histories = values["actor_input_history"][ids]
    controls = clocks["current_control_step"][ids]
    versions = (controls - 1) // 24
    actual_mean_targets = values["actor_mean"][ids, 4:] * (25. * WHEEL_SIGNS)
    raw_wheel_ids = [validation["raw_joint_names"].index(name) for name in ("jwheel_left", "jwheel_right")]
    segments = []
    for version in versions.unique_consecutive().tolist():
        indices = torch.where(versions == version)[0]
        selected = histories[indices]
        derivatives = wheel_jacobians(actors[version], selected)
        with torch.inference_mode():
            predictions = goals(actors[version], selected)
        replay_error = maximum_error(predictions, actual_mean_targets[indices], "准确版本物理目标回读", 5e-4)
        frames = []
        for local, index in enumerate(indices.tolist()):
            frames.append(tensor_lists({"control_step": int(controls[index]),
                "physics_step": int(clocks["physics_step"][ids[index]]),
                "episode_steps_before": int(values["episode_steps_before"][ids[index]]),
                "actual_mean_targets_rad_s": actual_mean_targets[index],
                "actual_physical_wheel_velocities_rad_s": values["pre_joint_velocity"][ids[index], raw_wheel_ids],
                **{name: tensor[local] for name, tensor in derivatives.items()}}))
        segment = {"network_updates": version, "control_range": [int(controls[indices[0]]), int(controls[indices[-1]])],
            "controls": len(indices), "physical_target_cpu_replay_max_abs_error": replay_error,
            "fixed_network_target_change_rad_s": (predictions[-1] - predictions[0]).tolist(),
            "uniform_five_frame_jacobian_mean": derivatives["d_target_d_uniform_five_frame_velocity_shift"].mean(0).tolist(),
            "uniform_five_frame_jacobian_minimum": derivatives["d_target_d_uniform_five_frame_velocity_shift"].amin(0).tolist(),
            "uniform_five_frame_jacobian_maximum": derivatives["d_target_d_uniform_five_frame_velocity_shift"].amax(0).tolist(),
            "per_real_control_input": frames}
        if version in (218, 219):
            segment["fixed_network_input_path_contributions"] = integrated_groups(actors[version], selected[0], selected[-1])
        segments.append(segment)
    boundaries = []
    for after in (torch.where(versions[1:] != versions[:-1])[0] + 1).tolist():
        before = after - 1
        old, new = int(versions[before]), int(versions[after])
        if new != old + 1:
            raise ValueError("原记录的网络更新边界不连续")
        item = {"completed_ppo_update": new, "control_before": int(controls[before]),
                "control_after": int(controls[after]),
                **four_corners(actors[old], actors[new], histories[before:before + 1], histories[after:after + 1])}
        observed = (actual_mean_targets[after] - actual_mean_targets[before]).double()
        error = maximum_error(torch.tensor(item["total_change_rad_s"], dtype=torch.float64), observed,
                              "四角首末与原实际目标变化", 1e-3)
        item["actual_observed_change_rad_s"] = observed.tolist()
        item["cpu_corner_delta_vs_actual_error_rad_s"] = error
        boundaries.append(item)
    return {"schema": "ExactActorFeedbackAndUpdateDecompositionV1", "cpu_only": True,
        "sources": sources, "source_control_validation": validation, "same_version_policy_replay": replay,
        "focus_environment": 523, "old_fault_last_episode_controls": 75,
        "network_segments": segments, "update_boundary_four_corners": boundaries,
        "semantics": {"output_order": ["left_physical_target", "right_physical_target"],
            "feedback_order": ["left_physical_velocity", "right_physical_velocity"],
            "per_frame_jacobian_layout": "target_wheel,history_frame_oldest_to_newest,feedback_wheel",
            "uniform_jacobian_layout": "target_wheel,feedback_wheel",
            "right_coordinate": "physical_target=-25*mean[5]; encoded_feedback=clamp(-0.05*physical_dq,-5,5)",
            "left_coordinate": "physical_target=25*mean[4]; encoded_feedback=clamp(0.05*physical_dq,-5,5)",
            "saturation": "encoded绝对值>=5的帧在effective导数中列0；真实速度恰好100rad/s的边界存在单侧差异，不使用该值推断双侧响应",
            "four_corners": "对称状态贡献与权重贡献相加恢复首末变化；interaction已经各分一半，不能再次计入"},
        "limitations": ["实际准确网络217至220均先回读其同版本真实均值，未借用200网络替代",
            "2×2 Jacobian固定其余真实输入，不包括PACE、惯量、接触、随机采样及未来历史滚动，不能当成闭环稳定性证明",
            "四角交叉评价使用实际网络和实际两个输入；网络与状态之间的交互由对称公式分摊，不代表物理干预",
            "积分梯度只分配固定网络对输入路径的目标变化，不能证明某个奖励项导致该网络",
            "本工具不重放PPO或推断优势，真实奖励/GAE/Adam证据由独立PPO分析核验"]}


def markdown(report):
    lines = ["准确217～220次网络的真实输入回读、双轮反馈及更新边界分解。", "",
        "| 网络 | 控制区间 | 固定网络左目标变化rad/s | 固定网络右目标变化rad/s |",
        "| ---: | --- | ---: | ---: |"]
    for item in report["network_segments"]:
        change = item["fixed_network_target_change_rad_s"]
        lines.append(f"| {item['network_updates']} | {item['control_range'][0]}–{item['control_range'][1]} | {change[0]:.9g} | {change[1]:.9g} |")
    lines.extend(["", "右轮目标的更新边界四角分解：", "",
        "| 更新 | 实际首末变化 | 对称状态贡献 | 对称权重贡献 | 交互项（已分摊） |",
        "| ---: | ---: | ---: | ---: | ---: |"])
    for item in report["update_boundary_four_corners"]:
        lines.append(f"| {item['completed_ppo_update']} | {item['actual_observed_change_rad_s'][1]:.9g} | "
            f"{item['symmetric_state_contribution_rad_s'][1]:.9g} | {item['symmetric_weight_contribution_rad_s'][1]:.9g} | "
            f"{item['interaction_already_split_between_state_and_weight_rad_s'][1]:.9g} |")
    lines.extend(["", "各实际区间五帧共同轮速变化的平均条件Jacobian，行为目标轮、列为反馈轮：", ""])
    for item in report["network_segments"]:
        lines.append(f"- 网络{item['network_updates']}: {item['uniform_five_frame_jacobian_mean']}")
    lines.extend(["", *report["limitations"], ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="准确Actor双轮反馈Jacobian与状态/PPO权重四角分解，仅CPU读取完整封存结果")
    parser.add_argument("--exact-run", type=Path, required=True)
    parser.add_argument("--trace-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    report = analyze(args.exact_run.resolve(), args.trace_run.resolve())
    report["analyzer"] = evidence(Path(__file__))
    output.mkdir(parents=True)
    (output / "analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "REPORT.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"output": str(output), "same_version_replay": report["same_version_policy_replay"],
                      "boundaries": report["update_boundary_four_corners"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
