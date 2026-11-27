from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from university_reproduction.tools.analyze_acceleration_trace import digest, evidence, read, sealed


def distribution(value):
    value = value.double().flatten()
    if not torch.isfinite(value).all():
        raise ValueError("诊断数值包含非有限值")
    return {"minimum": float(value.min()), "maximum": float(value.max()),
            "abs_p50": float(value.abs().quantile(.5)),
            "abs_p95": float(value.abs().quantile(.95)),
            "abs_p99": float(value.abs().quantile(.99))}


def actor_from_state(state):
    actor = nn.Sequential(nn.Linear(110, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                          nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 6)).eval()
    actor.load_state_dict({name.removeprefix("actor."): value for name, value in state.items()
                           if name.startswith("actor.")}, strict=True)
    return actor


def investigate(run, original):
    trace = run / "acceleration_trace"
    completion = read(trace / "observer_completion.json")
    blocks = [torch.load(sealed(row, trace), map_location="cpu", weights_only=False)
              for row in completion["focus_blocks"]]
    values = {name: torch.cat([block["values"][name] for block in blocks])
              for name in blocks[0]["values"]}
    clock = {name: torch.cat([block["clock"][name] for block in blocks])
             for name in blocks[0]["clock"]}
    physics, control = clock["physics_step"], clock["current_control_step"]
    if not torch.equal(physics, torch.arange(1, len(physics) + 1)):
        raise ValueError("完整真实轨迹缺少连续物理步")
    selected = clock["substep"] == 1
    row_ids = torch.where(selected)[0]
    if not values["actor_distribution_valid"][selected].all():
        raise ValueError("真实Actor输入未完整记录")

    def record(row):
        history = values["actor_input_history"][row].reshape(5, 22)
        return {"physics_step": int(physics[row]), "control_step": int(control[row]),
                "policy_updates_before_action": (int(control[row]) - 1) // 24,
                "reset_generation": int(values["reset_generation"][row]),
                "episode_steps_before": int(values["episode_steps_before"][row]),
                "pose_id": int(values["pose_id"][row]),
                "right_velocity_rad_s": float(values["pre_joint_velocity"][row, 5]),
                "right_mean_target_rad_s": float(-25 * values["actor_mean"][row, 5]),
                "right_sample_target_rad_s": float(values["target"][row, 5]),
                "right_mean_action": float(values["actor_mean"][row, 5]),
                "right_action_std": float(values["actor_std"][row, 5]),
                "right_history_velocity_inputs": history[:, 15].tolist(),
                "right_history_previous_actions": history[:, 21].tolist()}

    events = {}
    for threshold in (25., 50., 100., 150.):
        mask = selected & ((-25 * values["actor_mean"][:, 5]).abs() > threshold)
        events[f"first_mean_target_abs_gt_{threshold:g}"] = record(int(torch.where(mask)[0][0])) if mask.any() else None
    clipped = selected & (values["actor_input_history"].reshape(-1, 5, 22)[:, -1, 15].abs() >= 5.)
    events["first_velocity_observation_saturation"] = record(int(torch.where(clipped)[0][0])) if clipped.any() else None
    events["final_action"] = record(int(row_ids[-1]))
    generation = values["reset_generation"][-1]
    last_episode = torch.where(selected & (values["reset_generation"] == generation))[0]
    events["last_episode_first_action"] = record(int(last_episode[0]))

    timeline = []
    for lower in range(0, 225, 25):
        mask = selected & (((control - 1) // 24) >= lower) & (((control - 1) // 24) < lower + 25)
        if mask.any():
            timeline.append({"policy_updates_before_action_range": [lower, lower + 24],
                "controls": int(mask.sum()), "right_mean_target_rad_s": distribution(-25 * values["actor_mean"][mask, 5]),
                "right_pre_velocity_rad_s": distribution(values["pre_joint_velocity"][mask, 5]),
                "clipped_latest_right_velocity_controls": int((clipped & mask).sum())})

    fixed_ids = [int(row_ids[0]), int(last_episode[0]), int(row_ids[-1])]
    fixed = values["actor_input_history"][fixed_ids]
    checkpoints, sources = [], [evidence(trace / "observer_completion.json"), evidence(trace / "layout.json")]
    with torch.inference_mode():
        for update in range(25, 201, 25):
            path = original / f"checkpoint_{update:06d}.pt"
            identity = read(path.with_suffix(".json"))
            if digest(path) != identity["sha256"] or path.stat().st_size != identity["bytes"]:
                raise ValueError("原检查点大小或SHA256不符")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            runner = payload["runner"]
            if runner["completed_updates"] != update:
                raise ValueError("检查点实际更新次数不符")
            actor = actor_from_state(runner["model_state_dict"])
            own_history = runner["environment_state"]["history"]
            mean = actor(own_history)
            own_frame = own_history.reshape(-1, 5, 22)
            next_row = int(torch.where(control == update * 24 + 1)[0][0])
            actual_mean = values["actor_mean"][next_row]
            replayed = actor(values["actor_input_history"][next_row])
            error = float((actual_mean - replayed).abs().max())
            if error > 2e-5:
                raise ValueError("CPU Actor与相同检查点下一控制步的真实均值不同")
            checkpoints.append({"updates": update, "next_real_action_replay_max_abs_error": error,
                "right_mean_target_own_8192_histories_rad_s": distribution(-25 * mean[:, 5]),
                "right_mean_target_fixed_histories_rad_s": (-25 * actor(fixed)[:, 5]).tolist(),
                "right_latest_velocity_clipped_environments": int((own_frame[:, -1, 15].abs() >= 5.).sum()),
                "cumulative_episodes": runner["environment_state"]["statistics"],
                "right_mean_abs_gt_100_environments": int((25 * mean[:, 5].abs() > 100).sum())})
            sources.append(evidence(path))

    # 保持封存网络及其余输入不变，仅测量该真实history中的前动作输入依赖。
    actor = actor_from_state({name: value.clone() for name, value in runner["model_state_dict"].items()})
    actor.requires_grad_(False)
    final_input = fixed[-1:].clone()
    input_conditions = []
    with torch.inference_mode():
        for factor in (0., .25, .5, .75, 1.):
            changed = final_input.clone().reshape(1, 5, 22)
            changed[..., 16:22] *= factor
            input_conditions.append({"previous_action_input_factor": factor,
                "right_mean_target_rad_s": float(-25 * actor(changed.flatten(1))[0, 5])})
    differentiated = final_input.clone().requires_grad_(True)
    final_goal = -25 * actor(differentiated)[0, 5]
    gradient, = torch.autograd.grad(final_goal, differentiated)
    gradient = gradient.reshape(5, 22)
    sensitivity = {"checkpoint_updates": 200, "input_event": "final_action",
        "previous_action_input_conditions": input_conditions,
        "right_mean_target_gradient_by_previous_action_history": gradient[:, 16:22].tolist(),
        "scope": "固定真实物理history的输入敏感性；修改后的输入未经过物理仿真",
        "causality_limitation": "不证明修改前动作观测会改善闭环训练或阻止超速"}

    return {"schema": "AccelerationPolicyDiagnosisV1", "focus_environment": 523,
            "sources": sources, "events": events, "timeline": timeline,
            "fixed_history_events": [record(row) for row in fixed_ids], "checkpoints": checkpoints,
            "conditional_actor_input_sensitivity": sensitivity,
            "scope": "真实连续轨迹与封存Actor的CPU回读；无物理反事实或奖励消融",
            "limitations": ["单环境连续记录不能代表全部环境分布；检查点另包含8192环境快照",
                "固定输入比较仅反映网络输出变化，不能单独证明某项奖励导致该变化",
                "高目标先于速度观测饱和，仅排除该饱和作为本环境首次高目标的先行原因"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = investigate(args.run.resolve(), args.original.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    report["analyzer"] = evidence(Path(__file__))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "events": report["events"], "timeline": report["timeline"],
                      "checkpoints": [{key: value for key, value in row.items() if key != "cumulative_episodes"}
                                      for row in report["checkpoints"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
