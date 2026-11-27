from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from university_reproduction.tools.acceleration_trace import seal, write_json
from university_reproduction.tools.replay_exact_ppo import load_update, statistics, validate_source


def group(rows):
    if not rows:
        return {"count": 0}
    return {"count": len(rows), "controls": [rows[0]["control_step"], rows[-1]["control_step"]],
        "raw_gae": statistics(torch.tensor([row["raw_gae"] for row in rows])),
        "advantages": statistics(torch.tensor([row["advantage"] for row in rows])),
        "positive_advantage_count": sum(row["advantage"] > 0 for row in rows),
        "right_signed_score_times_advantage": statistics(torch.tensor([row["old_policy_physical_mean_score_times_advantage"][1] for row in rows])),
        "reward_component_means": {key: sum(row["reward_terms"][key] for row in rows) / len(rows) for key in rows[0]["reward_terms"]},
        "failure_controls": [row["control_step"] for row in rows if row["done"]]}


def execute(args):
    args.run, args.replay, args.output = args.run.resolve(), args.replay.resolve(), args.output.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    validate_source(args.run)
    replay = json.loads(args.replay.read_text(encoding="utf-8"))
    if not replay["completed"] or not replay["all_cuda_updates_bitwise_exact"]:
        raise ValueError("原四次PPO CUDA重放尚未逐位通过")
    result = {"schema": "ExactPPOFocusNormalizationAnalysisV1", "sources": [seal(args.replay), seal(Path(__file__))],
              "last_fault_episode_start_control": 5221, "updates": []}
    for item in replay["cpu_updates"]:
        number = item["update"]
        data = load_update(args.run, number)
        raw = data["rollout"]["raw_gae"]
        mean, std = float(raw.mean()), float(raw.std())
        rows = item["focus"]
        normalization_error = max(abs((row["raw_gae"] - mean) / (std + 1e-8) - row["advantage"]) for row in rows)
        result["updates"].append({"update": number, "source_policy_updates": number - 1,
            "global_raw_gae_mean_float32_cpu": mean, "global_raw_gae_std_correction1_float32_cpu": std,
            "global_raw_gae_mean_float64_cpu": float(raw.double().mean()),
            "global_raw_gae_std_correction1_float64_cpu": float(raw.double().std()),
            "global_raw_gae": statistics(raw), "normalization_denominator": std + 1e-8,
            "focus_formula_reconstruction_max_abs": normalization_error,
            "full_focus_rollout": group(rows),
            "focus_before_last_fault_episode": group([row for row in rows if row["control_step"] < 5221]),
            "focus_last_fault_episode": group([row for row in rows if row["control_step"] >= 5221])})
        del data
    result["scope"] = "全体均值/标准差来自该次完整24×8192真实rawGAE；使用原全batch归一化。相关score不等于完整共享网络的权重变化。"
    args.output.mkdir(parents=True)
    write_json(args.output / "summary.json", result)
    lines = ["# 真实PPO归一化与故障环境证据", "", "217至220四次原CUDA更新的全部40步均已逐位重放通过。", "",
             "| PPO更新 | rollout网络 | 全体rawGAE均值 | 全体rawGAE标准差 | env523 rawGAE均值 | env523优势均值 | 优势正样本 | 右轮signed score均值 |", "|---|---|---|---|---|---|---|---|"]
    for item in result["updates"]:
        focus = item["full_focus_rollout"]
        lines.append(f"| {item['update']} | {item['source_policy_updates']} | {item['global_raw_gae_mean_float32_cpu']:.8g} | {item['global_raw_gae_std_correction1_float32_cpu']:.8g} | {focus['raw_gae']['mean']:.8g} | {focus['advantages']['mean']:.8g} | {focus['positive_advantage_count']}/24 | {focus['right_signed_score_times_advantage']['mean']:.8g} |")
    lines.extend(["", "218号rollout在control5220终止后重新开始；末次故障回合从5221开始，应分开读取两段。", "",
        "219、220号rollout来自218、219网络。rawGAE已经为负，全batch较小标准差进一步放大其归一化幅度。负优势的低于均值采样可能具有正的物理均值score；具体权重效应同时取决于网络特征、ratio/clipping、Adam及其他全部样本。", "",
        "controls5281至5295使用220网络，其自身221号rollout没有保存到本批217至220优势文件，不能把这些样本归到更早更新。", ""])
    (args.output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="真实PPO全batch归一化与env523分段摘要")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    execute(parser.parse_args())
