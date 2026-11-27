from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from policy_switching.contracts import digest, write_json


NAMES = {"fudan_walking": "复旦行走（原PGS）", "scut_walking_pgs": "华工行走（原PGS）",
         "fudan_recovery": "复旦起身（原PGS）", "scut_recovery_tgs": "华工起身（TGS）",
         "scut_walking_tgs": "华工行走（共同TGS）", "fudan_switch": "复旦起身→行走",
         "scut_switch_tgs": "华工起身→行走（共同TGS）"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fraction(rate):
    return f"{rate['successes']}/{rate['total']}" if rate["total"] else "无样本"


def _mean(values):
    return None if not values else float(np.mean(values, dtype=np.float64))


def compile_report(output):
    output = Path(output).resolve()
    batch, plan = read(output / "batch.json"), read(output / "plan.json")
    if batch.get("completed") is not True or len(batch["results"]) != len(plan["cases"]):
        raise ValueError("全部评测尚未完成")
    quant, videos = {}, {}
    for row in batch["results"]:
        path = Path(row["summary"])
        if digest(path) != row["summary_sha256"]:
            raise ValueError("封存评测报告SHA改变")
        summary = read(path)
        if not summary["completed"] or summary["case"]["name"] != row["case"]:
            raise ValueError("评测完成身份不同")
        case = summary["case"]
        if case["video"]:
            video = summary["video"]
            if digest(video["path"]) != video["sha256"] or Path(video["path"]).stat().st_size != video["bytes"]:
                raise ValueError("录像摘要改变")
            videos[case["name"]] = {"video": video, "summary": str(path),
                                     "controller_completed": sum(item["controller_success"] for item in summary["cases"]),
                                     "sample_count": summary["sample_count"]}
            continue
        if summary["sample_count"] != case["num_envs"]:
            raise ValueError("评测样本数与冻结计划不一致")
        segments = [segment for item in summary["cases"] for segment in item["walking"]["segments"]
                    if segment["complete"]]
        quant[case["name"]] = {"name": NAMES[case["name"]], "summary": str(path),
            "passed": summary["success"], "recovered": summary["recovery_success"],
            "entered_walking": summary["entered_walking"],
            "controller_completed": sum(item["controller_success"] for item in summary["cases"]),
            "failure_reasons": summary["failure_reason_counts"],
            "quality_failure_without_controller_failure": sum(item["controller_success"] and not item["passed"]
                                                              for item in summary["cases"]),
            "complete_walking_segments": len(segments),
            "sample_count": summary["sample_count"],
            "expected_walking_segments": 0 if case["task"] == "recovery" else summary["sample_count"] * 7,
            "complete_segment_height_mae_m": _mean([item["steady_height_error_mae_m"] for item in segments]),
            "complete_segment_vx_rmse_m_s": _mean([item["vx_rmse_m_s"] for item in segments]),
            "complete_segment_yaw_rate_rmse_rad_s": _mean([item["yaw_rate_rmse_rad_s"] for item in segments]),
            "accepted_fixed_samples": summary["accepted_fixed_samples"]}
    full_delivery = (set(quant) == set(NAMES) and len(videos) == 6
                     and all(row["sample_count"] == 128 for row in quant.values()))
    if not full_delivery:
        result = {"schema": "SelectedPolicyEvaluationReportV1", "completed": True,
                  "full_delivery_acceptance_eligible": False, "quantitative": quant, "videos": videos,
                  "world_model": False, "gate_observations": "truth", "hardware_verified": False,
                  "plan_sha256": digest(output / "plan.json"), "batch_sha256": digest(output / "batch.json"),
                  "selection": [row["name"] for row in plan["cases"]]}
        write_json(output / "selected_report.json", result)
        (output / "REPORT.md").write_text("# 独立选择评测\n\n本次按计划仅运行所选项目/样本或省略录像；不具备原完整七项128试次及六份录像的交付验收资格。\n", encoding="utf-8")
        return result
    result = {"schema": "FourPolicyEvaluationDeliveryV1", "completed": True,
              "simulator": "IsaacSim5.1/IsaacLab0.54.2", "device": "see_each_case_backend_metadata",
              "world_model": False, "gate_observations": "truth", "quantitative": quant, "videos": videos,
              "plan_sha256": digest(output / "plan.json"), "batch_sha256": digest(output / "batch.json"),
              "generalization_acceptance": False, "hardware_verified": False,
              "scut_recovery_source_status": "1000_updates_complete_original_cross_device_export_gate_failed_independent_same_device_export_verified"}
    write_json(output / "delivery.json", result)
    lines = ["# 四份最终策略能力与连续切换评测", "",
             "运行设备见各case后端元数据；仿真采用Isaac Sim 5.1 / Isaac Lab 0.54.2。所有策略固定为第1000次更新；未根据本次结果选择中途检查点。世界模型关闭。",
             "", "华工起身1000次更新已完整保存，原运行在CPU/CUDA导出差值检查处结束。原failure与缺少completion的状态保留；本次使用最终检查点真实历史与原Actor副本的独立证据包，CPU和CUDA各自回读误差均为0。跨设备float32差值另行保存，未改写原导出验收结论。",
             "", "每项128条初始试次、8种固定姿态各16组新物理参数。起身、行走和切换分别评估；行走的20秒指令是连续运行扩展。",
             "", "| 测试 | 控制流程完成 | 全部能力条件通过 | 起身成功 | 进入行走 |",
             "| --- | --- | --- | --- | --- |"]
    for key, row in quant.items():
        recovered = _fraction(row["recovered"]) if "recovery" in key or "switch" in key else "未安排"
        entered = _fraction(row["entered_walking"]) if "recovery" not in key else "未安排"
        lines.append(f"| {row['name']} | {row['controller_completed']}/128 | {_fraction(row['passed'])} | "
                     f"{recovered} | {entered} |")
    lines.extend(("", "流程完成表示控制器走完要求阶段。能力通过还要求每段高度、轮部支撑、非轮承重、停车速度以及移动/转向方向和幅度均满足冻结门槛。未执行段与失败试次保留在总分母。", ""))
    for key, row in quant.items():
        reasons = "；".join(f"{name}: {number}" for name, number in row["failure_reasons"].items()) or "无控制器或物理终止"
        lines.append(f"- {row['name']}：{reasons}；流程完成但能力不满足 {row['quality_failure_without_controller_failure']} 条。"
                     f"[逐环境结果]({Path(row['summary']).as_posix()})。")
    lines.extend(("", "华工行走原训练采用PGS，本次共同切换全程采用TGS；额外的华工TGS行走单项用于区分求解器迁移与交接状态影响。复旦组合全程PGS。切换保持物理参数、PACE状态与根状态连续，按实际电机目标插值。", "",
                  "两个Actor均不读取真实高度、接触或真实线速度；当前切换门控使用仿真真值。结果不构成实机传感器切换或sim2real验收。固定样本成功率及每姿态Wilson区间保存在各summary。", "", "## 固定姿态录像", "",
                  "录像各用8个独立新参数实例。画面覆盖姿态编号0至7，终止后冻结；闭链隔离现场另存原始子步，画面标注最近有效图像。它们与128环境量化会话分别保存。", ""))
    for name, row in videos.items():
        title = NAMES[name.removesuffix("_video")]
        lines.append(f"- [{title}]({Path(row['video']['path']).as_posix()})；[对应记录]({Path(row['summary']).as_posix()})。")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description="汇总四策略真实量化评测和录像")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compile_report(args.output)


if __name__ == "__main__":
    main()
