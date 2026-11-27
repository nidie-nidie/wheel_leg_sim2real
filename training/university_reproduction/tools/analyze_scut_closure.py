from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from policy_switching.contracts import KNEE_LIMITS
from university_reproduction.tools.acceleration_trace import seal, write_json


def array(value, shape, label):
    result = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    result = np.asarray(result, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"记录维度或数值无效：{label}，{result.shape}")
    return result


def anchors(state, names, loops):
    positions = array(state["body_link_position_w"], (1, len(names), 3), "link位置")[0]
    quaternions = array(state["body_link_quaternion_wxyz"], (1, len(names), 4), "link四元数")[0]
    if np.max(np.abs(np.linalg.norm(quaternions, axis=-1) - 1.0)) > 4e-5:
        raise ValueError("link四元数未归一化")
    rotations = Rotation.from_quat(quaternions[:, [1, 2, 3, 0]])
    result = []
    for loop in loops:
        sides = []
        for side in loop["sides"]:
            index = names.index(side["body_name"])
            local = array(side["local_position_m"], (3,), "局部锚点")
            sides.append(positions[index] + rotations[index].apply(local))
        result.append(sides)
    return np.asarray(result)


def contact_summary(state, names):
    forces = array(state["contact_forces_w"], (1, len(names), 3), "接触力")[0]
    return {name: force.tolist() for name, force in zip(names, forces, strict=True)
            if np.linalg.norm(force) > 1e-8}


def anchor_velocities(state, names, loops, local_com):
    positions = array(state["body_link_position_w"], (1, len(names), 3), "link位置")[0]
    quaternions = array(state["body_link_quaternion_wxyz"], (1, len(names), 4), "link四元数")[0]
    rotations = Rotation.from_quat(quaternions[:, [1, 2, 3, 0]])
    com_positions = positions + rotations.apply(local_com)
    com_velocities = array(state["body_com_velocity_w"], (1, len(names), 6), "COM速度")[0]
    points = anchors(state, names, loops)
    result = []
    for loop_index, loop in enumerate(loops):
        sides = []
        for side_index, side in enumerate(loop["sides"]):
            body = names.index(side["body_name"])
            offset = points[loop_index, side_index] - com_positions[body]
            sides.append(com_velocities[body, :3] + np.cross(com_velocities[body, 3:], offset))
        result.append(sides)
    return np.asarray(result)


def continuity_error(previous, current):
    fields = ("joint_position", "joint_velocity", "root_link_state_w", "body_link_position_w",
              "body_link_quaternion_wxyz", "body_com_velocity_w", "reset_generation", "bank_indices")
    return {name: float(np.max(np.abs(np.asarray(previous[name]) - np.asarray(current[name]))))
            for name in fields}


def analyze(run, output):
    trace_path = run / "trace/physics_steps.pt"
    layout_path = run / "trace/layout.json"
    result_path = run / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("schema") == "SCUTClosureDiagnosticResultV1":
        if result.get("expected_original_failure_reproduced") is not True:
            raise ValueError("PGS复现报告没有确认原始故障复现")
        comparison_scope, expected_solver, require_source_fault_equality = "exact_PGS_failure_reproduction", "PGS", True
    elif result.get("schema") == "SCUTTGSDiagnosticResultV1":
        if (result.get("diagnostic_completed") is not True
                or result.get("same_state_single_interval_causality") is not False
                or result.get("outcome") not in ("bounded_prefix_completed", "original_loop_closure_guard")):
            raise ValueError("TGS报告没有完成有界轨迹比较")
        comparison_scope, expected_solver, require_source_fault_equality = "TGS_trajectory_from_shared_initialization", "TGS", False
    else:
        raise ValueError("分析要求已完成的PGS复现或TGS诊断报告")
    trace = torch.load(trace_path, map_location="cpu", weights_only=False)
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    readback_path = run / "environment/physics/physical_readback_00000000.json"
    readback = json.loads(readback_path.read_text(encoding="utf-8"))
    if trace["schema"] != "SCUTClosureTraceV1" or layout["schema"] != "SCUTClosureTraceLayoutV1":
        raise ValueError("分析只接受SCUT完整逐子步记录")
    if layout["focus_environment"] != 6610 or layout["num_envs"] != 8192:
        raise ValueError("环境身份与闭链故障来源不符")
    rows, body_names, joint_names = trace["rows"], layout["body_names"], layout["joint_names"]
    if (readback["parameters_sha256"] != layout["parameters_sha256"]
            or readback["parameters"]["body_names"] != body_names
            or readback["parameters"]["solver"]["solver"] != expected_solver):
        raise ValueError("实际COM参数身份或刚体顺序与逐步记录不同")
    local_com = array(readback["parameters"]["com_xyzw"][layout["focus_environment"]],
                      (len(body_names), 7), "实际局部COM")[:, :3]
    loops, dt = layout["geometry"]["loops"], layout["physics_dt_s"]
    if not rows or len(loops) != 4 or len(body_names) != 27 or len(joint_names) != 26 or dt != .005:
        raise ValueError("记录的机构维度或时间步长不符")
    if result["recorded_physics_steps"] != len(rows):
        raise ValueError("诊断完成报告与逐步记录数量不同")
    if [row["physics_step"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("记录没有从首个真实子步连续开始")
    knee_ids = [joint_names.index(name) for name in ("jOP", "jGH")]
    previous = None
    summaries = []
    maximum_recompute_difference = 0.0
    maximum_continuity_error = {}
    previous_action = previous_targets = None
    for row in rows:
        before, after = row["before"], row["after"]
        interval_dt = row["simulation_time_after_s"] - row["simulation_time_before_s"]
        if abs(interval_dt - dt) > 1e-8:
            raise ValueError("实际时间差与物理步长不同")
        before_anchors = anchors(before, body_names, loops)
        after_anchors = anchors(after, body_names, loops)
        before_residual = before_anchors[:, 0] - before_anchors[:, 1]
        after_residual = after_anchors[:, 0] - after_anchors[:, 1]
        before_distance, after_distance = np.linalg.norm(before_residual, axis=-1), np.linalg.norm(after_residual, axis=-1)
        for state, distance in ((before, before_distance), (after, after_distance)):
            recorded = array(state["loop_errors_m"], (1, 4), "记录闭链误差")[0]
            difference = float(np.max(np.abs(distance - recorded)))
            maximum_recompute_difference = max(maximum_recompute_difference, difference)
            if difference > 2e-7:
                raise ValueError("独立SciPy锚点复算与记录误差不同")
        if previous is not None:
            differences = continuity_error(previous, before)
            for key, value in differences.items():
                maximum_continuity_error[key] = max(value, maximum_continuity_error.get(key, 0.0))
            if before["reset_generation"].item() == previous["reset_generation"].item() and any(differences.values()):
                raise ValueError("同一重置代次相邻物理子步状态不连续")
        # 这里使用锚点真实位移差，不把COM线速度作为link原点速度。
        relative_velocity = (after_residual - before_residual) / dt
        point_velocity_before = anchor_velocities(before, body_names, loops, local_com)
        point_velocity_after = anchor_velocities(after, body_names, loops, local_com)
        relative_before = point_velocity_before[:, 0] - point_velocity_before[:, 1]
        relative_after = point_velocity_after[:, 0] - point_velocity_after[:, 1]
        q_before = array(before["joint_position"], (1, len(joint_names)), "关节位置")[0]
        q_after = array(after["joint_position"], (1, len(joint_names)), "关节位置")[0]
        dq_after = array(after["joint_velocity"], (1, len(joint_names)), "关节速度")[0]
        body_velocity = array(after["body_com_velocity_w"], (1, len(body_names), 6), "COM速度")[0]
        knees = q_after[knee_ids]
        limit_excess = np.maximum(np.maximum(KNEE_LIMITS[:, 0] - knees, knees - KNEE_LIMITS[:, 1]), 0.0)
        limits = array(row["interval_input"]["effort_limits_nm"], (6,), "实际转矩限幅")
        limited = array(row["interval_input"]["limited_effort_nm"], (6,), "限幅后转矩")
        raw = array(row["interval_input"]["raw_effort_nm"], (6,), "限幅前转矩")
        applied = array(row["interval_input"]["physx_actuation_effort_nm"], (6,), "PhysX实际施力")
        if np.any(limits <= 0.0) or np.max(np.abs(limited - applied)) > 1e-5:
            raise ValueError("实际限幅或PhysX施力回读不符")
        action = array(row["interval_input"]["action"], (6,), "策略动作")
        targets = array(row["compute_input"]["targets"], (6,), "执行器目标")
        summary = {"physics_step": row["physics_step"], "current_control_step": row["current_control_step"],
            "substep_in_control": row["substep_in_control"], "time_before_s": row["simulation_time_before_s"],
            "time_after_s": row["simulation_time_after_s"], "generation_before": int(before["reset_generation"].item()),
            "generation_after": int(after["reset_generation"].item()), "pose_id": int(row["pose_id_before"].item()),
            "bank_index": int(after["bank_indices"].item()),
            "loop_before_m": before_distance.tolist(), "loop_after_m": after_distance.tolist(),
            "loop_distance_growth_m": (after_distance - before_distance).tolist(),
            "loop_residual_before_w_m": before_residual.tolist(), "loop_residual_after_w_m": after_residual.tolist(),
            "loop_relative_displacement_velocity_w_m_s": relative_velocity.tolist(),
            "anchor_velocities_before_w_m_s": point_velocity_before.tolist(),
            "anchor_velocities_after_w_m_s": point_velocity_after.tolist(),
            "loop_relative_velocity_before_w_m_s": relative_before.tolist(),
            "loop_relative_velocity_after_w_m_s": relative_after.tolist(),
            "loop_radial_velocity_before_m_s": (np.sum(before_residual * relative_before, axis=-1) / before_distance).tolist(),
            "loop_radial_velocity_after_m_s": (np.sum(after_residual * relative_after, axis=-1) / after_distance).tolist(),
            "anchors_before_w_m": before_anchors.tolist(), "anchors_after_w_m": after_anchors.tolist(),
            "contacts_before_w_n": contact_summary(before, body_names),
            "contacts_after_w_n": contact_summary(after, body_names),
            "minimum_collision_height_before_m": float(np.min(np.asarray(before["collider_minimum_heights_m"]))),
            "minimum_collision_height_after_m": float(np.min(np.asarray(after["collider_minimum_heights_m"]))),
            "knee_positions_before_rad": q_before[knee_ids].tolist(), "knee_positions_after_rad": knees.tolist(),
            "knee_limit_excess_rad": limit_excess.tolist(),
            "maximum_body_linear_speed_m_s": float(np.max(np.linalg.norm(body_velocity[:, :3], axis=-1))),
            "maximum_body_angular_speed_rad_s": float(np.max(np.linalg.norm(body_velocity[:, 3:], axis=-1))),
            "maximum_joint_speed_rad_s": float(np.max(np.abs(dq_after))),
            "action": action.tolist(), "targets": targets.tolist(), "raw_effort_nm": raw.tolist(),
            "limited_effort_nm": limited.tolist(), "actual_effort_nm": applied.tolist(), "effort_limits_nm": limits.tolist(),
            "saturated_axes": [layout["actual_axis_names"][i] for i in range(6) if abs(raw[i]) > limits[i] + 1e-6],
            "maximum_action_change": None if previous_action is None else float(np.max(np.abs(action - previous_action))),
            "target_change": None if previous_targets is None else (targets - previous_targets).tolist(),
            "global_maximum_loop_error_m": row["global_maximum_loop_error_m"],
            "global_environments_above_5mm": row["global_environments_above_5mm"]}
        summaries.append(summary)
        previous, previous_action, previous_targets = after, action, targets
    threshold_crossings = {}
    loop_maxima = []
    for index, loop in enumerate(loops):
        label = loop["path"]
        crossings = {}
        for threshold in (.0005, .001, .002, .003, .004, .005):
            crossing = next((row for row in summaries if row["loop_after_m"][index] >= threshold), None)
            crossings[str(threshold)] = None if crossing is None else crossing["physics_step"]
        threshold_crossings[label] = crossings
        maximum = max(summaries, key=lambda row: row["loop_after_m"][index])
        growth = max(summaries, key=lambda row: row["loop_distance_growth_m"][index])
        loop_maxima.append({"path": label, "maximum_physics_step": maximum["physics_step"],
            "maximum_error_m": maximum["loop_after_m"][index], "maximum_growth_physics_step": growth["physics_step"],
            "maximum_growth_m": growth["loop_distance_growth_m"][index]})
    source_files = [trace_path, layout_path, readback_path, run / "trace/observer.json", run / "trace/ppo_updates.json", result_path]
    inputs_path = run / "diagnostic_inputs.json"
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    fault_records = [record for record in inputs["sources"]
                     if Path(record["path"]).name == "first_loop_closure_failure.pt"]
    if len(fault_records) != 1 or seal(fault_records[0]["path"]) != fault_records[0]:
        raise ValueError("原始故障证据缺失或发生变化")
    source_fault = torch.load(fault_records[0]["path"], map_location="cpu", weights_only=False)
    source_state_match = {name: name in source_fault and torch.equal(value, source_fault[name])
                          for name, value in rows[-1]["after"].items()}
    if require_source_fault_equality and not all(source_state_match.values()):
        raise ValueError("独立分析发现最终真实状态与原始故障Tensor不同")
    source_files.extend((inputs_path, Path(fault_records[0]["path"])))
    report = {"schema": "SCUTClosureIndependentOfflineAnalysisV1", "sources": [seal(path) for path in source_files],
        "analysis_code": seal(Path(__file__)),
        "comparison_scope": comparison_scope, "actual_solver": expected_solver,
        "same_state_single_interval_causality": False,
        "source_fault_reference_solver": "PGS", "source_fault_equality_required": require_source_fault_equality,
        "source_fault_state_equal": source_state_match,
        "diagnostic_result": result, "independent_recomputation": "SciPy_Rotation_normalized_WXYZ_to_XYZW",
        "maximum_loop_recomputation_difference_m": maximum_recompute_difference,
        "maximum_adjacent_state_difference": maximum_continuity_error,
        "focus_environment": layout["focus_environment"], "recorded_intervals": len(rows),
        "physics_dt_s": dt, "loop_layout": loops, "threshold_crossings_m": threshold_crossings,
        "loop_maxima": loop_maxima, "initial_loop_error_m": summaries[0]["loop_before_m"],
        "final_interval": summaries[-1], "reset_events": [
            {"physics_step": item["physics_step"], "control_step": item["control_step"],
             "focus_reset": item["focus_reset"]} for item in trace["reset_events"]],
        "knee_limits_rad": np.asarray(KNEE_LIMITS).tolist(),
        "anchor_velocity_semantics": "world_COM_velocity_plus_omega_cross_anchor_minus_COM; COM_from_verified_local_readback",
        "limitations": ["锚点位移速度为5ms平均量，瞬时锚点速度由实际COM速度和局部COM回读重建",
            "接触数据是每个刚体的合力，不能从这些合力确定球约束反力",
            "时序共同变化只能用于定位，单独不能证明PACE或求解器为唯一原因",
            "本分析不表示闭链保护门槛或正式训练已经通过"], "intervals": summaries}
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "analysis.json"
    write_json(report_path, report)
    csv_path = output / "intervals.csv"
    fields = ["physics_step", "current_control_step", "substep_in_control", "time_after_s", "generation_after",
        "minimum_collision_height_after_m", "maximum_joint_speed_rad_s", "maximum_body_linear_speed_m_s",
        "maximum_body_angular_speed_rad_s", "global_maximum_loop_error_m", "global_environments_above_5mm"]
    fields += [f"loop_{i}_{key}" for i in range(4) for key in ("before_m", "after_m", "growth_m")]
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            record = {name: row[name] for name in fields[:11]}
            for index in range(4):
                for key, source in (("before_m", "loop_before_m"), ("after_m", "loop_after_m"), ("growth_m", "loop_distance_growth_m")):
                    record[f"loop_{index}_{key}"] = row[source][index]
            writer.writerow(record)
    return {"report": seal(report_path), "csv": seal(csv_path), "recorded_intervals": len(rows),
            "maximum_loop_recomputation_difference_m": maximum_recompute_difference, "loop_maxima": loop_maxima}


def main():
    parser = argparse.ArgumentParser(description="独立离线复算SCUT连接点误差和时序")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run.resolve(), args.output.resolve()), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
