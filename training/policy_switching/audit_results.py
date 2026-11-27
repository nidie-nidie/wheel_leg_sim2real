from pathlib import Path
import argparse
import json

import numpy as np
import torch

from .contracts import JOINTS, NOMINAL_EFFORT, check_effort, check_limits, digest, write_json
from .policies import FILES
from .runner import tracking_statistics, walking_checks


def source_ids(record):
    values = [record[name] for name in ("source_environment_ids", "source_env_ids") if name in record]
    if not values or not values[0] or any(type(value) is not int or not 0 <= value < 4096 for value in values[0]):
        raise ValueError("缺少有效的恢复检查点来源环境编号")
    for value in values[1:]:
        np.testing.assert_array_equal(value, values[0])
    return tuple(values[0])


def checkpoint_effort(ids):
    path, expected = FILES["recovery"]
    actual = digest(path)
    if actual != expected:
        raise ValueError("独立审计的固定恢复1400检查点SHA256不符")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["environment_state"]
    if (payload["schema_version"] != "MultiPoseRecoveryCheckpointV2" or payload["completed_updates"] != 1400
            or state["version"] != "multi_pose.v2" or state["num_envs"] != 4096):
        raise ValueError("独立审计的恢复检查点版本或更新次数不符")
    all_caps = state["effort_limits"].detach().cpu().numpy()
    if all_caps.shape != (4096, 6):
        raise ValueError("检查点未保存完整4096环境六维能力")
    caps = all_caps[list(ids)].astype(np.float64)
    check_effort(caps, caps)
    return caps, {"path": str(path), "bytes": path.stat().st_size, "sha256": actual,
                  "completed_updates": 1400, "source_environment_ids": list(ids),
                  "action_joint_names": list(JOINTS), "source_effort_limits_nm": caps.tolist()}


def limits(raw):
    return np.asarray([[[(-np.inf if column == 0 else np.inf) if value is None else value
                         for column, value in enumerate(row)] for row in environment] for environment in raw])


def check_parameter_readback(record, backend, caps, ids, joint_names):
    contract = record["joint_limit_and_effort_contract"]
    if (contract["source_checkpoint_sha256"] != FILES["recovery"][1]
            or source_ids(contract) != ids or tuple(contract["joint_names"]) != joint_names):
        raise ValueError("参数读回的检查点、来源编号或关节顺序不符")
    np.testing.assert_array_equal(contract["nominal_effort_limits_nm"], NOMINAL_EFFORT)
    check_effort(contract["source_effort_limits_nm"], caps)
    actual_limits = limits(contract["hard_limits_rad"])
    if actual_limits.shape != (len(ids), 26, 2):
        raise ValueError("每份参数读回必须包含全部来源环境26个关节限位")
    check_limits(joint_names, actual_limits)
    if "source_environment_ids" in record or "source_env_ids" in record:
        if source_ids(record) != ids:
            raise ValueError("顶层参数来源编号不一致")
    if "source_checkpoint_sha256" in record and record["source_checkpoint_sha256"] != FILES["recovery"][1]:
        raise ValueError("顶层来源检查点SHA256不符")
    if backend == "isaac":
        if tuple(record["action_joint_names"]) != JOINTS:
            raise ValueError("Isaac能力读回的控制关节顺序不符")
        for name in ("native_effort_limits_nm", "software_effort_limits_nm"):
            check_effort(contract[name], caps)
            check_effort(record[name], caps)
    elif backend == "mujoco":
        if contract["motor_gear"] != 1. or contract["ctrl_and_force_limits_enabled"] is not True:
            raise ValueError("MuJoCo读回的能力语义不符")
        physical = record["physical_readback"]
        if len(physical) != len(ids):
            raise ValueError("MuJoCo实际参数读回数量不符")
        for env, actual in enumerate(physical):
            expected_range = np.column_stack((-caps[env], caps[env]))
            for name in ("ctrlrange_nm", "forcerange_nm"):
                value = np.asarray(actual[name])
                if value.shape != (6, 2) or not np.isfinite(value).all():
                    raise ValueError("MuJoCo六电机实际上下界缺失或无效")
                np.testing.assert_allclose(value, expected_range, atol=1e-5, rtol=0)
    else:
        raise ValueError("不支持的物理后端")
    return actual_limits


def check_mujoco_models(parameters, caps, ids, joint_names):
    import mujoco

    initializations = parameters["initialization"]
    if len(initializations) != len(ids):
        raise ValueError("MuJoCo绑定模型数量与来源环境数不符")
    result = []
    for env, row in enumerate(initializations):
        path = Path(row["model_path"])
        actual_sha = digest(path)
        if row["source_env_id"] != ids[env] or actual_sha != row["model_sha256"]:
            raise ValueError("MuJoCo保存的来源模型或摘要不符")
        model = mujoco.MjModel.from_xml_path(str(path))
        motors = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_" + name) for name in JOINTS])
        active = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINTS])
        if (model.nu != 6 or np.any(motors < 0) or np.any(active < 0)
                or np.any(model.actuator_trntype[motors] != mujoco.mjtTrn.mjTRN_JOINT)
                or np.any(model.actuator_trnid[motors, 0] != active)
                or not np.all(model.actuator_ctrllimited[motors])
                or not np.all(model.actuator_forcelimited[motors])
                or model.opt.disableflags & (mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL | mujoco.mjtDisableBit.mjDSBL_ACTUATION
                                             | mujoco.mjtDisableBit.mjDSBL_LIMIT | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
                or np.any(model.actuator_dyntype[motors] != mujoco.mjtDyn.mjDYN_NONE)
                or np.any(model.actuator_gaintype[motors] != mujoco.mjtGain.mjGAIN_FIXED)
                or np.any(model.actuator_biastype[motors] != mujoco.mjtBias.mjBIAS_NONE)):
            raise ValueError("绑定MuJoCo模型的实际电机传动或限幅配置不符")
        np.testing.assert_array_equal(model.actuator_gear[motors], np.tile([1., 0., 0., 0., 0., 0.], (6, 1)))
        np.testing.assert_array_equal(model.actuator_gainprm[motors, 0], np.ones(6))
        expected_range = np.column_stack((-caps[env], caps[env]))
        for actual in (model.actuator_ctrlrange[motors], model.actuator_forcerange[motors]):
            np.testing.assert_allclose(actual, expected_range, atol=1e-5, rtol=0)
        for joint, bounds in zip(active, expected_range, strict=True):
            if model.jnt_actfrclimited[joint]:
                np.testing.assert_allclose(model.jnt_actfrcrange[joint], bounds, atol=1e-5, rtol=0)
        actual_limits = []
        for name in joint_names:
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint < 0:
                raise ValueError("绑定MuJoCo模型缺少具名关节")
            actual_limits.append(model.jnt_range[joint] if model.jnt_limited[joint] else [-np.inf, np.inf])
        check_limits(joint_names, actual_limits)
        result.append({"source_environment_id": ids[env], "path": str(path), "sha256": actual_sha,
                       "actual_motor_gear": model.actuator_gear[motors].tolist(),
                       "actual_ctrlrange_nm": model.actuator_ctrlrange[motors].tolist(),
                       "actual_forcerange_nm": model.actuator_forcerange[motors].tolist(),
                       "evidence_scope": "sha_bound_initialization_model_reloaded_without_physics_steps"})
    return result


def check_transition_alignment(arrays, initial, substep_counts, physics_dt_s, backend):
    counts = np.asarray(substep_counts)
    if counts.ndim != 2 or not counts.size or not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("实际物理子步计数必须为非负整数矩阵")
    for name, value in arrays.items():
        if value.ndim < 2 or value.shape[:2] != counts.shape:
            raise ValueError(f"状态日志与逐子步日志的控制帧或来源环境数不符：{name}")
    cumulative = np.cumsum(counts, axis=0)
    np.testing.assert_allclose(arrays["physics_step"], np.asarray(initial["physics_step"]) + cumulative, atol=0, rtol=0)
    expected_time = np.asarray(initial["time_s"]) + cumulative * physics_dt_s
    time_rtol = float(np.finfo(np.float32).eps) if backend == "isaac" else 0.
    np.testing.assert_allclose(arrays["time_s"], expected_time, atol=1e-8, rtol=time_rtol)
    return float(np.max(np.abs(arrays["time_s"] - expected_time))), time_rtol


def audit(path):
    path = Path(path)
    parameters = json.loads((path / "parameters.json").read_text(encoding="utf-8"))
    contract = parameters["joint_limit_and_effort_contract"]
    ids, backend, joint_names = source_ids(contract), parameters["backend"], tuple(contract["joint_names"])
    caps, source = checkpoint_effort(ids)
    initial_limits = check_parameter_readback(parameters, backend, caps, ids, joint_names)
    if backend == "isaac":
        identity = parameters["checkpoint_identity"]
        if (identity["checkpoint_sha256"] != source["sha256"] or identity["completed_updates"] != 1400
                or source_ids(identity) != ids):
            raise ValueError("Isaac初始化检查点身份不符")
    models = check_mujoco_models(parameters, caps, ids, joint_names) if backend == "mujoco" else []
    readbacks = []
    for file in sorted(path.glob("parameter_readback_frame_*.json")):
        actual = json.loads(file.read_text(encoding="utf-8"))
        actual_limits = check_parameter_readback(actual, backend, caps, ids, joint_names)
        np.testing.assert_array_equal(actual_limits, initial_limits)
        readbacks.append({"path": str(file), "sha256": digest(file)})
    if not readbacks:
        raise ValueError("缺少运行期参数读回证据")
    largest = np.zeros_like(caps)
    saturated, physics_samples = np.zeros_like(caps), np.zeros(len(caps), dtype=int)
    control_rates, substep_counts = [], []
    with (path / "substeps.jsonl").open(encoding="utf-8") as stream:
        for frame, line in enumerate(stream, start=1):
            row = json.loads(line)
            if type(row["frame_id"]) is not int or row["frame_id"] != frame:
                raise ValueError("逐子步日志控制帧缺失、重复或乱序")
            if "source_effort_limits_nm" in row:
                check_effort(row["source_effort_limits_nm"], caps)
            records = row["applied_motor_torque_nm"] if "applied_motor_torque_nm" in row else row["substeps"]
            if len(records) != len(caps):
                raise ValueError("逐子步力矩的来源环境数不符")
            rates, counts = [], []
            for env in range(len(caps)):
                if "applied_motor_torque_nm" in row:
                    torque = np.asarray(row["applied_motor_torque_nm"])[env]
                else:
                    torque = np.asarray([sample["motor_torque_nm"] for sample in row["substeps"][env]]).reshape(-1, 6)
                if torque.ndim != 2 or torque.shape[1] != 6 or not np.isfinite(torque).all():
                    raise ValueError("逐子步实际电机力矩缺失或无效")
                if len(torque) > round(parameters["control_dt_s"] / parameters["physics_dt_s"]):
                    raise ValueError("单个控制周期保存了过多物理子步")
                if "completed_physics_substeps" in row and len(torque) != row["completed_physics_substeps"]:
                    raise ValueError("实际力矩样本数与已完成物理子步数不符")
                if len(torque):
                    largest[env] = np.maximum(largest[env], np.abs(torque).max(axis=0))
                flags = np.abs(torque) >= caps[env] - 1e-5
                saturated[env] += flags.sum(axis=0)
                physics_samples[env] += len(torque)
                rates.append(flags.mean(axis=0) if len(torque) else np.zeros(6))
                counts.append(len(torque))
            control_rates.append(rates)
            substep_counts.append(counts)
    if not control_rates or np.any(physics_samples == 0):
        raise ValueError("缺少真实已执行的物理子步力矩证据")
    if np.any(largest > caps + 1e-5):
        raise ValueError("真实逐子步电机力矩超过训练实际上限")
    with np.load(path / "transitions.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    initial = json.loads((path / "initial_state.json").read_text(encoding="utf-8"))
    steps = len(control_rates)
    time_error, time_rtol = check_transition_alignment(arrays, initial, substep_counts, parameters["physics_dt_s"], backend)
    arrays["motor_saturation_fraction"] = np.asarray(control_rates)
    report = {"schema_version": "PolicySwitchReadbackAuditV2", "source": str(path.resolve()),
        "source_parameters_sha256": digest(path / "parameters.json"),
        "transitions_sha256": digest(path / "transitions.npz"), "control_steps": len(control_rates),
        "substeps_sha256": digest(path / "substeps.jsonl"), "transition_rows_verified": steps,
        "maximum_time_rounding_error_s": time_error,
        "time_absolute_tolerance_s": 1e-8, "time_relative_tolerance": time_rtol,
        "independent_checkpoint_source": source, "reloaded_mujoco_models": models,
        "parameter_readbacks_verified": 1 + len(readbacks),
        "source_effort_limits_nm": caps.tolist(), "largest_actual_motor_torque_nm": largest.tolist(),
        "maximum_motor_limit_excess_nm": float(np.maximum(largest - caps, 0.).max()),
        "physics_samples_per_environment": physics_samples.tolist(),
        "motor_saturation_fraction": (saturated / physics_samples[:, None]).tolist(),
        "limits_and_effort_unchanged_readbacks": readbacks, "limit_and_effort_contract_passed": True,
        "tracking_statistics": tracking_statistics(arrays, len(caps), tuple(initial["body_names"])),
        "walking_checks": walking_checks(arrays, len(caps)),
        "policy_quality_passed": json.loads((path / "summary.json").read_text(encoding="utf-8"))["accepted"]}
    write_json(path / "physical_contract_audit.json", report)
    print(json.dumps({"source": str(path), "limit_and_effort_contract_passed": True,
                      "maximum_motor_limit_excess_nm": report["maximum_motor_limit_excess_nm"]}))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="独立回查真实运行的限位、实际力矩、交接参数与行走统计")
    parser.add_argument("paths", type=Path, nargs="+")
    for path in parser.parse_args().paths:
        audit(path)
