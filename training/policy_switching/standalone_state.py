from __future__ import annotations

import hashlib
import importlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from .bootstrap import require_frozen
from .contracts import PhysicalSnapshot, digest, write_json


SEED_RUN = Path(__file__).resolve().parent / "artifacts/isaac_all_8"
SEED_FIELDS = ("root_link_pose_w", "root_com_position_w", "root_com_velocity_w",
               "root_angular_velocity_w", "joint_position", "joint_velocity", "body_link_pose_w",
               "body_com_velocity_w", "origin_w", "total_mass_kg")


def _source_state(source_ids, joint_names, body_names):
    files = {name: SEED_RUN / name for name in
             ("manifest.json", "parameters.json", "initial_state.json", "transitions.npz")}
    metadata = {name: {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}
                for name, path in files.items()}
    manifest = json.loads(files["manifest.json"].read_text(encoding="utf-8"))
    initial = json.loads(files["initial_state.json"].read_text(encoding="utf-8"))
    source_order = manifest["source_environment_ids"]
    if len(set(source_order)) != len(source_order) or any(source not in source_order for source in source_ids):
        raise ValueError("真实站立记录缺少请求的独立参数来源，不能以其他来源替代")
    if (set(initial["joint_names"]) != set(joint_names)
            or set(initial["body_names"]) != set(body_names)):
        raise ValueError("真实站立记录必须包含相同完整26关节和27刚体")
    joint_order = [initial["joint_names"].index(name) for name in joint_names]
    body_order = [initial["body_names"].index(name) for name in body_names]
    records, values = [], {name: [] for name in SEED_FIELDS}
    with np.load(files["transitions.npz"], allow_pickle=False) as archive:
        for source_id in source_ids:
            column = source_order.index(source_id)
            matches = np.flatnonzero((archive["phase"][:, column] == 0)
                                     & (archive["phase_after"][:, column] == 1))
            if len(matches) != 1 or not bool(archive["ready"][matches[0], column]):
                raise ValueError("来源必须恰有一次真实就绪RECOVERY→TRANSFER边界")
            row = int(matches[0])
            for name in values:
                value = np.asarray(archive[name][row, column], dtype=float).copy()
                if name in ("joint_position", "joint_velocity"):
                    value = value[joint_order]
                elif name in ("body_link_pose_w", "body_com_velocity_w"):
                    value = value[body_order]
                if not np.isfinite(value).all():
                    raise ValueError(f"真实站立来源包含非有限值：{name}")
                values[name].append(value)
            records.append({"source_env_id": source_id, "source_column": column, "source_row": row,
                            "source_frame_id": row + 1,
                            "source_physics_step": int(archive["physics_step"][row, column]),
                            "source_time_s": float(archive["time_s"][row, column]),
                            "source_pose_id": manifest["pose_ids"][column],
                            "phase": "RECOVERY", "phase_after": "TRANSFER", "ready": True})
    state = {name: np.stack(value) for name, value in values.items()}
    return state, {"files": metadata, "records": records,
                   "source_checkpoint_sha256": manifest["policies"]["recovery"]["sha256"],
                   "joint_names": list(joint_names), "body_names": list(body_names),
                   "source_state": {name: value.tolist() for name, value in state.items()}}


def _physical_identity(audit):
    # 审计中的时间与PACE运行计数不是物理参数，初始化允许把PACE计数清零。
    physical = {key: deepcopy(value) for key, value in audit.items()
                if key not in ("frame_id", "physics_step", "time_s", "pace")}
    # 当前姿态的世界COM重建残差由原读回单独约束，属于状态核验结果。
    if "inertial_parameters" in physical:
        physical["inertial_parameters"].pop("world_com_max_abs_reconstruction_error_m", None)
    return hashlib.sha256(json.dumps(physical, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def _restore_isaac(backend, state):
    import torch

    source = importlib.import_module("recovery.single_pose_env")
    require_frozen(source)
    local_pose = state["root_link_pose_w"].copy()
    local_pose[:, :3] -= state["origin_w"]
    offset = state["root_com_position_w"] - state["root_link_pose_w"][:, :3]
    link_velocity = state["root_com_velocity_w"] - np.cross(state["root_angular_velocity_w"], offset)
    root = np.c_[local_pose, link_velocity, state["root_angular_velocity_w"]]
    supplied = {"joint_names": list(backend._joint_names),
                "joint_positions": state["joint_position"], "joint_velocities": state["joint_velocity"],
                "root_state_wxyz": root}
    with torch.inference_mode():
        source.SinglePoseRecoveryEnv.set_restored_pose(backend.direct, supplied)
        backend._previous_action.fill(0.)
        snapshot, diagnostics = backend._snapshot_and_physics()
    if any(diagnostics["failure_reasons"]):
        raise ValueError(f"真实站立初始化物理检查失败：{diagnostics['failure_reasons']}")
    return snapshot


def _restore_mujoco(backend, state):
    import mujoco
    import torch

    for index, (model, data, mapping) in enumerate(zip(backend.models, backend.data, backend.maps, strict=True)):
        qadr = int(model.jnt_qposadr[mapping["free"]])
        vadr = int(model.jnt_dofadr[mapping["free"]])
        root = state["root_link_pose_w"][index].copy()
        root[:3] -= state["origin_w"][index]
        data.qpos[qadr:qadr + 7] = root
        data.qpos[mapping["qadr"]] = state["joint_position"][index]
        data.qvel[mapping["vadr"]] = state["joint_velocity"][index]
        mujoco.mj_forward(model, data)
        # 自由根的平移速度为链接世界速度，角速度为局部速度。
        rotation = data.xmat[mapping["base"]].reshape(3, 3)
        offset = data.xipos[mapping["base"]] - data.xpos[mapping["base"]]
        omega = state["root_angular_velocity_w"][index]
        data.qvel[vadr:vadr + 3] = state["root_com_velocity_w"][index] - np.cross(omega, offset)
        data.qvel[vadr + 3:vadr + 6] = rotation.T @ omega
        data.ctrl.fill(0.)
        data.qfrc_applied.fill(0.)
        data.xfrc_applied.fill(0.)
        mujoco.mj_forward(model, data)
        position = torch.tensor(data.qpos[mapping["active_qadr"]], dtype=torch.float32)[None]
        backend.leg_pace[index].prime(position[:, :4])
        backend.wheel_pace[index].prime(position[:, 4:])
    backend.previous_action.fill(0.)
    backend.contact_force_w.fill(0.)
    backend.contact_window_duration_s.fill(0.)
    backend.speed_peaks.fill(0.)
    return backend._snapshot()


def _angle_error(actual, expected):
    dots = np.abs(np.sum(actual * expected, axis=-1))
    dots /= np.linalg.norm(actual, axis=-1) * np.linalg.norm(expected, axis=-1)
    return float(np.max(2. * np.arccos(np.clip(dots, 0., 1.))))


def _verify(snapshot, state, initial):
    shift = snapshot.origin_w - state["origin_w"]
    errors = {}
    for name in ("joint_position", "joint_velocity", "root_com_velocity_w", "root_angular_velocity_w", "total_mass_kg"):
        errors[name] = float(np.max(np.abs(getattr(snapshot, name) - state[name])))
    errors["root_link_position_m"] = float(np.max(np.abs(snapshot.root_link_pose_w[:, :3]
                                               - state["root_link_pose_w"][:, :3] - shift)))
    errors["root_com_position_m"] = float(np.max(np.abs(snapshot.root_com_position_w
                                              - state["root_com_position_w"] - shift)))
    errors["full_body_position_m"] = float(np.max(np.abs(snapshot.body_link_pose_w[..., :3]
                                               - state["body_link_pose_w"][..., :3] - shift[:, None])))
    errors["root_angle_rad"] = _angle_error(snapshot.root_link_pose_w[:, 3:], state["root_link_pose_w"][:, 3:])
    errors["full_body_angle_rad"] = _angle_error(snapshot.body_link_pose_w[..., 3:], state["body_link_pose_w"][..., 3:])
    for name, value in errors.items():
        threshold = 1e-3 if name.endswith("angle_rad") else 1e-4
        if value > threshold:
            raise ValueError(f"真实站立初态回读偏离来源：{name}={value} > {threshold}")
    if snapshot.loop_error_m.max() > .005 or snapshot.minimum_collision_height_m.min() < -.001:
        raise ValueError("真实站立初态不满足闭链或最低碰撞点约束，禁止修正初态掩盖差异")
    if (snapshot.frame_id != initial.frame_id or not np.array_equal(snapshot.physics_step, initial.physics_step)
            or not np.array_equal(snapshot.time_s, initial.time_s) or np.any(snapshot.previous_action != 0.)):
        raise ValueError("站立初始化不得推进物理、改变运行计数或继承来源动作")
    return {"errors": errors, "loop_errors_m": snapshot.loop_error_m.tolist(),
            "minimum_collision_height_m": snapshot.minimum_collision_height_m.tolist(),
            "physics_advanced": False, "previous_action_zero": True}


def initialize_standing(backend) -> PhysicalSnapshot:
    initial = backend.initialize()
    state, provenance = _source_state(backend.source_env_ids, initial.joint_names, initial.body_names)
    before = backend.audit_parameters()
    contract = before["joint_limit_and_effort_contract"]
    if contract["source_checkpoint_sha256"] != provenance["source_checkpoint_sha256"]:
        raise ValueError("站立记录与目标物理的恢复检查点来源不一致")
    before_sha = _physical_identity(before)
    engine = backend.parameter_report["backend"]
    if engine == "isaac":
        snapshot = _restore_isaac(backend, state)
    elif engine == "mujoco":
        snapshot = _restore_mujoco(backend, state)
    else:
        raise ValueError(f"未实现真实站立初始化的后端：{engine}")
    validation = _verify(snapshot, state, initial)
    after = backend.audit_parameters()
    write_json(backend.output / "standing_physical_readbacks.json", {"before": before, "after": after})
    after_sha = _physical_identity(after)
    if after_sha != before_sha:
        write_json(backend.output / "standing_physical_identity_mismatch.json", {"before": before, "after": after})
        raise ValueError("站立初始化改变了实际物理参数，禁止继续")
    report = {"schema_version": "StandaloneRealStandingStateV1", "backend": engine,
              "provenance": provenance, "target_origin_w": snapshot.origin_w.tolist(),
              "physical_audit_before_sha256": before_sha, "physical_audit_after_sha256": after_sha,
              "physical_parameters_unchanged": True, "validation": validation,
              "initialization_only": True, "history_initialization": "caller_pads_real_current_frame",
              "pace_initialization": "prime_actual_native_joint_position"}
    backend.parameter_report["standing_initialization"] = report
    write_json(backend.output / "standing_initialization.json", report)
    write_json(backend.output / "parameters.json", backend.parameter_report)
    return snapshot
