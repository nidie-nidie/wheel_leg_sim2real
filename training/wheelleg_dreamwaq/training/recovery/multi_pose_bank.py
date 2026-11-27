from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .contracts import stable_hash
from university_reproduction.paths import project_path


BANK_SCHEMA = "MultiPoseRecoveryBankV1"
POSE_IDS = ("original", "candidate_02", "candidate_03", "candidate_05",
            "candidate_06", "candidate_10", "candidate_14", "candidate_17")
ACTIVE_JOINTS = ("jIO", "jOP", "jAG", "jGH", "jwheel_left", "jwheel_right")


def _sha(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdefABCDEF" for c in value):
        raise ValueError(f"多姿态{name}必须为完整SHA256")
    return value.lower()


def _load_verified(parent, filename, digest, name):
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"多姿态{name}路径无效")
    path = project_path(filename, parent=parent)
    expected = _sha(digest, name)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"多姿态{name}文件SHA256不一致：{path}")
    return json.loads(raw.decode("utf-8")), path, expected


def _vector(value, length, name):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"多姿态{name}必须为{length}维")
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in value):
        raise ValueError(f"多姿态{name}包含无效数值")
    return value


def _orientation_error(a, b):
    # 先归一化再计算，避免JSON中的float32舍入被当成真实旋转。
    na, nb = math.sqrt(sum(v * v for v in a)), math.sqrt(sum(v * v for v in b))
    dot = min(1., abs(sum(x * y for x, y in zip(a, b))) / (na * nb))
    return math.degrees(2. * math.acos(dot))


def _validate_pose(pose, identifier, original):
    if pose.get("schema_version") != "SinglePoseRecoveryStateV1" or pose.get("candidate_id") != identifier:
        raise ValueError(f"{identifier}姿态版本或具名身份无效")
    names, bodies = pose["joint_names"], pose["body_names"]
    if (len(names) != 26 or len(set(names)) != 26 or not set(ACTIVE_JOINTS) <= set(names)
            or len(bodies) != 27 or len(set(bodies)) != 27 or "base_link" not in bodies):
        raise ValueError(f"{identifier}必须保存完整26关节及27刚体")
    q = _vector(pose["joint_positions"], 26, identifier + "关节角")
    qd = _vector(pose["joint_velocities"], 26, identifier + "关节速度")
    root = _vector(pose["root_state_wxyz"], 13, identifier + "根状态")
    if abs(sum(v * v for v in root[3:7]) - 1.) > 1e-5:
        raise ValueError(f"{identifier}根四元数不是单位WXYZ")
    if max(abs(v) for v in [*root[7:], *qd]) > 1e-8:
        raise ValueError(f"{identifier}必须以显式零速度重置")
    body_poses = pose["body_poses_xyzw"]
    if not isinstance(body_poses, list) or len(body_poses) != 27:
        raise ValueError(f"{identifier}必须保存27个完整刚体位姿")
    for row in body_poses:
        _vector(row, 7, identifier + "刚体位姿")
        if abs(sum(v * v for v in row[3:]) - 1.) > 5e-5:
            raise ValueError(f"{identifier}刚体四元数不是单位XYZW")
    base = body_poses[bodies.index("base_link")]
    if (max(abs(a - b) for a, b in zip(base[:3], root[:3])) > 1e-5
            or _orientation_error([base[6], *base[3:6]], root[3:7]) > .01):
        raise ValueError(f"{identifier}根状态与base_link刚体状态不一致")
    for name, lower, upper in (("jOP", -92.5, 3.), ("jGH", -3., 92.5)):
        angle = math.degrees(q[names.index(name)])
        if not lower - 1e-5 <= angle <= upper + 1e-5:
            raise ValueError(f"{identifier}的{name}超出真实限位")
    if (pose.get("history_source") != "reset_padding_current_physical_observation"
            or pose.get("prior_action_count") != 0 or pose.get("candidate_only") is not True):
        raise ValueError(f"{identifier}历史或候选来源声明不完整")
    _sha(pose.get("source_sha256"), identifier + "来源")
    if original is None:
        if pose.get("source_was_dynamic") is not False or pose.get("velocity_initialization") != "source_static_zero":
            raise ValueError("原始姿态必须保留真实静置来源")
        return
    if set(names) != set(original["joint_names"]) or set(bodies) != set(original["body_names"]):
        raise ValueError(f"{identifier}的完整关节或刚体集合与原始姿态不同")
    if _orientation_error(root[3:7], original["root_state_wxyz"][3:7]) > .01:
        raise ValueError(f"{identifier}改变了底盘初始朝向")
    if (pose.get("source_was_dynamic") is not True or pose.get("velocity_initialization") != "explicit_zero"
            or pose.get("ground_clearance_applied") is not True
            or pose.get("source_physics") != "single_pose.v2_checkpoint_400_deterministic_real_PhysX_transition"):
        raise ValueError(f"{identifier}必须保留完整真实轨迹来源及零速度/地面间隙声明")
    source = pose["source"]
    source_q = _vector(source["joint_positions"], 26, identifier + "原始完整关节角")
    if max(abs(a - b) for a, b in zip(source_q, q)) > 1e-6:
        raise ValueError(f"{identifier}不得在真实完整姿态上局部改关节")
    if (source.get("checkpoint_completed_updates") != 400
            or _sha(source.get("transitions_sha256"), identifier + "轨迹") != pose["source_sha256"].lower()
            or not isinstance(source.get("rigid_transform"), dict)):
        raise ValueError(f"{identifier}完整轨迹或整体刚体旋转证明缺失")


def load_multi_pose_bank(path: str | Path) -> tuple[list[dict], dict]:
    path = project_path(path)
    raw = path.read_bytes()
    bank = json.loads(raw.decode("utf-8"))
    if bank.get("schema_version") != BANK_SCHEMA:
        raise ValueError("多姿态库版本无效")
    records = bank["records"]
    if not isinstance(records, list) or [record.get("id") for record in records] != list(POSE_IDS):
        raise ValueError("多姿态库必须按已复核顺序包含全部8姿态")
    summary, _, summary_sha = _load_verified(path.parent, bank["validation_summary_path"],
                                            bank["validation_summary_sha256"], "真实物理审计")
    verification, _, verification_sha = _load_verified(path.parent, bank["verification_path"],
                                                       bank["verification_sha256"], "视频及朝向复核")
    if (summary.get("complete") is not True or summary.get("training") is not False
            or summary.get("candidate_only") is not True or summary.get("candidate_ids") != list(POSE_IDS)
            or summary.get("candidate_count") != 7 or summary.get("total_with_original") != 8
            or summary.get("release_physics_substeps") != 100 or summary.get("release_duration_s") != .5
            or any(summary.get(key) is not True for key in ("release_native_stiffness_zero",
                "release_native_damping_zero", "release_actuation_forces_zero", "parameters_equal_across_candidates",
                "network_parameters_unchanged"))
            or summary["network_digest_before"] != summary["network_digest_after"]):
        raise ValueError("多姿态库缺少相同物理参数、完整重置和0.5秒零驱动力真实核验")
    checkpoint = summary["checkpoint_identity"]
    if checkpoint.get("completed_updates") != 400 or checkpoint.get("source_task_version") != "single_pose.v2":
        raise ValueError("姿态库物理审计不是已复核的400策略来源")
    audits = summary["chosen_physics_audits"]
    if [audit.get("candidate_id") for audit in audits] != list(POSE_IDS[1:]):
        raise ValueError("七份新增姿态的真实释放证明不完整")
    for audit in audits:
        if (audit.get("passed") is not True or audit.get("reset_passed") is not True
                or audit.get("release_failure_bits") != 0):
            raise ValueError(f"{audit.get('candidate_id')}未通过真实物理释放")
        for key, lower, upper in (("initial_root_orientation_error_deg", 0., .01),
                ("body_position_max_error_m", 0., 1e-4), ("body_rotation_max_error_deg", 0., .1),
                ("joint_position_max_error_rad", 0., 1e-4), ("initial_maximum_loop_error_m", 0., .005),
                ("initial_minimum_collision_height_m", -.001, math.inf),
                ("release_maximum_loop_error_m", 0., .005), ("release_minimum_collision_height_m", -.01, math.inf),
                ("release_maximum_body_linear_speed_m_s", 0., 50.), ("release_maximum_joint_speed_rad_s", 0., 1000.)):
            value = audit[key]
            if type(value) not in (float, int) or not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"{audit['candidate_id']}物理审计{key}未通过")
    if (verification.get("passed") is not True or verification.get("all_videos_fully_decoded") is not True
            or verification.get("all_successful_episodes_hold_all_conditions_for_50_steps") is not True
            or [item.get("id") for item in verification["results"]] != list(POSE_IDS)
            or any(not math.isfinite(item["orientation_error_deg"]) or item["orientation_error_deg"] > .01
                   for item in verification["results"])):
        raise ValueError("多姿态方向及真实视频复核未通过")
    poses, identities = [], []
    for index, record in enumerate(records):
        pose, pose_path, sha = _load_verified(path.parent, record["path"], record["sha256"], record["id"])
        _validate_pose(pose, record["id"], poses[0] if poses else None)
        if index:
            if (pose["source"] != audits[index - 1]["source"]
                    or pose["source"]["checkpoint_sha256"].lower() != checkpoint["checkpoint_sha256"].lower()):
                raise ValueError(f"{record['id']}来源与真实物理审计不一致")
        pose.update(bank_record_id=record["id"], bank_record_path=str(pose_path), bank_record_sha256=sha)
        poses.append(pose)
        identities.append({"id": record["id"], "sha256": sha})
    if _orientation_error(summary["root_orientation_target_wxyz"], poses[0]["root_state_wxyz"][3:7]) > .01:
        raise ValueError("物理审计的目标朝向与原始姿态不同")
    identity = {"schema_version": BANK_SCHEMA, "bank_file_sha256": hashlib.sha256(raw).hexdigest(),
                "records": identities, "validation_summary_sha256": summary_sha,
                "verification_sha256": verification_sha, "source_task_version": "single_pose.v2",
                "root_orientation_target_wxyz": poses[0]["root_state_wxyz"][3:7]}
    identity["bank_identity_sha256"] = stable_hash(identity).lower()
    return poses, identity
