from __future__ import annotations

import math

import torch

from .contracts import JOINT_NAMES
from .control_profile import SERIAL_PROFILE


PASSIVE_JOINT_NAMES = ("jOP", "jGH")
LIMIT_TOLERANCE_RAD = math.radians(0.5)
MAX_ANCHOR_ERROR_M = 0.005
MAX_AXIS_ERROR_DEG = 2.0
EPISODE_SAFETY_VERSION = "serial_joint_limit.v1"


def serial_episode_safety(profile: str, hard_limits: dict) -> dict:
    if profile != SERIAL_PROFILE:
        raise ValueError("关节限位回合终止仅适用于串联驱动配置")
    if not isinstance(hard_limits, dict) or any(name not in hard_limits for name in PASSIVE_JOINT_NAMES):
        raise ValueError("限位回合终止缺少实际关节硬限位")
    limits = [hard_limits[name] for name in PASSIVE_JOINT_NAMES]
    if any(not isinstance(row, list) or len(row) != 2
           or any(type(value) not in (int, float) or not math.isfinite(value) for value in row)
           or row[0] >= row[1] for row in limits):
        raise ValueError("限位回合终止必须使用完整有限真实硬限位")
    return {"version": EPISODE_SAFETY_VERSION, "joint_names": list(PASSIVE_JOINT_NAMES),
            "state_joint_indices": [JOINT_NAMES.index(name) for name in PASSIVE_JOINT_NAMES],
            "hard_limits_rad": [list(row) for row in limits], "limit_tolerance_deg": 0.5,
            "grace_applies": False}


def _fail(env, report: dict, metric: str, message: str, **details) -> None:
    report["passed"] = False
    report["failure"] = {"metric": metric, "message": message, **details}
    env.last_physics_audit = report
    raise ValueError(message)


def _require_finite(env, report: dict, metric: str, values: torch.Tensor, names=None) -> None:
    invalid = ~torch.isfinite(values)
    if invalid.any():
        index = torch.nonzero(invalid, as_tuple=False)[0].tolist()
        value = str(values[tuple(index)].item())
        details = {"environment": index[0], "index": index, "value": value}
        if names is not None:
            details["name"] = names[index[1]]
        report["finite"] = False
        _fail(env, report, metric, f"实际物理数据非有限：{metric}, {details}", **details)


def classify_physics_boundaries(report: dict, positions: torch.Tensor, limits: torch.Tensor,
                                anchor_errors: torch.Tensor, axis_errors: torch.Tensor,
                                loop_paths: list[str], *, allow_limit_termination: bool) -> dict:
    def fail(metric, message, **details):
        report["passed"] = False
        report["failure"] = {"metric": metric, "message": message, **details}
        raise ValueError(message)

    report["passed"] = False
    report["finite_and_closed_chain_passed"] = False
    if not torch.isfinite(positions).all() or not torch.isfinite(limits).all():
        report["finite"] = False
        fail("joint_limits", "关节位置或硬限位包含非有限值")
    for metric, values, threshold, unit in (
        ("anchor_error", anchor_errors, MAX_ANCHOR_ERROR_M, "m"),
        ("axis_error", axis_errors, MAX_AXIS_ERROR_DEG, "degree"),
    ):
        if not torch.isfinite(values).all():
            report["finite"] = False
            fail(metric, f"闭链误差包含非有限值：{metric}")
        if (values > threshold).any():
            index = torch.nonzero(values > threshold, as_tuple=False)[0].tolist()
            value = float(values[tuple(index)].item())
            path = loop_paths[index[1]]
            fail(metric, f"动态闭链误差超过阈值：env={index[0]}, loop={path}, "
                 f"{metric}={value} {unit}, threshold={threshold} {unit}",
                 environment=index[0], name=path, value=value, threshold=threshold, unit=unit)
    report["finite_and_closed_chain_passed"] = True
    violations = torch.maximum(limits[..., 0].double() - positions.double(),
                               positions.double() - limits[..., 1].double()).clamp_min(0)
    if (violations > LIMIT_TOLERANCE_RAD).any():
        if allow_limit_termination:
            ids = torch.nonzero((violations > LIMIT_TOLERANCE_RAD).any(dim=1), as_tuple=False).flatten()
            report.update(limit_terminated_count=len(ids), limit_terminated_environments=ids.cpu().tolist(),
                          failure={"metric": "passive_limit_violation", "classification": "episode_termination",
                                   "message": "有限且闭链合格的串联关节超限，终止对应回合"})
            return report
        index = torch.nonzero(violations > LIMIT_TOLERANCE_RAD, as_tuple=False)[0].tolist()
        name = PASSIVE_JOINT_NAMES[index[1]]
        position = float(positions[tuple(index)].item())
        actual_limits = limits[tuple(index)].tolist()
        excess = float(violations[tuple(index)].item())
        fail("passive_limit_violation",
             f"关节超限超过 0.5 degree：env={index[0]}, joint={name}, "
             f"q={position} rad, limits={actual_limits}, violation={math.degrees(excess)} degree",
             environment=index[0], name=name, position_rad=position,
             limits_rad=actual_limits, violation_rad=excess)
    report["passed"] = True
    return report


def audit_limited_physics(env, *, allow_limit_termination: bool = False) -> dict:
    robot = env.robot
    view = robot.root_physx_view
    num_envs = int(robot.num_instances)
    joint_names = list(robot.joint_names)
    body_names = list(robot.body_names)
    report = {"version": "limited_physics_audit.v1", "checked_environments": num_envs,
              "finite": False, "passed": False,
              "limit_tolerance_deg": 0.5, "anchor_tolerance_m": MAX_ANCHOR_ERROR_M,
              "axis_tolerance_deg": MAX_AXIS_ERROR_DEG,
              "finite_and_closed_chain_passed": False,
              "limit_terminated_count": 0, "limit_terminated_environments": []}
    env.last_physics_audit = report
    if (num_envs < 1 or len(joint_names) != 26 or len(set(joint_names)) != 26
            or len(body_names) != 27 or len(set(body_names)) != 27):
        _fail(env, report, "articulation_shape",
              f"实际 articulation 数量错误：envs={num_envs}, joints={joint_names}, bodies={body_names}")
    if any(name not in joint_names for name in PASSIVE_JOINT_NAMES):
        _fail(env, report, "passive_joint_names", f"实际 articulation 缺少 jOP/jGH：{joint_names}")
    positions = view.get_dof_positions()
    velocities = view.get_dof_velocities()
    transforms = view.get_link_transforms()
    link_velocities = view.get_link_velocities()
    root_velocities = view.get_root_velocities()
    limits = view.get_dof_limits().to(device=positions.device)
    fields = (("joint_position", positions, (num_envs, 26), joint_names),
              ("joint_velocity", velocities, (num_envs, 26), joint_names),
              ("link_transform", transforms, (num_envs, 27, 7), body_names),
              ("link_velocity", link_velocities, (num_envs, 27, 6), body_names),
              ("root_velocity", root_velocities, (num_envs, 6), None))
    for metric, values, expected_shape, names in fields:
        if tuple(values.shape) != expected_shape:
            _fail(env, report, metric, f"实际物理数据维度错误：{metric}, "
                  f"actual={tuple(values.shape)}, expected={expected_shape}")
        _require_finite(env, report, metric, values, names)
    if tuple(limits.shape) != (num_envs, 26, 2):
        _fail(env, report, "joint_limits", f"实际关节限位维度错误：{tuple(limits.shape)}")
    passive_ids = [joint_names.index(name) for name in PASSIVE_JOINT_NAMES]
    passive_positions = positions[:, passive_ids].double()
    passive_limits = limits[:, passive_ids].double()
    _require_finite(env, report, "passive_joint_limits", passive_limits, PASSIVE_JOINT_NAMES)
    if (passive_limits[..., 0] > passive_limits[..., 1]).any():
        index = torch.nonzero(passive_limits[..., 0] > passive_limits[..., 1], as_tuple=False)[0].tolist()
        values = passive_limits[tuple(index)].tolist()
        name = PASSIVE_JOINT_NAMES[index[1]]
        _fail(env, report, "passive_joint_limits",
              f"实际被动关节上下限颠倒：env={index[0]}, joint={name}, limits={values}",
              environment=index[0], name=name, limits_rad=values)
    violations = torch.maximum(passive_limits[..., 0] - passive_positions,
                               passive_positions - passive_limits[..., 1]).clamp_min(0)
    anchor_errors = env.closed_chain_reset.errors()
    axis_errors = env.closed_chain_reset.axis_errors()
    loop_paths = list(env.closed_chain_reset.paths)
    if (len(loop_paths) != 4 or tuple(anchor_errors.shape) != (num_envs, 4)
            or tuple(axis_errors.shape) != (num_envs, 4)):
        _fail(env, report, "closed_chain_shape", f"闭链回读维度错误：paths={loop_paths}, "
              f"anchors={tuple(anchor_errors.shape)}, axes={tuple(axis_errors.shape)}")
    _require_finite(env, report, "anchor_error", anchor_errors, loop_paths)
    _require_finite(env, report, "axis_error", axis_errors, loop_paths)
    report.update(
        finite=True,
        max_abs_joint_velocity_rad_s=float(velocities.abs().max().item()),
        max_root_linear_speed_m_s=float(root_velocities[:, :3].double().norm(dim=-1).max().item()),
        max_root_angular_speed_rad_s=float(root_velocities[:, 3:].double().norm(dim=-1).max().item()),
        max_link_linear_speed_m_s=float(link_velocities[..., :3].double().norm(dim=-1).max().item()),
        max_link_angular_speed_rad_s=float(link_velocities[..., 3:].double().norm(dim=-1).max().item()),
        max_anchor_error_m=float(anchor_errors.max().item()),
        max_axis_error_deg=float(axis_errors.max().item()),
        max_passive_limit_violation_rad=float(violations.max().item()),
        max_passive_limit_violation_deg=math.degrees(float(violations.max().item())),
        passive_limit_violation_count=int((violations > 0).sum().item()),
        passive_limit_tolerance_exceeded_count=int((violations > LIMIT_TOLERANCE_RAD).sum().item()),
        passive_joints={},
    )
    for column, name in enumerate(PASSIVE_JOINT_NAMES):
        minimum = float(passive_positions[:, column].min().item())
        maximum = float(passive_positions[:, column].max().item())
        violation = float(violations[:, column].max().item())
        report["passive_joints"][name] = {
            "min_rad": minimum, "max_rad": maximum,
            "min_deg": math.degrees(minimum), "max_deg": math.degrees(maximum),
            "max_limit_violation_rad": violation, "max_limit_violation_deg": math.degrees(violation),
            "limit_violation_count": int((violations[:, column] > 0).sum().item()),
            "tolerance_exceeded_count": int((violations[:, column] > LIMIT_TOLERANCE_RAD).sum().item()),
        }
    if allow_limit_termination:
        task = getattr(env, "_task", None)
        if (getattr(env.cfg, "control_profile", None) != SERIAL_PROFILE
                or task is None or task.episode_safety is None):
            _fail(env, report, "episode_safety", "限位回合终止缺少匹配串联任务身份")
        expected = task.joint_limit_hard_limits.to(device=passive_limits.device)
        if not torch.equal(passive_limits, expected.expand_as(passive_limits)):
            _fail(env, report, "episode_safety", "动态实际硬限位与任务身份不符")
    return classify_physics_boundaries(report, passive_positions, passive_limits, anchor_errors,
                                       axis_errors, loop_paths, allow_limit_termination=allow_limit_termination)
