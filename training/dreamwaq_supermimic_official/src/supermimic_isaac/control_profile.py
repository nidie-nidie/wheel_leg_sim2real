import math
from dataclasses import dataclass

import torch

from .contracts import JOINT_NAMES


SERIAL_PROFILE = "serial_position.v1"
SERIAL_JOINTS = ("jIO", "jOP", "jAG", "jGH", "jwheel_left", "jwheel_right")
SERIAL_REFERENCE = (.33367157, -.37150037, .33367112, .37148619)


def configured_control_profile(config: dict) -> str | None:
    value = config.get("control_profile")
    if value is not None and value != SERIAL_PROFILE:
        raise ValueError(f"未知控制配置：{value!r}")
    if value is not None:
        if ("policy_update" in config and config["policy_update"] != "real_ppo"
                or "train_world_model" in config and config["train_world_model"] is not False):
            raise ValueError("串联驱动实验要求真实PPO且关闭世界模型")
        if (config.get("baseline701_profile") != "wheel_only_701.v2"
                or config.get("asset_profile") != "joint_limits_mass_20261119.v1"):
            raise ValueError("串联驱动必须使用新质量限位及701v2配置")
        reference = config.get("leg_reference")
        if (not isinstance(reference, list) or len(reference) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in reference)
                or tuple(reference) != SERIAL_REFERENCE):
            raise ValueError("串联驱动必须使用完整闭链种子的主动参考")
    return value


def control_joint_names(profile: str | None) -> tuple[str, ...]:
    if profile is None:
        return JOINT_NAMES[:6]
    if profile != SERIAL_PROFILE:
        raise ValueError(f"未知控制配置：{profile!r}")
    return SERIAL_JOINTS


def control_joint_indices(profile: str | None) -> tuple[int, ...]:
    return tuple(JOINT_NAMES.index(name) for name in control_joint_names(profile))


def control_contract(profile: str) -> dict:
    names = control_joint_names(profile)
    return {"version": profile, "action_joint_names": list(names),
            "state_joint_indices": list(control_joint_indices(profile)),
            "leg_reference_rad": list(SERIAL_REFERENCE), "leg_action_scale": [.35] * 4,
            "feedback_sign": [1., 1., 1., 1., 1., -1.],
            "drive_semantics": "native_joint_axis_position_target"}


def _multiply(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat((aw * bw - (av * bv).sum(-1, keepdim=True),
                      aw * bv + bw * av + torch.linalg.cross(av, bv)), -1)


def _rotate(q, v):
    cross = 2. * torch.linalg.cross(q[..., 1:], v)
    return v + q[..., :1] * cross + torch.linalg.cross(q[..., 1:], cross)


@dataclass(frozen=True)
class SerialLegGeometry:
    chains: tuple[tuple[dict, ...], ...]

    @classmethod
    def from_stage(cls, stage, root_path):
        from pxr import UsdPhysics

        chains = []
        for names in (("jIO", "jOP", "jwheel_left"), ("jAG", "jGH", "jwheel_right")):
            expected_parent = "base_link"
            chain = []
            for name in names:
                joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{root_path}/joints/{name}"))
                if not joint or not joint.GetJointEnabledAttr().Get() or joint.GetExcludeFromArticulationAttr().Get():
                    raise ValueError(f"串联转动关节无效：{name}")
                body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
                if (len(body0) != 1 or len(body1) != 1 or body0[0].name != expected_parent
                        or body1[0].name != name or not body0[0].HasPrefix(root_path)
                        or not body1[0].HasPrefix(root_path)):
                    raise ValueError(f"串联刚体连接不符：{name}, {body0}, {body1}")
                axis = joint.GetAxisAttr().Get()
                if axis not in ("X", "Y", "Z"):
                    raise ValueError(f"串联关节轴不合法：{name}, {axis}")
                row = {"joint_name": name, "body0": expected_parent, "body1": name, "axis": axis}
                for index in (0, 1):
                    row[f"local_pos{index}"] = list(getattr(joint, f"GetLocalPos{index}Attr")().Get())
                    rotation = getattr(joint, f"GetLocalRot{index}Attr")().Get()
                    row[f"local_rot{index}"] = [rotation.GetReal(), *rotation.GetImaginary()]
                values = [v for key in ("local_pos0", "local_pos1", "local_rot0", "local_rot1") for v in row[key]]
                if not all(math.isfinite(v) for v in values):
                    raise ValueError(f"串联Schema框架包含非有限值：{name}")
                for key in ("local_rot0", "local_rot1"):
                    if not math.isclose(sum(v * v for v in row[key]), 1., abs_tol=1e-5):
                        raise ValueError(f"串联Schema旋转必须归一化：{name}")
                chain.append(row)
                expected_parent = name
            chains.append(tuple(chain))
        return cls(tuple(chains))

    def contract(self):
        return {"version": "usd_serial_fk.v1", "chains": [[dict(row) for row in chain] for chain in self.chains]}

    def wheel_vectors(self, q):
        if q.shape[-1] != 4 or not q.is_floating_point():
            raise ValueError("串联FK输入必须为浮点[...,4]")
        vectors = []
        for side, chain in enumerate(self.chains):
            position = q.new_zeros((*q.shape[:-1], 3))
            rotation = q.new_tensor([1., 0., 0., 0.]).expand(*q.shape[:-1], 4)
            for index, row in enumerate(chain[:2]):
                p0, p1 = (q.new_tensor(row[f"local_pos{i}"]).expand_as(position) for i in (0, 1))
                r0, r1 = (q.new_tensor(row[f"local_rot{i}"]).expand_as(rotation) for i in (0, 1))
                inverse = torch.cat((r1[..., :1], -r1[..., 1:]), -1)
                angle = q[..., side * 2 + index] / 2.
                axis = q.new_zeros((*q.shape[:-1], 3))
                axis[..., ("X", "Y", "Z").index(row["axis"])] = 1.
                turn = torch.cat((angle.cos().unsqueeze(-1), axis * angle.sin().unsqueeze(-1)), -1)
                child_rotation = _multiply(_multiply(_multiply(rotation, r0), turn), inverse)
                position = position + _rotate(rotation, p0) - _rotate(child_rotation, p1)
                rotation = child_rotation
            wheel = position + _rotate(rotation, q.new_tensor(chain[2]["local_pos0"]).expand_as(position))
            vectors.append(wheel - q.new_tensor(chain[0]["local_pos0"]))
        return torch.stack(vectors, -2)


def validate_serial_geometry(env) -> dict:
    data = env.robot.data
    geometry = env.serial_geometry
    vectors = []
    for chain in geometry.chains:
        ids = [env.robot.body_names.index(chain[0]["body0"]), env.robot.body_names.index(chain[2]["body0"])]
        positions = data.body_link_pos_w[:, ids]
        rotations = data.body_link_quat_w[:, ids]
        offsets = positions.new_tensor([chain[0]["local_pos0"], chain[2]["local_pos0"]]).expand_as(positions)
        anchors = positions + _rotate(rotations, offsets)
        delta = anchors[:, 1] - anchors[:, 0]
        root = data.root_link_quat_w
        inverse = torch.cat((root[..., :1], -root[..., 1:]), -1)
        vectors.append(_rotate(inverse, delta))
    actual = torch.stack(vectors, 1)
    q = data.joint_pos[:, env._leg_joint_ids]
    expected = geometry.wheel_vectors(q)
    error = (actual - expected).norm(dim=-1)
    maximum = float(error.max())
    if not torch.isfinite(error).all() or maximum > .0005:
        raise ValueError(f"串联Schema FK与真实PhysX轮轴不符：{maximum}m")
    return {"version": "usd_serial_fk.v1", "checked_environments": env.num_envs,
            "max_wheel_axis_error_m": maximum, "tolerance_m": .0005}


def control_drive_readback(env) -> dict:
    profile = env.cfg.control_profile
    if profile != SERIAL_PROFILE:
        raise ValueError("串联驱动回读要求明确控制配置")
    robot = env.robot
    names = control_joint_names(profile)
    actual_names = [robot.joint_names[index] for index in env._control_joint_ids]
    if actual_names != list(names):
        raise ValueError(f"实际控制关节次序不同：{actual_names}")
    groups = {name: list(actuator.joint_names) for name, actuator in robot.actuators.items()}
    flattened = [joint for values in groups.values() for joint in values]
    if (len(flattened) != 26 or len(set(flattened)) != 26 or set(flattened) != set(JOINT_NAMES)
            or set(groups["legs"]) != set(names[:4]) or set(groups["wheels"]) != set(names[4:])
            or set(groups["undriven_hips"]) != {"jIJ", "jAB"}):
        raise ValueError(f"串联执行器关节组不符：{groups}")
    view = robot.root_physx_view
    stiffness, damping, effort = (method().to(env.device) for method in
                                (view.get_dof_stiffnesses, view.get_dof_dampings, view.get_dof_max_forces))
    ids = env._control_joint_ids
    explicit = getattr(env.cfg, "actuator_profile", None) is not None
    for value, expected in ((stiffness[:, ids], torch.zeros_like(env.randomization.realized_stiffness)
                            if explicit else env.randomization.realized_stiffness),
                            (damping[:, ids], torch.zeros_like(env.randomization.realized_damping)
                             if explicit else env.randomization.realized_damping),
                            (effort[:, ids], env.randomization.realized_effort_limit)):
        if not torch.isfinite(value).all() or not torch.allclose(value, expected, atol=1e-5, rtol=0):
            raise ValueError("串联实际增益或力矩与随机化参数不同")
    undriven = [robot.joint_names.index(name) for name in ("jIJ", "jAB")]
    passive = [robot.joint_names.index(name) for name in groups["passive_joints"]]
    if ((stiffness[:, undriven] != 0).any() or (damping[:, undriven] != 0).any()
            or (stiffness[:, passive] != 0).any()
            or not torch.allclose(damping[:, passive], torch.full_like(damping[:, passive], .05))):
        raise ValueError("串联实验的旧主动关节或其他被动关节增益错误")
    result = {"version": profile, "checked_environments": env.num_envs, "action_joint_names": actual_names,
            "state_joint_indices": list(env._control_state_indices), "physx_joint_indices": list(ids),
            "actuator_joint_groups": groups,
            "stiffness_range": torch.stack((stiffness[:, ids].amin(0), stiffness[:, ids].amax(0)), 1).cpu().tolist(),
            "damping_range": torch.stack((damping[:, ids].amin(0), damping[:, ids].amax(0)), 1).cpu().tolist(),
            "effort_limit_range_nm": torch.stack((effort[:, ids].amin(0), effort[:, ids].amax(0)), 1).cpu().tolist(),
            "undriven_joint_names": ["jIJ", "jAB"], "undriven_stiffness_damping": [0., 0.]}
    if explicit:
        from .pace_actuator import ProvisionalPaceActuator

        software = {field: torch.empty_like(env.randomization.realized_stiffness)
                    for field in ("stiffness", "damping", "effort_limit", "effort_limit_sim")}
        for name in ("legs", "wheels"):
            actuator = robot.actuators[name]
            if not isinstance(actuator, ProvisionalPaceActuator) or actuator.is_implicit_model:
                raise TypeError("PACE六主动关节必须使用显式执行器")
            columns = [actual_names.index(joint) for joint in actuator.joint_names]
            for field, values in software.items():
                values[:, columns] = getattr(actuator, field)
        for field, expected in (("stiffness", env.randomization.realized_stiffness),
                                ("damping", env.randomization.realized_damping),
                                ("effort_limit", env.randomization.realized_effort_limit),
                                ("effort_limit_sim", env.randomization.realized_effort_limit)):
            if not torch.isfinite(software[field]).all() or not torch.allclose(software[field], expected, atol=1e-5, rtol=0):
                raise ValueError(f"PACE软件随机化读回不同：{field}")
        result.update(actuator_profile=env.cfg.actuator_profile, native_pd_zero_verified=True,
                      software_stiffness_range=torch.stack((software["stiffness"].amin(0), software["stiffness"].amax(0)), 1).cpu().tolist(),
                      software_damping_range=torch.stack((software["damping"].amin(0), software["damping"].amax(0)), 1).cpu().tolist(),
                      software_effort_verified=True)
    return result
