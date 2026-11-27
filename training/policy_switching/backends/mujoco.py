from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ..contracts import (FROZEN, JOINTS, KNEES, KNEE_LIMITS, RECOVERY_RUN,
                         REFERENCE, PhysicalSnapshot, check_effort, check_limits,
                         digest, write_json)
from ..models.build_model import build_model


CHECKPOINT_SHA256 = "d17e5f55c4a4658acde1fd348d0d6c60b7ebb7683ab2b07bb512244f4dbb6e9d"
PACE_SOURCE = FROZEN / "dreamwaq_supermimic_official/src"
sys.path.insert(0, str(PACE_SOURCE))
pace_module = importlib.import_module("supermimic_isaac.pace_response")
if digest(pace_module.__file__) != digest(PACE_SOURCE / "supermimic_isaac/pace_response.py"):
    raise ValueError("PACE 数学实现与恢复训练冻结来源不符")
PaceResponse = pace_module.PaceResponse


def _array(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()


def _named(model, object_type, name):
    index = mujoco.mj_name2id(model, object_type, name)
    if index < 0:
        raise ValueError(f"MuJoCo 缺少具名物理对象：{name}")
    return int(index)


def _matrix(quaternion_wxyz):
    quaternion = np.asarray(quaternion_wxyz)
    return Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()


class MujocoBackend:
    def __init__(self, output: Path, pose_ids=(0,), source_env_ids=(0,), render=False, viewer=False,
                 motor_joint_names=JOINTS):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.pose_ids = tuple(pose_ids)
        self.source_env_ids = tuple(source_env_ids)
        if (not self.pose_ids or len(self.pose_ids) != len(self.source_env_ids)
                or any(type(value) is not int or not 0 <= value < 8 for value in self.pose_ids)
                or any(type(value) is not int or not 0 <= value < 4096 for value in self.source_env_ids)):
            raise ValueError("姿态和参数来源必须为等长的有效编号序列")
        self.num_envs = len(self.pose_ids)
        checkpoint_path = RECOVERY_RUN / "training/model_1400.pt"
        if digest(checkpoint_path) != CHECKPOINT_SHA256:
            raise ValueError("恢复1400检查点身份不符")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["completed_updates"] != 1400 or checkpoint["environment_state"]["version"] != "multi_pose.v2":
            raise ValueError("恢复策略更新次数或物理版本不符")
        state = checkpoint["environment_state"]
        self.joint_names = tuple(state["physical_state"]["joint_names"])
        self.motor_joint_names = tuple(motor_joint_names)
        if (len(self.motor_joint_names) != 6 or len(set(self.motor_joint_names)) != 6
                or not set(self.motor_joint_names) <= set(self.joint_names)):
            raise ValueError("实际驱动必须指定六个不同的现有关节")
        self.body_names = tuple(state["physical_state"]["body_names"])
        self.geometry = json.loads((RECOVERY_RUN / "training/initial_parameters.json").read_text(encoding="utf-8"))["geometry"]
        if set(self.body_names) != set(self.geometry["body_names"]):
            raise ValueError("检查点和真实几何的完整刚体名称不符")
        bank_path = Path(checkpoint["identity"]["config"]["multi_pose"]["bank_path"])
        if digest(bank_path) != checkpoint["identity"]["config"]["multi_pose"]["bank_sha256"]:
            raise ValueError("真实多姿态来源摘要不符")
        bank = json.loads(bank_path.read_text(encoding="utf-8"))
        if bank["schema_version"] != "MultiPoseRecoveryBankV1" or len(bank["records"]) != 8:
            raise ValueError("必须使用完整8姿态来源库")
        self.poses = []
        for pose_id in self.pose_ids:
            record = bank["records"][pose_id]
            pose_path = bank_path.parent / record["path"]
            if digest(pose_path) != record["sha256"]:
                raise ValueError("完整姿态文件摘要不符")
            pose = json.loads(pose_path.read_text(encoding="utf-8"))
            if (set(pose["joint_names"]) != set(self.joint_names)
                    or set(pose["body_names"]) != set(self.body_names)):
                raise ValueError("姿态来源必须包含相同完整26关节和27刚体")
            self.poses.append(pose)
        self.parameters = {name: _array(state[name])[list(self.source_env_ids)]
                           for name in ("stiffness", "damping", "effort_limits", "friction")}
        inertial = state["inertial_parameters"]
        inertial_order = [inertial["body_names"].index(name) for name in self.body_names]
        self.inertial = {name: _array(inertial[name])[list(self.source_env_ids)][:, inertial_order]
                         for name in ("masses", "inertias", "coms")}
        self.parameter_plan_sha256 = inertial["parameter_plan_sha256"]
        check_effort(self.parameters["effort_limits"], self.parameters["effort_limits"])
        self.models, self.data, self.maps = [], [], []
        self.manifests = []
        self.leg_pace, self.wheel_pace = [], []
        self._render_enabled = bool(render)
        self._renderers = {}
        self._viewer_requested = bool(viewer)
        self._viewer = None
        self._initialized = False
        self._closed = False
        self.frame_id = 0
        self.physics_steps = np.zeros(self.num_envs, dtype=np.int64)
        self.previous_action = np.zeros((self.num_envs, 6))
        self.contact_force_w = np.zeros((self.num_envs, 27, 3))
        self.contact_window_duration_s = np.zeros(self.num_envs)
        self.speed_peaks = np.zeros((self.num_envs, 3))
        self.failure_reasons = [""] * self.num_envs
        self.parameter_report = {}

    def _mapping(self, model):
        joints = np.array([_named(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in self.joint_names])
        bodies = np.array([_named(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in self.body_names])
        active = np.array([_named(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINTS])
        motor_joints = np.array([_named(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in self.motor_joint_names])
        motors = np.array([_named(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_" + name) for name in self.motor_joint_names])
        free = _named(model, mujoco.mjtObj.mjOBJ_JOINT, "root_free")
        if (model.njnt != 27 or model.nu != 6 or model.nbody != 28
                or np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE)
                or model.jnt_type[free] != mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError("MuJoCo 必须包含真实26转动关节、根自由关节及27机器人刚体")
        colliders = np.array([index for index in range(model.ngeom)
                              if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index) or "").startswith("collider_")])
        floor = _named(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if len(colliders) != 14 or np.any(model.geom_type[colliders] != mujoco.mjtGeom.mjGEOM_MESH):
            raise ValueError("MuJoCo 必须包含14个具名启用Mesh碰撞体")
        return {"joints": joints, "bodies": bodies, "active": active, "motors": motors,
                "motor_joints": motor_joints, "motor_vadr": model.jnt_dofadr[motor_joints],
                "qadr": model.jnt_qposadr[joints], "vadr": model.jnt_dofadr[joints],
                "active_qadr": model.jnt_qposadr[active], "active_vadr": model.jnt_dofadr[active],
                "free": free, "floor": floor, "colliders": colliders,
                "base": _named(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")}

    def initialize(self):
        if self._initialized or self._closed:
            raise RuntimeError("连续后端仅允许显式初始化一次")
        reports = []
        for env_index, source_env_id in enumerate(self.source_env_ids):
            model_path = build_model(self.output / "models" / f"environment_{env_index:02d}",
                source_env_id=source_env_id, motor_joint_names=self.motor_joint_names)
            manifest = json.loads((Path(model_path).parent / "manifest.json").read_text(encoding="utf-8"))
            if (manifest["model_sha256"] != digest(model_path) or manifest["source_env_id"] != source_env_id
                    or manifest["source_checkpoint_sha256"] != CHECKPOINT_SHA256
                    or manifest["geometry_verified"] is not True):
                raise ValueError("MuJoCo 模型来源、实际参数或PhysX凸包身份不符")
            model = mujoco.MjModel.from_xml_path(str(model_path))
            if not np.isclose(model.opt.timestep, .001, atol=1e-12, rtol=0):
                raise ValueError("MuJoCo 物理步必须为1ms")
            model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
            data = mujoco.MjData(model)
            mapping = self._mapping(model)
            self.models.append(model)
            self.data.append(data)
            self.maps.append(mapping)
            self.manifests.append(manifest)
            pose = self.poses[env_index]
            root = np.asarray(pose["root_state_wxyz"], dtype=float)
            qorder = [pose["joint_names"].index(name) for name in self.joint_names]
            data.qpos[mapping["qadr"]] = np.asarray(pose["joint_positions"])[qorder]
            data.qvel[mapping["vadr"]] = np.asarray(pose["joint_velocities"])[qorder]
            qadr, vadr = int(model.jnt_qposadr[mapping["free"]]), int(model.jnt_dofadr[mapping["free"]])
            data.qpos[qadr:qadr + 7] = root[:7]
            mujoco.mj_forward(model, data)
            rotation = data.xmat[mapping["base"]].reshape(3, 3)
            offset = data.xipos[mapping["base"]] - data.xpos[mapping["base"]]
            data.qvel[vadr:vadr + 3] = root[7:10] - np.cross(root[10:13], offset)
            data.qvel[vadr + 3:vadr + 6] = rotation.T @ root[10:13]
            mujoco.mj_forward(model, data)
            expected = np.asarray(pose["body_poses_xyzw"])[[pose["body_names"].index(name) for name in self.body_names]]
            expected_quaternion = expected[:, [6, 3, 4, 5]]
            actual_quaternion = data.xquat[mapping["bodies"]]
            dots = np.abs(np.sum(expected_quaternion * actual_quaternion, axis=-1))
            dots /= np.linalg.norm(expected_quaternion, axis=-1) * np.linalg.norm(actual_quaternion, axis=-1)
            position_error = float(np.max(np.abs(data.xpos[mapping["bodies"]] - expected[:, :3])))
            angle_error = float(np.max(2 * np.arccos(np.clip(dots, 0., 1.))))
            np.testing.assert_allclose(data.qpos[mapping["qadr"]], np.asarray(pose["joint_positions"])[qorder], atol=1e-9, rtol=0)
            if position_error > 1e-4 or angle_error > 1e-3:
                raise ValueError(f"完整27刚体初态与来源不符：{position_error}m / {angle_error}rad")
            leg = PaceResponse(JOINTS[:4], 1, dtype=torch.float32)
            wheel = PaceResponse(JOINTS[4:], 1, dtype=torch.float32)
            actual_q = torch.tensor(data.qpos[mapping["active_qadr"]], dtype=torch.float32)[None]
            leg.prime(actual_q[:, :4])
            wheel.prime(actual_q[:, 4:])
            self.leg_pace.append(leg)
            self.wheel_pace.append(wheel)
            loops, minimum = self._geometry(env_index)
            if loops.max() > .005 or minimum < -.001:
                raise ValueError(f"完整初态物理不合格：闭链{loops.max()}m，最低点{minimum}m")
            reports.append({"pose_id": self.pose_ids[env_index], "source_env_id": source_env_id,
                            "full_body_position_max_error_m": position_error,
                            "full_body_orientation_max_error_rad": angle_error,
                            "initial_loop_errors_m": loops.tolist(), "initial_minimum_height_m": minimum,
                            "model_path": str(model_path), "model_sha256": digest(model_path)})
        self._initialized = True
        self.parameter_report = {"schema_version": "PolicySwitchMujocoParametersV1", "backend": "mujoco",
            "mujoco_version": mujoco.__version__, "source_checkpoint_sha256": CHECKPOINT_SHA256,
            "source_env_ids": list(self.source_env_ids), "pose_ids": list(self.pose_ids),
            "parameter_plan_sha256": self.parameter_plan_sha256, "physics_dt_s": .001,
            "pace_dt_s": .005, "control_dt_s": .02, "initialization": reports,
            "contact_force_measurement": {"window_s": .005, "source": "integrated_solver_contact_impulses",
                "sample_timing": "after_mj_step_before_extra_mj_forward", "initial_value": "zero_no_integrated_window"},
            "software_stiffness": self.parameters["stiffness"].tolist(),
            "software_damping": self.parameters["damping"].tolist(),
            "friction": self.parameters["friction"].tolist()}
        self.parameter_report.update(self.audit_parameters())
        write_json(self.output / "parameters.json", self.parameter_report)
        if self._viewer_requested:
            self.open_viewer()
        return self._snapshot()

    def audit_parameters(self):
        if len(self.models) != self.num_envs:
            raise RuntimeError("完整模型创建后才可审计物理参数")
        limits, caps, physical = [], [], []
        for env_index, (model, mapping) in enumerate(zip(self.models, self.maps, strict=True)):
            prohibited = (mujoco.mjtDisableBit.mjDSBL_CONSTRAINT | mujoco.mjtDisableBit.mjDSBL_EQUALITY
                | mujoco.mjtDisableBit.mjDSBL_LIMIT | mujoco.mjtDisableBit.mjDSBL_CONTACT
                | mujoco.mjtDisableBit.mjDSBL_GRAVITY | mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL
                | mujoco.mjtDisableBit.mjDSBL_ACTUATION)
            if model.opt.disableflags & prohibited:
                raise ValueError("物理约束、接触、重力、控制限幅或电机驱动被禁用")
            floor = mapping["floor"]
            if (model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE or model.geom_bodyid[floor] != 0
                    or model.neq != 8 or not np.all(model.eq_active0)
                    or not np.all(self.data[env_index].eq_active)):
                raise ValueError("外部地面或8个闭链连接不完整")
            np.testing.assert_allclose(model.geom_pos[floor, 2], 0., atol=1e-12, rtol=0)
            np.testing.assert_allclose(_matrix(model.geom_quat[floor])[:, 2], [0., 0., 1.], atol=1e-12, rtol=0)
            np.testing.assert_allclose(model.opt.gravity, [0., 0., -9.81], atol=0, rtol=0)
            if model.npair != 14:
                raise ValueError("MuJoCo 必须显式保留14个地面碰撞对")
            actual_pairs = {frozenset((int(first), int(second)))
                            for first, second in zip(model.pair_geom1, model.pair_geom2, strict=True)}
            expected_pairs = {frozenset((floor, int(geom))) for geom in mapping["colliders"]}
            if actual_pairs != expected_pairs or np.any(model.pair_dim != 3):
                raise ValueError("实际地面碰撞对与14个训练碰撞体不符")
            np.testing.assert_allclose(model.pair_friction[:, :2], self.parameters["friction"][env_index], atol=1e-7, rtol=0)
            bounds = np.full((26, 2), [-np.inf, np.inf])
            for index, joint in enumerate(mapping["joints"]):
                if model.jnt_limited[joint]:
                    bounds[index] = model.jnt_range[joint]
            check_limits(self.joint_names, bounds)
            motors = mapping["motors"]
            cap = self.parameters["effort_limits"][env_index]
            if (np.any(model.actuator_trntype[motors] != mujoco.mjtTrn.mjTRN_JOINT)
                    or np.any(model.actuator_trnid[motors, 0] != mapping["motor_joints"])
                    or not np.all(model.actuator_ctrllimited[motors])
                    or not np.all(model.actuator_forcelimited[motors])
                    or np.any(model.actuator_dyntype[motors] != mujoco.mjtDyn.mjDYN_NONE)
                    or np.any(model.actuator_gaintype[motors] != mujoco.mjtGain.mjGAIN_FIXED)
                    or np.any(model.actuator_biastype[motors] != mujoco.mjtBias.mjBIAS_NONE)):
                raise ValueError("MuJoCo 六电机必须使用直接力矩传动及启用的能力限制")
            np.testing.assert_allclose(model.actuator_gear[motors], np.tile([1., 0., 0., 0., 0., 0.], (6, 1)), atol=0, rtol=0)
            np.testing.assert_allclose(model.actuator_gainprm[motors, 0], 1., atol=0, rtol=0)
            for ranges in (model.actuator_ctrlrange[motors], model.actuator_forcerange[motors]):
                np.testing.assert_allclose(ranges, np.column_stack((-cap, cap)), atol=1e-5, rtol=0)
            for joint, maximum in zip(mapping["motor_joints"], cap, strict=True):
                if model.jnt_actfrclimited[joint]:
                    np.testing.assert_allclose(model.jnt_actfrcrange[joint], [-maximum, maximum], atol=1e-5, rtol=0)
            check_effort(model.actuator_forcerange[motors, 1], cap)
            bodies = mapping["bodies"]
            inertia = np.array([_matrix(model.body_iquat[body]) @ np.diag(model.body_inertia[body])
                                @ _matrix(model.body_iquat[body]).T for body in bodies])
            expected_inertia = self.inertial["inertias"][env_index].reshape(27, 3, 3)
            np.testing.assert_allclose(model.body_mass[bodies], self.inertial["masses"][env_index], atol=1e-9, rtol=1e-6)
            np.testing.assert_allclose(model.body_ipos[bodies], self.inertial["coms"][env_index, :, :3], atol=1e-7, rtol=0)
            np.testing.assert_allclose(inertia, expected_inertia, atol=1e-9, rtol=1e-5)
            np.testing.assert_allclose(model.dof_damping[mapping["vadr"]], 0., atol=0, rtol=0)
            armature = np.array([.05 if name in JOINTS else .005 for name in self.joint_names])
            np.testing.assert_allclose(model.dof_armature[mapping["vadr"]], armature, atol=1e-8, rtol=0)
            limits.append([[None, None] if not model.jnt_limited[joint] else model.jnt_range[joint].tolist()
                           for joint in mapping["joints"]])
            caps.append(cap.tolist())
            physical.append({"masses_kg": model.body_mass[bodies].tolist(), "local_com_position_m": model.body_ipos[bodies].tolist(),
                             "inertias_at_com_link_frame_kg_m2": inertia.tolist(), "damping": model.dof_damping[mapping["vadr"]].tolist(),
                             "armature": model.dof_armature[mapping["vadr"]].tolist(),
                             "ctrlrange_nm": model.actuator_ctrlrange[motors].tolist(),
                             "forcerange_nm": model.actuator_forcerange[motors].tolist(),
                             "effective_ground_pair_friction": model.pair_friction.tolist(),
                             "closed_chain_connections_active": self.data[env_index].eq_active.tolist()})
        return {"joint_limit_and_effort_contract": {"joint_names": list(self.joint_names), "limited_joint_names": list(KNEES),
                "hard_limits_deg": np.rad2deg(KNEE_LIMITS).tolist(), "hard_limits_rad": limits,
                "nominal_effort_limits_nm": [18., 18., 18., 18., 2.42, 2.42], "source_effort_limits_nm": caps,
                "source_checkpoint_sha256": CHECKPOINT_SHA256, "source_env_ids": list(self.source_env_ids),
                "motor_joint_names": list(self.motor_joint_names),
                "motor_gear": 1., "ctrl_and_force_limits_enabled": True}, "physical_readback": physical}

    def _connect_errors(self, env_index):
        model, data = self.models[env_index], self.data[env_index]
        errors = []
        for connection in self.manifests[env_index]["connects"]:
            sites = [_named(model, mujoco.mjtObj.mjOBJ_SITE, side["site_name"]) for side in connection["sides"]]
            errors.append(float(np.linalg.norm(data.site_xpos[sites[0]] - data.site_xpos[sites[1]])))
        return errors

    def _geometry(self, env_index):
        model, data, mapping = self.models[env_index], self.data[env_index], self.maps[env_index]
        loop_errors = []
        for loop in self.geometry["loops"]:
            anchors = []
            for side in loop["sides"]:
                body = _named(model, mujoco.mjtObj.mjOBJ_BODY, side["body_name"])
                anchors.append(data.xpos[body] + data.xmat[body].reshape(3, 3) @ np.asarray(side["local_position_m"]))
            loop_errors.append(np.linalg.norm(anchors[0] - anchors[1]))
        minimum = np.inf
        for geom in mapping["colliders"]:
            mesh = int(model.geom_dataid[geom])
            address, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            vertices = model.mesh_vert[address:address + count]
            height = vertices @ data.geom_xmat[geom].reshape(3, 3)[2] + data.geom_xpos[geom, 2]
            minimum = min(minimum, float(height.min()))
        return np.asarray(loop_errors), minimum

    def _body_velocities(self, env_index):
        model, data, mapping = self.models[env_index], self.data[env_index], self.maps[env_index]
        velocities = np.zeros((27, 6))
        jacobian_position, jacobian_rotation = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        object_velocity = np.zeros(6)
        for index, body in enumerate(mapping["bodies"]):
            mujoco.mj_jacBodyCom(model, data, jacobian_position, jacobian_rotation, int(body))
            velocities[index, :3] = jacobian_position @ data.qvel
            velocities[index, 3:] = jacobian_rotation @ data.qvel
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, int(body), object_velocity, 0)
            np.testing.assert_allclose(velocities[index], object_velocity[[3, 4, 5, 0, 1, 2]], atol=1e-7, rtol=1e-7)
        return velocities

    def _contacts(self, env_index):
        model, data, mapping = self.models[env_index], self.data[env_index], self.maps[env_index]
        forces = np.zeros((27, 3))
        body_index = {int(body): index for index, body in enumerate(mapping["bodies"])}
        force = np.zeros(6)
        contacts = []
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            if mapping["floor"] not in (contact.geom1, contact.geom2):
                raise ValueError("关闭自碰撞的场景出现额外机器人碰撞对")
            geom = int(contact.geom2 if contact.geom1 == mapping["floor"] else contact.geom1)
            body = int(model.geom_bodyid[geom])
            mujoco.mj_contactForce(model, data, contact_index, force)
            world = contact.frame.reshape(3, 3).T @ force[:3]
            if contact.geom2 == mapping["floor"]:
                world = -world
            forces[body_index[body]] += world
            expected_friction = self.parameters["friction"][env_index]
            np.testing.assert_allclose(contact.friction[:2], expected_friction, atol=1e-7, rtol=0)
            contacts.append({"body": self.body_names[body_index[body]], "force_world_n": world.tolist(),
                             "distance_m": float(contact.dist), "sliding_friction": contact.friction[:2].tolist()})
        return forces, contacts

    def _snapshot(self):
        fields = {name: [] for name in ("root_link_pose_w", "root_com_position_w", "root_com_velocity_w",
            "root_angular_velocity_w", "joint_position", "joint_velocity", "body_link_pose_w", "body_com_velocity_w",
            "contact_force_w", "loop_error_m", "minimum_collision_height_m", "total_mass_kg")}
        for env_index, (model, data, mapping) in enumerate(zip(self.models, self.data, self.maps, strict=True)):
            velocities = self._body_velocities(env_index)
            base = mapping["base"]
            base_index = self.body_names.index("base_link")
            loop_errors, minimum = self._geometry(env_index)
            values = {"root_link_pose_w": np.r_[data.xpos[base], data.xquat[base]], "root_com_position_w": data.xipos[base],
                "root_com_velocity_w": velocities[base_index, :3], "root_angular_velocity_w": velocities[base_index, 3:],
                "joint_position": data.qpos[mapping["qadr"]], "joint_velocity": data.qvel[mapping["vadr"]],
                "body_link_pose_w": np.c_[data.xpos[mapping["bodies"]], data.xquat[mapping["bodies"]]],
                "body_com_velocity_w": velocities, "contact_force_w": self.contact_force_w[env_index], "loop_error_m": loop_errors,
                "minimum_collision_height_m": minimum, "total_mass_kg": model.body_mass[mapping["bodies"]].sum()}
            for name, value in values.items():
                fields[name].append(np.asarray(value).copy())
        return PhysicalSnapshot(frame_id=self.frame_id, physics_step=self.physics_steps.copy(),
            time_s=np.array([data.time for data in self.data]), joint_names=self.joint_names, body_names=self.body_names,
            origin_w=np.zeros((self.num_envs, 3)), previous_action=self.previous_action.copy(),
            **{name: np.stack(value) for name, value in fields.items()})

    def _failure(self, env_index):
        model, data, mapping = self.models[env_index], self.data[env_index], self.maps[env_index]
        if not all(np.isfinite(value).all() for value in (data.qpos, data.qvel, data.xpos, data.xquat, data.qfrc_actuator)):
            np.savez(self.output / f"nonfinite_environment_{env_index}.npz", qpos=data.qpos.copy(), qvel=data.qvel.copy(),
                     qfrc_actuator=data.qfrc_actuator.copy(), time_s=data.time)
            raise FloatingPointError("MuJoCo 真实子步包含非有限值，现场已保存")
        loops, minimum = self._geometry(env_index)
        reasons = []
        for warning in mujoco.mjtWarning.__members__.values():
            if warning != mujoco.mjtWarning.mjNWARNING and data.warning[int(warning)].number:
                reasons.append("mujoco_" + warning.name.lower())
        if loops.max() > .005:
            reasons.append("loop_closure")
        if minimum < -.01:
            reasons.append("ground_penetration")
        for name, bounds in zip(KNEES, KNEE_LIMITS, strict=True):
            value = data.qpos[model.jnt_qposadr[_named(model, mujoco.mjtObj.mjOBJ_JOINT, name)]]
            if value < bounds[0] - .005 or value > bounds[1] + .005:
                reasons.append("joint_limit")
                break
        velocities = self._body_velocities(env_index)
        self.speed_peaks[env_index] = [np.linalg.norm(velocities[:, :3], axis=-1).max(),
            np.linalg.norm(velocities[:, 3:], axis=-1).max(), np.abs(data.qvel[mapping["vadr"]]).max()]
        if np.any(self.speed_peaks[env_index] > [50., 200., 1000.]):
            reasons.append("excess_velocity")
        torque = data.qfrc_actuator[mapping["motor_vadr"]]
        if np.any(np.abs(torque) > self.parameters["effort_limits"][env_index] + 1e-5):
            reasons.append("motor_effort_limit")
        return "|".join(reasons)

    def _compute_effort(self, env_index, targets):
        data, mapping = self.data[env_index], self.maps[env_index]
        position = torch.tensor(data.qpos[mapping["active_qadr"]], dtype=torch.float32)[None]
        velocity = torch.tensor(data.qvel[mapping["active_vadr"]], dtype=torch.float32)[None]
        effort = np.zeros(6)
        sample = {"targets": targets.tolist(), "joint_position_native": position[0].numpy().tolist(),
                  "joint_velocity_native": velocity[0].numpy().tolist(), "groups": {}}
        for name, columns, response in (("legs", slice(0, 4), self.leg_pace[env_index]),
                                        ("wheels", slice(4, 6), self.wheel_pace[env_index])):
            applied = response.compute(torch.tensor(targets[columns])[None], position[:, columns], velocity[:, columns],
                torch.tensor(self.parameters["stiffness"][env_index, columns], dtype=torch.float32)[None],
                torch.tensor(self.parameters["damping"][env_index, columns], dtype=torch.float32)[None],
                torch.tensor(self.parameters["effort_limits"][env_index, columns], dtype=torch.float32)[None])
            effort[columns] = applied.numpy()[0]
            sample["groups"][name] = {"history_pointer": response.pointer, "steps": int(response.steps[0]),
                "target_history": response.history[:, 0].numpy().tolist(),
                "delayed_targets": response.last_delayed_targets[0].numpy().tolist(),
                "computed_effort_nm": response.computed_effort[0].numpy().tolist(),
                "applied_effort_nm": response.applied_effort[0].numpy().tolist()}
        return effort, sample

    def step(self, action):
        if not self._initialized or self._closed:
            raise RuntimeError("必须先初始化完整真实姿态")
        action = np.asarray(action, dtype=float)
        if action.shape != (self.num_envs, 6) or not np.isfinite(action).all():
            raise ValueError("实际控制动作必须为[N,6]有限原始数值")
        traces, pace_traces, contact_windows = [], [], []
        for env_index, (model, data, mapping) in enumerate(zip(self.models, self.data, self.maps, strict=True)):
            substeps, pace_samples, windows = [], [], []
            if self.failure_reasons[env_index]:
                traces.append(substeps)
                pace_traces.append(pace_samples)
                contact_windows.append(windows)
                continue
            targets = np.zeros((6, 3), dtype=np.float32)
            targets[:4, 0] = REFERENCE + .35 * action[env_index, :4]
            targets[4:, 1] = 25. * action[env_index, 4:] * [1., -1.]
            window_impulse = np.zeros((27, 3))
            window_samples = 0
            window_start = float(data.time)
            for substep in range(20):
                if substep % 5 == 0:
                    effort, sample = self._compute_effort(env_index, targets)
                    sample.update({"time_s": float(data.time), "substep": substep})
                    if np.any(np.abs(effort) > self.parameters["effort_limits"][env_index] + 1e-5):
                        raise ValueError("PACE 实际力矩超出来源能力")
                    data.ctrl[mapping["motors"]] = effort
                    pace_samples.append(sample)
                prior_time = float(data.time)
                mujoco.mj_step(model, data)
                integrated_force, contacts = self._contacts(env_index)
                if not np.isfinite(integrated_force).all():
                    raise FloatingPointError("MuJoCo 实际积分接触力包含非有限值")
                window_impulse += integrated_force * .001
                window_samples += 1
                mujoco.mj_forward(model, data)
                self.physics_steps[env_index] += 1
                failure = self._failure(env_index)
                if not np.isclose(data.time - prior_time, .001, atol=1e-12, rtol=0):
                    failure = "|".join(filter(None, (failure, "unexpected_physics_time_change")))
                loops, minimum = self._geometry(env_index)
                native_torque = data.qfrc_actuator[mapping["motor_vadr"]].copy()
                substeps.append({"time_s": float(data.time), "motor_torque_nm": native_torque.tolist(),
                    "maximum_body_com_speed_m_s": float(self.speed_peaks[env_index, 0]),
                    "maximum_body_angular_speed_rad_s": float(self.speed_peaks[env_index, 1]),
                    "maximum_joint_speed_rad_s": float(self.speed_peaks[env_index, 2]),
                    "joint_position_native": data.qpos[mapping["qadr"]].copy().tolist(),
                    "joint_velocity_native": data.qvel[mapping["vadr"]].copy().tolist(),
                    "root_com_position_w": data.xipos[mapping["base"]].copy().tolist(),
                    "connect_site_errors_m": self._connect_errors(env_index),
                    "effort_max_excess_nm": float(np.maximum(np.abs(native_torque) - self.parameters["effort_limits"][env_index], 0.).max()),
                    "effort_saturated": (np.abs(native_torque) >= self.parameters["effort_limits"][env_index] - 1e-5).tolist(),
                    "loop_error_m": loops.tolist(), "minimum_collision_height_m": minimum,
                    "contacts": contacts, "contact_force_sample_start_s": prior_time,
                    "contact_force_sample_dt_s": .001, "failure_reason": failure})
                if window_samples == 5 or failure:
                    duration = window_samples * .001
                    self.contact_force_w[env_index] = window_impulse / duration
                    self.contact_window_duration_s[env_index] = duration
                    windows.append({"start_s": window_start, "end_s": float(data.time), "duration_s": duration,
                        "complete": window_samples == 5, "sample_count": window_samples,
                        "impulse_world_ns": window_impulse.tolist(),
                        "force_world_n": self.contact_force_w[env_index].tolist()})
                    window_impulse.fill(0.)
                    window_samples = 0
                    window_start = float(data.time)
                if failure:
                    self.failure_reasons[env_index] = failure
                    break
            self.previous_action[env_index] = action[env_index]
            traces.append(substeps)
            pace_traces.append(pace_samples)
            contact_windows.append(windows)
        self.frame_id += 1
        return self._snapshot(), {"failure_reasons": self.failure_reasons.copy(), "substeps": traces, "pace": pace_traces,
            "contact_windows": contact_windows, "contact_force_window_duration_s": self.contact_window_duration_s.tolist()}

    def render(self, selected=0):
        if not self._initialized or self._closed or not self._render_enabled:
            raise RuntimeError("必须使用render=True初始化后才可渲染")
        if type(selected) is not int or not 0 <= selected < self.num_envs:
            raise ValueError("渲染环境编号无效")
        if selected not in self._renderers:
            self._renderers[selected] = mujoco.Renderer(self.models[selected], height=360, width=640)
        renderer = self._renderers[selected]
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = self.data[selected].xipos[self.maps[selected]["base"]] + [0., 0., .05]
        camera.distance, camera.azimuth, camera.elevation = 1.3, 135., -20.
        renderer.update_scene(self.data[selected], camera=camera)
        return renderer.render().copy()

    def open_viewer(self, selected=0):
        if not self._initialized or self._closed or self._viewer is not None:
            raise RuntimeError("实时查看需要已初始化且没有其他查看窗口的后端")
        if type(selected) is not int or not 0 <= selected < self.num_envs:
            raise ValueError("实时查看环境编号无效")
        import mujoco.viewer

        self._viewer_selected = selected
        self._viewer = mujoco.viewer.launch_passive(self.models[selected], self.data[selected],
            show_left_ui=False, show_right_ui=False)
        with self._viewer.lock():
            self._viewer.cam.lookat[:] = self.data[selected].xipos[self.maps[selected]["base"]] + [0., 0., .05]
            self._viewer.cam.distance, self._viewer.cam.azimuth, self._viewer.cam.elevation = 1.3, 135., -20.
        self.sync_viewer()

    def sync_viewer(self):
        if self._viewer is None:
            return True
        if self._closed or not self._viewer.is_running():
            return False
        data = self.data[self._viewer_selected]
        fields = ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied")
        before = {name: getattr(data, name).copy() for name in fields}
        before_time = float(data.time)
        self._viewer.sync()
        if data.time != before_time or any(not np.array_equal(before[name], getattr(data, name)) for name in fields):
            raise RuntimeError("实时查看修改了连续物理状态、控制或外力；本窗口仅用于观察")
        return True

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
        self._closed = True
