from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from policy_switching.contracts import ROOT, JOINTS, KNEE_LIMITS, digest, write_json
from policy_switching.motor_transmission.control import MOTOR_JOINTS
from .control import IdealComparisonControl, LIMITS


ACCEPTED = ROOT / "policy_switching/artifacts/mit_velocity_adaptation_20261124_accepted"
CONDITIONS = ("A_revolute", "A_spherical", "B_revolute", "B_spherical")


def load_physics():
    inputs = {
        "config": ACCEPTED / "recovery_config.json",
        "parameters": ACCEPTED / "walking_physics/physical_readback_00000000.json",
        "initial_parameters": ACCEPTED / "walking_physics/physics_runtime/initial_parameters.json",
        "inertial": ACCEPTED / "walking_physics/physics_runtime/inertial_readback.json",
    }
    loaded = {key: json.loads(path.read_text(encoding="utf-8")) for key, path in inputs.items()}
    loaded["parameters"] = loaded["parameters"]["parameters"]
    loaded["identity"] = {key: {"path": str(path), "sha256": digest(path)} for key, path in inputs.items()}
    return loaded


class ComparisonEnvironment:
    def __init__(self, assets, output, device):
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation
        from pxr import UsdGeom
        from recovery.randomized_multi_pose_env import build_randomized_multi_pose_cfg
        from .geometry import SinglePoseGeometry
        from policy_switching.training.mapped_control import TorchTransmissionGeometry
        from isaaclab.sensors import ContactSensor, ContactSensorCfg

        self.output, self.device, self.count = Path(output), device, 8
        self.source = load_physics()
        config = deepcopy(self.source["config"])
        config.update(num_envs=8, device=device, motor_transmission="none", run_dir=str(self.output / "runtime"))
        config["environment"].update(device=device, run_dir=config["run_dir"])
        cfg = build_randomized_multi_pose_cfg(config)
        self.sim = sim_utils.SimulationContext(cfg.sim)
        self.stage = self.sim.stage
        cfg.ground.spawn.func(cfg.ground.prim_path, cfg.ground.spawn, translation=cfg.ground.translation)
        self.robots, self.origins, self.contacts = {}, {}, {}
        for group, label in enumerate(CONDITIONS):
            for index in range(8):
                prim = UsdGeom.Xform.Define(self.stage, f"/World/{label}/env_{index}")
                prim.AddTranslateOp().Set((10. * group, 3. * index, 0.))
            robot_cfg = cfg.robot_cfg.copy()
            robot_cfg.prim_path = f"/World/{label}/env_.*/Robot"
            robot_cfg.spawn.usd_path = assets["variants"][label.split("_")[1]]["asset_path"]
            robot_cfg.actuators = {"zero": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0., damping=0.,
                effort_limit_sim=18., velocity_limit_sim=1e6, armature=0., friction=0.)}
            self.robots[label] = Articulation(robot_cfg)
            self.origins[label] = torch.tensor([[10. * group, 3. * i, 0.] for i in range(8)], device=device)
            self.contacts[label] = ContactSensor(ContactSensorCfg(
                prim_path=f"/World/{label}/env_.*/Robot/.*", update_period=.005, history_length=1))
        self.sim.reset()
        self.geometries, self.controllers, self.reference_axes = {}, {}, {}
        for label, robot in self.robots.items():
            robot.update(.005)
            self.contacts[label].update(.005)
            geometry = SinglePoseGeometry(self.stage, f"/World/{label}/env_0/Robot", robot.body_names, device,
                loop_joint_type="PhysicsSphericalJoint" if label.endswith("spherical") else "PhysicsRevoluteJoint")
            self.geometries[label] = geometry
            from pxr import Gf, UsdPhysics

            rotations = []
            for row in geometry.identity["loops"]:
                joint = UsdPhysics.Joint(self.stage.GetPrimAtPath(row["path"]))
                rotations.append([list(Gf.Rotation(attr.Get()).TransformDir(Gf.Vec3d(0., 1., 0.)))
                    for attr in (joint.GetLocalRot0Attr(), joint.GetLocalRot1Attr())])
            self.reference_axes[label] = torch.tensor(rotations, device=device)[None].expand(8, -1, -1, -1)
        self.joint_names = tuple(self.robots[CONDITIONS[0]].joint_names)
        self.body_names = tuple(self.robots[CONDITIONS[0]].body_names)
        self.actual_ids = [self.joint_names.index(name) for name in MOTOR_JOINTS]
        self.virtual_ids = [self.joint_names.index(name) for name in JOINTS[:4]]
        self.knee_ids = [self.joint_names.index(name) for name in ("jOP", "jGH")]
        self.transmission = TorchTransmissionGeometry(device=device)
        if self.transmission.identity["model_sha256"] != config["mapped_geometry_sha256"]:
            raise ValueError("实际传动几何与accepted合同摘要不同")
        self._install_parameters()
        motor = self.source["parameters"]["motor_parameters"]
        dry = torch.tensor(motor["dry_friction_nm"][0], device=device).expand(8, -1).clone()
        viscous = torch.tensor(motor["viscous_friction_nm_s_per_rad"][0], device=device).expand(8, -1).clone()
        for label in CONDITIONS:
            self.controllers[label] = IdealComparisonControl(self.transmission, label[0], self.joint_names,
                                                            8, dry, viscous)
        self.initials, self.initial_identity = self._initial_states(config)
        torch.save(self.initials, self.output / "initial_states.pt")
        write_json(self.output / "initial_sources.json", self.initial_identity)
        self.reset("standing")

    def _install_parameters(self):
        source = self.source["inertial"]
        order = [source["body_names"].index(name) for name in self.body_names]
        expected = {}
        for key, method in (("actual_masses_kg", "get_masses"),
                            ("actual_inertias_kg_m2_column_major", "get_inertias"),
                            ("actual_local_com_pose_xyzw", "get_coms")):
            value = torch.tensor(source[key][0], dtype=torch.float32)[order]
            expected[method] = value.unsqueeze(0).expand(8, *value.shape).clone()
        motor = self.source["parameters"]["motor_parameters"]
        armature = torch.zeros((8, 26), device=self.device)
        motor_order = [motor["actual_joint_names"].index(name) for name in MOTOR_JOINTS]
        armature[:, self.actual_ids] = torch.tensor(motor["armature_kg_m2"][0], device=self.device)[motor_order]
        friction = float(self.source["initial_parameters"]["friction"][0])
        self.mass = expected["get_masses"].to(self.device)
        self.inertia = expected["get_inertias"].to(self.device).reshape(8, 27, 3, 3)
        self.armature = armature
        reports = {}
        for label, robot in self.robots.items():
            if tuple(robot.joint_names) != self.joint_names or tuple(robot.body_names) != self.body_names:
                raise ValueError("四条件刚体或关节顺序不同")
            view, ids = robot.root_physx_view, torch.arange(8, dtype=torch.int32)
            view.set_masses(expected["get_masses"], ids)
            view.set_coms(expected["get_coms"], ids)
            view.set_inertias(expected["get_inertias"], ids)
            robot.write_joint_armature_to_sim(armature)
            zeros = torch.zeros_like(armature)
            robot.write_joint_friction_coefficient_to_sim(zeros, zeros, zeros)
            bounds = zeros.clone()
            bounds[:, self.actual_ids] = bounds.new_tensor(LIMITS)
            robot.write_joint_effort_limit_to_sim(bounds)
            torch.testing.assert_close(view.get_dof_max_forces().to(self.device), bounds, atol=1e-5, rtol=0.)
            materials = view.get_material_properties().clone()
            materials[..., :2] = friction
            materials[..., 2] = 0.
            view.set_material_properties(materials, ids)
            torch.testing.assert_close(view.get_material_properties(), materials, atol=1e-7, rtol=0.)
            for method, value in expected.items():
                torch.testing.assert_close(getattr(view, method)().cpu(), value, atol=1e-7, rtol=1e-5)
            torch.testing.assert_close(view.get_dof_armatures().to(self.device), armature, atol=1e-8, rtol=0.)
            if (view.get_dof_stiffnesses() != 0).any() or (view.get_dof_dampings() != 0).any():
                raise ValueError("四条件原生PD必须全部为零")
            if not torch.equal(view.get_dof_friction_properties(), torch.zeros_like(view.get_dof_friction_properties())):
                raise ValueError("附加摩擦只能在软件计算一次")
            reports[label] = {"armature_kg_m2": armature.cpu().tolist(), "friction": friction,
                "native_effort_limits_nm": view.get_dof_max_forces().tolist(),
                "geometry": self.geometries[label].identity}
        write_json(self.output / "parameters.json", {"sources": self.source["identity"], "conditions": reports,
            "fixed_source_environment": 0, "body_names": self.body_names, "joint_names": self.joint_names,
            "transmission_geometry": self.transmission.identity,
            **{key: value.tolist() for key, value in expected.items()}})

    def _initial_states(self, config):
        from policy_switching.standalone_state import _source_state

        standing, identity = _source_state(tuple(range(8)), self.joint_names, self.body_names)
        root = standing["root_link_pose_w"].copy()
        root[:, :3] -= standing["origin_w"]
        offset = standing["root_com_position_w"] - standing["root_link_pose_w"][:, :3]
        link_velocity = standing["root_com_velocity_w"] - np.cross(standing["root_angular_velocity_w"], offset)
        initial = {"standing": {"root": np.c_[root, link_velocity, standing["root_angular_velocity_w"]],
            "q": standing["joint_position"], "dq": standing["joint_velocity"],
            "bodies": standing["body_link_pose_w"].copy()}}
        initial["standing"]["bodies"][..., :3] -= standing["origin_w"][:, None]
        bank_path = Path(config["multi_pose"]["bank_path"])
        bank = json.loads(bank_path.read_text(encoding="utf-8"))
        fallen, records = [], []
        for record in bank["records"]:
            path = bank_path.parent / record["path"]
            if digest(path) != record["sha256"]:
                raise ValueError("倒地姿态来源SHA不符")
            pose = json.loads(path.read_text(encoding="utf-8"))
            qo = [pose["joint_names"].index(name) for name in self.joint_names]
            bo = [pose["body_names"].index(name) for name in self.body_names]
            bodies = np.array(pose["body_poses_xyzw"], dtype=float)[bo]
            bodies[:, 3:] = bodies[:, [6, 3, 4, 5]]
            fallen.append({"root": pose["root_state_wxyz"], "q": np.array(pose["joint_positions"])[qo],
                "dq": np.array(pose["joint_velocities"])[qo], "bodies": bodies})
            records.append({"path": str(path), "sha256": digest(path)})
        if len(fallen) != 8:
            raise ValueError("倒地来源必须恰有8个初态")
        initial["fallen"] = {key: np.stack([row[key] for row in fallen]) for key in fallen[0]}
        return initial, {"standing": identity, "fallen": records}

    def reset(self, family):
        saved = self.initials[family]
        q = torch.tensor(saved["q"], device=self.device, dtype=torch.float32)
        dq = torch.tensor(saved["dq"], device=self.device, dtype=torch.float32)
        root = torch.tensor(saved["root"], device=self.device, dtype=torch.float32)
        self.transmission.assert_assembly(q[:, self.actual_ids[:4]])
        self.initial_virtual, _ = self.transmission.forward(q[:, self.actual_ids[:4]])
        checks = {}
        for label, robot in self.robots.items():
            robot.reset()
            pose = root[:, :7].clone()
            pose[:, :3] += self.origins[label]
            robot.write_root_pose_to_sim(pose)
            robot.write_root_link_velocity_to_sim(root[:, 7:])
            robot.write_joint_state_to_sim(q, dq)
            robot.set_joint_effort_target(torch.zeros_like(q))
            robot.write_data_to_sim()
            robot.root_physx_view.set_dof_actuation_forces(torch.zeros_like(q), robot._ALL_INDICES)
            self._invalidate(robot)
            actual_p = robot.data.body_link_pos_w - self.origins[label][:, None]
            expected = torch.tensor(saved["bodies"], device=self.device, dtype=torch.float32)
            position = float((actual_p - expected[..., :3]).abs().amax())
            cosine = (robot.data.body_link_quat_w.double() * expected[..., 3:].double()).sum(-1).abs()
            cosine /= robot.data.body_link_quat_w.double().norm(dim=-1) * expected[..., 3:].double().norm(dim=-1)
            angle = float(2. * torch.acos(cosine.clamp(0., 1.)).amax())
            torch.testing.assert_close(robot.data.joint_pos, q, atol=1e-4, rtol=0.)
            torch.testing.assert_close(robot.data.joint_vel, dq, atol=1e-4, rtol=0.)
            torch.testing.assert_close(robot.data.root_link_state_w[:, 7:], root[:, 7:], atol=1e-4, rtol=0.)
            if position > 1e-4 or angle > 1e-3:
                raise ValueError(f"{label}/{family}完整初态回读偏离来源：{position}m/{angle}rad")
            checks[label] = {"body_position_error_m": position, "body_angle_error_rad": angle}
            self.contacts[label].reset()
        return checks

    @staticmethod
    def _invalidate(robot):
        for name, value in vars(robot.data).items():
            if hasattr(value, "timestamp"):
                value.timestamp = -1.

    def state(self, label):
        robot, geometry = self.robots[label], self.geometries[label]
        data = robot.data
        p, q = data.body_link_pos_w, data.body_link_quat_w
        loop = geometry.loop_errors(p, q)
        minimum = geometry.minimum_height(p, q, self.origins[label])
        from isaaclab.utils.math import quat_apply, matrix_from_quat

        selected_q = q[:, geometry.loop_indices]
        local = geometry.loop_local[None].to(q.dtype).expand(8, -1, -1, -1)
        anchors = p[:, geometry.loop_indices] + quat_apply(selected_q.reshape(-1, 4), local.reshape(-1, 3)).reshape(8, 4, 2, 3)
        axes = self.reference_axes[label]
        world_axes = quat_apply(selected_q.reshape(-1, 4), axes.reshape(-1, 3)).reshape(8, 4, 2, 3)
        cosine = (world_axes[:, :, 0] * world_axes[:, :, 1]).sum(-1).clamp(-1., 1.)
        angle = torch.acos(cosine)
        # 正负轴描述同一铰链方向。
        angle = torch.minimum(angle, torch.pi - angle)
        com_p, com_v = data.body_com_pos_w, data.body_com_vel_w
        mass, inertia = self.mass, self.inertia
        rotation = matrix_from_quat(q)
        omega_local = torch.matmul(rotation.transpose(-1, -2), com_v[..., 3:, None]).squeeze(-1)
        kinetic = .5 * (mass * com_v[..., :3].square().sum(-1)).sum(-1)
        kinetic += .5 * torch.einsum("nbi,nbij,nbj->n", omega_local, inertia, omega_local)
        kinetic += .5 * (self.armature * data.joint_vel.square()).sum(-1)
        potential = (mass * 9.81 * com_p[..., 2]).sum(-1)
        knee = data.joint_pos[:, self.knee_ids]
        bounds = knee.new_tensor(KNEE_LIMITS)
        flags = {"loop_closure": loop.amax(-1) > .005, "penetration": minimum < -.01,
            "joint_limit": ((knee < bounds[:, 0] - .005) | (knee > bounds[:, 1] + .005)).any(-1),
            "excess_velocity": (com_v[..., :3].norm(dim=-1).amax(-1) > 50.)
                | (com_v[..., 3:].norm(dim=-1).amax(-1) > 200.) | (data.joint_vel.abs().amax(-1) > 1000.)}
        contact_order = [self.contacts[label].body_names.index(name) for name in self.body_names]
        contact = self.contacts[label].data.net_forces_w[:, contact_order]
        nonwheel = [i for i, name in enumerate(self.body_names) if name not in MOTOR_JOINTS[4:]]
        base_quat = q[:, self.body_names.index("base_link")]
        plane_normal = quat_apply(base_quat, q.new_tensor([0., 1., 0.]).expand(8, -1))
        lateral = ((anchors[:, :, 0] - anchors[:, :, 1]) * plane_normal[:, None]).sum(-1)
        result = {"q": data.joint_pos, "dq": data.joint_vel, "body_link_position_w": p,
            "body_link_quaternion_wxyz": q, "body_com_velocity_w": com_v,
            "root_link_state_w": data.root_link_state_w, "loop_error_m": loop,
            "minimum_collision_height_m": minimum, "world_anchors": anchors,
            "anchor_lateral_difference_m": lateral,
            "world_reference_axes": world_axes, "axis_angle_rad": angle,
            "kinetic_energy_j": kinetic, "potential_energy_j": potential, "contact_force_w": contact,
            "nonwheel_support_n": contact[:, nonwheel, 2].clamp_min(0.).sum(-1),
            **{f"failure_{key}": value for key, value in flags.items()}}
        if not all(torch.isfinite(value).all() for value in result.values()):
            raise FloatingPointError("物理读回包含非有限状态")
        return result

    def step(self, requests, wheel_targets):
        inputs = {}
        for label, robot in self.robots.items():
            applied, audit = self.controllers[label].compute(robot.data.joint_pos, robot.data.joint_vel,
                                                             requests, wheel_targets)
            robot.set_joint_effort_target(torch.zeros_like(robot.data.joint_pos))
            robot.write_data_to_sim()
            full = torch.zeros_like(robot.data.joint_pos)
            full[:, self.actual_ids] = applied
            robot.root_physx_view.set_dof_actuation_forces(full, robot._ALL_INDICES)
            readback = robot.root_physx_view.get_dof_actuation_forces()
            torch.testing.assert_close(readback, full, atol=1e-5, rtol=0.)
            audit.update(full_submitted_effort_nm=full, full_readback_effort_nm=readback,
                         force_readback_error_nm=(readback - full).abs().amax(-1))
            inputs[label] = {key: value.detach().cpu().clone() for key, value in audit.items()}
        self.sim.step(render=False)
        results = {}
        for label, robot in self.robots.items():
            robot.update(.005)
            self.contacts[label].update(.005)
            results[label] = {key: value.detach().cpu().clone() for key, value in self.state(label).items()}
        return inputs, results

    def close(self):
        self.contacts.clear()
        self.robots.clear()
        self.sim.clear_all_callbacks()
        self.sim.clear_instance()
