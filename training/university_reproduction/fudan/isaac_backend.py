from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from .contract import BODY_NAMES, JOINT_NAMES


class IsaacSerialBackend:
    physics_dt = .005
    is_physical_backend = True

    def __init__(self, asset, hardware, num_envs, device="cuda:0"):
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.utils import configclass
        from pxr import UsdPhysics

        hardware.validate()
        asset = Path(asset).resolve()
        if hashlib.sha256(asset.read_bytes()).hexdigest() != hardware.serial_asset_sha256:
            raise ValueError("串联USD与硬件合同摘要不同")
        if num_envs < 1:
            raise ValueError("环境数量必须为正")
        self.num_envs, self.device, self.hardware = num_envs, torch.device(device), hardware
        self.joint_names, self.body_names = JOINT_NAMES, BODY_NAMES
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=.005, device=str(device), render_interval=2,
            physx=sim_utils.PhysxCfg(solver_type=1, bounce_threshold_velocity=.5)))
        effort = dict(zip(JOINT_NAMES, hardware.effort_limit_nm))
        robot_cfg = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(asset), activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False, linear_damping=0., angular_damping=0.,
                    max_linear_velocity=1000., max_angular_velocity=1000.,
                    max_depenetration_velocity=1.),
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.01, rest_offset=0.),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False, solver_position_iteration_count=4,
                    solver_velocity_iteration_count=0)),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=hardware.initial_root_position_m, rot=hardware.initial_root_quaternion_wxyz,
                joint_pos=dict(zip(JOINT_NAMES, hardware.default_q_rad)), joint_vel={".*": 0.}),
            actuators={"software": ImplicitActuatorCfg(
                joint_names_expr=list(JOINT_NAMES), stiffness=0., damping=0., armature=0., friction=0.,
                effort_limit_sim=effort, velocity_limit_sim=1000.)})

        @configclass
        class SerialSceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg(
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=.5, dynamic_friction=.5, restitution=.5,
                    friction_combine_mode="average", restitution_combine_mode="average")))
            robot = robot_cfg
            contacts = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", update_period=.005,
                                        history_length=1)

        self.scene = InteractiveScene(SerialSceneCfg(num_envs=num_envs, env_spacing=3., replicate_physics=True))
        self.robot, self.contact = self.scene["robot"], self.scene["contacts"]
        self.origins = self.scene.env_origins
        self.sim.reset()
        self.scene.update(.005)
        if set(self.robot.joint_names) != set(JOINT_NAMES) or set(self.robot.body_names) != set(BODY_NAMES):
            raise ValueError("串联资产必须恰有六关节七刚体")
        self._jids = [self.robot.joint_names.index(name) for name in JOINT_NAMES]
        self._bids = [self.robot.body_names.index(name) for name in BODY_NAMES]
        self._cids = [self.contact.body_names.index(name) for name in BODY_NAMES]
        self._base = self.robot.body_names.index("base_link")
        self._wheel = [self.robot.body_names.index(name) for name in ("jwheel_left", "jwheel_right")]
        hips = []
        for name in ("jIO", "jAG"):
            joint = UsdPhysics.Joint(self.sim.stage.GetPrimAtPath(f"/World/envs/env_0/Robot/joints/{name}"))
            if not joint or str(joint.GetBody0Rel().GetTargets()[0]).split("/")[-1] != "base_link":
                raise ValueError("髋锚点必须连接base_link")
            hips.append(list(joint.GetLocalPos0Attr().Get()))
        self._hips_b = torch.tensor(hips, device=self.device, dtype=torch.float32)
        view = self.robot.root_physx_view
        if bool((view.get_dof_stiffnesses() != 0).any() or (view.get_dof_dampings() != 0).any()):
            raise ValueError("软件PD后端原生PD必须为零")
        self._nominal_mass = view.get_masses().clone()
        self._nominal_com = view.get_coms().clone()
        self._nominal_inertia = view.get_inertias().clone()
        self._nominal_material = view.get_material_properties().clone()
        self.base_mass = self._nominal_mass[:, self._base].to(self.device)
        self.base_com = self._nominal_com[:, self._base, :3].to(self.device)
        self._effort = torch.tensor(hardware.effort_limit_nm, device=self.device)
        actual_effort = view.get_dof_max_forces().to(self.device)[:, self._jids]
        torch.testing.assert_close(actual_effort, self._effort.expand(num_envs, -1), atol=1e-5, rtol=0.)
        self.friction = torch.ones(num_envs, device=self.device)
        self.restitution = torch.zeros(num_envs, device=self.device)
        self.randomization_applied = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self.last_force_readback_error_nm = 0.
        self.contact_feedback_fresh = False
        self.refresh()

    def _invalidate(self):
        # PhysX写入不推进时钟，显式失效姿态和COM派生缓存。
        for value in vars(self.robot.data).values():
            if hasattr(value, "timestamp"):
                value.timestamp = -1.

    def refresh(self):
        from isaaclab.utils.math import quat_apply

        state = self.robot.data.root_link_state_w
        self.q = self.robot.data.joint_pos[:, self._jids]
        self.dq = self.robot.data.joint_vel[:, self._jids]
        self.root_pos_w, self.root_quat_wxyz = state[:, :3], state[:, 3:7]
        self.root_lin_vel_w, self.root_ang_vel_w = state[:, 7:10], state[:, 10:13]
        self.wheel_pos_w = self.robot.data.body_link_pos_w[:, self._wheel]
        hip_q = self.root_quat_wxyz[:, None].expand(-1, 2, -1)
        self.hip_pos_w = self.root_pos_w[:, None] + quat_apply(hip_q, self._hips_b.expand(self.num_envs, -1, -1))
        self.contact_forces_w = self.contact.data.net_forces_w[:, self._cids]
        for value in (self.q, self.dq, state, self.wheel_pos_w, self.contact_forces_w):
            if not torch.isfinite(value).all():
                raise FloatingPointError("真实串联后端反馈出现非有限值")

    def reset(self, env_ids, q, dq, root_pos_w, root_quat_wxyz, root_vel_w):
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        if q.shape != (len(env_ids), 6) or dq.shape != q.shape or root_vel_w.shape != (len(env_ids), 6):
            raise ValueError("串联重置张量尺寸错误")
        self.robot.reset(env_ids)
        self.robot.write_root_pose_to_sim(torch.cat((root_pos_w, root_quat_wxyz), -1), env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(root_vel_w, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q, dq, joint_ids=self._jids, env_ids=env_ids)
        self.robot.set_joint_effort_target(torch.zeros_like(q), joint_ids=self._jids, env_ids=env_ids)
        self.robot.write_data_to_sim()
        self.contact.reset(env_ids)
        self.contact_feedback_fresh = False
        self._invalidate()
        self.refresh()
        torch.testing.assert_close(self.q[env_ids], q, atol=1e-4, rtol=0.)
        torch.testing.assert_close(self.dq[env_ids], dq, atol=1e-4, rtol=0.)
        torch.testing.assert_close(self.root_pos_w[env_ids], root_pos_w, atol=1e-4, rtol=0.)
        torch.testing.assert_close(self.root_lin_vel_w[env_ids], root_vel_w[:, :3], atol=1e-4, rtol=0.)

    def step(self, torques):
        if torques.shape != (self.num_envs, 6) or not torch.isfinite(torques).all():
            raise ValueError("六轴施力必须为有限N×6张量")
        if (torques.abs() > self._effort + 1e-4).any():
            raise ValueError("任务必须在施力前执行硬件合同限幅")
        self.robot.set_joint_effort_target(torques, joint_ids=self._jids)
        self.scene.write_data_to_sim()
        actual = self.robot.root_physx_view.get_dof_actuation_forces()[:, self._jids]
        self.last_force_readback_error_nm = float((actual - torques).abs().amax())
        if self.last_force_readback_error_nm > 1e-5:
            raise ValueError("PhysX六轴施力缓冲与请求不同")
        self.sim.step(render=False)
        self.scene.update(.005)
        self.contact_feedback_fresh = True
        self.refresh()

    def apply_randomization(self, params, env_ids):
        ids = env_ids.to(device="cpu", dtype=torch.int32)
        n = len(ids)
        if self.randomization_applied[env_ids].any():
            raise ValueError("原复旦物理随机化每个环境仅在创建时执行")
        scale = params["body_mass_inertia_scale"].detach().cpu().float()
        if scale.shape != (n, 7) or not torch.isfinite(scale).all():
            raise ValueError("七体惯性缩放尺寸错误")
        # 任务声明的七体顺序转换到真实PhysX顺序。
        reorder = [BODY_NAMES.index(name) for name in self.robot.body_names]
        scale = scale[:, reorder]
        masses, coms, inertia = self._nominal_mass.clone(), self._nominal_com.clone(), self._nominal_inertia.clone()
        base_add = params["base_add_mass_kg"].detach().cpu().float()
        offset = params["base_com_offset_m"].detach().cpu().float()
        masses[ids, self._base] += base_add
        coms[ids, self._base, :3] += offset
        masses[ids] *= scale
        inertia[ids] *= scale[..., None]
        if (masses <= 0).any() or not all(torch.isfinite(v).all() for v in (masses, coms, inertia)):
            raise ValueError("物理随机化产生无效质量或惯性")
        view = self.robot.root_physx_view
        view.set_masses(masses, ids)
        view.set_coms(coms, ids)
        view.set_inertias(inertia, ids)
        materials = view.get_material_properties().clone()
        friction = params["friction_coefficient"].detach().cpu().float()
        restitution = params["restitution"].detach().cpu().float()
        materials[ids, :, :2] = friction[:, None, None]
        materials[ids, :, 2] = restitution[:, None]
        view.set_material_properties(materials, ids)
        torch.testing.assert_close(view.get_masses()[ids], masses[ids], atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(view.get_coms()[ids, :, :3], coms[ids, :, :3], atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(view.get_inertias()[ids], inertia[ids], atol=1e-9, rtol=1e-5)
        torch.testing.assert_close(view.get_material_properties()[ids], materials[ids], atol=1e-6, rtol=0.)
        self.friction[env_ids] = friction.to(self.device)
        self.restitution[env_ids] = restitution.to(self.device)
        self.randomization_applied[env_ids] = True
        self.base_mass = view.get_masses()[:, self._base].to(self.device)
        self.base_com = view.get_coms()[:, self._base, :3].to(self.device)
        self._invalidate()
        self.refresh()

    def close(self):
        self.sim.clear_all_callbacks()
        self.sim.clear_instance()
