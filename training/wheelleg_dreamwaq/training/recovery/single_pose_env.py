from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.tensorboard import SummaryWriter

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor, ContactSensorCfg

from supermimic_isaac.asset_profile import PROFILE, profile_readback, solver_readback
from supermimic_isaac.pace_response import MODEL_SHA256

from wheelleg_dreamwaq.schemas.frames import (
    projected_gravity_from_quaternion, quat_rotate_inverse_wxyz, quat_rotate_wxyz,
    transform_usd_vector_to_control,
)

from .contracts import RecoveryContractV2, file_sha256, stable_hash, write_json
from .observations import HistoryBuffer, build_actor_frame, build_critic_frame
from .performance import RecoveryPerformance, profile_phase
from .rewards import compute_reward
from .single_pose_config import EFFORT_LIMITS, JOINTS, REFERENCE, SINGLE_POSE_VERSION, SinglePoseEnvCfg, load_pose
from .single_pose_geometry import SinglePoseGeometry
from .single_pose_rewards import compute_nonwheel_support_penalty
from .mapped_articulation import MappedEffortArticulation


class SinglePoseRecoveryEnv(DirectRLEnv):
    cfg: SinglePoseEnvCfg

    def __init__(self, cfg: SinglePoseEnvCfg, render_mode=None, **kwargs):
        self.config = cfg.config
        self.resolved_config = cfg.config
        self.pose = load_pose(self.config["pose_path"])
        self.pose_sha256 = file_sha256(self.config["pose_path"])
        reward_parameters = asdict(RecoveryContractV2())
        reward_parameters.update(schema_version=SINGLE_POSE_VERSION, q_nominal=REFERENCE,
                                 effort_limits=EFFORT_LIMITS)
        if self.config.get("mapped_response_profile") == "actual_mit_velocity_20261124":
            reward_parameters.update(leg_kp=19.902319902319903, leg_kd=.5995115995115995, wheel_kd=0.)
        self.contract = SimpleNamespace(**reward_parameters)
        self._initialized = False
        super().__init__(cfg, render_mode, **kwargs)
        self._performance = RecoveryPerformance(self.device)
        self._controlled_ids, names = self.robot.find_joints(list(JOINTS), preserve_order=True)
        if tuple(names) != JOINTS or len(self.robot.joint_names) != 26 or len(self.robot.body_names) != 27:
            raise ValueError("单姿态环境的完整关节、刚体或主动顺序不正确")
        self._leg_ids, self._wheel_ids = self._controlled_ids[:4], self._controlled_ids[4:]
        self._knee_ids, knee_names = self.robot.find_joints(["jOP", "jGH"], preserve_order=True)
        if knee_names != ["jOP", "jGH"]:
            raise ValueError("单姿态环境缺少真实限位膝关节")
        self._base_id = self.robot.body_names.index("base_link")
        if self._base_id != 0:
            raise ValueError("单姿态根刚体必须为base_link")
        self._geometry = SinglePoseGeometry(self.sim.stage, "/World/envs/env_0/Robot",
                                            self.robot.body_names, self.device)
        self._q_reference = torch.tensor(REFERENCE, device=self.device).expand(self.num_envs, -1)
        self._signs = torch.tensor([1., 1., 1., 1., 1., -1.], device=self.device)
        self._wheel_signs = self._signs[4:]
        self._action = torch.zeros(self.num_envs, 6, device=self.device)
        self._raw_action = torch.zeros_like(self._action)
        self._previous_action = torch.zeros_like(self._action)
        self._previous_previous_action = torch.zeros_like(self._action)
        self._leg_targets = self._q_reference.clone()
        self._wheel_targets = torch.zeros(self.num_envs, 2, device=self.device)
        self._previous_potential = torch.zeros(self.num_envs, device=self.device)
        self._prior_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._hold_steps = torch.zeros_like(self._prior_count)
        self._success = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._failure = torch.zeros_like(self._success)
        self._failure_reasons = torch.zeros_like(self._prior_count)
        self._substep_reasons = torch.zeros_like(self._prior_count)
        self._minimum_height = torch.full((self.num_envs,), math.inf, device=self.device)
        self._maximum_loop = torch.zeros(self.num_envs, device=self.device)
        self._history = HistoryBuffer(self.num_envs, device=self.device)
        self._history_frame_step = None
        self._observation_cache = None
        self._reward_terms = {}
        self._wheel_contact_ids = [self.contacts.body_names.index(name) for name in JOINTS[4:]]
        self._nonwheel_contact_ids = [i for i in range(len(self.contacts.body_names))
                                     if i not in self._wheel_contact_ids]
        self._total_mass = self.robot.root_physx_view.get_masses().to(self.device).sum(dim=1)
        if not torch.isfinite(self._total_mass).all() or (self._total_mass <= 0).any():
            raise ValueError("实际总质量无效")
        self._weight = self._total_mass * 9.81
        self.asset_readback = profile_readback(self.robot, PROFILE)
        self.solver_readback = solver_readback(self)
        self._parameter_generators = {}
        self.motor_transmission = self.config.get("motor_transmission", "none")
        self._mapped_controller = None
        self._mapped_geometry = None
        self._mapped_actual_ids = None
        self._mapped_virtual_ids = None
        self._mapped_actual_effort_limits = None
        self._initialize_parameters()
        if self.motor_transmission != "none":
            self._setup_mapped_control()
        self._joint_limits = self.robot.root_physx_view.get_dof_limits().to(self.device)
        expected_limits = self._joint_limits.new_tensor([[-92.5, 3.], [-3., 92.5]]) * math.pi / 180.
        if not torch.allclose(self._joint_limits[:, self._knee_ids],
                              expected_limits.expand(self.num_envs, -1, -1), atol=1e-5, rtol=0):
            raise ValueError("实际膝关节限位与已标定角度不同")
        self._run_dir = Path(self.config["run_dir"])
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(str(self._run_dir / "tensorboard"))
        self._metrics_stream = SimpleNamespace(statistics={
            "control_steps": 0, "physical_substeps": 0, "resets": 0,
            "written_rollouts": 0, "completed_episodes": 0, "successful_episodes": 0,
            "failed_episodes": 0, "written_jsonl_records": 0})
        self._rollout_steps = 0
        self._rollout_sums = {}
        self._episode_reward = torch.zeros(self.num_envs, device=self.device)
        self._rollout_episode_counts = torch.zeros(3, device=self.device, dtype=torch.long)
        self._rollout_episode_reward = torch.zeros((), device=self.device, dtype=torch.float64)
        self._rollout_episode_length = torch.zeros((), device=self.device, dtype=torch.float64)
        self._failure_counts = torch.zeros(5, device=self.device, dtype=torch.long)
        self._total_failure_counts = torch.zeros_like(self._failure_counts)
        self._total_episode_counts = torch.zeros(3, device=self.device, dtype=torch.long)
        self._total_episode_length = torch.zeros((), device=self.device, dtype=torch.float64)
        self._physics_inspections = 0
        self._physics_peaks = torch.zeros(5, device=self.device, dtype=torch.float64)
        self.last_rollout_record = None
        self.reset_validation_statistics = {"validated_states": 0, "joint_position_max_abs_error": 0.,
                                            "joint_velocity_max_abs_error": 0., "body_position_max_abs_error_m": 0.,
                                            "root_pose_max_abs_error": 0., "com_height_max_abs_error_m": 0.,
                                            "maximum_loop_error_m": 0., "minimum_collision_height_m": None}
        self.reset_validation_reports = []
        self._initialized = True
        self.initial_parameter_readback = self.parameter_readback()
        write_json(self._run_dir / "initial_parameters.json", self.initial_parameter_readback)

    def _setup_scene(self):
        from pxr import Usd, UsdPhysics

        articulation_type = (MappedEffortArticulation
            if self.config.get("motor_transmission", "none") != "none" else Articulation)
        self.robot = articulation_type(self.cfg.robot_cfg)
        if hasattr(self.sim, "get_initial_stage"):
            stage = self.sim.get_initial_stage()
        else:
            from omni.usd import get_context
            stage = get_context().get_stage()
        robot_prim = stage.GetPrimAtPath("/World/envs/env_0/Robot")
        enabled, disabled, owners = [], [], set()
        for prim in Usd.PrimRange(robot_prim):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            path = str(prim.GetPath())
            if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                disabled.append(path)
                continue
            if "/GroundPlane" in path:
                raise ValueError("单姿态机器人资产包含启用的内置地面")
            owner = prim
            while owner.IsValid() and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                owner = owner.GetParent()
            if not owner.IsValid():
                raise ValueError(f"单姿态碰撞体缺少所属刚体：{path}")
            enabled.append(path)
            owners.add(owner.GetName())
        required = {"base_link", "jOP", "jGH", "jwheel_left", "jwheel_right"}
        if len(enabled) != 14 or not required <= owners:
            raise ValueError("单姿态必须保留源资产14个实际碰撞体并包含底盘、小腿和双轮")
        self.contact_manifest = {"schema_version": "SinglePoseAuthoredContactV1",
            "enabled_collision_paths": sorted(enabled), "disabled_collision_paths": sorted(disabled),
            "enabled_body_names": sorted(owners), "self_collision_enabled": False,
            "selection": "source_authored_enabled_colliders"}
        self.cfg.ground.spawn.func(self.cfg.ground.prim_path, self.cfg.ground.spawn,
                                  translation=self.cfg.ground.translation)
        self.contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_.*/Robot/.*",
            update_period=self.cfg.sim.dt, history_length=1, track_air_time=False))
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.ground.prim_path])
        self.scene.articulations["robot"] = self.robot
        self.scene.sensors["contacts"] = self.contacts
        light = sim_utils.DomeLightCfg(intensity=1800., color=(.75, .75, .75))
        light.func("/World/Light", light)

    def _generator(self, stream: str):
        value = int.from_bytes(hashlib.sha256(f"single_pose.v1|{self.config['seed']}|{stream}".encode()).digest()[:8], "little")
        generator = torch.Generator(device=self.device).manual_seed(value & ((1 << 63) - 1))
        self._parameter_generators[stream] = generator
        return generator

    def _initialize_parameters(self):
        gains = .95 + .10 * torch.rand((self.num_envs, 2, 6), device=self.device,
                                      generator=self._generator("gains"))
        effort_scale = .95 + .05 * torch.rand((self.num_envs, 6), device=self.device,
                                            generator=self._generator("effort"))
        self._friction = .6 + .8 * torch.rand((self.num_envs,), device=self.device,
                                            generator=self._generator("friction"))
        self._stiffness = gains[:, 0] * self._action.new_tensor([120., 120., 120., 120., 0., 0.])
        self._damping = gains[:, 1] * self._action.new_tensor([4., 4., 4., 4., .6, .6])
        if self.config.get("mapped_response_profile") == "actual_mit_velocity_20261124":
            self._stiffness[:] = self._action.new_tensor([19.902319902319903] * 4 + [0., 0.])
            self._damping[:] = self._action.new_tensor([.5995115995115995] * 4 + [0., 0.])
        self._effort_limits = effort_scale * self._action.new_tensor(EFFORT_LIMITS)
        self._apply_parameters()

    def _apply_parameters(self):
        for name in ("legs", "wheels"):
            actuator = self.robot.actuators[name]
            columns = [JOINTS.index(joint) for joint in actuator.joint_names]
            actuator.stiffness.copy_(self._stiffness[:, columns])
            actuator.damping.copy_(self._damping[:, columns])
            actuator.effort_limit.copy_(self._effort_limits[:, columns])
            actuator.effort_limit_sim.copy_(self._effort_limits[:, columns])
            self.robot.write_joint_effort_limit_to_sim(actuator.effort_limit_sim,
                                                       joint_ids=actuator.joint_indices)
        # PACE直接输出力矩，软件增益不得写入PhysX的隐式PD。
        native_k = self.robot.root_physx_view.get_dof_stiffnesses()
        native_d = self.robot.root_physx_view.get_dof_dampings()
        if (native_k != 0).any() or (native_d != 0).any():
            raise ValueError("PACE任务要求全部PhysX原生刚度和阻尼为零")
        if self._mapped_controller is not None:
            self._apply_mapped_native_limits()
        materials = self.robot.root_physx_view.get_material_properties()
        friction = self._friction.to(materials.device)
        materials[..., 0] = friction[:, None]
        materials[..., 1] = friction[:, None]
        materials[..., 2] = 0.
        ids = torch.arange(self.num_envs, device="cpu", dtype=torch.int32)
        self.robot.root_physx_view.set_material_properties(materials, ids)

    def _setup_mapped_control(self):
        from policy_switching.training.mapped_control import DEFAULT_GEOMETRY, TorchTransmissionGeometry
        from policy_switching.training.mit_control import PROFILE, build_controller

        if self.motor_transmission not in ("chassis_mapped_ideal", "chassis_mapped_legacy_pace", "chassis_mit_velocity"):
            raise ValueError("单姿态传动模式不受支持")
        self._mapped_geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device=self.device)
        self._mapped_controller = build_controller(self._mapped_geometry, self._stiffness,
            self._damping, self._effort_limits, self.device,
            response_profile=self.config.get("mapped_response_profile", "legacy"), seed=self.config["seed"])
        if self.config.get("mapped_response_profile") == PROFILE:
            if (self._mapped_geometry.identity["model_sha256"] != self.config.get("mapped_geometry_sha256")
                    or self._mapped_controller.response_contract()["model_sha256"] != self.config.get("pace_model_sha256")):
                raise ValueError("起身实际MIT控制加载的几何或PACE模型摘要不同")
            self._mapped_controller.install_physical_parameters(self.robot)
        self._mapped_actual_ids = [self.robot.joint_names.index(name) for name in
                                   ("jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right")]
        self._mapped_virtual_ids = [self.robot.joint_names.index(name) for name in JOINTS]
        self._mapped_actual_effort_limits = self._effort_limits.clone()
        self.robot.stage_mapped_effort(torch.zeros_like(self.robot.data.joint_pos),
                                      torch.zeros_like(self.robot.data.joint_pos))
        self._apply_mapped_native_limits()

    def _apply_mapped_native_limits(self):
        native_limits = self.robot.root_physx_view.get_dof_max_forces().clone()
        native_limits[:, self._mapped_actual_ids] = self._mapped_actual_effort_limits.to(native_limits.device)
        native_limits[:, self._mapped_virtual_ids[1]] = native_limits.new_tensor(0.)
        native_limits[:, self._mapped_virtual_ids[3]] = native_limits.new_tensor(0.)
        self.robot.write_joint_effort_limit_to_sim(native_limits)
        for name in ("legs", "wheels"):
            self.robot.actuators[name].stiffness.zero_()
            self.robot.actuators[name].damping.zero_()

    def parameter_readback(self):
        motor_parameters = None
        if self.config.get("mapped_response_profile") == "actual_mit_velocity_20261124" and self._mapped_controller is not None:
            motor_parameters = self._mapped_controller.validate_physical_parameters(self.robot)
        native_caps = self.robot.root_physx_view.get_dof_max_forces().to(self.device)
        if self._mapped_controller is None:
            caps = native_caps[:, self._controlled_ids]
            if not torch.allclose(caps, self._effort_limits, atol=1e-5, rtol=0):
                raise ValueError("PACE硬件力矩限制真实读回与随机化参数不同")
        else:
            actual_caps = native_caps[:, self._mapped_actual_ids]
            if not torch.allclose(actual_caps, self._effort_limits, atol=1e-5, rtol=0):
                raise ValueError("mapped实际电机力矩限制真实读回与随机化参数不同")
            if (native_caps[:, [self._mapped_virtual_ids[1], self._mapped_virtual_ids[3]]] != 0).any():
                raise ValueError("mapped虚拟膝关节不得保留原生力矩能力")
            caps = actual_caps
        materials = self.robot.root_physx_view.get_material_properties().to(self.device)
        if (not torch.allclose(materials[..., 0], self._friction[:, None].expand_as(materials[..., 0]), atol=1e-6, rtol=0)
                or not torch.allclose(materials[..., 1], self._friction[:, None].expand_as(materials[..., 1]), atol=1e-6, rtol=0)):
            raise ValueError("摩擦参数真实读回与随机化参数不同")
        return {"version": SINGLE_POSE_VERSION, "action_joint_names": list(JOINTS),
                "motor_parameters": motor_parameters,
                "motor_transmission": self.motor_transmission,
                "transmission_geometry": None if self._mapped_geometry is None else self._mapped_geometry.identity,
                "pose_sha256": self.pose_sha256, "asset_path": self.cfg.robot_cfg.spawn.usd_path,
                "asset_entry_sha256": file_sha256(self.cfg.robot_cfg.spawn.usd_path),
                "asset_readback": self.asset_readback, "solver_readback": self.solver_readback,
                "pace_model_sha256": (MODEL_SHA256 if self._mapped_controller is None else
                                      self._mapped_controller.response_contract()["model_sha256"]),
                "mapped_response_contract": (None if self._mapped_controller is None else
                                             self._mapped_controller.response_contract()),
                "contact_manifest": self.contact_manifest, "geometry": self._geometry.identity,
                "total_mass_kg": self._total_mass.cpu().tolist(),
                "software_stiffness": self._stiffness.cpu().tolist(), "software_damping": self._damping.cpu().tolist(),
                "software_effort_limits_nm": self._effort_limits.cpu().tolist(),
                "native_effort_limits_nm": caps.cpu().tolist(),
                "actual_motor_effort_limits_nm": native_caps[:, self._mapped_actual_ids].cpu().tolist()
                if self._mapped_controller is not None else caps.cpu().tolist(),
                "friction": self._friction.cpu().tolist(),
                "native_stiffness_all_zero": bool((self.robot.root_physx_view.get_dof_stiffnesses() == 0).all()),
                "native_damping_all_zero": bool((self.robot.root_physx_view.get_dof_dampings() == 0).all()),
                "passive_joint_names": list(self.robot.actuators["passive"].joint_names),
                "parameter_plan_sha256": stable_hash({"joints": JOINTS, "stiffness": self._stiffness.cpu().tolist(),
                    "damping": self._damping.cpu().tolist(), "effort": caps.cpu().tolist(),
                    "friction": self._friction.cpu().tolist()})}

    def _assert_finite(self, values: dict):
        invalid = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        for value in values.values():
            invalid |= ~torch.isfinite(value).reshape(self.num_envs, -1).all(dim=1)
        if invalid.any():
            ids = invalid.nonzero().flatten()[:16]
            destination = Path(self.config["run_dir"]) / f"fault_nonfinite_step_{self.common_step_counter}.pt"
            torch.save({"version": SINGLE_POSE_VERSION, "env_ids": ids.cpu(),
                        "physics_step": self._sim_step_counter,
                        "values": {name: value[ids].detach().cpu() for name, value in values.items()}}, destination)
            raise FloatingPointError(f"单姿态真实状态包含非有限数值，证据：{destination}")

    def _read_state(self):
        root_com_pos_w = self._root_com_position_w()
        root_com_lin_vel_b = self._root_com_linear_velocity_b()
        if self._mapped_controller is None:
            joint_position = self.robot.data.joint_pos[:, self._controlled_ids] * self._signs
            joint_velocity = self.robot.data.joint_vel[:, self._controlled_ids] * self._signs
            torque = self.robot.data.applied_torque[:, self._controlled_ids] * self._signs
        else:
            actual_position = self.robot.data.joint_pos[:, self._mapped_actual_ids]
            actual_velocity = self.robot.data.joint_vel[:, self._mapped_actual_ids]
            virtual_position, jacobian = self._mapped_geometry.forward(actual_position[:, :4])
            virtual_velocity = torch.bmm(jacobian, actual_velocity[:, :4].unsqueeze(-1)).squeeze(-1)
            joint_position = torch.cat((virtual_position, actual_position[:, 4:]), dim=-1) * self._signs
            joint_velocity = torch.cat((virtual_velocity, actual_velocity[:, 4:]), dim=-1) * self._signs
            # The policy observes virtual coordinates, but reward and critic
            # torque must describe the effort that reached the physical motor
            # axes after the mapped per-axis limit.
            torque = self._mapped_controller.last_motor_effort * self._signs
        state = {"joint_position": joint_position,
                 "joint_velocity": joint_velocity,
                 "angular_velocity": transform_usd_vector_to_control(self.robot.data.root_link_ang_vel_b),
                 "projected_gravity": transform_usd_vector_to_control(
                     projected_gravity_from_quaternion(self.robot.data.root_link_quat_w)),
                 "linear_velocity": transform_usd_vector_to_control(root_com_lin_vel_b),
                 "height": root_com_pos_w[:, 2] - self.scene.env_origins[:, 2],
                 "torque": torque}
        self._assert_finite(state)
        return state

    def _root_com_position_w(self):
        data = self.robot.data
        com_pos_b = getattr(data, "body_com_pos_b", None)
        if com_pos_b is None:
            com_pos_b = getattr(data, "com_pos_b", None)
        if com_pos_b is None:
            raise AttributeError("当前IsaacLab ArticulationData缺少局部COM位置接口")
        return data.root_link_pos_w + quat_rotate_wxyz(data.root_link_quat_w, com_pos_b[:, 0])

    def _root_com_linear_velocity_w(self):
        data = self.robot.data
        com_pos_b = getattr(data, "body_com_pos_b", None)
        if com_pos_b is None:
            com_pos_b = getattr(data, "com_pos_b", None)
        if com_pos_b is None:
            raise AttributeError("当前IsaacLab ArticulationData缺少局部COM位置接口")
        offset_w = quat_rotate_wxyz(data.root_link_quat_w, com_pos_b[:, 0])
        return data.root_link_lin_vel_w + torch.linalg.cross(data.root_link_ang_vel_w, offset_w, dim=-1)

    def _root_com_linear_velocity_b(self):
        return transform_usd_vector_to_control(
            quat_rotate_inverse_wxyz(self.robot.data.root_link_quat_w, self._root_com_linear_velocity_w()))

    def _inspect_physics(self):
        positions, orientations = self.robot.data.body_link_pos_w, self.robot.data.body_link_quat_w
        values = {"positions": positions, "orientations": orientations,
                  "joint_position": self.robot.data.joint_pos, "joint_velocity": self.robot.data.joint_vel,
                  "body_com_velocity": self.robot.data.body_com_vel_w}
        self._assert_finite(values)
        loops = self._geometry.loop_errors(positions, orientations)
        minimum = self._geometry.minimum_height(positions, orientations, self.scene.env_origins)
        self._assert_finite({"loop_errors": loops, "minimum_height": minimum})
        self._minimum_height.copy_(torch.minimum(self._minimum_height, minimum))
        self._maximum_loop.copy_(torch.maximum(self._maximum_loop, loops.amax(dim=1)))
        knee_q = self.robot.data.joint_pos[:, self._knee_ids]
        bounds = self._joint_limits[:, self._knee_ids]
        joint_bad = ((knee_q < bounds[..., 0] - .005) | (knee_q > bounds[..., 1] + .005)).any(dim=1)
        velocity = self.robot.data.body_com_vel_w
        linear_speed = velocity[..., :3].norm(dim=-1).amax(dim=1)
        angular_speed = velocity[..., 3:].norm(dim=-1).amax(dim=1)
        joint_speed = self.robot.data.joint_vel.abs().amax(dim=1)
        speed_bad = ((linear_speed > 50.) | (angular_speed > 200.) | (joint_speed > 1000.))
        self._physics_inspections += 1
        peaks = torch.stack((loops.amax(), (-minimum.amin()).clamp_min(0.), linear_speed.amax(),
                             angular_speed.amax(), joint_speed.amax())).to(torch.float64)
        self._physics_peaks.copy_(torch.maximum(self._physics_peaks, peaks))
        self._substep_reasons |= ((loops.amax(dim=1) > .005).long()
                                 | ((minimum < -.01).long() << 1)
                                 | (joint_bad.long() << 2) | (speed_bad.long() << 3))
        return loops, minimum

    @profile_phase("action_decode")
    def _pre_physics_step(self, actions):
        if actions.shape != self._action.shape or not torch.isfinite(actions).all():
            raise FloatingPointError("单姿态原始动作必须为有限的N×6张量")
        self._raw_action.copy_(actions)
        if self._mapped_controller is not None and self.config.get("mapped_response_profile") != "actual_mit_velocity_20261124":
            # The mapped recovery contract uses a bounded executed action.  A
            # raw Normal sample is retained for diagnostics, while targets,
            # action history and smoothness rewards use the executed value.
            actions = actions.clamp(-1., 1.)
        self._previous_potential.copy_((1. - self._read_state()["projected_gravity"][:, 2]) * .5)
        self._previous_previous_action.copy_(self._previous_action)
        self._previous_action.copy_(self._action)
        self._action.copy_(actions)
        self._leg_targets.copy_(self._q_reference + .35 * actions[:, :4])
        self._wheel_targets.copy_(25. * actions[:, 4:])
        self._substep_reasons.zero_()
        self._minimum_height.fill_(math.inf)
        self._maximum_loop.zero_()
        self._observation_cache = None

    def _apply_action(self):
        self._performance.end_physics_interval()
        self._inspect_physics()
        if self._mapped_controller is None:
            self.robot.set_joint_position_target(self._leg_targets, joint_ids=self._leg_ids)
            self.robot.set_joint_velocity_target(self._wheel_targets * self._wheel_signs, joint_ids=self._wheel_ids)
        else:
            motor_effort = self._mapped_controller.compute(
                self._action, self.robot.data.joint_pos, self.robot.data.joint_vel, self.robot.joint_names)
            command = torch.zeros((self.num_envs, len(self.robot.joint_names)), device=self.device, dtype=torch.float32)
            computed_command = torch.zeros_like(command)
            for column, joint_id in enumerate(self._mapped_actual_ids):
                command[:, joint_id] = motor_effort[:, column]
                computed_command[:, joint_id] = self._mapped_controller.last_response_motor_effort[:, column]
            self.robot.stage_mapped_effort(command, computed_command)
        self._metrics_stream.statistics["physical_substeps"] += 1
        self._performance.begin_physics_interval()

    @profile_phase("termination")
    def _get_dones(self):
        self._performance.end_physics_interval()
        self._inspect_physics()
        state = self._read_state()
        force = self.contacts.data.net_forces_w
        self._assert_finite({"contact_forces": force})
        upward = force[..., 2].clamp_min(0.)
        wheel_support = (upward[:, self._wheel_contact_ids] >= 1.).all(dim=1)
        other_support = upward[:, self._nonwheel_contact_ids].sum(dim=1)
        tilt = torch.acos((-state["projected_gravity"][:, 2]).clamp(-1., 1.))
        xy_speed = self._root_com_linear_velocity_w()[:, :2].norm(dim=1)
        physical = ((state["height"] - .2).abs() <= .02) & (tilt <= math.radians(10.))
        physical &= ((xy_speed <= .1) & (state["angular_velocity"].norm(dim=1) <= .5)
                     & wheel_support & (other_support <= .05 * self._weight))
        timeout = self.episode_length_buf >= 400
        self._failure_reasons.copy_(self._substep_reasons | (timeout.long() << 4))
        self._failure.copy_(self._failure_reasons != 0)
        physical &= ~self._failure
        self._hold_steps.copy_(torch.where(physical, self._hold_steps + 1, 0))
        self._success.copy_((self._hold_steps >= 50) & ~self._failure)
        self._prior_count += 1
        self._add_rollout("physical_pass_fraction", physical.float())
        self._add_rollout("base_height_m", state["height"])
        self._add_rollout("height_error_m", (state["height"] - .2).abs())
        self._add_rollout("tilt_rad", tilt)
        self._add_rollout("xy_speed_m_s", xy_speed)
        self._add_rollout("wheel_support_fraction", wheel_support.float())
        self._add_rollout("nonwheel_support_n", other_support)
        self._add_rollout("maximum_loop_error_m", self._maximum_loop)
        self._add_rollout("minimum_collision_height_m", self._minimum_height)
        return self._success | self._failure, torch.zeros_like(self._failure)

    def _add_rollout(self, name, tensor):
        if name not in self._rollout_sums:
            self._rollout_sums[name] = torch.zeros((), device=self.device, dtype=torch.float64)
        self._rollout_sums[name].add_(tensor.sum(dtype=torch.float64))

    @profile_phase("reward")
    def _get_rewards(self):
        state = self._read_state()
        reward, self._reward_terms = compute_reward(state["projected_gravity"], state["joint_position"],
            state["joint_velocity"], state["angular_velocity"], state["height"], state["torque"],
            self._effort_limits, self._action, self._previous_action, self._previous_previous_action,
            self._previous_potential, self._success, self._failure, self._prior_count >= 3,
            q_nominal=self._q_reference, contract=self.contract)
        knee_q = self.robot.data.joint_pos[:, self._knee_ids]
        bounds = self._joint_limits[:, self._knee_ids]
        width = math.radians(5.)
        lower = ((bounds[..., 0] + width - knee_q) / width).clamp_min(0.)
        upper = ((knee_q - bounds[..., 1] + width) / width).clamp_min(0.)
        limit = -.02 * 10. * (lower.square() + upper.square()).sum(dim=1)
        reward = reward + limit
        self._reward_terms["joint_limit_buffer"] = limit
        upward = self.contacts.data.net_forces_w[..., 2].clamp_min(0.)
        nonwheel_force = upward[:, self._nonwheel_contact_ids].sum(dim=1)
        nonwheel, fraction, gate = compute_nonwheel_support_penalty(
            nonwheel_force, self._weight, state["height"], control_dt_s=self.contract.control_dt_s,
            **self.config["nonwheel_support_penalty"])
        reward = reward + nonwheel
        self._reward_terms["nonwheel_support"] = nonwheel
        self._add_rollout("nonwheel_support_fraction", fraction)
        self._add_rollout("nonwheel_support_penalty_gate", gate)
        self._assert_finite({"reward": reward})
        for name, term in self._reward_terms.items():
            if name != "potential":
                self._add_rollout("reward/" + name, term)
        self._add_rollout("mean_step_reward", reward)
        self._episode_reward.add_(reward)
        done = self._success | self._failure
        self._rollout_episode_counts += torch.stack((done.sum(), self._success.sum(), self._failure.sum()))
        self._total_episode_counts += torch.stack((done.sum(), self._success.sum(), self._failure.sum()))
        self._rollout_episode_reward.add_(torch.where(done, self._episode_reward, 0.).sum(dtype=torch.float64))
        self._rollout_episode_length.add_(torch.where(done, self.episode_length_buf, 0).sum(dtype=torch.float64))
        self._total_episode_length.add_(torch.where(done, self.episode_length_buf, 0).sum(dtype=torch.float64))
        for bit in range(5):
            count = ((self._failure_reasons & (1 << bit)) != 0).sum()
            self._failure_counts[bit] += count
            self._total_failure_counts[bit] += count
        self._rollout_steps += 1
        self._metrics_stream.statistics["control_steps"] += 1
        self.extras["log"] = {"Recovery/success": self._success.float().mean(),
                              "Recovery/failure": self._failure.float().mean()}
        return reward

    @profile_phase("observation")
    def _get_observations(self):
        if self._observation_cache is None:
            state = self._read_state()
            frame = build_actor_frame(state["angular_velocity"], state["projected_gravity"],
                state["joint_position"], state["joint_velocity"], self._action, self._q_reference)
            if self._history_frame_step != self.common_step_counter:
                self._history.append(frame, self.common_step_counter)
                self._history_frame_step = self.common_step_counter
            critic = build_critic_frame(frame, state["linear_velocity"], state["height"], state["torque"],
                self._hold_steps.float() / 50., (400 - self.episode_length_buf).clamp_min(0).float() / 400.)
            self._observation_cache = {"policy": self._history.flattened(), "critic": critic}
        return {key: value.clone() for key, value in self._observation_cache.items()}

    def _invalidate_pose(self):
        data = self.robot.data
        # IsaacLab's root/link state buffers are timestamped independently from
        # the body and COM buffers.  After a partial reset, leaving a previously
        # cached root state valid makes root_link_state_w/root_com_state_w read
        # the old environment pose even though PhysX and the body kinematics
        # already contain the new pose.  Invalidate every root-derived buffer
        # together with the existing body buffers so reset readback is coherent.
        for name in ("_root_state_w", "_root_link_state_w", "_root_com_state_w",
                     "_root_link_vel_w", "_root_com_vel_w", "_root_com_pose_w",
                     "_body_com_vel_w", "_body_link_vel_w",
                     "_body_com_pose_w", "_body_link_pose_w", "_body_state_w", "_body_link_state_w",
                     "_body_com_state_w"):
            value = getattr(data, name, None)
            if value is not None and hasattr(value, "timestamp"):
                value.timestamp = -1.0
        physics_view = getattr(data, "_physics_sim_view", None)
        if physics_view is not None and hasattr(physics_view, "update_articulations_kinematic"):
            physics_view.update_articulations_kinematic()

    @torch.inference_mode()
    def set_restored_pose(self, state=None, env_ids=None):
        ids = torch.as_tensor(self.robot._ALL_INDICES if env_ids is None else env_ids,
                              device=self.device, dtype=torch.long)
        source = self.pose if state is None else state
        self.robot.reset(ids)
        self.contacts.reset(ids)
        names = source["joint_names"]
        if set(names) != set(self.robot.joint_names):
            raise ValueError("恢复姿态必须保存相同的完整26关节集合")
        order = [names.index(name) for name in self.robot.joint_names]
        q = torch.as_tensor(source["joint_positions"], device=self.device, dtype=torch.float32)
        qd = torch.as_tensor(source["joint_velocities"], device=self.device, dtype=torch.float32)
        root = torch.as_tensor(source["root_state_wxyz"], device=self.device, dtype=torch.float32)
        if q.ndim == 1:
            q, qd = q[order].expand(len(ids), -1).clone(), qd[order].expand(len(ids), -1).clone()
            root = root.expand(len(ids), -1).clone()
        else:
            q, qd, root = q[:, order].clone(), qd[:, order].clone(), root.clone()
        if q.shape != (len(ids), 26) or qd.shape != q.shape or root.shape != (len(ids), 13):
            raise ValueError("完整姿态批量维度与待重置环境不同")
        if not all(torch.isfinite(value).all() for value in (q, qd, root)):
            raise ValueError("完整姿态包含非有限数值")
        root[:, :3] += self.scene.env_origins[ids]
        self.robot.write_root_pose_to_sim(root[:, :7], ids)
        self.robot.write_root_link_velocity_to_sim(root[:, 7:], ids)
        self.robot.write_joint_state_to_sim(q, qd, None, ids)
        self.robot.set_joint_effort_target(torch.zeros_like(q), env_ids=ids)
        self.robot._joint_effort_target_sim[ids] = 0.
        if self._mapped_controller is not None:
            self.robot.clear_mapped_effort(ids)
        self.robot.data.computed_torque[ids] = 0.
        self.robot.data.applied_torque[ids] = 0.
        self.robot.root_physx_view.set_dof_actuation_forces(self.robot._joint_effort_target_sim, ids)
        self._invalidate_pose()
        self.episode_length_buf[ids] = 0
        self._action[ids] = 0.
        self._raw_action[ids] = 0.
        self._previous_action[ids] = 0.
        self._previous_previous_action[ids] = 0.
        self._prior_count[ids] = 0
        self._hold_steps[ids] = 0
        self._success[ids] = False
        self._failure[ids] = False
        self._failure_reasons[ids] = 0
        self._substep_reasons[ids] = 0
        self._episode_reward[ids] = 0.
        self._leg_targets[ids] = q[:, self._leg_ids]
        self._wheel_targets[ids] = qd[:, self._wheel_ids] * self._wheel_signs
        if self._mapped_controller is None:
            self.robot.set_joint_position_target(self._leg_targets[ids], joint_ids=self._leg_ids, env_ids=ids)
            self.robot.set_joint_velocity_target(self._wheel_targets[ids] * self._wheel_signs,
                                                 joint_ids=self._wheel_ids, env_ids=ids)
            for name in ("legs", "wheels"):
                actuator = self.robot.actuators[name]
                actuator.prime(self.robot.data.joint_pos[:, actuator.joint_indices], ids)
        else:
            self._mapped_controller.prime(self.robot.data.joint_pos, self.robot.joint_names, ids)
            # PhysX实际施力由映射控制器接管，但源PACE执行器仍会参与场景写回，必须同步清零历史。
            for name in ("legs", "wheels"):
                actuator = self.robot.actuators[name]
                actuator.prime(self.robot.data.joint_pos[:, actuator.joint_indices], ids)
        measured = self._read_state()
        frame = build_actor_frame(measured["angular_velocity"][ids], measured["projected_gravity"][ids],
            measured["joint_position"][ids], measured["joint_velocity"][ids], self._action[ids], self._q_reference[ids])
        self._history.reset(ids, frame[:, None].expand(-1, 5, -1).clone())
        self._previous_potential[ids] = (1. - measured["projected_gravity"][ids, 2]) * .5
        self._observation_cache = None
        positions, orientations = self.robot.data.body_link_pos_w, self.robot.data.body_link_quat_w
        loops = self._geometry.loop_errors(positions, orientations)[ids]
        minimum = self._geometry.minimum_height(positions, orientations, self.scene.env_origins)[ids]
        body_com_pos_b = getattr(self.robot.data, "body_com_pos_b", None)
        if body_com_pos_b is None:
            body_com_pos_b = getattr(self.robot.data, "com_pos_b", None)
        if body_com_pos_b is None:
            raise AttributeError("当前IsaacLab ArticulationData缺少局部COM位置接口")
        expected_com = root[:, :3] + quat_rotate_wxyz(root[:, 3:7], body_com_pos_b[ids, 0])
        q_error = (self.robot.data.joint_pos[ids] - q).abs().amax()
        qd_error = (self.robot.data.joint_vel[ids] - qd).abs().amax()
        root_error = (self.robot.data.root_link_pos_w[ids] - root[:, :3]).abs().amax()
        orientation_error = (1. - (self.robot.data.root_link_quat_w[ids] * root[:, 3:7]).sum(-1).abs()).abs().amax()
        actual_com = self._root_com_position_w()
        height_error = (actual_com[ids, 2] - expected_com[:, 2]).abs().amax()
        body_error = torch.zeros((), device=self.device)
        if state is None:
            body_order = [self.pose["body_names"].index(name) for name in self.robot.body_names]
            expected_bodies = torch.as_tensor(self.pose["body_poses_xyzw"], device=self.device, dtype=torch.float32)
            expected_positions = expected_bodies[body_order, :3][None] + self.scene.env_origins[ids, None]
            body_error = (positions[ids] - expected_positions).abs().amax()
        self._assert_finite({"body_positions": positions, "body_orientations": orientations})
        if (q_error > 1e-4 or qd_error > 1e-4 or body_error > 1e-4 or root_error > 1e-4 or orientation_error > 1e-5
                or height_error > 1e-4 or loops.amax() > .005 or minimum.amin() < -.001):
            torch.save({"env_ids": ids.cpu(), "requested_joint_position": q.cpu(), "requested_root": root.cpu(),
                        "errors": {"q": float(q_error), "qd": float(qd_error), "body": float(body_error),
                                   "root": float(root_error), "orientation": float(orientation_error),
                                   "com_height": float(height_error), "loop": float(loops.amax()),
                                   "minimum_height": float(minimum.amin())},
                        "expected_com": expected_com.cpu(),
                        "actual_com": actual_com[ids].detach().cpu(),
                        "com_pos_b": body_com_pos_b[ids, 0].detach().cpu(),
                        "actual": self.readback_state(ids, tensors=True)}, self._run_dir / "fault_reset.pt")
            raise ValueError("单姿态真实重置未通过完整关节、根状态、COM、闭链或地面检查")
        report = {"environments": len(ids), "joint_position_max_abs_error": float(q_error),
                  "joint_velocity_max_abs_error": float(qd_error), "body_position_max_abs_error_m": float(body_error),
                  "root_pose_max_abs_error": max(float(root_error), float(orientation_error)),
                  "com_height_max_abs_error_m": float(height_error), "maximum_loop_error_m": float(loops.amax()),
                  "minimum_collision_height_m": float(minimum.amin()),
                  "com_height_range_m": [float(measured["height"][ids].min()), float(measured["height"][ids].max())],
                  "history_source": "reset_padding_current_physical_observation", "prior_action_count": 0}
        stats = self.reset_validation_statistics
        stats["validated_states"] += len(ids)
        for key in ("joint_position_max_abs_error", "joint_velocity_max_abs_error", "body_position_max_abs_error_m",
                    "root_pose_max_abs_error", "com_height_max_abs_error_m", "maximum_loop_error_m"):
            stats[key] = max(stats[key], report[key])
        previous = stats["minimum_collision_height_m"]
        stats["minimum_collision_height_m"] = report["minimum_collision_height_m"] if previous is None else min(previous, report["minimum_collision_height_m"])
        if len(self.reset_validation_reports) < 16:
            self.reset_validation_reports.append(report)
        self._metrics_stream.statistics["resets"] += len(ids)
        return report

    @torch.inference_mode()
    @profile_phase("reset")
    def _reset_idx(self, env_ids):
        if not self._initialized:
            raise RuntimeError("单姿态环境必须完成初始化后才重置")
        ids = torch.as_tensor(self.robot._ALL_INDICES if env_ids is None else env_ids,
                              device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        super()._reset_idx(ids)
        self.set_restored_pose(env_ids=ids)

    @property
    def physics_statistics(self):
        peaks = self._physics_peaks.cpu().tolist()
        episodes = self._total_episode_counts.cpu().tolist()
        return {"inspected_states": self._physics_inspections,
                "inspected_substeps": self._metrics_stream.statistics["physical_substeps"],
                "maximum_loop_error_m": peaks[0], "maximum_ground_penetration_m": peaks[1],
                "maximum_body_linear_speed_m_s": peaks[2], "maximum_body_angular_speed_rad_s": peaks[3],
                "maximum_joint_speed_rad_s": peaks[4], "completed_episodes": episodes[0],
                "successful_episodes": episodes[1], "failed_episodes": episodes[2],
                "completed_episode_length_sum": float(self._total_episode_length),
                "mean_completed_episode_length": None if episodes[0] == 0 else float(self._total_episode_length) / episodes[0],
                "failure_counts": dict(zip(("loop_closure", "ground_penetration", "joint_limit", "excess_velocity", "timeout"),
                                             self._total_failure_counts.cpu().tolist())),
                "reset_states": self._metrics_stream.statistics["resets"],
                "hard_limit_tolerance_rad": .005,
                "excess_velocity_thresholds": {"body_linear_m_s": 50., "body_angular_rad_s": 200., "joint_rad_s": 1000.}}

    def readback_state(self, env_ids=None, *, tensors=False):
        ids = torch.as_tensor(self.robot._ALL_INDICES if env_ids is None else env_ids,
                              device=self.device, dtype=torch.long)
        root = self.robot.data.root_link_state_w[ids].clone()
        root[:, :3] -= self.scene.env_origins[ids]
        positions, orientations = self.robot.data.body_link_pos_w, self.robot.data.body_link_quat_w
        values = {"schema_version": "SinglePoseRecoveryReadbackV1", "joint_names": list(self.robot.joint_names),
                  "body_names": list(self.robot.body_names), "root_state_wxyz": root,
                  "joint_positions": self.robot.data.joint_pos[ids], "joint_velocities": self.robot.data.joint_vel[ids],
                  "body_link_pos_w": positions[ids], "body_link_quat_w": orientations[ids],
                  "com_height_m": self._root_com_position_w()[ids, 2] - self.scene.env_origins[ids, 2],
                  "loop_errors_m": self._geometry.loop_errors(positions, orientations)[ids],
                  "geometry_minimum_height_m": self._geometry.minimum_height(positions, orientations, self.scene.env_origins)[ids],
                  "episode_steps": self.episode_length_buf[ids], "hold_steps": self._hold_steps[ids],
                  "success": self._success[ids], "failure": self._failure[ids], "failure_reasons": self._failure_reasons[ids]}
        result = {key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value for key, value in values.items()}
        if tensors:
            return result
        tensor_keys = [key for key, value in result.items() if isinstance(value, torch.Tensor)]
        summary = {"schema_version": result["schema_version"], "version": SINGLE_POSE_VERSION,
                   "num_envs": len(ids), "pose_sha256": self.pose_sha256,
                   "reset_validation_statistics": dict(self.reset_validation_statistics),
                   "physics_statistics": self.physics_statistics,
                   "com_height_range_m": [float(result["com_height_m"].min()), float(result["com_height_m"].max())],
                   "maximum_loop_error_m": float(result["loop_errors_m"].max()),
                   "minimum_collision_height_m": float(result["geometry_minimum_height_m"].min()),
                   "env0": {key: result[key][0].tolist() for key in tensor_keys},
                   "joint_names": result["joint_names"], "body_names": result["body_names"]}
        return summary

    def check_workers(self):
        if self._writer is None:
            raise RuntimeError("单姿态日志已关闭")

    def rollout_barrier(self):
        self.check_workers()
        if self._rollout_steps == 0:
            return
        counts = self._rollout_episode_counts.cpu().tolist()
        statistics = self._metrics_stream.statistics
        statistics["written_rollouts"] += 1
        statistics["completed_episodes"] += counts[0]
        statistics["successful_episodes"] += counts[1]
        statistics["failed_episodes"] += counts[2]
        statistics["written_jsonl_records"] += 1
        denominator = self._rollout_steps * self.num_envs
        record = {"version": SINGLE_POSE_VERSION, "rollout": statistics["written_rollouts"],
                  "control_steps": statistics["control_steps"], "environments": self.num_envs,
                  "transitions": denominator, "completed_episodes": counts[0], "successes": counts[1], "failures": counts[2],
                  "episode_success_rate": None if counts[0] == 0 else counts[1] / counts[0],
                  "mean_episode_reward": None if counts[0] == 0 else float(self._rollout_episode_reward) / counts[0],
                  "mean_episode_length": None if counts[0] == 0 else float(self._rollout_episode_length) / counts[0],
                  "means": {key: float(value) / denominator for key, value in self._rollout_sums.items()},
                  "failure_counts": dict(zip(("loop_closure", "ground_penetration", "joint_limit", "excess_velocity", "timeout"),
                                              self._failure_counts.cpu().tolist())),
                  "statistics": dict(statistics)}
        self.last_rollout_record = record
        with (self._run_dir / "single_pose_metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        step = statistics["written_rollouts"]
        for key in ("episode_success_rate", "mean_episode_reward", "mean_episode_length", "successes", "failures"):
            if record[key] is not None:
                self._writer.add_scalar("Recovery/" + key, record[key], step)
        for name, value in record["means"].items():
            self._writer.add_scalar(("Reward/" + name[7:]) if name.startswith("reward/") else ("Physical/" + name), value, step)
        for name, value in record["failure_counts"].items():
            self._writer.add_scalar("Failure/" + name, value, step)
        self._writer.flush()
        self._rollout_sums.clear()
        self._rollout_steps = 0
        self._rollout_episode_counts.zero_()
        self._rollout_episode_reward.zero_()
        self._rollout_episode_length.zero_()
        self._failure_counts.zero_()

    def environment_state_dict(self):
        self.rollout_barrier()
        return {"version": SINGLE_POSE_VERSION, "pose_sha256": self.pose_sha256,
                "motor_transmission": self.motor_transmission,
                "transmission_geometry": None if self._mapped_geometry is None else self._mapped_geometry.identity,
                "num_envs": self.num_envs, "physical_state": self.readback_state(tensors=True),
                "stiffness": self._stiffness.cpu(), "damping": self._damping.cpu(),
                "effort_limits": self._effort_limits.cpu(), "friction": self._friction.cpu(),
                "statistics": dict(self._metrics_stream.statistics),
                "physics_statistics": self.physics_statistics,
                "reset_validation_statistics": dict(self.reset_validation_statistics),
                "history": self._history.flattened().detach().cpu().clone(),
                "actions": self._action.cpu().clone(), "previous_action": self._previous_action.cpu().clone(),
                "previous_previous_action": self._previous_previous_action.cpu().clone(),
                "parameter_rng_states": {name: generator.get_state().cpu() for name, generator in self._parameter_generators.items()}}

    def restore_environment_state(self, state):
        if (state["version"] != SINGLE_POSE_VERSION or state["pose_sha256"] != self.pose_sha256
                or state["num_envs"] != self.num_envs
                or state.get("motor_transmission", "none") != self.motor_transmission):
            raise ValueError("恢复环境状态的任务、初态或环境数量不同")
        for attr, key in (("_stiffness", "stiffness"), ("_damping", "damping"),
                          ("_effort_limits", "effort_limits"), ("_friction", "friction")):
            getattr(self, attr).copy_(state[key].to(self.device))
        self._apply_parameters()
        self._metrics_stream.statistics = dict(state["statistics"])
        self.reset_validation_statistics = dict(state["reset_validation_statistics"])
        for name, rng_state in state["parameter_rng_states"].items():
            self._parameter_generators[name].set_state(rng_state.cpu())
        # 恢复优化器后重新开始同一固定初态回合，避免把检查点记录当作额外训练转移。
        self.reset()

    def close(self):
        if getattr(self, "_writer", None) is not None:
            self.rollout_barrier()
            self._writer.close()
            self._writer = None
        super().close()


SinglePoseEnv = SinglePoseRecoveryEnv
