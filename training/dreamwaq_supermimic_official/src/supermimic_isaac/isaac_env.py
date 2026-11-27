from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import omni.client
import omni.usd
import torch
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab.actuators import ImplicitActuator, ImplicitActuatorCfg
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz
from serial_leg_rl.tasks.standing.standing_env import StandingEnv
from serial_leg_rl.tasks.standing.standing_env_cfg import StandingEnvCfg
from wheelleg_dreamwaq.schemas.normalization import RawActionNormalizationV1
from pxr import Sdf, UsdUtils

from .contracts import (ACTION_PROCESSING, JOINT_NAMES, JOINT_WORLD_MODEL, SCHEMA_VERSION,
                        Snapshot, StepPacket, TaskMetadata,
                        canonical_hash, encode_physical_upper_limits, encode_soft_joint_limits,
                        require_finite_metadata)
from .scene_contract import apply_wheel_only_collision, validate_scene_geometry
from .baseline701 import (
    configured_leg_reference, create_randomization, nominal_effort_limits, profile_enabled, randomization_contract,
)
from .closed_chain_reset import ClosedChainReset
from .joint_seed import load_joint_seed
from .asset_profile import configured_asset_profile, profile_asset_path, profile_readback, solver_readback
from .physics_audit import audit_limited_physics, serial_episode_safety
from .control_profile import (SerialLegGeometry, configured_control_profile, control_contract,
                              control_drive_readback, control_joint_indices, control_joint_names,
                              validate_serial_geometry)
from .reward_physics import PhysicsReward
from .command_profile import CommandController, command_contract
from .heading import heading_metadata, heading_step, heading_yaw
from .pace_response import configured_actuator_profile, pace_contract, pace_model_path
from .task import TaskConfig, actor_observation, full_state_from_physics, joint_limit_termination, termination


def _cpu(value: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(value.detach().cpu().numpy())


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _asset_dependencies(path: Path) -> list:
    mdl_base = Path(os.environ["CARB_APP_PATH"]) / "mdl" / "core" / "Base"
    if mdl_base.as_posix() not in omni.client.get_default_search_paths():
        omni.client.add_default_search_path(mdl_base.as_posix())
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(path.as_posix()))
    if unresolved:
        raise FileNotFoundError(f"USD引用资源无法解析：{unresolved}")
    paths = {Path(layer.realPath).resolve() for layer in layers}
    paths.update(Path(str(asset)).resolve() for asset in assets)
    return sorted((p.name, _hash(p)) for p in paths)


@configclass
class OfficialStandingEnvCfg(StandingEnvCfg):
    baseline701 = False
    joint_world_model = False
    baseline701_profile: str | None = None
    leg_reference: tuple[float, float, float, float] | None = None
    heading_control: dict | None = None
    asset_profile: str | None = None
    control_profile: str | None = None
    actuator_profile: str | None = None
    single_observation_dim = 25
    observation_space = 125
    action_noise_model = None
    observation_noise_model = None


class _PhysicsEnv(StandingEnv):
    def _setup_scene(self):
        super()._setup_scene()
        if self.cfg.baseline701:
            apply_wheel_only_collision(omni.usd.get_context().get_stage())

    def __init__(self, cfg, commands: bool = False):
        torch._C._jit_set_texpr_fuser_enabled(False)
        if omni.usd.get_context().get_stage() is None:
            omni.usd.get_context().new_stage()
        super().__init__(cfg)
        self.geometry = validate_scene_geometry(omni.usd.get_context().get_stage(), self.num_envs,
                                                wheel_only=cfg.baseline701)
        self._base_contact_view = self.left_wheel_contact._physics_sim_view.create_rigid_contact_view(
            "/World/envs/env_*/Robot/base_link")
        if self._base_contact_view.sensor_count != self.num_envs:
            raise ValueError("底盘接触视图必须逐环境覆盖")
        self._base_body_view = self.left_wheel_contact._physics_sim_view.create_rigid_body_view(
            "/World/envs/env_*/Robot/base_link")
        for body, view in (("base_link", self._base_body_view),
                           ("jwheel_left", self.left_wheel_contact.body_physx_view),
                           ("jwheel_right", self.right_wheel_contact.body_physx_view)):
            expected = [f"/World/envs/env_{index}/Robot/{body}" for index in range(self.num_envs)]
            if list(view.prim_paths) != expected:
                raise ValueError(f"支撑力刚体视图环境顺序不一致：{body}")
        self.support_order_verified = True
        self._indices, names = self.robot.find_joints(list(JOINT_NAMES), preserve_order=True)
        if tuple(names) != JOINT_NAMES or len(self.robot.joint_names) != 26:
            raise ValueError("串腿完整关节名称与契约不符")
        self._control_state_indices = list(control_joint_indices(cfg.control_profile))
        self._control_joint_ids = [self._indices[index] for index in self._control_state_indices]
        if list(self._leg_joint_ids) != self._control_joint_ids[:4] or list(self._wheel_joint_ids) != self._control_joint_ids[4:]:
            raise ValueError("实际主动关节次序与控制配置不同")
        if cfg.control_profile is not None:
            self.serial_geometry = SerialLegGeometry.from_stage(
                omni.usd.get_context().get_stage(), "/World/envs/env_0/Robot")
        self._episode_id = torch.full((self.num_envs,), -1, dtype=torch.int64, device=self.device)
        self._generator = torch.Generator(device=self.device)
        self._task = None
        self._terminal = None
        self._before = None
        self._reward_action = torch.zeros_like(self.actions)
        self._reward_previous_action = torch.zeros_like(self.actions)
        self._reward_previous_previous_action = torch.zeros_like(self.actions)
        self._pending_raw_action = None
        self._q_reference = self.robot.data.default_joint_pos[0, self._indices].clone()
        if cfg.control_profile is not None:
            seed = load_joint_seed(Path(__file__).resolve().parents[3]
                                   / "wheelleg_dreamwaq/training/wheelleg_dreamwaq/assets/wheelleg.py")
            self._q_reference[:] = self._q_reference.new_tensor([seed[name] for name in JOINT_NAMES])
        if cfg.leg_reference is None:
            self._q_reference[:4] += self._q_reference.new_tensor([.48, -.48, .48, -.48])
        else:
            self._q_reference[self._control_state_indices[:4]] = self._q_reference.new_tensor(cfg.leg_reference)
        limits = self.robot.data.soft_joint_pos_limits[0, self._indices]
        reference, leg_limits = self._q_reference[self._control_state_indices[:4]], limits[self._control_state_indices[:4]]
        if ((reference < leg_limits[:, 0]) | (reference > leg_limits[:, 1])).any():
            raise ValueError("站立关节参考超出真实软限位")
        self._scale = limits.new_tensor([.35, .35, .35, .35, 25., -25.])
        self._offset = torch.cat((reference, limits.new_zeros(2)))
        self._friction = torch.ones((self.num_envs, 1), device=self.device)
        materials = self.robot.root_physx_view.get_material_properties().clone()
        materials[..., :2] = 1.
        self.robot.root_physx_view.set_material_properties(materials, torch.arange(self.num_envs))
        actual = self.robot.root_physx_view.get_material_properties()
        if not (actual[..., :2] == 1).all():
            raise ValueError("实际PhysX摩擦不符合任务定义")
        self.randomization = create_randomization(self) if cfg.baseline701 else None
        self._environment_reference = self._q_reference.repeat(self.num_envs, 1)
        if self.randomization is not None:
            self._environment_reference[:, self._control_state_indices[:4]] = self.randomization.q_reference
            self._friction[:, 0] = self.randomization.wheel_friction.to(self.device)
        self._command = self.actions.new_tensor([0., 0., .2]).expand(self.num_envs, 3).clone()
        self.command_controller = CommandController(self.num_envs, self.device) if commands else None
        self._heading_reference = torch.zeros(self.num_envs, device=self.device)
        self._heading_was_turning = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._heading_initialized = torch.zeros_like(self._heading_was_turning)
        self.reset_truth_max_error = 0.
        self.closed_chain_reset = ClosedChainReset(self)
        self._prime_pace()
        self._reset_joint_position = self.closed_chain_reset.project()
        self._prime_pace()
        if cfg.control_profile is not None:
            self.serial_geometry_check = validate_serial_geometry(self)
            self.control_readback = control_drive_readback(self)
        if self.cfg.asset_profile is not None:
            audit_limited_physics(self)
        self.reward_evaluator = PhysicsReward(self, omni.usd.get_context().get_stage())

    def _state(self) -> torch.Tensor:
        data = self.robot.data
        return full_state_from_physics(
            data.root_com_pos_w, data.root_quat_w, data.joint_pos[:, self._indices],
            data.root_com_lin_vel_w, data.root_ang_vel_w, data.joint_vel[:, self._indices],
            self.scene.env_origins).detach().clone()

    def _snapshot(self) -> Snapshot:
        state = self._state()
        if self.cfg.joint_world_model:
            torque, phi0 = self.reward_evaluator.auxiliary()
            state = torch.cat((state, torque, phi0), dim=-1)
        result = Snapshot(_cpu(state), _cpu(self._command), _cpu(self.actions),
                          _cpu(self._episode_id), _cpu(self.episode_length_buf.to(torch.int64)), _cpu(self._friction))
        result.validate(self.num_envs)
        return result

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._before = self._snapshot()
        if self._pending_raw_action is None:
            raise ValueError("真实物理步骤缺少原始策略动作")
        self._reward_previous_previous_action.copy_(self._reward_previous_action)
        self._reward_previous_action.copy_(self._reward_action)
        self._reward_action.copy_(self._pending_raw_action)
        self._pending_raw_action = None
        if not torch.isfinite(actions).all():
            raise FloatingPointError("真实动作包含非有限值")
        self.previous_actions.copy_(self.actions)
        self.actions.copy_(actions)
        offset = torch.cat((self._environment_reference[:, self._control_state_indices[:4]],
                            torch.zeros_like(actions[:, 4:])), dim=-1)
        command = actions * self._scale + offset
        self._leg_position_targets.copy_(command[:, :4])
        self._wheel_velocity_targets.copy_(command[:, 4:])

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self._leg_position_targets, joint_ids=self._leg_joint_ids)
        self.robot.set_joint_velocity_target(self._wheel_velocity_targets, joint_ids=self._wheel_joint_ids)

    def _prime_pace(self, env_ids=None):
        if self.cfg.actuator_profile is None:
            return
        from .pace_actuator import ProvisionalPaceActuator

        for name in ("legs", "wheels"):
            actuator = self.robot.actuators[name]
            if not isinstance(actuator, ProvisionalPaceActuator):
                raise TypeError("PACE配置缺少明确的显式执行器")
            actuator.prime(self.robot.data.joint_pos[:, actuator.joint_indices], env_ids=env_ids)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.asset_profile is not None:
            self.last_terminal_physics_audit = audit_limited_physics(
                self, allow_limit_termination=self._task.episode_safety is not None)
        if self._task.episode_safety is not None:
            self.terminal_leg_position_targets = self._leg_position_targets.detach().clone()
            self.terminal_wheel_velocity_targets = self._wheel_velocity_targets.detach().clone()
        if self.cfg.joint_world_model or self.cfg.actuator_profile is not None:
            self.reward_evaluator.capture_executed_torque()
        self._terminal = self._snapshot()
        state = torch.as_tensor(self._terminal.state, device=self.device)
        if getattr(self, "contact_logging", False):
            # 与terminal状态同时保存，防止自动重置后的接触值混入诊断。
            self.terminal_support_forces = torch.stack((
                self._base_contact_view.get_net_contact_forces(dt=self.physics_dt),
                self.left_wheel_contact.data.net_forces_w.sum(dim=1),
                self.right_wheel_contact.data.net_forces_w.sum(dim=1)), dim=1).detach().clone()
            magnitudes = self.terminal_support_forces.norm(dim=-1)
            forces = magnitudes[:, 1:]
            self.terminal_contact_diagnostic = {
                "wheel_contact_force_mean_n": forces.mean(0).tolist(),
                "wheel_contact_fraction_above_1n": (forces > 1.).float().mean(0).tolist(),
                "wheel_velocity_mean_rad_s": state[:, 43:45].mean(0).tolist(),
                "base_contact_force_mean_n": float(magnitudes[:, 0].mean()),
                "base_contact_fraction_above_1n": float((magnitudes[:, 0] > 1.).float().mean()),
                "base_contact_force_mean_xyz_n": self.terminal_support_forces[:, 0].mean(0).tolist()}
        ended = termination(state, self.episode_length_buf, self._task, soft=False)
        if self._task.episode_safety is not None:
            ids = torch.nonzero(joint_limit_termination(state, self._task), as_tuple=False).flatten().cpu().tolist()
            if ids != self.last_terminal_physics_audit["limit_terminated_environments"]:
                raise ValueError("限位终止状态与独立PhysX审计不符")
        return ended, self.episode_length_buf >= self._task.episode_steps

    def _get_rewards(self) -> torch.Tensor:
        reward, terms = self.reward_evaluator.evaluate(self.reset_terminated)
        # 保存终点独立副本，自动重置只清理下一回合历史。
        self._terminal_reward, self._terminal_reward_terms = _cpu(reward), _cpu(terms)
        if self.command_controller is not None:
            self._command.copy_(self.command_controller.advance())
        return reward

    def _get_observations(self) -> dict[str, torch.Tensor]:
        state = self._state()
        if self.cfg.heading_control is not None:
            if self.command_controller is None or not self._heading_initialized.all():
                raise ValueError("航向控制缺少源指令或真实重置初始状态")
            self._command, self._heading_reference, self._heading_was_turning = heading_step(
                state, self.command_controller.current(), self._heading_reference, self._heading_was_turning,
                **{key: self.cfg.heading_control[key] for key in ("kp", "kd", "max_yaw_rate")})
        observation = actor_observation(state, self._command, self.actions, self._task,
                                         reference=self._environment_reference[:, self._control_state_indices[:4]])
        return {"policy": observation.repeat(1, 5)}

    def _reset_idx(self, env_ids) -> None:
        ids = self.robot._ALL_INDICES if env_ids is None else torch.as_tensor(env_ids, dtype=torch.int64, device=self.device)
        super()._reset_idx(ids)
        self._reward_action[ids] = 0
        self._reward_previous_action[ids] = 0
        self._reward_previous_previous_action[ids] = 0
        if self.cfg.joint_world_model or self.cfg.actuator_profile is not None:
            self.reward_evaluator.reset_executed_torque(ids)
        count = len(ids)
        noise = torch.rand((count, 4), device=self.device, generator=self._generator) * 2 - 1
        zero = noise[:, 0] * 0
        quat = quat_from_euler_xyz(noise[:, 0] * .02, noise[:, 1] * .02, zero)
        com_offset = self.robot.data.com_pos_b[ids, 0]
        com_position = self.scene.env_origins[ids].clone()
        com_position[:, 2] += .21
        pose = torch.cat((com_position - quat_apply(quat, com_offset), quat), dim=-1)
        velocity = torch.zeros((count, 6), device=self.device)
        velocity[:, :2] = noise[:, 2:4] * .02
        if self.randomization is not None:
            velocity.copy_(self.randomization.sample_root_velocity(count))
        joints = self._reset_joint_position[ids]
        joint_vel = torch.zeros_like(joints)
        self.robot.write_root_pose_to_sim(pose, env_ids=ids)
        self.robot.write_root_velocity_to_sim(velocity, env_ids=ids)
        self.robot.write_joint_state_to_sim(joints, joint_vel, env_ids=ids)
        self.robot.data._root_com_state_w.timestamp = -1.
        # Isaac Lab0.54将COM位姿拆为独立缓存，写入重置状态后需要一并刷新。
        if hasattr(self.robot.data, "_root_com_pose_w"):
            self.robot.data._root_com_pose_w.timestamp = -1.
        if self.cfg.heading_control is not None:
            self._heading_reference[ids] = heading_yaw(self._state()[ids])
            self._heading_was_turning[ids] = False
            self._heading_initialized[ids] = True
        self.closed_chain_reset.validate(ids)
        self._leg_position_targets[ids] = self._environment_reference[ids][:, self._control_state_indices[:4]]
        self._wheel_velocity_targets[ids] = 0
        self.robot.set_joint_position_target(self._leg_position_targets[ids], joint_ids=self._leg_joint_ids, env_ids=ids)
        self.robot.set_joint_velocity_target(self._wheel_velocity_targets[ids], joint_ids=self._wheel_joint_ids, env_ids=ids)
        self._prime_pace(ids)
        self._episode_id[ids] += 1
        if self.command_controller is not None:
            self._command.copy_(self.command_controller.reset(ids))
        for name, actuator in self.robot.actuators.items():
            if self.cfg.actuator_profile is not None and name in ("legs", "wheels"):
                continue
            if self.cfg.baseline701:
                if not isinstance(actuator, ImplicitActuator):
                    raise TypeError("701配置必须使用无延迟隐式PD执行器")
                continue
            for field in ("positions_delay_buffer", "velocities_delay_buffer", "efforts_delay_buffer"):
                if (getattr(actuator, field).time_lags[ids] != 0).any():
                    raise ValueError("实际执行器延迟必须为0")
        truth = self.independent_truth()
        expected = self._state()
        error = float((truth[ids] - expected[ids]).abs().max())
        self.reset_truth_max_error = max(self.reset_truth_max_error, error)
        if error > 2e-5:
            raise ValueError(f"重置后PhysX独立回读不一致：{error}")
        if not torch.allclose(truth[ids, :3], self.scene.env_origins[ids] - self.scene.env_origins[ids] + truth.new_tensor([0, 0, .21]), atol=2e-5, rtol=0):
            raise ValueError("重置COM位置未达到指定局部参考")
        if self.cfg.asset_profile is not None:
            audit_limited_physics(self)

    def independent_truth(self) -> torch.Tensor:
        pose = self.robot.root_physx_view.get_root_transforms().clone()
        quat = pose[:, [6, 3, 4, 5]]
        position = pose[:, :3] + quat_apply(quat, self.robot.data.com_pos_b[:, 0])
        velocity = self.robot.root_physx_view.get_root_velocities()
        q = self.robot.root_physx_view.get_dof_positions()[:, self._indices]
        qd = self.robot.root_physx_view.get_dof_velocities()[:, self._indices]
        return torch.cat((position - self.scene.env_origins, quat, q, velocity[:, :3], velocity[:, 3:], qd), dim=-1)


class IsaacStandingEnv:
    def __init__(self, config: dict) -> None:
        baseline701 = profile_enabled(config)
        joint_world_model = (baseline701 and config.get("policy_update") == "world_model_bptt"
                             and config.get("train_world_model") is True)
        commands = "commands" in config
        if commands and (config["commands"] != command_contract()["version"]
                         or not (config.get("policy_update") == "real_ppo" or joint_world_model)):
            raise ValueError("多指令任务必须使用model_400指令及真实PPO或701联合BPTT")
        expected_task = {"physics_dt": .005, "decimation": 4, "episode_seconds": 8.,
                         "height_target": .2, "reset_com_height": .21, "height_threshold": .12,
                         "tilt_threshold": .65, "grace_steps": 25, "leg_scale": .35,
                         "wheel_scale": 25., "termination_softness": .05}
        if commands:
            expected_task["episode_seconds"] = 10.
        if baseline701:
            real_ppo = config.get("policy_update") == "real_ppo" and config.get("train_world_model") is False
            if not commands or not (real_ppo or joint_world_model):
                raise ValueError("701配置必须使用多指令真实PPO或显式启用世界模型的联合BPTT")
            expected_task.update(tilt_threshold=.8, grace_steps=10, min_base_height=.1, max_base_height=.4)
        if config.get("schema_version") != SCHEMA_VERSION or config.get("task") != expected_task:
            raise ValueError("仿真配置必须完整符合当前任务契约")
        cfg = OfficialStandingEnvCfg()
        cfg.baseline701 = baseline701
        cfg.joint_world_model = joint_world_model
        cfg.baseline701_profile = config.get("baseline701_profile")
        cfg.leg_reference = configured_leg_reference(config)
        cfg.heading_control = heading_metadata(config)
        cfg.asset_profile = configured_asset_profile(config)
        cfg.control_profile = configured_control_profile(config)
        cfg.actuator_profile = configured_actuator_profile(config)
        if cfg.control_profile is not None:
            if config.get("policy_update") != "real_ppo" or config.get("train_world_model") is not False:
                raise ValueError("串联驱动实验要求真实PPO且关闭世界模型")
            cfg.leg_joint_names = list(control_joint_names(cfg.control_profile)[:4])
            cfg.passive_joint_names = [name for name in JOINT_NAMES if name not in control_joint_names(cfg.control_profile)]
            cfg.scene.robot.actuators["legs"].joint_names_expr = cfg.leg_joint_names.copy()
            cfg.scene.robot.actuators["passive_joints"].joint_names_expr = cfg.passive_joint_names.copy()
        cfg.scene.num_envs = int(config["num_envs"])
        cfg.scene.robot.spawn.usd_path = str(Path(__file__).resolve().parents[2] / "assets/standing_robot.usda")
        if cfg.asset_profile is not None:
            profile_asset_path(cfg.asset_profile)
            cfg.scene.robot.spawn.usd_path = str(Path(__file__).resolve().parents[2] / "assets/limited_mass_robot.usda")
            cfg.sim.physx.solver_type = 0
            cfg.scene.robot.spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg(
                solver_position_iteration_count=96, solver_velocity_iteration_count=4)
        cfg.seed = int(config["seed"])
        cfg.sim.device = config.get("device", "cuda:0")
        cfg.sim.dt = .005
        cfg.decimation = 4
        cfg.episode_length_s = expected_task["episode_seconds"]
        for actuator in cfg.scene.robot.actuators.values():
            actuator.min_delay = actuator.max_delay = 0
        cfg.scene.robot.actuators["passive_joints"].stiffness = 0.
        cfg.scene.robot.actuators["passive_joints"].damping = 0.
        if baseline701:
            leg_effort, wheel_effort = nominal_effort_limits(cfg.baseline701_profile)
            for name, stiffness, damping in (("legs", 120., 4.), ("wheels", 0., .6), ("passive_joints", 0., .05)):
                original = cfg.scene.robot.actuators[name]
                effort = {"legs": leg_effort, "wheels": wheel_effort}.get(name, original.effort_limit)
                cfg.scene.robot.actuators[name] = ImplicitActuatorCfg(
                    joint_names_expr=original.joint_names_expr, stiffness=stiffness, damping=damping,
                    effort_limit_sim=effort, velocity_limit_sim=original.velocity_limit_sim,
                    armature=original.armature, friction=original.friction,
                )
        if cfg.control_profile is not None:
            passive = cfg.scene.robot.actuators["passive_joints"]
            passive.joint_names_expr = [name for name in cfg.passive_joint_names if name not in ("jIJ", "jAB")]
            cfg.scene.robot.actuators["undriven_hips"] = ImplicitActuatorCfg(
                joint_names_expr=["jIJ", "jAB"], stiffness=0., damping=0.,
                effort_limit_sim=passive.effort_limit_sim, velocity_limit_sim=passive.velocity_limit_sim,
                armature=passive.armature, friction=passive.friction)
        if cfg.actuator_profile is not None:
            from .pace_actuator import ProvisionalPaceActuatorCfg

            for name in ("legs", "wheels"):
                original = cfg.scene.robot.actuators[name]
                cfg.scene.robot.actuators[name] = ProvisionalPaceActuatorCfg(
                    joint_names_expr=original.joint_names_expr, stiffness=original.stiffness,
                    damping=original.damping, effort_limit=original.effort_limit_sim,
                    effort_limit_sim=original.effort_limit_sim,
                    velocity_limit_sim=original.velocity_limit_sim,
                    armature=original.armature, friction=original.friction)
        self.env = _PhysicsEnv(cfg, commands=commands)
        self.device = self.env.device
        self._metadata = self._build_metadata()
        self.env._task = TaskConfig(self._metadata, device=self.device)
        self._sequence = 0
        self._ready = False

    def _build_metadata(self) -> TaskMetadata:
        env, robot = self.env, self.env.robot
        base = Path(__file__).resolve().parents[3]
        dreamwaq = base / "wheelleg_dreamwaq" / "training" / "wheelleg_dreamwaq"
        source_files = [dreamwaq / "schemas" / "normalization.py", dreamwaq / "schemas" / "observation.py",
                        dreamwaq / "schemas" / "action.py", dreamwaq / "algorithms" / "dreamwaq" / "cenet.py",
                        dreamwaq / "algorithms" / "dreamwaq" / "actor_critic.py", Path(__file__).resolve(),
                        Path(__file__).with_name("task.py").resolve(),
                        Path(__file__).with_name("scene_contract.py").resolve(),
                        Path(__file__).with_name("closed_chain_reset.py").resolve(),
                        Path(__file__).with_name("joint_seed.py").resolve()]
        source_files += [Path(__file__).with_name(name) for name in
                         ("dreamwaq_reward.py", "reward_physics.py", "command_profile.py")]
        if env.randomization is not None:
            source_files += [Path(__file__).with_name("baseline701.py"),
                             dreamwaq / "tasks/direct/wheelleg_flat/randomization.py",
                             dreamwaq / "tasks/direct/wheelleg_flat/observations.py",
                             dreamwaq / "schemas/randomization.py"]
        source_files += [dreamwaq / name for name in ("schemas/frames.py", "kinematics/virtual_leg.py",
                         "tasks/direct/wheelleg_flat/rewards.py", "tasks/direct/wheelleg_flat/commands.py")]
        source_files += [Path(__file__).with_name("heading.py"), dreamwaq / "schemas/heading_control.py"]
        source_files.append(Path(__file__).with_name("control_profile.py"))
        if env.cfg.control_profile is not None:
            source_files.append(Path(__file__).with_name("serial_randomization.py"))
        if env.cfg.actuator_profile is not None:
            source_files += [Path(__file__).with_name("pace_response.py"),
                             Path(__file__).with_name("pace_actuator.py"), pace_model_path()]
        source_files.append(dreamwaq / "assets/wheelleg.py")
        if env.cfg.asset_profile is not None:
            source_files += [Path(__file__).with_name(name) for name in ("asset_profile.py", "physics_audit.py")]
        source_files += [base / "wheelleg_dreamwaq/artifacts/phase1_v4/usd-anchor-audit.json",
                         Path(__file__).resolve().parents[2] / "configs/reward_model400.json",
                         Path(__file__).resolve().parents[2] / "configs/commands_model400.json"]
        serial = base / "serial_leg_rl" / "source" / "serial_leg_rl" / "serial_leg_rl"
        source_files += [serial / name for name in ("tasks/standing/standing_env.py", "tasks/standing/standing_env_cfg.py",
                                                    "tasks/standing/terrain_cfg.py", "assets/local_terrain.py", "assets/wheel_leg_robot.py")]
        sources = {str(p.relative_to(base)).replace("\\", "/"): _hash(p) for p in source_files}
        physics = {"height_reference": "root_body_com", "target_com_height": .2, "reset_com_height": .21,
                   "height_error_threshold": .12, "tilt_threshold": .65, "grace_steps": 25,
                   "episode_steps": round(env.cfg.episode_length_s / .02),
                   "ground_friction": [1., 1.], "friction_combine": "multiply", "actuators": {},
                   "masses": _cpu(robot.root_physx_view.get_masses()[0]).tolist(),
                   "material_properties": _cpu(robot.root_physx_view.get_material_properties()[0]).tolist(),
                   "geometry": env.geometry, "reset": env.closed_chain_reset.contract(),
                   "real_reward": env.reward_evaluator.contract, "action_processing": dict(ACTION_PROCESSING)}
        if env.command_controller is not None:
            physics.update(commands=command_contract(), control_frame="ControlFrameV1")
        if env.randomization is not None:
            physics.update(baseline701_profile=env.cfg.baseline701_profile, min_base_height=.1, max_base_height=.4,
                           tilt_threshold=.8, grace_steps=10,
                           randomization=randomization_contract(env.randomization, env.cfg.baseline701_profile))
        if env.cfg.asset_profile is not None:
            physics["asset_profile"] = env.cfg.asset_profile
            physics["asset_readback"] = profile_readback(robot, env.cfg.asset_profile)
            physics["solver"] = solver_readback(env)
        if env.cfg.control_profile is not None:
            physics.update(control_profile=env.cfg.control_profile, control_mapping=control_contract(env.cfg.control_profile),
                           serial_geometry=env.serial_geometry.contract(), serial_geometry_check=env.serial_geometry_check,
                           control_readback=env.control_readback)
            physics["episode_safety"] = serial_episode_safety(
                env.cfg.control_profile, physics["asset_readback"]["passive_joint_limits_rad"])
        if env.cfg.joint_world_model:
            physics["joint_world_model"] = dict(JOINT_WORLD_MODEL)
        if env.cfg.heading_control is not None:
            physics["heading_control"] = dict(env.cfg.heading_control)
        if env.cfg.actuator_profile is not None:
            physics["actuator_profile"] = env.cfg.actuator_profile
            physics["pace_response"] = pace_contract(env.cfg.actuator_profile)
        for name, actuator in robot.actuators.items():
            physics["actuators"][name] = {}
            for key in ("stiffness", "damping", "effort_limit", "velocity_limit"):
                actual = _cpu(getattr(actuator, key)[0])
                path = f"metadata.physics.actuators.{name}.{key}"
                encoded = encode_physical_upper_limits(actual, path) if key in ("effort_limit", "velocity_limit") else actual.tolist()
                physics["actuators"][name][key] = encoded
            physics["actuators"][name]["delay"] = [0, 0]
            if env.cfg.actuator_profile is not None and name in ("legs", "wheels"):
                physics["actuators"][name]["delay"] = physics["pace_response"]["delay"]
                physics["actuators"][name]["model"] = type(actuator).__name__
                physics["actuators"][name]["is_implicit_model"] = actuator.is_implicit_model
        limits = robot.data.soft_joint_pos_limits[:, env._indices]
        if not torch.equal(limits, limits[:1].expand_as(limits)):
            raise ValueError("各环境关节限位必须相同")
        offsets = robot.data.com_pos_b[:, 0]
        if not torch.equal(offsets, offsets[:1].expand_as(offsets)):
            raise ValueError("各环境COM偏移必须相同")
        asset = Path(env.cfg.scene.robot.spawn.usd_path)
        physics["asset_dependencies"] = _asset_dependencies(asset)
        runtime = {"python": platform.python_version(), "torch": str(torch.__version__),
                   "cuda": torch.version.cuda, "isaaclab": importlib.metadata.version("isaaclab"),
                   "isaacsim": importlib.metadata.version("isaacsim"), "device": str(env.device),
                   "device_name": torch.cuda.get_device_name(env.device)}
        metadata = TaskMetadata(SCHEMA_VERSION, "", env.num_envs, list(JOINT_NAMES), .005, 4,
                                _cpu(env._scale).tolist(), _cpu(env._offset).tolist(),
                                [None] * 6, [None] * 6,
                                _cpu(env._q_reference).tolist(), encode_soft_joint_limits(_cpu(limits[0])),
                                _cpu(offsets[0]).tolist(), canonical_hash(physics["asset_dependencies"]),
                                {"schema_version": RawActionNormalizationV1.schema_version,
                                 **asdict(RawActionNormalizationV1())}, sources,
                                runtime, physics)
        require_finite_metadata(asdict(metadata))
        metadata = replace(metadata, task_signature=metadata.signature())
        metadata.validate()
        return metadata

    def metadata(self) -> TaskMetadata:
        return self._metadata

    def reset(self, seed: int) -> Snapshot:
        env = self.env
        env._episode_id.fill_(-1)
        env._generator.manual_seed(seed)
        if env.randomization is not None:
            env.randomization._generators["reset_velocity_rng"].manual_seed(seed)
        if env.command_controller is not None:
            env.command_controller.seed(seed)
        env.reset(seed=seed)
        # SDK reset会写入目标但不推进物理，重新预热以排除这次计算。
        env._prime_pace()
        self._sequence, self._ready = 0, True
        return env._snapshot()

    def step(self, action: np.ndarray | torch.Tensor, *, raw_action=None) -> StepPacket:
        if not self._ready:
            raise RuntimeError("必须先RESET真实仿真")
        value = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        raw = torch.as_tensor(action if raw_action is None else raw_action, dtype=torch.float32, device=self.device)
        if raw.shape != value.shape or value.shape != (self.env.num_envs, 6) or not torch.isfinite(raw).all():
            raise ValueError("原始动作形状或数值不合法")
        if not torch.equal(raw, value):
            raise ValueError("原始动作必须与仿真输入逐项相同")
        self.env._pending_raw_action = raw.detach().clone()
        _, _, terminated, truncated, _ = self.env.step(value)
        result = StepPacket(self._sequence, self.env._before, self.env._terminal,
                            self.env._snapshot(), _cpu(value), _cpu(terminated), _cpu(truncated),
                            _cpu(raw), self.env._terminal_reward, self.env._terminal_reward_terms)
        self.last_packet = result
        result.validate(self._metadata.num_envs)
        self._sequence += 1
        return result

    def close(self) -> None:
        env = self.env
        if env._is_closed:
            return
        simulation = env.sim
        env.close()
        simulation.stop()
        omni.usd.get_context().close_stage()
        simulation.app.update()
