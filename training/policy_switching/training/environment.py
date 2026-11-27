from __future__ import annotations

from collections import deque
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from policy_switching.contracts import JOINTS, KNEES, KNEE_LIMITS, NOMINAL_EFFORT, REFERENCE, digest, write_json
from policy_switching.standalone_state import _source_state
from .sources import (load_training_physics_source, require_training_source,
                      training_source_identity, use_training_sources)


def _numpy(value):
    return value.detach().cpu().numpy().copy()


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


class CommonWalkingEnvironment:
    def __init__(self, config, run_dir):
        use_training_sources(config)
        import recovery.randomized_multi_pose_env as source
        import recovery.single_pose_env as single
        from .reward_commands import CommandController, dependency_identity, reward_contract
        from .nonwheel_support_penalty import compute_nonwheel_support_penalty
        from wheelleg_dreamwaq.schemas.normalization import RawActionNormalizationV1
        from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.rewards import RawSplitStraightRewardWeights

        require_training_source(source)
        require_training_source(single)
        source_identity = training_source_identity(config)
        self.config, self.run_dir = deepcopy(config), Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.count = int(config["num_envs"])
        self.device = config["device"]
        self._closed = False
        self._started = False
        self.control_steps = 0
        self.physics_steps = 0
        self._recent_control_trace = deque(maxlen=32)
        self._current_substep_trace = []
        self._failure_kinds = ("joint_limit", "penetration", "loop_closure", "excess_velocity")
        self._first_failure_saved = set()
        self._failure_totals = {name: 0 for name in self._failure_kinds}
        self._physical_failure_total = 0
        self._failure_environment_steps = 0
        self.walking_dependencies = dependency_identity()
        self.reward_contract = reward_contract("serial_position.v1")
        original, recovery_identity = load_training_physics_source(config)
        original.update(num_envs=self.count, seed=int(config["seed"]), device=self.device,
                        run_dir=str(self.run_dir / "physics_runtime"))
        original["environment"].update(device=self.device, run_dir=original["run_dir"])
        cfg = source.build_randomized_multi_pose_cfg(original)
        self.direct = source.RandomizedMultiPoseRecoveryEnv(cfg)
        if (self.direct.step_dt != .02 or self.direct.cfg.sim.dt != .005
                or self.direct.cfg.decimation != 4):
            raise ValueError("共同训练必须保持5ms物理步、20ms控制步")
        self.single_source = single
        self.joint_names, self.body_names = tuple(self.direct.robot.joint_names), tuple(self.direct.robot.body_names)
        self.control_ids = [self.joint_names.index(name) for name in JOINTS]
        self.motor_transmission = config.get("motor_transmission", "none")
        self._mapped_controller = None
        self._mapped_geometry = None
        self._mapped_actual_ids = None
        self._mapped_virtual_ids = None
        self._mapped_actual_effort_limits = None
        self._last_mapped_full_effort = None
        self._pace_contract = None
        if self.motor_transmission != "none":
            if self.motor_transmission not in ("chassis_mapped_ideal", "chassis_mapped_legacy_pace", "chassis_mit_velocity"):
                raise ValueError(f"未知传动模式：{self.motor_transmission}")
            from .mapped_control import DEFAULT_GEOMETRY, TorchTransmissionGeometry
            from .mit_control import PROFILE, build_controller
            self._mapped_geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device=self.device)
            self._mapped_controller = build_controller(self._mapped_geometry, self.direct._stiffness,
                                                            self.direct._damping, self.direct._effort_limits,
                self.device, response_profile=config.get("mapped_response_profile", "legacy"), seed=config["seed"])
            if config.get("mapped_response_profile") == PROFILE:
                self._mapped_controller.install_physical_parameters(self.direct.robot)
            self._pace_contract = self._mapped_controller.response_contract()
            if config.get("mapped_response_profile") == PROFILE:
                if (self._mapped_geometry.identity["model_sha256"] != config.get("mapped_geometry_sha256")
                        or self._pace_contract["model_sha256"] != config.get("pace_model_sha256")):
                    raise ValueError("实际MIT控制加载的几何或PACE模型与配置摘要不同")
            self._mapped_actual_ids = [self.joint_names.index(name) for name in (
                "jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right")]
            self._mapped_virtual_ids = [self.joint_names.index(name) for name in JOINTS]
            self._mapped_actual_effort_limits = self.direct._effort_limits.clone()
            self._last_mapped_full_effort = torch.zeros(
                (self.count, len(self.joint_names)), device=self.device, dtype=torch.float32)
            native_limits = self.direct.robot.root_physx_view.get_dof_max_forces().clone()
            native_limits[:, self._mapped_actual_ids] = self._mapped_actual_effort_limits.to(native_limits.device)
            native_limits[:, self._mapped_virtual_ids[1]] = native_limits.new_tensor(0.)
            native_limits[:, self._mapped_virtual_ids[3]] = native_limits.new_tensor(0.)
            self.direct.robot.write_joint_effort_limit_to_sim(native_limits)
            for group in ("legs", "wheels"):
                self.direct.robot.actuators[group].stiffness.zero_()
                self.direct.robot.actuators[group].damping.zero_()
        self.knee_ids = [self.joint_names.index(name) for name in KNEES]
        self.contact_order = [self.direct.contacts.body_names.index(name) for name in self.body_names]
        self.wheel_body_ids = [self.body_names.index(name) for name in JOINTS[4:]]
        wheel_names = set(JOINTS[4:])
        self.nonwheel_body_ids = [index for index, name in enumerate(self.body_names)
                                  if name not in wheel_names]
        self.normalization = RawActionNormalizationV1()
        bank, self.bank_identity = _source_state(tuple(range(8)), self.joint_names, self.body_names)
        self.bank_q = torch.tensor(bank["joint_position"], device=self.device, dtype=torch.float32)
        self.bank_dq = torch.tensor(bank["joint_velocity"], device=self.device, dtype=torch.float32)
        root = bank["root_link_pose_w"].copy()
        offset = bank["root_com_position_w"] - root[:, :3]
        root[:, :3] -= bank["origin_w"]
        link_velocity = bank["root_com_velocity_w"] - np.cross(bank["root_angular_velocity_w"], offset)
        self.bank_root = torch.tensor(np.c_[root, link_velocity, bank["root_angular_velocity_w"]],
                                      device=self.device, dtype=torch.float32)
        body = bank["body_link_pose_w"].copy()
        body[..., :3] -= bank["origin_w"][:, None]
        self.bank_body = torch.tensor(body, device=self.device, dtype=torch.float32)
        self.pose_generator = torch.Generator(device=self.device).manual_seed(int(config["seed"]) + 1)
        self.commands = CommandController(self.count, self.device)
        self.commands.seed(int(config["seed"]) + 2)
        self.command = torch.zeros((self.count, 3), device=self.device)
        self.command[:, 2] = .2
        self.episode_step = torch.zeros(self.count, dtype=torch.long, device=self.device)
        self.seed_ids = torch.arange(self.count, device=self.device).remainder(8)
        self.weights = RawSplitStraightRewardWeights(**self.reward_contract["weights"])
        self._compute_nonwheel_support_penalty = compute_nonwheel_support_penalty
        self.reward_task = SimpleNamespace(serial_buffer_reward=True,
            reward_limit_control_indices=torch.tensor([1, 3], device=self.device),
            reward_joint_hard_limits=torch.tensor(KNEE_LIMITS, dtype=torch.float64, device=self.device))
        self._prepare_anchors()
        # 所有实际随机参数均由新训练种子创建，来源姿态不覆盖随机物理。
        self._constant_critic_context = self._critic_context()
        self.initial_pose_validation = self._reset(torch.arange(self.count, device=self.device), initial=True)
        self._parameter_sha = None
        initial_audit = self.audit()
        self._parameter_sha = initial_audit["parameters_sha256"]
        self._metadata = {"protocol": "common_walking_v1", "num_envs": self.count, "dt": .02,
            "physics_dt": .005, "decimation": 4, "frame_dim": 25, "critic_dim": 79,
            "velocity_target_dim": 3, "action_dim": 6, "parameters_sha256": self._parameter_sha,
            "train_world_model": False, "motor_transmission": self.motor_transmission,
            "mapped_response_profile": config.get("mapped_response_profile", "legacy"),
            "transmission_geometry": None if self._mapped_geometry is None else self._mapped_geometry.identity,
            "physics_seed": int(config["seed"]),
            "pose_seed": int(config["seed"]) + 1, "command_seed": int(config["seed"]) + 2,
            "pace_contract": self._pace_contract,
            "source": {"policies": source_identity, "recovery": recovery_identity,
                       "standing_bank": self.bank_identity, "walking_dependencies": self.walking_dependencies,
                       "implementation": {path.name: {"path": str(path), "sha256": digest(path)} for path in
                           (Path(__file__), Path(__file__).with_name("service.py"),
                            Path(__file__).with_name("reward_commands.py"),
                            Path(__file__).with_name("nonwheel_support_penalty.py"),
                            Path(__file__).parents[1] / "standalone_state.py")}},
            "reward_contract": self.reward_contract, "initial_pose_validation": self.initial_pose_validation,
            "reference": REFERENCE.tolist(), "observation_noise": False,
            "failure_statistics_scope": "current_physics_service_process_reset_on_resume",
            "resume_semantics": "reset_physics_at_update_boundary"}
        write_json(self.run_dir / "service_metadata.json", self._metadata)

    def _prepare_anchors(self):
        from pxr import UsdPhysics
        from wheelleg_dreamwaq.kinematics.virtual_leg import load_usd_anchor_audit
        from .reward_commands import ANCHOR_AUDIT

        audit = load_usd_anchor_audit(ANCHOR_AUDIT)
        records = [audit["legs"][side][part] for part in ("hip", "wheel") for side in ("left", "right")]
        body_ids, offsets = [], []
        for record in records:
            joint = UsdPhysics.Joint(self.direct.sim.stage.GetPrimAtPath(
                "/World/envs/env_0/Robot/joints/" + record["joint_name"]))
            if not joint or not joint.GetJointEnabledAttr().Get():
                raise ValueError("行走奖励虚拟腿锚点不存在或被禁用")
            relation = (joint.GetBody0Rel(), joint.GetBody1Rel())[record["side"]].GetTargets()
            local = (joint.GetLocalPos0Attr(), joint.GetLocalPos1Attr())[record["side"]].Get()
            if len(relation) != 1 or relation[0].name != record["body_name"]:
                raise ValueError("真实虚拟腿奖励锚点所属刚体不同")
            np.testing.assert_allclose(list(local), record["local_anchor_m"], atol=1e-6, rtol=0)
            body_ids.append(self.body_names.index(record["body_name"]))
            offsets.append(list(local))
        self.anchor_body_ids = body_ids
        self.anchor_offsets = torch.tensor(offsets, device=self.device)

    def _critic_context(self):
        from supermimic_isaac.asset_profile import ENTITY_MASSES_KG

        direct = self.direct
        entity_ids = [self.body_names.index(name) for name in ENTITY_MASSES_KG]
        kp_nominal = direct._stiffness.new_tensor([120., 120., 120., 120., 0., 0.])
        kd_nominal = direct._damping.new_tensor([4., 4., 4., 4., .6, .6])
        if self.config.get("mapped_response_profile") == "actual_mit_velocity_20261124":
            kp, kd = torch.zeros_like(direct._stiffness), torch.zeros_like(direct._damping)
        else:
            kp = torch.where(kp_nominal > 0., (direct._stiffness / kp_nominal.clamp_min(1.) - 1.) / .05, 0.)
            kd = (direct._damping / kd_nominal - 1.) / .05
        mass = direct._mass_scales[:, entity_ids].to(self.device)
        com = (direct._base_com_offsets / direct._base_com_bound).to(self.device, dtype=torch.float32)
        capability = (direct._effort_limits / direct._effort_limits.new_tensor(NOMINAL_EFFORT) - .975) / .025
        return torch.cat(((mass - 1.) / .2, com, kp, kd, capability, ((direct._friction - 1.) / .4)[:, None]), -1)

    @torch.inference_mode()
    def _reset(self, ids, *, initial=False):
        if not ids.numel():
            return {"environments": 0}
        selected = (ids.remainder(8) if initial else torch.randint(8, (len(ids),), device=self.device,
                                                                  generator=self.pose_generator))
        source = {"joint_names": list(self.joint_names), "joint_positions": self.bank_q[selected],
                  "joint_velocities": self.bank_dq[selected], "root_state_wxyz": self.bank_root[selected]}
        report = self.single_source.SinglePoseRecoveryEnv.set_restored_pose(self.direct, source, ids)
        self.direct._invalidate_com()
        actual = self.direct.robot.data
        expected = self.bank_body[selected]
        expected_position = expected[..., :3] + self.direct.scene.env_origins[ids, None]
        position_error = (actual.body_link_pos_w[ids] - expected_position).abs().amax()
        a = actual.body_link_quat_w[ids].double()
        b = expected[..., 3:].double()
        cosine = (a * b).sum(-1).abs() / (a.norm(dim=-1) * b.norm(dim=-1))
        angle_error = 2. * torch.acos(cosine.clamp(0., 1.)).amax()
        velocity_error = (actual.root_link_state_w[ids, 7:] - self.bank_root[selected, 7:]).abs().amax()
        if position_error > 1e-4 or angle_error > 1e-3 or velocity_error > 1e-4:
            self._fault("standing_seed_readback", {"env_ids": ids, "seed_ids": selected,
                "position_error_m": position_error, "angle_error_rad": angle_error,
                "root_link_velocity_error": velocity_error})
        self.seed_ids[ids] = selected
        self.episode_step[ids] = 0
        if self._mapped_controller is not None:
            # 传动历史必须从重置后的实际电机编码器状态开始。
            self._mapped_controller.prime(actual.joint_pos, self.joint_names, ids)
        fixed = self.command.new_zeros((len(ids), 3))
        fixed[:, 2] = .2
        self.commands.practice.reset(ids, fixed)
        self.command[ids] = fixed
        return {**report, "full_body_position_max_error_m": float(position_error),
                "full_body_angle_max_error_rad": float(angle_error),
                "root_link_velocity_max_error": float(velocity_error),
                "seed_counts": torch.bincount(selected, minlength=8).cpu().tolist(),
                "source_link_velocity_preserved": True, "target_com_recomputed_from_actual_parameters": True}

    @torch.inference_mode()
    def _policy_state(self):
        # mapped模式使用实际电机编码器，并转换到策略的虚拟关节坐标。
        state = self.direct._read_state()
        if self._mapped_geometry is None:
            return state
        full_position = self.direct.robot.data.joint_pos
        full_velocity = self.direct.robot.data.joint_vel
        motor_ids = [self.joint_names.index(name) for name in ("jIO", "jIJ", "jAG", "jAB")]
        qv, jacobian = self._mapped_geometry.forward(full_position[:, motor_ids])
        dqv = torch.bmm(jacobian, full_velocity[:, motor_ids].unsqueeze(-1)).squeeze(-1)
        wheel_ids = [self.joint_names.index(name) for name in ("jwheel_left", "jwheel_right")]
        converted = dict(state)
        converted["joint_position"] = state["joint_position"].clone()
        converted["joint_velocity"] = state["joint_velocity"].clone()
        converted["joint_position"][:, :4] = qv
        converted["joint_velocity"][:, :4] = dqv
        converted["joint_position"][:, 4:] = full_position[:, wheel_ids]
        converted["joint_velocity"][:, 4:] = full_velocity[:, wheel_ids]
        # The policy state keeps virtual positions, while torque features and
        # rewards must describe the effort actually sent to the physical motor
        # axes after their limits.
        converted["torque"] = self._mapped_controller.last_motor_effort.clone()
        return converted

    @torch.inference_mode()
    def _submit_mapped_effort(self, action):
        # 覆盖原生执行器的零力矩输出，提交完整26轴实际电机力矩。
        full_position = self.direct.robot.data.joint_pos
        full_velocity = self.direct.robot.data.joint_vel
        motor_effort = self._mapped_controller.compute(
            torch.as_tensor(action, device=self.device), full_position, full_velocity, self.joint_names)
        command = torch.zeros((self.count, len(self.joint_names)), device=self.device, dtype=torch.float32)
        motor_names = ("jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right")
        for column, joint_name in enumerate(motor_names):
            command[:, self.joint_names.index(joint_name)] = motor_effort[:, column]
        self.direct.robot.root_physx_view.set_dof_actuation_forces(command, self.direct.robot._ALL_INDICES)
        self._last_mapped_full_effort.copy_(command)
        getter = getattr(self.direct.robot.root_physx_view, "get_dof_actuation_forces", None)
        if getter is not None:
            readback = getter()
            if not torch.allclose(readback, command, atol=1e-5, rtol=0):
                self._fault("mapped_actuation_readback", {"expected": command, "actual": readback})

    def _physics_snapshot(self, reason, detail, env_ids=None):
        data = self.direct.robot.data
        ids = (torch.arange(self.count, device=self.device) if env_ids is None else env_ids)

        def selected(value):
            return value.detach().index_select(0, ids.to(value.device)).cpu().clone()

        def cpu(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().clone()
            if isinstance(value, dict):
                return {key: cpu(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [cpu(item) for item in value]
            return value

        def trace(rows):
            return [{key: selected(value) if isinstance(value, torch.Tensor) else value
                     for key, value in row.items()} for row in rows]

        return {"reason": reason, "control_steps": self.control_steps, "physics_steps": self.physics_steps,
            "environment_ids": ids.detach().cpu().clone(), "total_environments": self.count,
            "detail": cpu(detail), "joint_names": self.joint_names, "body_names": self.body_names,
            "joint_position": selected(data.joint_pos), "joint_velocity": selected(data.joint_vel),
            "root_link_state": selected(data.root_link_state_w),
            "body_link_position": selected(data.body_link_pos_w),
            "body_link_quaternion": selected(data.body_link_quat_w),
            "body_com_velocity_world": selected(data.body_com_vel_w),
            "root_com_position_world": selected(data.root_com_pos_w),
            "root_com_velocity_world": selected(data.root_com_lin_vel_w),
            "contact_force_world": selected(self.direct.contacts.data.net_forces_w[:, self.contact_order]),
            "actual_weight_n": selected(self.direct._weight),
            "actual_motor_capability_nm": selected(self.direct._effort_limits),
            "applied_torque_nm": selected(data.applied_torque),
            "env_origins_world": selected(self.direct.scene.env_origins),
            "episode_step": selected(self.episode_step), "source_pose_id": selected(self.seed_ids),
            "action": selected(self.direct._action),
            "previous_action": selected(self.direct._previous_action),
            "previous_previous_action": selected(self.direct._previous_previous_action),
            "trace_schema": "common_walking_physics_trace_v1",
            "trace_collider_names": [row["body_name"] for row in self.direct._geometry.identity["colliders"]],
            "trace_collider_paths": [row["path"] for row in self.direct._geometry.identity["colliders"]],
            "trace_contact_body_names": list(self.body_names),
            "recent_control_trace": trace(self._recent_control_trace),
            "current_substep_trace": trace(self._current_substep_trace)}

    def _fault(self, reason, detail):
        torch.save(self._physics_snapshot(reason, detail), self.run_dir / "physics_fault.pt")
        raise RuntimeError(f"共同训练物理异常已保存并停止：{reason}")

    def _save_first_failures(self, failures, detail):
        for name, mask in failures.items():
            if name in self._first_failure_saved or not mask.any():
                continue
            # 只在该类首次触发的实际物理子步保存，环境编号与全量失败掩码明确区分。
            ids = mask.nonzero().flatten()
            selected_detail = {key: value.index_select(0, ids.to(value.device))
                               for key, value in detail.items()}
            snapshot = self._physics_snapshot(name, selected_detail, ids)
            snapshot["failure_masks"] = {key: value.detach().cpu().clone() for key, value in failures.items()}
            snapshot["failure_masks_scope"] = "all_environments_at_this_physics_substep"
            destination = self.run_dir / f"first_{name}_failure.pt"
            if destination.exists():
                raise FileExistsError(f"首次物理失败现场已存在，不能覆盖：{destination}")
            temporary = destination.with_suffix(".pt.partial")
            torch.save(snapshot, temporary)
            temporary.replace(destination)
            self._first_failure_saved.add(name)

    def _record_physics_trace(self, loops, minimum):
        direct = self.direct
        measured = self._policy_state()
        forces = direct.contacts.data.net_forces_w[:, self.contact_order]
        if not torch.isfinite(forces).all():
            self._fault("nonfinite_contact_forces", {})
        upward = forces[..., 2].clamp_min(0.)
        wheel_upward = upward[:, self.wheel_body_ids]
        nonwheel = upward.sum(dim=1) - wheel_upward.sum(dim=1)
        tensors = {
            "episode_completed_steps_before_control": self.episode_step,
            "source_pose_id": self.seed_ids,
            "com_height_m": measured["height"],
            "tilt_rad": torch.acos((-measured["projected_gravity"][:, 2]).clamp(-1., 1.)),
            "minimum_collision_height_m": minimum,
            "loop_error_m": loops,
            "wheel_contact_upward_n": wheel_upward,
            "nonwheel_contact_upward_n": nonwheel,
            "weight_n": direct._weight,
            "nonwheel_weight_fraction": nonwheel / direct._weight,
            "raw_action": direct._action,
        }
        snapshot = {"completed_control_steps": self.control_steps, "physics_step": self.physics_steps,
                    "substep": (self.physics_steps - 1) % 4 + 1,
                    **{name: value.detach().clone() for name, value in tensors.items()}}
        self._current_substep_trace.append(snapshot)

    def _guard(self):
        direct, data = self.direct, self.direct.robot.data
        values = (data.joint_pos, data.joint_vel, data.root_link_state_w,
                  data.body_link_pos_w, data.body_link_quat_w, data.body_com_vel_w, data.applied_torque)
        if any(not torch.isfinite(value).all() for value in values):
            self._fault("nonfinite_physics", {})
        loops = direct._geometry.loop_errors(data.body_link_pos_w, data.body_link_quat_w)
        minimum = direct._geometry.minimum_height(data.body_link_pos_w, data.body_link_quat_w, direct.scene.env_origins)
        if not torch.isfinite(loops).all() or not torch.isfinite(minimum).all():
            self._fault("nonfinite_physical_geometry", {})
        self._record_physics_trace(loops, minimum)
        velocity = data.body_com_vel_w
        linear = velocity[..., :3].norm(dim=-1).amax(dim=1)
        angular = velocity[..., 3:].norm(dim=-1).amax(dim=1)
        joint_speed = data.joint_vel.abs().amax(dim=1)
        if self._mapped_controller is None:
            torque = data.applied_torque[:, self.control_ids]
            caps = direct._effort_limits
        else:
            torque = self._last_mapped_full_effort[:, self._mapped_actual_ids]
            caps = self._mapped_actual_effort_limits
        if (torque.abs() > caps + 1e-5).any():
            self._fault("motor_capability", {"torque": torque.detach().cpu(), "caps": caps.detach().cpu()})
        q = data.joint_pos[:, self.knee_ids]
        bounds = direct._joint_limits[:, self.knee_ids]
        failures = {
            "joint_limit": ((q < bounds[..., 0] - .005) | (q > bounds[..., 1] + .005)).any(dim=1),
            "penetration": minimum < -.01,
            "loop_closure": loops.amax(dim=1) > .005,
            "excess_velocity": (linear > 50.) | (angular > 200.) | (joint_speed > 1000.),
        }
        self._save_first_failures(failures, {"loops": loops, "minimum": minimum,
            "linear": linear, "angular": angular, "joint_speed": joint_speed})
        return failures, loops.amax(), minimum.amin(), (torque.abs() >= caps - 1e-5).float().mean()

    def _observation(self, state):
        from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.observations import PhysicalActorFieldsV1, normalize_actor_fields

        direct = self.direct
        fields = PhysicalActorFieldsV1(state["angular_velocity"], state["projected_gravity"], self.command,
            state["joint_position"][:, :4] - direct._q_reference, state["joint_velocity"], direct._action)
        frame = normalize_actor_fields(fields, self.normalization)
        velocity = self.normalization.normalize_root_linear_velocity(state["linear_velocity"])
        if self._mapped_controller is None:
            native_torque = direct.robot.data.applied_torque[:, self.control_ids] / direct._effort_limits
        else:
            native_torque = self._mapped_controller.last_motor_effort / self._mapped_actual_effort_limits
        critic = torch.cat((frame, velocity, ((state["height"] - .2) / .2)[:, None], native_torque,
                            self._constant_critic_context, (1. - self.episode_step.float() / 500.)[:, None],
                            direct._previous_action), -1)
        result = {"frame": frame, "critic": critic, "velocity_target": velocity}
        for name, value in result.items():
            if value.shape != (self.count, {"frame": 25, "critic": 79, "velocity_target": 3}[name]) or not torch.isfinite(value).all():
                raise ValueError(f"真实训练观测{name}维度或数值无效")
        return {name: _numpy(value) for name, value in result.items()}

    def _phi0(self):
        from wheelleg_dreamwaq.kinematics.virtual_leg import virtual_leg_from_body_vector
        from wheelleg_dreamwaq.schemas.frames import quat_rotate_wxyz, quat_rotate_inverse_wxyz

        data = self.direct.robot.data
        q = data.body_link_quat_w[:, self.anchor_body_ids]
        positions = data.body_link_pos_w[:, self.anchor_body_ids]
        world = positions + quat_rotate_wxyz(q, self.anchor_offsets.expand(self.count, -1, -1))
        vector = world[:, 2:] - world[:, :2]
        body = quat_rotate_inverse_wxyz(data.root_link_quat_w[:, None].expand(-1, 2, -1), vector)
        return virtual_leg_from_body_vector(body)[1]

    def metadata(self):
        return deepcopy(self._metadata)

    @torch.inference_mode()
    def reset(self):
        if self._closed or self._started:
            raise RuntimeError("训练服务仅在采集开始前接受一次显式reset；恢复需重新创建物理服务")
        self._reset(torch.arange(self.count, device=self.device), initial=True)
        self._started = True
        return {"observation": self._observation(self._policy_state())}

    @torch.inference_mode()
    def step(self, action):
        from .reward_commands import DreamWaQRewardState, evaluate_reward

        if not self._started or self._closed:
            raise RuntimeError("真实训练步必须位于reset之后且close之前")
        if not isinstance(action, np.ndarray) or action.dtype != np.float32 or action.shape != (self.count, 6) or not np.isfinite(action).all():
            raise ValueError("训练动作必须为float32[N,6]有限未裁剪Gaussian样本")
        direct = self.direct
        before_velocity = self._policy_state()["joint_velocity"].clone()
        direct._previous_previous_action.copy_(direct._previous_action)
        direct._previous_action.copy_(direct._action)
        direct._action.copy_(torch.as_tensor(action, device=self.device))
        direct._leg_targets.copy_(direct._q_reference + .35 * direct._action[:, :4])
        direct._wheel_targets.copy_(25. * direct._action[:, 4:])
        self._current_substep_trace = []
        failures = {name: torch.zeros(self.count, dtype=torch.bool, device=self.device)
                    for name in self._failure_kinds}
        maximum_loop, minimum_height, saturation = 0., math.inf, 0.
        for _ in range(4):
            direct.robot.set_joint_position_target(direct._leg_targets, joint_ids=direct._leg_ids)
            direct.robot.set_joint_velocity_target(direct._wheel_targets * direct._wheel_signs,
                                                  joint_ids=direct._wheel_ids)
            pace_before = {name: direct.robot.actuators[name].response.steps.clone() for name in ("legs", "wheels")}
            direct.scene.write_data_to_sim()
            if any(not torch.equal(direct.robot.actuators[name].response.steps, pace_before[name] + 1)
                   for name in pace_before):
                self._fault("pace_clock", {})
            if self._mapped_controller is not None:
                self._submit_mapped_effort(action)
            direct.sim.step(render=False)
            direct.scene.update(dt=.005)
            direct._sim_step_counter += 1
            self.physics_steps += 1
            current_failures, loops, lowest, saturated = self._guard()
            for name in self._failure_kinds:
                failures[name] |= current_failures[name]
            maximum_loop, minimum_height = max(maximum_loop, float(loops)), min(minimum_height, float(lowest))
            saturation += float(saturated) / 4.
        self._recent_control_trace.append(self._current_substep_trace[-1])
        self.control_steps += 1
        direct.common_step_counter += 1
        direct.episode_length_buf += 1
        self.episode_step += 1
        state = self._policy_state()
        height = state["height"]
        gravity = state["projected_gravity"]
        tilt = torch.acos((-gravity[:, 2]).clamp(-1., 1.))
        posture_bad = (self.episode_step >= 10) & ((height < .1) | (height > .4) | (tilt > .8))
        physical_failure = torch.stack(tuple(failures.values())).any(dim=0)
        terminated = physical_failure | posture_bad
        truncated = (self.episode_step >= int(self.config["episode_steps"])) & ~terminated
        reward_state = DreamWaQRewardState(state["linear_velocity"], state["angular_velocity"], gravity,
            height[:, None], state["joint_position"], state["joint_velocity"],
            (state["joint_velocity"] - before_velocity) / .02, state["torque"], direct._action,
            direct._previous_action, direct._previous_previous_action, self.command, self._phi0())
        reward, matrix = evaluate_reward(reward_state, terminated, self.weights, task=self.reward_task)
        # terminal仍属于刚执行动作的指令，先取监督与奖励，再推进指令或重置。
        terminal = self._observation(state)
        from supermimic_isaac.contracts import REWARD_TERM_NAMES

        terms = {name: _numpy(matrix[:, column]) for column, name in enumerate(REWARD_TERM_NAMES)}
        force = direct.contacts.data.net_forces_w[:, self.contact_order, 2].clamp_min(0.)
        wheels = force[:, self.wheel_body_ids]
        nonwheel = force[:, self.nonwheel_body_ids].sum(dim=1)
        nonwheel_penalty, nonwheel_fraction, nonwheel_gate = self._compute_nonwheel_support_penalty(
            nonwheel, direct._weight, height)
        reward = reward + nonwheel_penalty
        terms["nonwheel_support"] = _numpy(nonwheel_penalty)
        metrics = {"mean_com_height": float(height.mean()), "tilt_mean_rad": float(tilt.mean()),
            "xy_speed_mean_m_s": float(state["linear_velocity"][:, :2].norm(dim=-1).mean()),
            "wheel_support_fraction": float((wheels >= 1.).all(dim=1).float().mean()),
            "nonwheel_support_mean_n": float(nonwheel.mean()),
            "nonwheel_support_fraction_mean": float(nonwheel_fraction.mean()),
            "nonwheel_support_penalty_gate_mean": float(nonwheel_gate.mean()),
            "maximum_loop_error_m": maximum_loop,
            "minimum_collision_height_m": minimum_height, "motor_saturation_fraction": saturation,
            "posture_terminations": int(posture_bad.sum()),
            "time_truncations": int(truncated.sum()), "control_steps": self.control_steps,
            "physics_steps": self.physics_steps, "mean_step_reward": float(reward.mean()),
            "action_abs_max": float(np.abs(action).max()), "action_outside_unit_fraction": float((np.abs(action) > 1.).mean()),
            "world_model_training_enabled": False}
        # 统计范围是当前物理服务进程；恢复会重建进程，累计值从零开始。
        self._failure_environment_steps += self.count
        self._physical_failure_total += int(physical_failure.sum())
        for name, mask in failures.items():
            count = int(mask.sum())
            self._failure_totals[name] += count
            metrics[f"{name}_terminations"] = count
            metrics[f"cumulative_{name}_terminations"] = self._failure_totals[name]
            metrics[f"cumulative_{name}_failure_rate"] = self._failure_totals[name] / self._failure_environment_steps
        metrics.update(physical_failure_terminations=int(physical_failure.sum()),
            environment_control_steps=self.count,
            cumulative_physical_failure_terminations=self._physical_failure_total,
            cumulative_environment_control_steps=self._failure_environment_steps,
            cumulative_physical_failure_rate=self._physical_failure_total / self._failure_environment_steps)
        result = {"terminal": terminal, "reward": _numpy(reward), "terminated": _numpy(terminated),
                  "truncated": _numpy(truncated), "action": action.copy(), "reward_terms": terms, "metrics": metrics}
        done = terminated | truncated
        active = ~done
        beginning = active & (self.episode_step == int(self.config["warmup_steps"]))
        self.commands.practice.steps[active & (self.episode_step > int(self.config["warmup_steps"]))] += 1
        if beginning.any():
            self.commands.reset(beginning.nonzero().flatten())
        self.command.copy_(self.commands.current())
        self._reset(done.nonzero().flatten())
        result["observation"] = self._observation(self._policy_state())
        return result

    @torch.inference_mode()
    def audit(self):
        from policy_switching.contracts import check_limits

        direct, view = self.direct, self.direct.robot.root_physx_view
        direct.validate_inertial_parameters()
        limits = _numpy(view.get_dof_limits())
        check_limits(self.joint_names, limits)
        stiffness, damping = _numpy(view.get_dof_stiffnesses()), _numpy(view.get_dof_dampings())
        if np.any(stiffness != 0.) or np.any(damping != 0.):
            raise ValueError("共同物理原生PD必须始终为零")
        armature = _numpy(view.get_dof_armatures())
        motor_parameters = None
        if self.config.get("mapped_response_profile") == "actual_mit_velocity_20261124":
            motor_parameters = self._mapped_controller.validate_physical_parameters(direct.robot)
        else:
            expected_armature = np.full((self.count, 26), .005)
            expected_armature[:, self.control_ids] = .05
            np.testing.assert_allclose(armature, expected_armature, atol=1e-8, rtol=0)
        caps = _numpy(view.get_dof_max_forces())
        if self._mapped_controller is None:
            np.testing.assert_allclose(caps[:, self.control_ids], _numpy(direct._effort_limits), atol=1e-5, rtol=0)
        else:
            actual_ids = self._mapped_actual_ids
            virtual_ids = self._mapped_virtual_ids
            np.testing.assert_allclose(caps[:, actual_ids], _numpy(self._mapped_actual_effort_limits),
                                       atol=1e-5, rtol=0)
            np.testing.assert_allclose(caps[:, [virtual_ids[1], virtual_ids[3]]], 0., atol=1e-5, rtol=0)
        for group in ("legs", "wheels"):
            actuator = direct.robot.actuators[group]
            columns = [JOINTS.index(name) for name in actuator.joint_names]
            expected_stiffness = (torch.zeros_like(direct._stiffness) if self._mapped_controller is not None
                                  else direct._stiffness)
            expected_damping = (torch.zeros_like(direct._damping) if self._mapped_controller is not None
                                else direct._damping)
            for name, expected in (("stiffness", expected_stiffness), ("damping", expected_damping),
                                   ("effort_limit", direct._effort_limits),
                                   ("effort_limit_sim", direct._effort_limits)):
                torch.testing.assert_close(getattr(actuator, name), expected[:, columns], atol=1e-5, rtol=0)
        materials = _numpy(view.get_material_properties())
        np.testing.assert_allclose(materials[..., 0], np.broadcast_to(_numpy(direct._friction)[:, None], materials[..., 0].shape), atol=1e-6, rtol=0)
        np.testing.assert_allclose(materials[..., 1], materials[..., 0], atol=1e-6, rtol=0)
        native = {"joint_names": list(self.joint_names), "body_names": list(self.body_names),
            "masses_kg": _numpy(view.get_masses()).tolist(), "local_com_xyzw": _numpy(view.get_coms()).tolist(),
            "inertias_kg_m2": _numpy(view.get_inertias()).tolist(),
            "native_stiffness": stiffness.tolist(), "native_damping": damping.tolist(), "armature": armature.tolist(),
            "native_effort_limits": caps.tolist(),
            "software_stiffness": _numpy(direct._stiffness).tolist(),
            "software_damping": _numpy(direct._damping).tolist(), "software_effort_limits": _numpy(direct._effort_limits).tolist(),
            "material_properties": materials.tolist(),
            "limits": [[[float(value) if abs(value) != np.finfo(np.float32).max and np.isfinite(value) else None
                         for value in bounds] for bounds in row] for row in limits],
            "geometry": direct._geometry.identity, "solver": direct.solver_readback,
            "reference": _numpy(direct._q_reference).tolist()}
        if motor_parameters is not None:
            native["motor_parameters"] = motor_parameters
        identity = _sha(native)
        if getattr(self, "_parameter_sha", None) is not None and identity != self._parameter_sha:
            self._fault("physical_parameters_changed", {"expected_sha256": self._parameter_sha, "actual_sha256": identity})
        path = self.run_dir / f"physical_readback_{self.control_steps:08d}.json"
        write_json(path, {"parameters_sha256": identity, "parameters": native})
        return {"parameters_sha256": identity, "parameters_unchanged": True,
                "control_steps": self.control_steps, "physics_steps": self.physics_steps, "readback_path": str(path)}

    def close(self):
        if not self._closed:
            self.direct.close()
            self._closed = True
