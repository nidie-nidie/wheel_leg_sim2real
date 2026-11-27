from __future__ import annotations

import torch
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul

from agent_tasks.direct.wheelbipe.wheelbipe_V14.env import WheelbipeV14Env

from .roles import ACTIVE_AXES, ACTIVE_LEGS, WHEELS, resolve_roles
from .source_contract import state_bank, write_json


class RoleArticulation(Articulation):
    def find_joints(self, name_keys, joint_subset=None, preserve_order=False):
        available = self.joint_names if joint_subset is None else joint_subset
        names = resolve_roles(name_keys, available, kind="joint")
        return [available.index(name) for name in names], names

    def find_bodies(self, name_keys, preserve_order=False):
        names = resolve_roles(name_keys, self.body_names, kind="link")
        return [self.body_names.index(name) for name in names], names


class SCUTV14Adapter(WheelbipeV14Env):
    def __init__(self, cfg, render_mode=None, **kwargs):
        self.adapter_bank = state_bank()
        self.adapter_reset_audit = {}
        self.adapter_reset_audits = []
        self.adapter_monitor = None
        self.adapter_geometry = None
        super().__init__(cfg, render_mode, **kwargs)

    def _setup_scene(self):
        self.robot = RoleArticulation(self.cfg.robot_cfg)
        self.scene.articulations["robot"] = self.robot
        self.contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self.contact_sensor
        self.height_scanner = None
        if self._use_raycast_height():
            self.height_scanner = RayCaster(self.cfg.height_scanner)
            self.scene.sensors["height_scanner"] = self.height_scanner
        for name in ("right_wheel_height_scanner", "left_wheel_height_scanner", "dot_scanner"):
            config = getattr(self.cfg, name, None)
            enabled = name != "dot_scanner" or bool(getattr(self.cfg, "enable_scan_dot", False))
            sensor = RayCaster(config) if config is not None and enabled else None
            setattr(self, name, sensor)
            if sensor is not None:
                self.scene.sensors[name] = sensor
        self._set_play_height_scanner_debug_vis()
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(.75, .75, .75))
        light.func("/World/Light", light)

    def _get_left_right_leg_joint_pair_indices(self):
        return ([self.robot.joint_names.index(name) for name in ACTIVE_LEGS[:2]],
                [self.robot.joint_names.index(name) for name in ACTIVE_LEGS[2:]])

    def _find_contact_sensor_indices(self, body_names_expr):
        names = resolve_roles(body_names_expr, self.robot.body_names, kind="link")
        # 上游的全部腿部接触集合对应本车全部非轮部件。
        if "base_link" in names and len(names) > 1:
            names = [name for name in self.robot.body_names if name not in WHEELS]
        missing = set(names) - set(self.contact_sensor.body_names)
        if missing:
            raise ValueError(f"接触传感器缺少本车刚体：{sorted(missing)}")
        return sorted({self.contact_sensor.body_names.index(name) for name in names})

    def _get_material_indices(self, body_patterns):
        names = resolve_roles(body_patterns, self.robot.body_names, kind="link")
        return super()._get_material_indices(names)

    def _validate_v14_bookkeeping(self):
        if set(self.robot.joint_names) != set(self.adapter_bank["joint_names"]):
            raise ValueError("华工本车26关节身份不完整")
        if set(self.robot.body_names) != set(self.adapter_bank["body_names"]):
            raise ValueError("华工本车27刚体身份不完整")
        actual_order = tuple(self.robot.joint_names[i] for i in self._actuate_idx)
        if actual_order != ACTIVE_AXES or len(self._ordered_leg_joint_idx) != 26 or len(self._ordered_leg_body_idx) != 27:
            raise ValueError(f"本车动作/完整机构索引错误：{actual_order}")
        if self.use_spring or self._use_gimbal or self._spring_idx or self._gimbal_idx:
            raise ValueError("本车未安装弹簧和云台")

    def _custom_reset_random(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(ids) == 0:
            return
        if self.adapter_geometry is None:
            from policy_switching.linkage_comparison.geometry import SinglePoseGeometry

            self.adapter_geometry = SinglePoseGeometry(self.sim.stage, "/World/envs/env_0/Robot",
                self.robot.body_names, self.device, loop_joint_type="PhysicsSphericalJoint")
        records = self.adapter_bank["records"]
        samples = torch.randint(len(records), (len(ids),), device=self.device)
        def source_field(name):
            return torch.tensor([record[name] for record in records], device=self.device, dtype=torch.float32)[samples]

        source_q = source_field("joint_position")
        order = [self.adapter_bank["joint_names"].index(name) for name in self.robot.joint_names]
        body_order = [self.adapter_bank["body_names"].index(name) for name in self.robot.body_names]
        positions = source_q[:, order]
        velocities = torch.zeros_like(positions)
        source_root = source_field("root_link_pose_w")
        source_com = source_field("root_com_position_w")
        source_body = source_field("body_link_pose_w")[:, body_order]
        source_origin = source_field("origin_w")
        origins = self.scene.env_origins[ids]
        source_root[:, 3:] = torch.nn.functional.normalize(source_root[:, 3:], dim=-1)
        source_body[:, :, 3:] = torch.nn.functional.normalize(source_body[:, :, 3:], dim=-1)
        # 原reset事件提供随机增量，完整来源构型作为该增量的参考。
        randomized_root = self.robot.data.root_link_state_w[ids].clone()
        default_root = self.robot.data.default_root_state[ids]
        translation = randomized_root[:, :3] - default_root[:, :3] - origins
        local_rotation = quat_mul(quat_conjugate(default_root[:, 3:7]), randomized_root[:, 3:7])
        world_rotation = quat_mul(quat_mul(source_root[:, 3:], local_rotation), quat_conjugate(source_root[:, 3:]))
        reference = source_com - source_origin + origins + translation
        expected_root_position = reference + quat_apply(world_rotation, source_root[:, :3] - source_com)
        expected_root_quaternion = quat_mul(world_rotation, source_root[:, 3:])
        rotations = world_rotation[:, None].expand(-1, 27, -1)
        expected_position = reference[:, None] + quat_apply(rotations, source_body[:, :, :3] - source_com[:, None])
        expected_quaternion = quat_mul(rotations, source_body[:, :, 3:])
        before_minimum = self.adapter_geometry.minimum_height(expected_position, expected_quaternion, origins)
        lift = (float(self.cfg.adapter_reset_clearance_m) - before_minimum).clamp_min(0.).to(expected_position.dtype)
        expected_root_position[:, 2] += lift
        expected_position[:, :, 2] += lift[:, None]
        # 线速度使用COM定义；官方采样的世界角速度保持，内部关节速度清零。
        randomized_com_velocity = self.robot.data.root_com_vel_w[ids].clone()
        orientation_change = quat_mul(source_root[:, 3:], quat_conjugate(default_root[:, 3:7]))
        randomized_com_velocity[:, :3] = quat_apply(orientation_change, randomized_com_velocity[:, :3])
        self.robot.write_root_pose_to_sim(torch.cat((expected_root_position, expected_root_quaternion), -1), env_ids=ids)
        self.robot.write_root_com_velocity_to_sim(randomized_com_velocity, env_ids=ids)
        self.robot.write_joint_state_to_sim(positions, velocities, env_ids=ids)
        self.sim.forward()
        self._invalidate_robot_buffers()
        transforms = self.robot.root_physx_view.get_link_transforms()[ids]
        actual_position = transforms[:, :, :3].clone()
        actual_quaternion = transforms[:, :, [6, 3, 4, 5]].clone()
        angle_dot = (torch.nn.functional.normalize(actual_quaternion, dim=-1)
                     * torch.nn.functional.normalize(expected_quaternion, dim=-1)).sum(-1).abs().clamp(0., 1.)
        body_position_error = (actual_position - expected_position).abs().amax(-1)
        body_angle_error = 2. * torch.acos(angle_dot)
        q_error = (self.robot.data.joint_pos[ids] - positions).abs().amax(-1)
        minimum = self.adapter_geometry.minimum_height(actual_position, actual_quaternion, origins)
        loop = self.adapter_geometry.loop_errors(actual_position, actual_quaternion)
        audit = {"environment_ids": ids.detach().cpu().tolist(),
            "bank_indices": samples.detach().cpu().tolist(), "internal_joint_velocity": "all_zero",
            "root_reset": "official_random_increments_about_paired_source_COM", "q_all26_written": True,
            "source_rows": [records[index]["source_row"] for index in samples.cpu().tolist()],
            "body_names": self.robot.body_names, "joint_names": self.robot.joint_names,
            "reference_com_w_m": reference.cpu().tolist(), "translation_random_m": translation.cpu().tolist(),
            "local_random_rotation_wxyz": local_rotation.cpu().tolist(),
            "minimum_before_lift_m": before_minimum.cpu().tolist(), "upward_lift_m": lift.cpu().tolist(),
            "expected_body_position_w": expected_position.cpu().tolist(),
            "expected_body_quaternion_wxyz": expected_quaternion.cpu().tolist(),
            "physx_body_position_w": actual_position.cpu().tolist(),
            "physx_body_quaternion_wxyz": actual_quaternion.cpu().tolist(),
            "body_position_max_abs_error_m": body_position_error.cpu().tolist(),
            "body_angle_error_rad": body_angle_error.cpu().tolist(),
            "q_readback_max_error_rad": q_error.cpu().tolist(),
            "actual_loop_error_m": loop.cpu().tolist(), "actual_minimum_collision_height_m": minimum.cpu().tolist()}
        self.adapter_reset_audit = audit
        if len(self.adapter_reset_audits) < 16:
            self.adapter_reset_audits.append(audit)
        if self.cfg.adapter_output_directory is not None:
            directory = Path(self.cfg.adapter_output_directory)
            write_json(directory / "reset_readbacks.json", self.adapter_reset_audits)
        if (q_error.max() > 1e-4 or body_position_error.max() > 1e-4 or body_angle_error.max() > 1e-3
                or loop.max() > .005 or minimum.min() < -.001):
            if self.cfg.adapter_output_directory is not None:
                write_json(Path(self.cfg.adapter_output_directory) / "reset_failure.json", audit)
            raise ValueError("配对完整闭链重置未通过27刚体读回、闭合或净空核验")

    def _apply_action(self):
        if self.adapter_monitor is not None:
            self.adapter_monitor(self)
        return super()._apply_action()

    def _get_dones(self):
        if self.adapter_monitor is not None:
            self.adapter_monitor(self)
        return super()._get_dones()

    def _invalidate_robot_buffers(self):
        for value in vars(self.robot.data).values():
            if hasattr(value, "timestamp"):
                value.timestamp = -1.0

    def adapter_diagnostics(self):
        data = self.robot.data
        p, q = data.body_link_pos_w, data.body_link_quat_w
        ids = [self.robot.body_names.index(name) for name in ("jIO", "jIJ", "jAG", "jAB")]
        return {"root_link_height_m": data.root_link_pos_w[:, 2],
            "root_com_height_m": data.root_com_pos_w[:, 2],
            "hip_midpoint_height_m": p[:, ids, 2].mean(-1),
            "root_link_pose_wxyz": torch.cat((data.root_link_pos_w, data.root_link_quat_w), -1),
            "joint_position_rad": data.joint_pos, "joint_velocity_rad_s": data.joint_vel,
            "body_link_position_w": p, "body_link_quaternion_wxyz": q,
            "applied_torque_nm": data.applied_torque}
