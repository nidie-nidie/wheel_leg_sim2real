from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from policy_switching.contracts import JOINTS, KNEE_LIMITS, REFERENCE, ROOT, digest, write_json

from .geometry import MechanismGeometry
from .randomization import SharedRandomization
from .physics_contract import default_physics_contract, validate_physics_contract, solver_readback
from university_reproduction.paths import project_path, read_config


ACCEPTED = ROOT / "policy_switching/artifacts/mit_velocity_adaptation_20261124_accepted"
ASSET_KEYS = {"fudan": "fudan_training_serial", "scut": "scut_training_closed_chain"}
ACTUAL_AXES = ("jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right")
SERIAL_BODIES = ("base_link", "jIO", "jOP", "jwheel_left", "jAG", "jGH", "jwheel_right")


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _values(value):
    return value.detach().cpu().tolist()


class SharedPhysicsBackend:
    physics_dt = .005
    control_dt = .02

    def __init__(self, arm, num_envs, device, seed, run_dir, *, record_guard_events=True, physics_contract=None):
        if arm not in ASSET_KEYS or type(num_envs) is not int or num_envs < 8 or num_envs % 8:
            raise ValueError("共同物理必须明确机构，并使用可被八整除的环境数")
        if type(record_guard_events) is not bool:
            raise TypeError("物理事件记录开关必须为bool")
        from policy_switching.training.sources import use_training_sources, WORKSPACE_PROFILE

        use_training_sources({"source_profile": WORKSPACE_PROFILE})
        import isaaclab.sim as sim_utils
        from recovery.randomized_multi_pose_env import build_randomized_multi_pose_cfg
        from policy_switching.standalone_state import _source_state, SEED_RUN

        self.arm, self.count, self.num_envs = arm, num_envs, num_envs
        self.device = torch.device(device)
        self.seed = int(seed)
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.control_steps, self.physics_steps = 0, 0
        self._closed = False
        self._parameter_sha = None
        self.record_guard_events = record_guard_events
        self._recorded_failures = set()
        self.physics_contract = validate_physics_contract(
            default_physics_contract() if physics_contract is None else physics_contract)
        self.loop_isolation_resets = 0
        self.loop_isolated_control_transitions = 0
        manifest_path = ROOT / "university_reproduction/asset_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for row in manifest["source_layers"]:
            if digest(project_path(row["path"])) != row["sha256"]:
                raise ValueError("原机器人来源层摘要改变")
        asset_row = manifest["variants"][ASSET_KEYS[arm]]
        self.asset_path = project_path(asset_row["asset_path"])
        if digest(self.asset_path) != asset_row["sha256"]:
            raise ValueError("机构副本摘要与资产清单不同")
        source_initial = json.loads((SEED_RUN / "initial_state.json").read_text(encoding="utf-8"))
        bank, self.standing_bank = _source_state(tuple(range(8)), source_initial["joint_names"], source_initial["body_names"])
        self._source_joint_names = tuple(source_initial["joint_names"])
        self._source_body_names = tuple(source_initial["body_names"])
        self.active_names = JOINTS if arm == "fudan" else ACTUAL_AXES
        expected_joints = JOINTS if arm == "fudan" else self._source_joint_names
        expected_bodies = SERIAL_BODIES if arm == "fudan" else self._source_body_names
        config = read_config(ACCEPTED / "recovery_config.json")
        config.update(num_envs=num_envs, seed=self.seed, device=str(device), motor_transmission="none",
                      run_dir=str(self.run_dir / "physics_runtime"))
        config["environment"].update(device=str(device), run_dir=config["run_dir"])
        cfg = build_randomized_multi_pose_cfg(config)
        cfg.sim.physx.solver_type = self.physics_contract["solver_type"]
        self._context_type = sim_utils.SimulationContext
        if self._context_type.instance() is not None:
            raise RuntimeError("共同物理后端必须独占SimulationContext")
        self.sim = self.scene = self.robot = self.contacts = None
        try:
            self.sim = self._context_type(cfg.sim)
            self._initialize(cfg, bank, expected_joints, expected_bodies, asset_row, manifest_path)
        except BaseException as error:
            # 已结束的初始化调用帧可能持有PhysX view；保留异常位置并释放这些引用。
            traceback.clear_frames(error.__traceback__)
            try:
                self.close()
            except BaseException as cleanup_error:
                error.add_note(f"共同物理初始化清理失败：{type(cleanup_error).__name__}: {cleanup_error}")
            raise

    def _initialize(self, cfg, bank, expected_joints, expected_bodies, asset_row, manifest_path):
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.utils import configclass
        from supermimic_isaac.mit_velocity_response import MitVelocityResponse

        arm, num_envs = self.arm, self.num_envs
        cfg.ground.spawn.func(cfg.ground.prim_path, cfg.ground.spawn, translation=cfg.ground.translation)
        robot_cfg = cfg.robot_cfg.copy()
        robot_cfg.prim_path = "{ENV_REGEX_NS}/Robot"
        robot_cfg.spawn.usd_path = str(self.asset_path)
        robot_cfg.init_state = ArticulationCfg.InitialStateCfg(
            pos=tuple(bank["root_link_pose_w"][0, :3] - bank["origin_w"][0]),
            rot=tuple(bank["root_link_pose_w"][0, 3:]),
            joint_pos={name: float(bank["joint_position"][0, self._source_joint_names.index(name)]) for name in expected_joints},
            joint_vel={".*": 0.})
        robot_cfg.actuators = {"software": ImplicitActuatorCfg(joint_names_expr=list(expected_joints),
            stiffness=0., damping=0., armature=0., friction=0., effort_limit_sim=18., velocity_limit_sim=1e6)}

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            robot = robot_cfg
            contacts = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", update_period=.005, history_length=1)

        self.scene = InteractiveScene(SceneCfg(num_envs=num_envs, env_spacing=cfg.scene.env_spacing, replicate_physics=True))
        self.scene.filter_collisions(global_prim_paths=[cfg.ground.prim_path])
        self.robot, self.contacts = self.scene["robot"], self.scene["contacts"]
        self.origins = self.scene.env_origins
        self.sim.reset()
        self.scene.update(.005)
        self._solver_readback = solver_readback(self, self.physics_contract)
        self.joint_names, self.body_names = tuple(self.robot.joint_names), tuple(self.robot.body_names)
        if set(self.joint_names) != set(expected_joints) or set(self.body_names) != set(expected_bodies):
            raise ValueError("导入PhysX的完整关节或刚体集合与机构合同不同")
        self.active_ids = [self.joint_names.index(name) for name in self.active_names]
        self.virtual_ids = [self.joint_names.index(name) for name in JOINTS]
        self.knee_ids = [self.joint_names.index(name) for name in ("jOP", "jGH")]
        self.wheel_body_ids = [self.body_names.index(name) for name in JOINTS[4:]]
        self.nonwheel_body_ids = [i for i, name in enumerate(self.body_names) if name not in JOINTS[4:]]
        self._contact_ids = [self.contacts.body_names.index(name) for name in self.body_names]
        self._base_id = self.body_names.index("base_link")
        self.geometry = MechanismGeometry(self.sim.stage, "/World/envs/env_0/Robot", self.body_names, self.device,
            collider_count=7 if arm == "fudan" else 14, loop_count=0 if arm == "fudan" else 4)
        base_colliders = [row for row in self.geometry.identity["colliders"] if row["body_name"] == "base_link"]
        lower = np.min([row["minimum_link_m"] for row in base_colliders], axis=0)
        upper = np.max([row["maximum_link_m"] for row in base_colliders], axis=0)
        self.randomization = SharedRandomization(num_envs, self.seed, (upper - lower) * .5, self.device)
        self.plan = self.randomization.plan(arm, self.body_names)
        self.randomization.apply(self.robot.root_physx_view, self.plan)
        self.effort_limits = self.randomization.effort_limits
        self.critic_context = self.randomization.critic_context
        self.weight = self.plan.masses.sum(-1).to(self.device) * 9.81
        self._task_com_local = self.randomization.task_com_local
        self._native_parameters()
        q_order = [self._source_joint_names.index(name) for name in self.joint_names]
        b_order = [self._source_body_names.index(name) for name in self.body_names]
        self._bank_q = torch.tensor(bank["joint_position"][:, q_order], device=self.device, dtype=torch.float32)
        self._bank_dq = torch.tensor(bank["joint_velocity"][:, q_order], device=self.device, dtype=torch.float32)
        root = bank["root_link_pose_w"].copy()
        offset = bank["root_com_position_w"] - root[:, :3]
        root[:, :3] -= bank["origin_w"]
        link_velocity = bank["root_com_velocity_w"] - np.cross(bank["root_angular_velocity_w"], offset)
        self._bank_root = torch.tensor(np.c_[root, link_velocity, bank["root_angular_velocity_w"]], device=self.device, dtype=torch.float32)
        body = bank["body_link_pose_w"][:, b_order].copy()
        body[..., :3] -= bank["origin_w"][:, None]
        self._bank_body = torch.tensor(body, device=self.device, dtype=torch.float32)
        self.action_reference_rad = self._bank_q[0, self.active_ids[:4]].clone()
        self.observation_reference_rad = torch.tensor(REFERENCE, device=self.device, dtype=torch.float32)
        self._signs = torch.tensor([1., 1., 1., 1., 1., -1.], device=self.device)
        self.response = MitVelocityResponse(num_envs, device=self.device)
        self.last_effort = torch.zeros((num_envs, 6), device=self.device)
        self.last_unclipped_effort = torch.zeros_like(self.last_effort)
        self._last_action = torch.zeros_like(self.last_effort)
        self._last_targets = torch.zeros_like(self.last_effort)
        self._last_input_valid = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self._reset_generation = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self._bank_selection = torch.full_like(self._reset_generation, -1)
        self._last_force_error = 0.
        self._transmission = None
        if arm == "scut":
            from policy_switching.training.mapped_control import TorchTransmissionGeometry

            self._transmission = TorchTransmissionGeometry(device=self.device)
        self._anchors()
        self.action_contract = {"action_schema": {"version": f"CommonMechanismActionV1/{arm}",
                "joint_names": list(self.active_names),
                "target_types": ["position_rad"] * 4 + ["velocity_rad_s"] * 2,
                "reference_rad": _values(self.action_reference_rad),
                "scales": [.35] * 4 + [25.] * 2},
            "axis_names": self.active_names, "target_types": ["position_rad"] * 4 + ["velocity_rad_s"] * 2,
            "action_reference_rad": _values(self.action_reference_rad),
            "observation_axis_names": JOINTS, "observation_reference_rad": REFERENCE.tolist(),
            "leg_action_scale_rad": .35, "wheel_action_scale_rad_s": 25., "wheel_signs": [1., -1.],
            "raw_action_clipped": False, "virtual_target_inverse": False, "jacobian_transpose_actuation": False,
            "pace_channel_roles": ACTUAL_AXES, "pace_binding": dict(zip(self.active_names, ACTUAL_AXES)),
            "serial_actuator_equivalent_approximation": arm == "fudan", "hardware_verified": False,
            "asset_sha256": asset_row["sha256"]}
        self._metadata = {"schema": "CommonMechanismBackendV1", "arm": arm, "num_envs": num_envs,
            "physics_dt": .005, "dt": .02, "decimation": 4, "physics_seed": self.seed,
            "action_contract": self.action_contract, "standing_bank": self.standing_bank,
            "asset": {"path": str(self.asset_path), "sha256": asset_row["sha256"]},
            "asset_manifest_sha256": digest(manifest_path), "geometry": self.geometry.identity,
            "pace_contract": self.response.contract(), "inertial_plan": self.plan.identity,
            "height_reference": "original_base_component_randomized_COM_as_shared_geometric_point",
            "velocity_frame": "world_link_twist_at_shared_point_to_USD_local_then_ControlFrameV1_once",
            "solver": self._solver_readback,
            "physics_contract": self.physics_contract,
            "transmission_geometry": None if self._transmission is None else self._transmission.identity}
        self.initial_pose_validation = self.reset(torch.arange(num_envs, device=self.device),
                                                 torch.arange(num_envs, device=self.device).remainder(8))
        first_audit = self.audit()
        self._parameter_sha = first_audit["parameters_sha256"]

    def _invalidate(self):
        for value in vars(self.robot.data).values():
            if hasattr(value, "timestamp"):
                value.timestamp = -1.
        self.robot.data._physics_sim_view.update_articulations_kinematic()

    def _native_parameters(self):
        armature = self.robot.data.joint_pos.new_zeros(self.robot.data.joint_pos.shape)
        armature[:, self.active_ids] = self.randomization.armature
        self.robot.write_joint_armature_to_sim(armature)
        zeros = torch.zeros_like(armature)
        self.robot.write_joint_friction_coefficient_to_sim(zeros, zeros, zeros)
        limits = torch.zeros_like(armature)
        limits[:, self.active_ids] = self.effort_limits
        self.robot.write_joint_effort_limit_to_sim(limits)
        self._expected_armature, self._expected_limits = armature, limits
        self._invalidate()

    def _anchors(self):
        from pxr import UsdPhysics
        from wheelleg_dreamwaq.kinematics.virtual_leg import load_usd_anchor_audit

        path = ROOT / "wheelleg_dreamwaq/artifacts/phase1_v4/usd-anchor-audit.json"
        if digest(path) != "6231c16a830401b46516880821d3e8c4225bf8d2963367619d0f7fbc9d69bb5f":
            raise ValueError("共同虚拟腿锚点来源摘要改变")
        audit = load_usd_anchor_audit(path)
        records = [audit["legs"][side][part] for part in ("hip", "wheel") for side in ("left", "right")]
        self._anchor_ids = [self.body_names.index(row["body_name"]) for row in records]
        self._anchor_offsets = torch.tensor([row["local_anchor_m"] for row in records], device=self.device)
        # 串联副本移除辅助驱动轴，几何锚点继续依附真实base构件与轮构件。
        for record in records:
            if self.arm == "scut" or record["body_name"] in JOINTS[4:]:
                joint = UsdPhysics.Joint(self.sim.stage.GetPrimAtPath("/World/envs/env_0/Robot/joints/" + record["joint_name"]))
                attr = (joint.GetLocalPos0Attr(), joint.GetLocalPos1Attr())[record["side"]]
                relation = (joint.GetBody0Rel(), joint.GetBody1Rel())[record["side"]].GetTargets()
                if len(relation) != 1 or relation[0].name != record["body_name"]:
                    raise ValueError("真实腿锚点所属刚体不同")
                np.testing.assert_allclose(list(attr.Get()), record["local_anchor_m"], atol=1e-6, rtol=0.)

    @property
    def contact_forces(self):
        return self.contacts.data.net_forces_w[:, self._contact_ids]

    @torch.inference_mode()
    def reset(self, ids, seed_ids):
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        selected = torch.as_tensor(seed_ids, device=self.device, dtype=torch.long)
        if ids.ndim != 1 or selected.shape != ids.shape or ids.unique().numel() != ids.numel():
            raise ValueError("重置必须提供不重复环境及配对bank索引")
        if (ids < 0).any() or (ids >= self.count).any() or (selected < 0).any() or (selected >= 8).any():
            raise ValueError("配对站立库或环境索引越界")
        if not len(ids):
            return {"environments": 0}
        q, dq = self._bank_q[selected], self._bank_dq[selected]
        root = self._bank_root[selected].clone()
        root[:, :3] += self.origins[ids]
        self.robot.reset(ids)
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids=ids)
        self.robot.write_root_link_velocity_to_sim(root[:, 7:], env_ids=ids)
        self.robot.write_joint_state_to_sim(q, dq, env_ids=ids)
        self.robot.set_joint_effort_target(torch.zeros_like(q), env_ids=ids)
        self.robot.write_data_to_sim()
        self.sim.forward()
        self._invalidate()
        data = self.robot.data
        expected = self._bank_body[selected]
        positions = expected[..., :3] + self.origins[ids, None]
        transforms = self.robot.root_physx_view.get_link_transforms()[ids]
        actual_q = transforms[:, :, [6, 3, 4, 5]].double()
        actual_p = transforms[:, :, :3]
        normalized_a = torch.nn.functional.normalize(actual_q, dim=-1)
        normalized_b = torch.nn.functional.normalize(expected[..., 3:].double(), dim=-1)
        angle = 2 * torch.acos((normalized_a * normalized_b).sum(-1).abs().clamp(0., 1.)).amax()
        position_error = (actual_p - positions).abs().amax()
        q_error = (data.joint_pos[ids] - q).abs().amax()
        dq_error = (data.joint_vel[ids] - dq).abs().amax()
        velocity_error = (data.root_link_state_w[ids, 7:] - root[:, 7:]).abs().amax()
        loops = self.geometry.loop_errors(actual_p, actual_q.float())
        minimum = self.geometry.minimum_height(actual_p, actual_q.float(), self.origins[ids])
        loop_max = float(loops.amax()) if self.geometry.loop_count else 0.
        report = {"environments": len(ids), "source_indices": _values(selected),
            "full_body_position_max_error_m": float(position_error), "full_body_angle_max_error_rad": float(angle),
            "joint_position_max_error_rad": float(q_error), "joint_velocity_max_error_rad_s": float(dq_error),
            "root_link_velocity_max_error": float(velocity_error), "maximum_loop_error_m": loop_max,
            "minimum_collision_height_m": float(minimum.amin()), "source_link_twist_preserved": True,
            "physics_advanced": False, "joint_count": len(self.joint_names), "body_count": len(self.body_names)}
        if (position_error > 1e-4 or angle > 1e-3 or q_error > 1e-4 or dq_error > 1e-4
                or velocity_error > 1e-4 or loop_max > .005 or minimum.amin() < -.001):
            write_json(self.run_dir / "reset_failure.json", report)
            raise ValueError("真实机构配对初态FK、速度、碰撞或闭合回读未通过")
        report["strict_passed"] = True
        report["thresholds"] = {"full_body_position_max_error_m": 1e-4,
            "full_body_angle_max_error_rad": 1e-3, "joint_position_max_error_rad": 1e-4,
            "joint_velocity_max_error_rad_s": 1e-4, "root_link_velocity_max_error": 1e-4,
            "maximum_loop_error_m": .005, "minimum_collision_height_m": -.001}
        self.response.prime(data.joint_pos[:, self.active_ids], ids)
        self.last_effort[ids] = 0.
        self.last_unclipped_effort[ids] = 0.
        self._last_action[ids] = 0.
        self._last_targets[ids, :4] = q[:, self.active_ids[:4]]
        self._last_targets[ids, 4:] = dq[:, self.active_ids[4:]]
        self._last_input_valid[ids] = False
        generation_before = self._reset_generation[ids].clone() if self.record_guard_events else None
        self._reset_generation[ids] += 1
        self._bank_selection[ids] = selected
        self.contacts.reset(ids)
        if self.record_guard_events:
            event = {"schema": "CommonMechanismResetEventV1", "control_step": self.control_steps,
                "physics_step": self.physics_steps, "environment_ids": _values(ids),
                "source_indices": _values(selected), "generation_before": _values(generation_before),
                "generation_after": _values(self._reset_generation[ids]),
                "initial_reset": bool((generation_before == 0).all()),
                "initial_environment_mask": _values(generation_before == 0), "validation": report}
            with (self.run_dir / "reset_events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        return report

    @torch.inference_mode()
    def state(self):
        from wheelleg_dreamwaq.schemas.frames import (quat_rotate_wxyz, quat_rotate_inverse_wxyz,
            transform_usd_vector_to_control, projected_gravity_from_quaternion)
        from wheelleg_dreamwaq.kinematics.virtual_leg import virtual_leg_from_body_vector

        data = self.robot.data
        q, dq = data.joint_pos[:, self.virtual_ids].clone(), data.joint_vel[:, self.virtual_ids].clone()
        position_residual, velocity_residual = q.new_zeros((self.count, 4)), q.new_zeros((self.count, 4))
        if self._transmission is not None:
            active_q, active_dq = data.joint_pos[:, self.active_ids], data.joint_vel[:, self.active_ids]
            virtual_q, jacobian = self._transmission.forward(active_q[:, :4])
            virtual_dq = torch.bmm(jacobian, active_dq[:, :4, None]).squeeze(-1)
            delta = virtual_q - q[:, :4]
            position_residual = torch.atan2(torch.sin(delta), torch.cos(delta))
            velocity_residual = virtual_dq - dq[:, :4]
            q[:, :4], dq[:, :4] = virtual_q, virtual_dq
        offset_w = quat_rotate_wxyz(data.root_link_quat_w, self._task_com_local)
        task_position = data.root_link_pos_w + offset_w
        task_velocity = data.root_link_lin_vel_w + torch.linalg.cross(data.root_link_ang_vel_w, offset_w, dim=-1)
        body_q = data.body_link_quat_w[:, self._anchor_ids]
        anchors = data.body_link_pos_w[:, self._anchor_ids] + quat_rotate_wxyz(body_q,
            self._anchor_offsets[None].expand(self.count, -1, -1))
        leg_vector = quat_rotate_inverse_wxyz(data.root_link_quat_w[:, None].expand(-1, 2, -1), anchors[:, 2:] - anchors[:, :2])
        result = {"joint_position": q * self._signs, "joint_velocity": dq * self._signs,
            "torque": self.last_effort * self._signs,
            "height": task_position[:, 2] - self.origins[:, 2],
            "linear_velocity": transform_usd_vector_to_control(quat_rotate_inverse_wxyz(data.root_link_quat_w, task_velocity)),
            "angular_velocity": transform_usd_vector_to_control(data.root_link_ang_vel_b),
            "projected_gravity": transform_usd_vector_to_control(projected_gravity_from_quaternion(data.root_link_quat_w)),
            "actual_knee_position": data.joint_pos[:, self.knee_ids],
            "phi0": virtual_leg_from_body_vector(leg_vector)[1],
            "task_com_position_w": task_position, "task_com_velocity_w": task_velocity,
            "aggregate_root_com_height_m": data.root_com_pos_w[:, 2] - self.origins[:, 2],
            "virtual_position_residual_rad": position_residual, "virtual_velocity_residual_rad_s": velocity_residual}
        if any(not torch.isfinite(value).all() for value in result.values()):
            torch.save(result, self.run_dir / "nonfinite_state.pt")
            raise FloatingPointError("共同真实状态包含非有限值")
        return result

    def _physics_values(self):
        data = self.robot.data
        return {"joint_position": data.joint_pos, "joint_velocity": data.joint_vel,
            "root_link_state_w": data.root_link_state_w,
            "body_link_position_w": data.body_link_pos_w,
            "body_link_quaternion_wxyz": data.body_link_quat_w,
            "body_com_velocity_w": data.body_com_vel_w,
            "contact_forces_w": self.contact_forces,
            "preceding_action": self._last_action, "preceding_targets": self._last_targets,
            "preceding_raw_effort_nm": self.last_unclipped_effort,
            "preceding_limited_effort_nm": self.last_effort,
            "preceding_input_valid": self._last_input_valid,
            "pace_steps": self.response.steps, "reset_generation": self._reset_generation,
            "bank_indices": self._bank_selection}

    def _event_state(self, values, ids):
        selected = {name: value[ids] for name, value in values.items()}
        positions, quaternions = selected["body_link_position_w"], selected["body_link_quaternion_wxyz"]
        selected["collider_minimum_heights_m"] = self.geometry.collider_minimum_heights(
            positions, quaternions, self.origins[ids])
        selected["loop_errors_m"] = self.geometry.loop_errors(positions, quaternions)
        return {name: value.detach().cpu() for name, value in selected.items()}

    def _record_guard_event(self, before, failures, inputs, peaks):
        if not self.record_guard_events:
            return
        ids = torch.stack(tuple(failures.values())).any(0).nonzero().flatten()
        if not len(ids):
            return
        directory = self.run_dir / "guard_events"
        directory.mkdir(exist_ok=True)
        path = directory / f"physics_{self.physics_steps:012d}.pt"
        counts = {name: int(mask.sum()) for name, mask in failures.items()}
        record = {"schema": "CommonMechanismGuardEventV1", "physics_step": self.physics_steps,
            "control_step": self.control_steps, "current_control_step": self.control_steps + 1,
            "substep_in_control": (self.physics_steps - 1) % 4 + 1,
            "simulation_time_s": float(self.sim.current_time), "physics_dt_s": self.physics_dt,
            "environment_ids": ids.detach().cpu(), "environment_origins_w": self.origins[ids].detach().cpu(),
            "failure_masks": {name: value[ids].detach().cpu() for name, value in failures.items()},
            "failure_counts": counts, "joint_names": self.joint_names, "body_names": self.body_names,
            "actual_axis_names": self.active_names, "parameters_sha256": self._parameter_sha,
            "geometry_sha256": self.geometry.identity["sha256"], "colliders": self.geometry.identity["colliders"],
            "before": {"physics_step": before["physics_step"], "simulation_time_s": before["simulation_time_s"],
                       **self._event_state(before["values"], ids)},
            "after": self._event_state(self._physics_values(), ids),
            "interval_input": {name: value[ids].detach().cpu() for name, value in inputs.items()},
            "peaks": {name: value[ids].detach().cpu() for name, value in peaks.items()},
            "evidence_scope": "triggering_environments_at_one_real_physics_interval",
            "physical_validity_accepted": False}
        with path.open("xb") as stream:
            torch.save(record, stream)
        with (directory / "index.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"schema": "CommonMechanismGuardEventIndexV1",
                "physics_step": self.physics_steps, "control_step": self.control_steps,
                "current_control_step": self.control_steps + 1, "file": path.name,
                "sha256": digest(path), "environment_ids": _values(ids),
                "reset_generation": _values(self._reset_generation[ids]),
                "failure_masks": {name: _values(value[ids]) for name, value in failures.items()},
                "failure_counts": counts,
                "bytes": path.stat().st_size}, ensure_ascii=False, allow_nan=False) + "\n")

    def _record_first_failures(self, failures, inputs, peaks):
        for name, failed in failures.items():
            if name in self._recorded_failures or not failed.any():
                continue
            ids = failed.nonzero().flatten()
            state = self._event_state(self._physics_values(), ids)
            record = {"schema": "CommonMechanismFirstGuardFailureV2", "failure": name,
                "physics_step": self.physics_steps, "control_step": self.control_steps,
                "environment_ids": ids.detach().cpu(), "joint_names": self.joint_names,
                "body_names": self.body_names, "actual_axis_names": self.active_names,
                **state, "effort_nm": self.last_effort[ids].detach().cpu(),
                "unclipped_effort_nm": self.last_unclipped_effort[ids].detach().cpu(),
                "minimum_collision_height_m": state["collider_minimum_heights_m"].amin(-1),
                **{key: value[ids].detach().cpu() for key, value in peaks.items()},
                "interval_input": {key: value[ids].detach().cpu() for key, value in inputs.items()},
                "evidence_scope": "selected_environment_rows_in_environment_ids_order",
                "physical_validity_accepted": False}
            with (self.run_dir / f"first_{name}_failure.pt").open("xb") as stream:
                torch.save(record, stream)
            self._recorded_failures.add(name)

    def _guard(self, before, inputs):
        data = self.robot.data
        values = (data.joint_pos, data.joint_vel, data.root_link_state_w, data.body_link_pos_w,
                  data.body_link_quat_w, data.body_com_vel_w, self.last_effort)
        if any(not torch.isfinite(value).all() for value in values):
            torch.save({"joint_pos": data.joint_pos, "joint_vel": data.joint_vel,
                        "root_link_state_w": data.root_link_state_w}, self.run_dir / "nonfinite_physics.pt")
            raise FloatingPointError("真实机构物理反馈包含非有限值")
        loops = self.geometry.loop_errors(data.body_link_pos_w, data.body_link_quat_w)
        loop = loops.amax(-1) if self.geometry.loop_count else data.joint_pos.new_zeros((self.count,))
        minimum = self.geometry.collider_minimum_heights(
            data.body_link_pos_w, data.body_link_quat_w, self.origins).amin(-1)
        bounds = data.joint_pos.new_tensor(KNEE_LIMITS)
        knees = data.joint_pos[:, self.knee_ids]
        linear = data.body_com_vel_w[..., :3].norm(dim=-1).amax(-1)
        angular = data.body_com_vel_w[..., 3:].norm(dim=-1).amax(-1)
        joint_speed = data.joint_vel.abs().amax(-1)
        knee_excess = torch.maximum(bounds[:, 0] - knees, knees - bounds[:, 1]).clamp_min(0.).amax(-1)
        failures = {"joint_limit": ((knees < bounds[:, 0] - .005) | (knees > bounds[:, 1] + .005)).any(-1),
            "penetration": minimum < -.01, "loop_closure": loop > .005,
            "excess_velocity": (linear > 50.) | (angular > 200.) | (joint_speed > 1000.)}
        peaks = {"maximum_knee_limit_excess_rad": knee_excess,
            "maximum_body_linear_speed_m_s": linear, "maximum_body_angular_speed_rad_s": angular,
            "maximum_joint_speed_rad_s": joint_speed}
        self._record_first_failures(failures, inputs, peaks)
        self._record_guard_event(before, failures, inputs, peaks)
        fatal = failures["loop_closure"] if self.physics_contract["loop_failure"] == "stop_run" else None
        if fatal is not None and fatal.any():
            counts = {"loop_closure": int(fatal.sum())}
            raise RuntimeError(f"真实机构物理保护停止：physics_step={self.physics_steps}，"
                f"current_control_step={self.control_steps + 1}，failures={counts}")
        return failures, loop, minimum, peaks

    def _record_loop_isolation(self, ids, inputs, peaks):
        directory = self.run_dir / "loop_isolation"
        directory.mkdir(exist_ok=True)
        path = directory / f"physics_{self.physics_steps:012d}.pt"
        record = {"schema": "UniversityLoopIsolationFaultV1", "physics_step": self.physics_steps,
            "control_step": self.control_steps + 1, "substep": (self.physics_steps - 1) % 4 + 1,
            "environment_ids": ids.detach().cpu(), "physics_contract": self.physics_contract,
            "parameters_sha256": self._parameter_sha, "geometry_sha256": self.geometry.identity["sha256"],
            "joint_names": self.joint_names, "body_names": self.body_names,
            "environment_origins_w": self.origins[ids].detach().cpu(),
            "state": self._event_state(self._physics_values(), ids),
            "interval_input": {name: value[ids].detach().cpu() for name, value in inputs.items()},
            "peaks": {name: value[ids].detach().cpu() for name, value in peaks.items()},
            "physical_validity_accepted": False, "saved_before_reset": True}
        with path.open("xb") as stream:
            torch.save(record, stream)
        return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest(path),
                "physics_step": self.physics_steps, "environment_ids": _values(ids)}

    def _isolate_loop_environments(self, ids, new_fault_record):
        # 子步隔离只重置物理状态，不消费上层任务的姿态随机数或回合统计。
        healthy = torch.ones(self.count, dtype=torch.bool, device=self.device)
        healthy[ids] = False
        before = {"q": self.robot.data.joint_pos[healthy].clone(),
            "dq": self.robot.data.joint_vel[healthy].clone(),
            "root": self.robot.data.root_link_state_w[healthy].clone(),
            "body_position": self.robot.data.body_link_pos_w[healthy].clone(),
            "body_quaternion": self.robot.data.body_link_quat_w[healthy].clone(),
            "body_velocity": self.robot.data.body_com_vel_w[healthy].clone(),
            "contacts": self.contact_forces[healthy].clone(),
            "pace_steps": self.response.steps[healthy].clone(),
            "pace_history": self.response.history[:, healthy].clone(),
            "pace_wheel": self.response.wheel_state[healthy].clone(),
            "actual_force": self.robot.root_physx_view.get_dof_actuation_forces()[healthy].clone(),
            "generation": self._reset_generation[healthy].clone()}
        selected = self._bank_selection[ids].clone()
        report = self.reset(ids, selected)
        if report.get("strict_passed") is not True or (self.response.steps[ids] != 0).any():
            raise RuntimeError("闭链子步隔离未通过严格物理重置或PACE清空检查")
        after = {"q": self.robot.data.joint_pos[healthy], "dq": self.robot.data.joint_vel[healthy],
            "root": self.robot.data.root_link_state_w[healthy], "pace_steps": self.response.steps[healthy],
            "body_position": self.robot.data.body_link_pos_w[healthy],
            "body_quaternion": self.robot.data.body_link_quat_w[healthy],
            "body_velocity": self.robot.data.body_com_vel_w[healthy], "contacts": self.contact_forces[healthy],
            "pace_history": self.response.history[:, healthy], "pace_wheel": self.response.wheel_state[healthy],
            "actual_force": self.robot.root_physx_view.get_dof_actuation_forces()[healthy],
            "generation": self._reset_generation[healthy]}
        for name in before:
            if not torch.equal(before[name], after[name]):
                torch.save({"before": before, "after": after, "ids": ids}, self.run_dir / "isolation_changed_healthy.pt")
                raise RuntimeError(f"闭链隔离改变健康环境：{name}")
        actual_force = self.robot.root_physx_view.get_dof_actuation_forces()[ids]
        if (actual_force != 0).any():
            raise RuntimeError("闭链隔离后的真实施力未归零")
        self.loop_isolation_resets += len(ids)
        event = {"schema": "UniversityLoopIsolationResetV1", "physics_step": self.physics_steps,
            "control_step": self.control_steps + 1, "environment_ids": _values(ids),
            "source_indices": _values(selected), "new_fault": new_fault_record,
            "healthy_environments_unchanged": True, "actual_force_zero": True,
            "pace_steps_zero": True, "validation": report}
        with (self.run_dir / "loop_isolation/index.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")

    @torch.inference_mode()
    def step(self, action):
        if (action.shape != (self.count, 6) or action.device != self.device
                or action.dtype != torch.float32 or not torch.isfinite(action).all()):
            raise ValueError("物理动作必须为同device的有限未裁剪float32[N,6]")
        targets = action.new_empty(action.shape)
        targets[:, :4] = self.action_reference_rad + .35 * action[:, :4]
        targets[:, 4:] = 25. * action[:, 4:] * self._signs[4:]
        failures = {name: torch.zeros(self.count, dtype=torch.bool, device=self.device)
                    for name in ("joint_limit", "penetration", "loop_closure", "excess_velocity")}
        maximum_loop, minimum_height, saturation, force_error = 0., float("inf"), 0., 0.
        peak_metrics = {name: 0. for name in ("maximum_knee_limit_excess_rad", "maximum_body_linear_speed_m_s",
            "maximum_body_angular_speed_rad_s", "maximum_joint_speed_rad_s")}
        steps_before = self.response.steps.clone()
        isolated = torch.zeros(self.count, dtype=torch.bool, device=self.device)
        isolation_before = self.loop_isolation_resets
        for _ in range(4):
            before = None
            if self.record_guard_events:
                before = {"physics_step": self.physics_steps, "simulation_time_s": float(self.sim.current_time),
                          "values": {name: value.clone() for name, value in self._physics_values().items()}}
            data = self.robot.data
            q, dq = data.joint_pos[:, self.active_ids], data.joint_vel[:, self.active_ids]
            response = self.response.compute(targets, q, dq)
            loss = self.randomization.dry_friction * torch.tanh(dq / .05) + self.randomization.viscous_friction * dq
            requested = response - loss
            effort = requested.clamp(-self.effort_limits, self.effort_limits)
            effort[isolated] = 0.
            if not torch.isfinite(effort).all() or not torch.isfinite(requested).all():
                raise FloatingPointError("PACE施力产生非有限值")
            self.last_unclipped_effort.copy_(requested)
            self.last_effort.copy_(effort)
            full = torch.zeros_like(data.joint_pos)
            full[:, self.active_ids] = effort
            self.robot.set_joint_effort_target(full)
            self.scene.write_data_to_sim()
            readback = self.robot.root_physx_view.get_dof_actuation_forces()
            current_error = float((readback - full).abs().amax())
            force_error = max(force_error, current_error)
            if current_error > 1e-5:
                torch.save({"requested": full, "physx": readback}, self.run_dir / "force_failure.pt")
                raise ValueError("真实PhysX施力缓冲与完整关节请求不同")
            self.sim.step(render=False)
            self.scene.update(.005)
            self.physics_steps += 1
            self._last_action.copy_(action)
            self._last_targets.copy_(targets)
            self._last_input_valid.fill_(True)
            inputs = {"action": action, "targets": targets, "pace_response_effort_nm": response,
                "friction_effort_nm": loss, "raw_effort_nm": requested, "limited_effort_nm": effort,
                "physx_actuation_effort_nm": readback[:, self.active_ids], "effort_limits_nm": self.effort_limits}
            current, loop, minimum, peaks = self._guard(before, inputs)
            del before
            for name in failures:
                failures[name] |= current[name]
            maximum_loop = max(maximum_loop, float(loop.amax()))
            minimum_height = min(minimum_height, float(minimum.amin()))
            for name, value in peaks.items():
                peak_metrics[name] = max(peak_metrics[name], float(value.amax()))
            saturation += float((effort.abs() >= self.effort_limits - 1e-5).float().mean()) / 4.
            if self.physics_contract["loop_failure"] != "stop_run":
                newly_isolated = current["loop_closure"] & ~isolated
                ids = newly_isolated.nonzero().flatten()
                fault_record = self._record_loop_isolation(ids, inputs, peaks) if len(ids) else None
                isolated |= current["loop_closure"]
                if isolated.any():
                    self._isolate_loop_environments(isolated.nonzero().flatten(), fault_record)
        if not torch.equal(self.response.steps[~isolated], (steps_before + 4)[~isolated]):
            raise ValueError("PACE时钟没有严格执行四个5ms子步")
        if (self.response.steps[isolated] != 0).any():
            raise ValueError("闭链隔离环境的PACE未在控制步末清空")
        self.loop_isolated_control_transitions += int(isolated.sum())
        self.control_steps += 1
        self._last_force_error = force_error
        state = self.state()
        result = {"failures": failures, "maximum_loop_error_m": maximum_loop,
            "minimum_collision_height_m": minimum_height, "motor_saturation_fraction": saturation,
            **peak_metrics,
            "force_submission_max_error_nm": force_error,
            "maximum_virtual_position_residual_rad": float(state["virtual_position_residual_rad"].abs().amax()),
            "maximum_virtual_velocity_residual_rad_s": float(state["virtual_velocity_residual_rad_s"].abs().amax())}
        if self.physics_contract["learning_invalid_on_loop"]:
            result.update(learning_valid=~isolated,
                          loop_isolation_resets=self.loop_isolation_resets - isolation_before)
        return result

    def metadata(self):
        return deepcopy(self._metadata)

    @torch.inference_mode()
    def audit(self):
        view = self.robot.root_physx_view
        inertial = self.randomization.validate(view, self.plan)
        solver = solver_readback(self, self.physics_contract)
        if solver != self._solver_readback:
            raise ValueError("真实求解器参数在运行期间发生改变")
        armature = view.get_dof_armatures().to(self.device)
        caps = view.get_dof_max_forces().to(self.device)
        torch.testing.assert_close(armature, self._expected_armature, atol=1e-8, rtol=0.)
        torch.testing.assert_close(caps, self._expected_limits, atol=1e-5, rtol=0.)
        native_friction = view.get_dof_friction_properties()
        if (native_friction != 0).any() or (view.get_dof_stiffnesses() != 0).any() or (view.get_dof_dampings() != 0).any():
            raise ValueError("原生PD和原生摩擦必须为零以避免重复施力")
        limits = view.get_dof_limits().to(self.device)
        for index, name in enumerate(self.joint_names):
            if name in ("jOP", "jGH"):
                expected = limits.new_tensor(KNEE_LIMITS[("jOP", "jGH").index(name)]).expand(self.count, -1)
                torch.testing.assert_close(limits[:, index], expected, atol=1e-6, rtol=0.)
            else:
                unbounded = torch.isneginf(limits[:, index, 0]) & torch.isposinf(limits[:, index, 1])
                maximum = torch.finfo(limits.dtype).max
                encoded = (limits[:, index, 0] == -maximum) & (limits[:, index, 1] == maximum)
                if not (unbounded | encoded).all():
                    raise ValueError(f"机构增加了未授权的关节限位：{name}")
        parameters = {"schema": "CommonMechanismPhysicalParametersV1", "arm": self.arm,
            "joint_names": self.joint_names, "body_names": self.body_names,
            "masses_kg": _values(view.get_masses()), "com_xyzw": _values(view.get_coms()),
            "inertias_kg_m2_column_major": _values(view.get_inertias()), "materials": _values(view.get_material_properties()),
            "armature_kg_m2": _values(armature), "effort_limits_nm": _values(caps),
            "native_stiffness": _values(view.get_dof_stiffnesses()), "native_damping": _values(view.get_dof_dampings()),
            "limits_rad": [[[float(x) if abs(float(x)) < 1e30 else None for x in bound] for bound in row] for row in limits.cpu()],
            "task_com_local": _values(self._task_com_local), "inertial_plan": self.plan.identity,
            "dry_friction_nm": _values(self.randomization.dry_friction),
            "viscous_friction_nm_s_per_rad": _values(self.randomization.viscous_friction),
            "critic_context": _values(self.critic_context), "action_contract": self.action_contract,
            "geometry": self.geometry.identity, "solver": solver,
            "physics_contract": self.physics_contract,
            "pace_model_sha256": self.response.contract()["model_sha256"]}
        sha = _identity(parameters)
        if self._parameter_sha is not None and self._parameter_sha != sha:
            raise ValueError("真实物理参数在运行期间发生改变")
        path = self.run_dir / f"physical_readback_{self.control_steps:08d}.json"
        write_json(path, {"parameters_sha256": sha, "parameters": parameters, "inertial_validation": inertial})
        return {"parameters_sha256": sha, "parameters_unchanged": True, "readback_path": str(path),
            "control_steps": self.control_steps, "physics_steps": self.physics_steps,
            "inertial_validation": inertial, "action_contract": self.action_contract}

    def close(self):
        if not self._closed:
            # 先释放场景实体，再清理SimulationContext，遵循Isaac Lab环境销毁顺序。
            self.robot = self.contacts = self.scene = None
            sim = self.sim if self.sim is not None else self._context_type.instance()
            if sim is not None:
                try:
                    sim.clear_all_callbacks()
                finally:
                    try:
                        # clear_instance先解除等待重新Play的停止回调，再结束时间线。
                        sim.clear_instance()
                    finally:
                        if not sim.has_gui():
                            sim.stop()
            self.sim = None
            self._closed = True
