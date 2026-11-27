from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from policy_switching.contracts import JOINTS, digest, write_json
from policy_switching.training.sources import use_training_sources, WORKSPACE_PROFILE

from .model import SOLVER, build_models, identity, load_case, matrix


PEAKS = ("maximum_knee_limit_excess_rad", "maximum_body_linear_speed_m_s",
         "maximum_body_angular_speed_rad_s", "maximum_joint_speed_rad_s")
FAILURES = ("loop_closure", "ground_penetration", "joint_limit", "excess_velocity", "mujoco_warning")


class Backend:
    physics_dt = .001
    control_dt = .02
    pace_dt = .005

    def __init__(self, case, output):
        use_training_sources({"source_profile": WORKSPACE_PROFILE})
        from supermimic_isaac.mit_velocity_response import MitVelocityResponse
        from policy_switching.training.mapped_control import TorchTransmissionGeometry
        from wheelleg_dreamwaq.kinematics.virtual_leg import load_usd_anchor_audit

        self.case, self.output = case, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.source = load_case(case)
        self.parameters = self.source["parameters"]
        self.count, self.device, self.arm = case["num_envs"], torch.device("cpu"), case["arm"]
        self.joint_names, self.body_names = self.source["joint_names"], self.source["body_names"]
        self.models, self.maps, self.manifest, self.geometry = build_models(case, self.source, self.output)
        self.data = [mujoco.MjData(model) for model in self.models]
        action_contract = self.parameters["action_contract"]
        self.action_reference_rad = torch.tensor(action_contract["action_reference_rad"], dtype=torch.float32)
        self.observation_reference_rad = torch.tensor(action_contract["observation_reference_rad"], dtype=torch.float32)
        self.active_columns = self.maps[0]["active_columns"]
        self.virtual_columns = np.array([self.joint_names.index(name) for name in JOINTS])
        self.knee_columns = np.array([self.joint_names.index(name) for name in ("jOP", "jGH")])
        self.wheel_columns = np.array([self.body_names.index(name) for name in JOINTS[4:]])
        self.nonwheel_columns = np.array([i for i, name in enumerate(self.body_names) if name not in JOINTS[4:]])
        self._signs = torch.tensor([1., 1., 1., 1., 1., -1.])
        selected = self.source["indices"]
        self._task_com_local = torch.tensor(np.asarray(self.parameters["task_com_local"])[selected], dtype=torch.float32)
        self.weight = torch.tensor(np.asarray(self.parameters["masses_kg"])[selected].sum(-1) * 9.81, dtype=torch.float32)
        self.effort_limits = torch.tensor(np.asarray(self.parameters["effort_limits_nm"])[selected][:, self.active_columns], dtype=torch.float32)
        self.dry = torch.tensor(np.asarray(self.parameters["dry_friction_nm"])[selected], dtype=torch.float32)
        self.viscous = torch.tensor(np.asarray(self.parameters["viscous_friction_nm_s_per_rad"])[selected], dtype=torch.float32)
        self.response = [MitVelocityResponse(1, device="cpu", physics_dt=.005) for _ in range(self.count)]
        if any(response.contract()["model_sha256"] != self.parameters["pace_model_sha256"] for response in self.response):
            raise ValueError("MuJoCo PACE模型与训练来源不同")
        self._transmission = TorchTransmissionGeometry(device="cpu") if self.arm == "scut" else None
        anchor_path = Path(__file__).resolve().parents[1] / "wheelleg_dreamwaq/artifacts/phase1_v4/usd-anchor-audit.json"
        if digest(anchor_path) != "6231c16a830401b46516880821d3e8c4225bf8d2963367619d0f7fbc9d69bb5f":
            raise ValueError("虚拟腿锚点来源不同")
        anchors = load_usd_anchor_audit(anchor_path)
        records = [anchors["legs"][side][part] for part in ("hip", "wheel") for side in ("left", "right")]
        self._anchor_ids = [self.body_names.index(row["body_name"]) for row in records]
        self._anchor_offsets = torch.tensor([row["local_anchor_m"] for row in records], dtype=torch.float32)
        self.control_steps, self.physics_steps = 0, 0
        self.per_environment_physics_steps = np.zeros(self.count, dtype=np.int64)
        self.contact_forces = torch.zeros((self.count, len(self.body_names), 3))
        self.last_effort = torch.zeros((self.count, 6))
        self.last_unclipped_effort = torch.zeros_like(self.last_effort)
        self._last_targets = torch.zeros_like(self.last_effort)
        self.failed = torch.zeros(self.count, dtype=torch.bool)
        self.evaluation_terminal, self._renderers = {}, {}
        self._closed = False
        self._restore()
        self._parameter_baseline = self._read_parameters()
        self._parameter_identity = identity(self._parameter_baseline)
        self._validate_parameters()
        self.initial_validation = self._validate_initial()
        write_json(self.output / "initial_validation.json", self.initial_validation)
        self.audit()

    def _restore(self):
        initial = self.source["initial"]
        for i, (model, data, mapping) in enumerate(zip(self.models, self.data, self.maps, strict=True)):
            free = mapping["free"]
            qadr, vadr = int(model.jnt_qposadr[free]), int(model.jnt_dofadr[free])
            root = initial["root_link_state_w"][i]
            data.qpos[qadr:qadr + 7] = root[:7]
            data.qpos[mapping["qadr"]] = initial["joint_position"][i]
            data.qvel[mapping["vadr"]] = initial["joint_velocity"][i]
            data.qvel[vadr:vadr + 3] = root[7:10]
            data.qvel[vadr + 3:vadr + 6] = matrix(root[3:7]).T @ root[10:13]
            data.ctrl.fill(0.)
            data.qfrc_applied.fill(0.)
            data.xfrc_applied.fill(0.)
            mujoco.mj_forward(model, data)
            self.response[i].prime(torch.tensor(data.qpos[mapping["active_qadr"]], dtype=torch.float32)[None])
        self._state_cache = None

    def _read_parameters(self):
        values = []
        for model, mapping in zip(self.models, self.maps, strict=True):
            bodies, joints, vadr = mapping["bodies"], mapping["joints"], mapping["vadr"]
            inertias = [matrix(model.body_iquat[body]) @ np.diag(model.body_inertia[body])
                        @ matrix(model.body_iquat[body]).T for body in bodies]
            values.append({"mass_kg": model.body_mass[bodies].tolist(), "com_local_m": model.body_ipos[bodies].tolist(),
                "inertia_link_kg_m2": np.asarray(inertias).tolist(), "armature_kg_m2": model.dof_armature[vadr].tolist(),
                "damping": model.dof_damping.tolist(), "frictionloss": model.dof_frictionloss.tolist(),
                "joint_limited": model.jnt_limited[joints].tolist(), "joint_range": model.jnt_range[joints].tolist(),
                "ctrlrange": model.actuator_ctrlrange.tolist(), "forcerange": model.actuator_forcerange.tolist(),
                "gear": model.actuator_gear.tolist(), "pair_friction": model.pair_friction.tolist(),
                "pair_solref": model.pair_solref.tolist(), "pair_solimp": model.pair_solimp.tolist(),
                "eq_data": model.eq_data.tolist(), "eq_solref": model.eq_solref.tolist(),
                "eq_solimp": model.eq_solimp.tolist(), "solver": int(model.opt.solver), "iterations": model.opt.iterations,
                "tolerance": model.opt.tolerance, "integrator": int(model.opt.integrator), "timestep": model.opt.timestep,
                "disableflags": int(model.opt.disableflags),
                "gravity": model.opt.gravity.tolist(), "body_parentid": model.body_parentid.tolist(),
                "body_pos": model.body_pos.tolist(), "body_quat": model.body_quat.tolist(),
                "jnt_pos": model.jnt_pos.tolist(), "jnt_axis": model.jnt_axis.tolist(),
                "actuator_trnid": model.actuator_trnid.tolist(), "geom_dataid": model.geom_dataid.tolist(),
                "mesh_vert_sha256": __import__("hashlib").sha256(model.mesh_vert.tobytes()).hexdigest()})
        return values

    def _validate_parameters(self):
        p = self.parameters
        for i, original in enumerate(self.source["indices"]):
            row = self._parameter_baseline[i]
            for key, expected in (("mass_kg", p["masses_kg"][original]), ("com_local_m", np.asarray(p["com_xyzw"])[original, :, :3]),
                    ("armature_kg_m2", p["armature_kg_m2"][original])):
                np.testing.assert_allclose(row[key], expected, atol=1e-10, rtol=0.)
            expected = np.asarray(p["inertias_kg_m2_column_major"])[original].reshape(-1, 3, 3).transpose(0, 2, 1)
            np.testing.assert_allclose(row["inertia_link_kg_m2"], expected, atol=1e-10, rtol=1e-6)
            if any(row["damping"]) or any(row["frictionloss"]):
                raise ValueError("原生阻尼或摩擦重复施加")
            for j, name in enumerate(self.joint_names):
                if bool(row["joint_limited"][j]) != (name in ("jOP", "jGH")):
                    raise ValueError("MuJoCo启用限位的轴不同")
                if name in ("jOP", "jGH"):
                    np.testing.assert_allclose(row["joint_range"][j], p["limits_rad"][original][j], atol=1e-10, rtol=0.)
            np.testing.assert_allclose(row["ctrlrange"], np.c_[-self.effort_limits[i].numpy(), self.effort_limits[i].numpy()], atol=1e-6, rtol=0.)
            if (row["solver"] != int(mujoco.mjtSolver.mjSOL_NEWTON) or row["iterations"] != 100
                    or row["tolerance"] != 1e-10 or row["integrator"] != int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
                    or row["timestep"] != .001 or row["gravity"] != [0., 0., -9.81]
                    or not row["disableflags"] & int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)):
                raise ValueError("MuJoCo实际求解器读回不同")

    def _validate_initial(self):
        initial = self.source["initial"]
        errors = []
        for i, (model, data, mapping) in enumerate(zip(self.models, self.data, self.maps, strict=True)):
            actual = np.c_[data.xpos[mapping["bodies"]], data.xquat[mapping["bodies"]]]
            expected = initial["source_body_pose"][i].copy()
            source_root = initial["source_root_pose"][i]
            current_root = initial["root_link_state_w"][i, :7]
            rotation = matrix(current_root[3:7]) @ matrix(source_root[3:7]).T
            expected[:, :3] = (expected[:, :3] - source_root[:3]) @ rotation.T + current_root[:3]
            expected_rotations = np.stack([rotation @ matrix(q) for q in expected[:, 3:]])
            actual_rotations = np.stack([matrix(q) for q in actual[:, 3:]])
            position_error = float(np.abs(actual[:, :3] - expected[:, :3]).max())
            rotation_error = float(np.abs(actual_rotations - expected_rotations).max())
            if position_error > 1e-4 or rotation_error > .002:
                np.savez(self.output / f"initial_fk_failure_{i}.npz", actual=actual, expected=expected,
                    expected_rotations=expected_rotations, joint_position=initial["joint_position"][i])
                raise ValueError(f"MuJoCo初始逐体FK不匹配：环境{i}，位置{position_error}，旋转{rotation_error}")
            reference_velocity = np.zeros((len(self.body_names), 6))
            buffer = np.zeros(6)
            for column, body_id in enumerate(mapping["bodies"]):
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, int(body_id), buffer, 0)
                reference_velocity[column] = buffer[[3, 4, 5, 0, 1, 2]]
            velocity_error = float(np.abs(self._body_velocities(i) - reference_velocity).max())
            np.testing.assert_allclose(self._body_velocities(i), reference_velocity, atol=1e-10, rtol=0.)
            loop, minimum = self._geometry(i)
            if loop > .005 or minimum < -.001:
                raise ValueError(f"MuJoCo配对初态物理无效：环境{i}，闭合{loop}，最低点{minimum}")
            errors.append({"environment": i, "body_position_max_error_m": position_error,
                           "body_rotation_matrix_max_error": rotation_error,
                           "body_velocity_object_api_max_error": velocity_error,
                           "initial_loop_error_m": loop, "initial_minimum_height_m": minimum})
        state = self.state()
        comparisons = {}
        for name in ("joint_position", "joint_velocity", "height", "linear_velocity", "angular_velocity", "projected_gravity", "actual_knee_position", "phi0"):
            actual, expected = state[name].numpy(), initial["state_" + name]
            error = float(np.max(np.abs(actual - expected)))
            tolerance = 1e-4 if name in ("phi0", "linear_velocity") else 1e-5
            if error > tolerance:
                np.savez(self.output / ("initial_state_failure_" + name + ".npz"), actual=actual, expected=expected)
                raise ValueError(f"MuJoCo初始{name}与封存Isaac不同：{error}")
            comparisons[name] = {"maximum_absolute_error": error, "absolute_tolerance": tolerance}
        return {"passed": True, "initial_source": self.source["source_directory"],
            "selected_environment_indices": self.source["indices"].tolist(), "full_joint_velocity_source": "frozen_pose_bank_or_standing_source_state",
            "root_velocity_semantics": "link_origin_world_linear_and_world_angular",
            "body_fk": errors, "state_comparisons": comparisons}

    def _body_velocities(self, index):
        model, data, mapping = self.models[index], self.data[index], self.maps[index]
        bodies = mapping["bodies"]
        spatial = data.cvel[bodies]
        offsets = data.xipos[bodies] - data.subtree_com[model.body_rootid[bodies]]
        return np.c_[spatial[:, 3:] + np.cross(spatial[:, :3], offsets), spatial[:, :3]]

    def _physical(self):
        rows = {name: [] for name in ("joint_position", "joint_velocity", "root_position", "root_quaternion", "root_linear_velocity",
            "root_angular_velocity", "root_com_position", "body_position", "body_quaternion")}
        for i, (model, data, mapping) in enumerate(zip(self.models, self.data, self.maps, strict=True)):
            base = mapping["base"]
            velocities = self._body_velocities(i)
            base_row = self.body_names.index("base_link")
            omega = velocities[base_row, 3:]
            link_velocity = velocities[base_row, :3] - np.cross(omega, data.xipos[base] - data.xpos[base])
            values = {"joint_position": data.qpos[mapping["qadr"]], "joint_velocity": data.qvel[mapping["vadr"]],
                "root_position": data.xpos[base], "root_quaternion": data.xquat[base], "root_linear_velocity": link_velocity,
                "root_angular_velocity": omega, "root_com_position": data.xipos[base],
                "body_position": data.xpos[mapping["bodies"]], "body_quaternion": data.xquat[mapping["bodies"]]}
            for name, value in values.items():
                rows[name].append(np.asarray(value).copy())
        return {name: torch.tensor(np.stack(values), dtype=torch.float32) for name, values in rows.items()}

    @torch.inference_mode()
    def state(self):
        from wheelleg_dreamwaq.schemas.frames import (quat_rotate_wxyz, quat_rotate_inverse_wxyz,
            transform_usd_vector_to_control, projected_gravity_from_quaternion)
        from wheelleg_dreamwaq.kinematics.virtual_leg import virtual_leg_from_body_vector

        p = self._physical()
        q, dq = p["joint_position"][:, self.virtual_columns].clone(), p["joint_velocity"][:, self.virtual_columns].clone()
        position_residual, velocity_residual = torch.zeros((self.count, 4)), torch.zeros((self.count, 4))
        healthy = ~self.failed
        if self._transmission is not None:
            for index in healthy.nonzero().flatten().tolist():
                active_q = p["joint_position"][index:index + 1, self.active_columns]
                active_dq = p["joint_velocity"][index:index + 1, self.active_columns]
                virtual_q, jacobian = self._transmission.forward(active_q[:, :4])
                virtual_dq = torch.bmm(jacobian, active_dq[:, :4, None]).squeeze(-1)
                delta = virtual_q - q[index:index + 1, :4]
                position_residual[index] = torch.atan2(torch.sin(delta), torch.cos(delta))[0]
                velocity_residual[index] = virtual_dq[0] - dq[index, :4]
                q[index, :4], dq[index, :4] = virtual_q[0], virtual_dq[0]
        offset = quat_rotate_wxyz(p["root_quaternion"], self._task_com_local)
        task_position = p["root_position"] + offset
        task_velocity = p["root_linear_velocity"] + torch.linalg.cross(p["root_angular_velocity"], offset, dim=-1)
        anchors = p["body_position"][:, self._anchor_ids] + quat_rotate_wxyz(p["body_quaternion"][:, self._anchor_ids],
            self._anchor_offsets[None].expand(self.count, -1, -1))
        leg_vector = quat_rotate_inverse_wxyz(p["root_quaternion"][:, None].expand(-1, 2, -1), anchors[:, 2:] - anchors[:, :2])
        state = {"joint_position": q * self._signs, "joint_velocity": dq * self._signs,
            "torque": self.last_effort * self._signs, "height": task_position[:, 2],
            "linear_velocity": transform_usd_vector_to_control(quat_rotate_inverse_wxyz(p["root_quaternion"], task_velocity)),
            "angular_velocity": transform_usd_vector_to_control(quat_rotate_inverse_wxyz(p["root_quaternion"], p["root_angular_velocity"])),
            "projected_gravity": transform_usd_vector_to_control(projected_gravity_from_quaternion(p["root_quaternion"])),
            "actual_knee_position": p["joint_position"][:, self.knee_columns],
            "phi0": torch.cat([virtual_leg_from_body_vector(row[None])[1] for row in leg_vector]),
            "task_com_position_w": task_position, "task_com_velocity_w": task_velocity,
            "aggregate_root_com_height_m": p["root_com_position"][:, 2],
            "virtual_position_residual_rad": position_residual, "virtual_velocity_residual_rad_s": velocity_residual}
        if self._state_cache is not None and self.failed.any():
            # 失效实例的策略输入冻结在其最后一个有效状态；原始终点独立保存。
            for key in state:
                state[key][self.failed] = self._state_cache[key][self.failed]
        if any(not torch.isfinite(value).all() for value in state.values()):
            torch.save({"physical": p, "state": state}, self.output / "nonfinite_state.pt")
            raise FloatingPointError("MuJoCo策略状态包含非有限数值")
        self._state_cache = {name: value.clone() for name, value in state.items()}
        return state

    def measurements(self):
        state = self.state()
        forces = self.contact_forces[..., 2].clamp_min(0.)
        wheel = forces[:, self.wheel_columns] >= 1.
        nonwheel = forces[:, self.nonwheel_columns].sum(-1) / self.weight
        tilt = torch.cat([torch.acos((-row[2:3]).clamp(-1., 1.)) for row in state["projected_gravity"]])
        ready = ((state["height"] - .20).abs() <= .02) & (tilt <= torch.pi / 18.)
        ready &= state["task_com_velocity_w"][:, :2].norm(dim=-1) <= .1
        ready &= state["angular_velocity"].norm(dim=-1) <= .5
        ready &= wheel.all(-1) & (nonwheel <= .05) & ~self.failed
        q = self._physical()["root_quaternion"]
        heading = torch.stack([torch.atan2(-(1. - 2. * (row[1].square() + row[3].square())),
            -2. * (row[2] * row[1] - row[0] * row[3])) for row in q])
        return state, {"height_m": state["height"], "tilt_rad": tilt, "linear_velocity": state["linear_velocity"],
            "world_linear_velocity": state["task_com_velocity_w"], "angular_velocity": state["angular_velocity"],
            "root_position_w": state["task_com_position_w"], "heading_rad": heading,
            "wheel_support": wheel, "nonwheel_weight_fraction": nonwheel, "ready": ready}

    def _geometry(self, index):
        model, data, mapping = self.models[index], self.data[index], self.maps[index]
        errors = [np.linalg.norm(data.site_xpos[a] - data.site_xpos[b]) for a, b in mapping["closure_sites"]]
        minimum = np.inf
        for geom in mapping["colliders"]:
            mesh = int(model.geom_dataid[geom])
            start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            vertices = model.mesh_vert[start:start + count]
            height = vertices @ data.geom_xmat[geom].reshape(3, 3)[2] + data.geom_xpos[geom, 2]
            minimum = min(minimum, float(height.min()))
        return float(max(errors, default=0.)), minimum

    def _contacts(self, index):
        model, data, mapping = self.models[index], self.data[index], self.maps[index]
        body_index = {int(body): i for i, body in enumerate(mapping["bodies"])}
        forces, records, force = np.zeros((len(self.body_names), 3)), [], np.zeros(6)
        for i in range(data.ncon):
            contact = data.contact[i]
            if mapping["floor"] not in (contact.geom1, contact.geom2):
                raise ValueError("未授权的自碰撞接触")
            geom = int(contact.geom2 if contact.geom1 == mapping["floor"] else contact.geom1)
            body = body_index[int(model.geom_bodyid[geom])]
            mujoco.mj_contactForce(model, data, i, force)
            world = contact.frame.reshape(3, 3).T @ force[:3]
            if contact.geom2 == mapping["floor"]:
                world *= -1.
            forces[body] += world
            records.append({"body": self.body_names[body], "force_world_n": world.tolist(), "distance_m": float(contact.dist)})
        return forces, records

    def _guard(self, index):
        model, data, mapping = self.models[index], self.data[index], self.maps[index]
        if any(not np.isfinite(value).all() for value in (data.qpos, data.qvel, data.xpos, data.xquat, data.qfrc_actuator)):
            np.savez(self.output / f"nonfinite_{index}_{self.physics_steps}.npz", qpos=data.qpos.copy(), qvel=data.qvel.copy(),
                     ctrl=data.ctrl.copy(), time_s=data.time)
            raise FloatingPointError("MuJoCo真实物理子步出现非有限数值")
        loop, minimum = self._geometry(index)
        q = data.qpos[mapping["qadr"]]
        bounds = np.asarray(self.parameters["limits_rad"])[self.source["indices"][index], self.knee_columns].astype(float)
        excess = float(np.maximum(bounds[:, 0] - q[self.knee_columns], q[self.knee_columns] - bounds[:, 1]).clip(0.).max())
        velocities = self._body_velocities(index)
        peaks = (excess, float(np.linalg.norm(velocities[:, :3], axis=-1).max()),
                 float(np.linalg.norm(velocities[:, 3:], axis=-1).max()), float(np.abs(data.qvel[mapping["vadr"]]).max()))
        warnings = [name for name, kind in mujoco.mjtWarning.__members__.items()
                    if name != "mjNWARNING" and data.warning[int(kind)].number]
        failures = dict(zip(FAILURES, (loop > .005, minimum < -.01, excess > .005,
            peaks[1] > 50. or peaks[2] > 200. or peaks[3] > 1000., bool(warnings))))
        torque = data.qfrc_actuator[mapping["active_vadr"]]
        if np.any(np.abs(torque) > self.effort_limits[index].numpy() + 1e-5):
            raise ValueError("实际施力超过已冻结电机能力")
        expected_torque = np.zeros(model.nv)
        expected_torque[mapping["active_vadr"]] = self.last_effort[index].numpy()
        np.testing.assert_allclose(data.qfrc_actuator, expected_torque, atol=1e-6, rtol=0.)
        return failures, loop, minimum, peaks, warnings

    def _save_fault(self, index, failures, loop, minimum, peaks, warnings, contacts, substep):
        data, mapping = self.data[index], self.maps[index]
        root = data.xquat[mapping["base"]]
        offset = matrix(root) @ self._task_com_local[index].numpy()
        height = float(data.xpos[mapping["base"], 2] + offset[2])
        gravity = matrix(root).T @ np.array([0., 0., -1.])
        tilt = float(np.arccos(np.clip(-gravity[2], -1., 1.)))
        event = {"schema": "MuJoCoFirstPhysicsFailureV1", "environment": index, "control_step": self.control_steps + 1,
            "physics_step": int(self.per_environment_physics_steps[index]), "substep": substep + 1,
            "time_s": float(data.time), "qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "ctrl": data.ctrl.copy(),
            "body_position_w": data.xpos[mapping["bodies"]].copy(), "body_quaternion_wxyz": data.xquat[mapping["bodies"]].copy(),
            "body_com_velocity_w": self._body_velocities(index), "qfrc_actuator": data.qfrc_actuator.copy(),
            "qfrc_constraint": data.qfrc_constraint.copy(), "inputs": {"targets": self._last_targets[index].clone(),
                "requested_effort_nm": self.last_unclipped_effort[index].clone(), "limited_effort_nm": self.last_effort[index].clone(),
                "effort_limits_nm": self.effort_limits[index].clone()}, "contacts": contacts,
            "failures": failures, "loop_error_m": loop, "minimum_height_m": minimum,
            "peaks": dict(zip(PEAKS, peaks)), "warnings": warnings, "pace": {
                "history": self.response[index].history.clone(), "pointer": self.response[index].pointer,
                "wheel_state": self.response[index].wheel_state.clone(), "steps": self.response[index].steps.clone()},
            "height_m": height, "tilt_rad": tilt, "saved_before_retirement": True}
        path = self.output / f"fault_{index:03d}_{self.per_environment_physics_steps[index]:08d}.pt"
        with path.open("xb") as stream:
            torch.save(event, stream)
        seal = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path),
            "height_m": height, "tilt_rad": tilt, "reasons": [name for name, value in failures.items() if value],
            "control_step": self.control_steps + 1, "physics_step": int(self.per_environment_physics_steps[index]),
            "saved_before_retirement": True}
        self.evaluation_terminal[index] = seal
        return seal

    @torch.inference_mode()
    def step(self, action, live):
        if self._closed:
            raise RuntimeError("MuJoCo后端已经关闭")
        action, live = torch.as_tensor(action, dtype=torch.float32), torch.as_tensor(live, dtype=torch.bool)
        if action.shape != (self.count, 6) or live.shape != (self.count,) or not torch.isfinite(action).all():
            raise ValueError("MuJoCo控制输入维度或数值无效")
        if torch.any(live & self.failed):
            raise ValueError("物理故障实例不能重新进入控制")
        self.state()
        targets = torch.cat((self.action_reference_rad[None] + .35 * action[:, :4], 25. * action[:, 4:] * torch.tensor([1., -1.])), dim=-1)
        self._last_targets[live] = targets[live]
        result = {"failures": {name: torch.zeros(self.count, dtype=torch.bool) for name in FAILURES},
            "loop_error_m": torch.zeros(self.count), "collider_minimum_height_m": torch.full((self.count,), torch.inf),
            "motor_saturation_fraction": torch.zeros(self.count), **{name: torch.zeros(self.count) for name in PEAKS},
            "first_failure_evidence": {}}
        executing = live.clone()
        for substep in range(20):
            if substep % 5 == 0:
                windows = np.zeros((self.count, len(self.body_names), 3))
                samples = np.zeros(self.count, dtype=int)
                for i in executing.nonzero().flatten().tolist():
                    data, mapping = self.data[i], self.maps[i]
                    q = torch.tensor(data.qpos[mapping["active_qadr"]], dtype=torch.float32)[None]
                    dq = torch.tensor(data.qvel[mapping["active_vadr"]], dtype=torch.float32)[None]
                    requested = self.response[i].compute(targets[i:i + 1], q, dq)[0]
                    requested -= self.dry[i] * torch.tanh(dq[0] / .05) + self.viscous[i] * dq[0]
                    effort = requested.clamp(-self.effort_limits[i], self.effort_limits[i])
                    self.last_effort[i], self.last_unclipped_effort[i] = effort, requested
                    data.ctrl[:] = effort.numpy()
                    result["motor_saturation_fraction"][i] += (effort.abs() >= self.effort_limits[i] - 1e-5).float().mean() / 4.
            self.physics_steps += 1
            for i in executing.nonzero().flatten().tolist():
                model, data = self.models[i], self.data[i]
                before = data.time
                mujoco.mj_step(model, data)
                forces, contacts = self._contacts(i)
                windows[i] += forces
                samples[i] += 1
                mujoco.mj_forward(model, data)
                self.per_environment_physics_steps[i] += 1
                if not np.isclose(data.time - before, .001, atol=1e-12, rtol=0.):
                    raise RuntimeError("真实MuJoCo子步时间改变")
                failures, loop, minimum, peaks, warnings = self._guard(i)
                result["loop_error_m"][i] = max(float(result["loop_error_m"][i]), loop)
                result["collider_minimum_height_m"][i] = min(float(result["collider_minimum_height_m"][i]), minimum)
                for name, value in zip(PEAKS, peaks, strict=True):
                    result[name][i] = max(float(result[name][i]), value)
                if substep % 5 == 4 or any(failures.values()):
                    self.contact_forces[i] = torch.tensor(windows[i] / samples[i], dtype=torch.float32)
                if any(failures.values()):
                    seal = self._save_fault(i, failures, loop, minimum, peaks, warnings, contacts, substep)
                    result["first_failure_evidence"][i] = seal
                    for name, value in failures.items():
                        result["failures"][name][i] = value
                    self.failed[i], executing[i] = True, False
        self.control_steps += 1
        result.update(torque_nm=self.last_effort.clone(), unclipped_torque_nm=self.last_unclipped_effort.clone(),
            joint_position=self._physical()["joint_position"], joint_velocity=self._physical()["joint_velocity"])
        return result

    def audit(self):
        current = self._read_parameters()
        if identity(current) != self._parameter_identity:
            raise ValueError("MuJoCo运行期间物理参数发生变化")
        self._validate_parameters()
        pace_steps = [int(response.steps[0]) for response in self.response]
        for i, steps in enumerate(self.per_environment_physics_steps):
            expected_pace = (int(steps) + 4) // 5
            if pace_steps[i] != expected_pace:
                raise ValueError("MuJoCo/PACE真实时序计数不同")
            np.testing.assert_allclose(self.data[i].time, steps * .001, atol=1e-9, rtol=0.)
        path = self.output / f"physical_readback_{self.control_steps:08d}.json"
        write_json(path, {"parameters": current, "parameters_sha256": self._parameter_identity})
        return {"schema": "PairedMuJoCoAuditV1", "parameters_unchanged": True,
            "parameters_sha256": self._parameter_identity, "source_parameters_sha256": self.source["parameters_sha256"],
            "readback_path": str(path), "control_steps": self.control_steps, "physics_steps": self.physics_steps,
            "per_environment_physics_steps": self.per_environment_physics_steps.tolist(), "pace_steps": pace_steps,
            "solver": SOLVER, "asset": self.manifest["asset"], "geometry_sha256": self.geometry["sha256"],
            "initial_validation": self.initial_validation}

    def render(self, index, width=640, height=360):
        if not 0 <= index < self.count or self._closed:
            raise ValueError("渲染实例编号或生命周期无效")
        key = (index, width, height)
        if key not in self._renderers:
            self.models[index].vis.global_.offwidth = max(width, self.models[index].vis.global_.offwidth)
            self.models[index].vis.global_.offheight = max(height, self.models[index].vis.global_.offheight)
            self._renderers[key] = mujoco.Renderer(self.models[index], height=height, width=width)
        renderer = self._renderers[key]
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = self.data[index].xipos[self.maps[index]["base"]] + [0., 0., .03]
        camera.distance, camera.azimuth, camera.elevation = 1.35, 135., -22.
        before_time, before_qpos = self.data[index].time, self.data[index].qpos.copy()
        option = mujoco.MjvOption()
        option.geomgroup[3:] = 0
        renderer.update_scene(self.data[index], camera=camera, scene_option=option)
        result = renderer.render().copy()
        if self.data[index].time != before_time or not np.array_equal(before_qpos, self.data[index].qpos):
            raise RuntimeError("渲染改变了真实物理状态")
        return result

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
        self._closed = True
