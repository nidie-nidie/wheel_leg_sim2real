from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

from policy_switching.contracts import (
    DT, FROZEN, JOINTS, KNEES, KNEE_LIMITS, NOMINAL_EFFORT, RECOVERY_RUN, ROOT,
    PhysicalSnapshot, check_effort, check_limits, digest, write_json,
)


_CHECKPOINT_SHA256 = "d17e5f55c4a4658acde1fd348d0d6c60b7ebb7683ab2b07bb512244f4dbb6e9d"


def _numpy(value):
    return value.detach().cpu().numpy().copy()


def _load_source():
    # 复用已经真实录像核验过的部署清单检查，不创建学习器或优化器。
    path = RECOVERY_RUN / "record_400.py"
    spec = importlib.util.spec_from_file_location("switching_frozen_recovery_source", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config, payload, identity = module.preflight(1400)
    if identity["checkpoint_sha256"] != _CHECKPOINT_SHA256:
        raise ValueError("连续Isaac后端的恢复1400检查点身份不同")
    return config, payload["environment_state"], identity


def _restore_parameters(direct, saved, source_ids):
    if saved["pose_bank_identity"] != direct.pose_bank_identity:
        raise ValueError("连续Isaac的完整姿态库与来源检查点不同")
    parameters = saved["inertial_parameters"]
    source = torch.as_tensor(source_ids, dtype=torch.long, device="cpu")
    if parameters["body_names"] != list(direct.robot.body_names):
        raise ValueError("组合运行的完整刚体顺序与保存参数不同")
    source_geometry = json.loads((RECOVERY_RUN / "training/initial_parameters.json").read_text(encoding="utf-8"))["geometry"]
    actual_geometry = direct._geometry.identity
    if source_geometry["sha256"] != parameters["geometry_sha256"]:
        raise ValueError("来源检查点与真实碰撞几何清单不同")
    for key, value in source_geometry.items():
        if key not in ("colliders", "sha256") and actual_geometry[key] != value:
            raise ValueError(f"连续Isaac碰撞几何结构不同：{key}")
    if len(source_geometry["colliders"]) != len(actual_geometry["colliders"]):
        raise ValueError("连续Isaac实际碰撞体数量不同")
    maximum_bound_error = 0.
    for expected, actual in zip(source_geometry["colliders"], actual_geometry["colliders"], strict=True):
        for key, value in expected.items():
            if key in ("minimum_link_m", "maximum_link_m"):
                error = float(np.abs(np.asarray(actual[key]) - np.asarray(value)).max())
                maximum_bound_error = max(error, maximum_bound_error)
                if error > 1e-10:
                    raise ValueError("连续Isaac实际凸包范围与冻结来源不同")
            elif key != "vertices_link_sha256" and actual[key] != value:
                raise ValueError(f"连续Isaac实际碰撞体结构不同：{key}")
    for key, attr in (("nominal_masses", "_nominal_masses"), ("nominal_inertias", "_nominal_inertias"),
                      ("nominal_coms", "_nominal_coms")):
        actual, expected = getattr(direct, attr), parameters[key].index_select(0, source)
        if key == "nominal_coms":
            actual, expected = actual[..., :3], expected[..., :3]
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(direct._base_half_extent, parameters["base_half_extent_m"], atol=1e-10, rtol=0)
    for key, attr in (("masses", "_target_masses"), ("inertias", "_target_inertias"),
                      ("coms", "_target_coms"), ("mass_scales", "_mass_scales"),
                      ("base_com_offsets", "_base_com_offsets")):
        getattr(direct, attr).copy_(parameters[key].index_select(0, source))
    direct._inertial_plan_sha256 = direct._plan_sha256()
    direct._apply_inertial_parameters()
    for key, attr in (("stiffness", "_stiffness"), ("damping", "_damping"),
                      ("effort_limits", "_effort_limits"), ("friction", "_friction")):
        values = saved[key].detach().cpu().index_select(0, source)
        getattr(direct, attr).copy_(values.to(direct.device))
    direct._apply_parameters()
    validation = direct.validate_inertial_parameters()
    view = direct.robot.root_physx_view
    for method, key, absolute, relative in ((view.get_masses, "masses", 1e-7, 1e-6),
                                           (view.get_inertias, "inertias", 1e-9, 1e-5)):
        torch.testing.assert_close(method().cpu(), parameters[key].index_select(0, source), atol=absolute, rtol=relative)
    torch.testing.assert_close(view.get_coms().cpu()[..., :3],
                               parameters["coms"].index_select(0, source)[..., :3], atol=1e-7, rtol=0)
    return {**validation, "source_geometry_sha256": source_geometry["sha256"],
            "actual_geometry_sha256": actual_geometry["sha256"],
            "cooked_geometry_maximum_bound_error_m": maximum_bound_error,
            "geometry_validation": "frozen_asset_SHA256_exact_structure_and_bounds_within_1e-10m"}


def _export_cooked_geometry(direct, output):
    geometry = direct._geometry
    identity = deepcopy(geometry.identity)
    hulls = {f"hull_{index}": np.ascontiguousarray(_numpy(vertices), dtype="<f8")
             for index, vertices in enumerate(geometry.hulls)}
    if len(hulls) != 14 or len(identity["colliders"]) != 14:
        raise ValueError("必须导出全部14个PhysX实际凸包")
    _validate_geometry_arrays(identity, hulls)
    destination = ROOT / "policy_switching/artifacts/source_geometry"
    destination.mkdir(parents=True, exist_ok=True)
    arrays_path, identity_path = destination / "physx_cooked_geometry.npz", destination / "geometry_identity.json"
    if arrays_path.exists() or identity_path.exists():
        if not arrays_path.is_file() or not identity_path.is_file():
            raise ValueError("现有实际凸包导出文件不完整")
        canonical_identity = json.loads(identity_path.read_text(encoding="utf-8"))
        with np.load(arrays_path, allow_pickle=False) as previous:
            if set(previous.files) != set(hulls):
                raise ValueError("现有实际凸包数组名称不同")
            canonical_hulls = {name: previous[name] for name in previous.files}
        _validate_geometry_arrays(canonical_identity, canonical_hulls)
        maximum_vertex_error, maximum_bound_error = _compare_cooked_geometry(
            canonical_identity, canonical_hulls, identity, hulls)
    else:
        np.savez(arrays_path, **hulls)
        write_json(identity_path, identity)
        canonical_identity = identity
        maximum_vertex_error = maximum_bound_error = 0.
    report = {"arrays_path": str(arrays_path), "arrays_sha256": digest(arrays_path),
              "identity_path": str(identity_path), "identity_file_sha256": digest(identity_path),
              "geometry_identity_sha256": canonical_identity["sha256"],
              "canonical_geometry_identity_sha256": canonical_identity["sha256"],
              "actual_geometry_identity_sha256": identity["sha256"],
              "maximum_vertex_error_m": maximum_vertex_error,
              "maximum_bound_error_m": maximum_bound_error,
              "comparison_tolerance_m": 1e-10, "collider_count": len(hulls),
              "vertex_counts": [len(hulls[f"hull_{index}"]) for index in range(14)],
              "coordinate_frame": "body_link_local", "dtype": "float64", "units": "m"}
    write_json(output / "cooked_geometry.json", report)
    return report


def _validate_geometry_arrays(identity, hulls):
    payload = {key: value for key, value in identity.items() if key != "sha256"}
    actual_sha = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    if actual_sha != identity["sha256"]:
        raise ValueError("PhysX几何身份清单自身SHA256不同")
    expected_names = {f"hull_{index}" for index in range(len(identity["colliders"]))}
    if set(hulls) != expected_names:
        raise ValueError("PhysX顶点数组与几何清单数量不同")
    for index, collider in enumerate(identity["colliders"]):
        vertices = np.ascontiguousarray(hulls[f"hull_{index}"], dtype="<f8")
        if vertices.shape != (collider["vertex_count"], 3) or not np.isfinite(vertices).all():
            raise ValueError("PhysX顶点形状或有限性无效")
        if hashlib.sha256(vertices.tobytes()).hexdigest() != collider["vertices_link_sha256"]:
            raise ValueError("实际PhysX顶点与其几何摘要不同")
        np.testing.assert_array_equal(vertices.min(axis=0), collider["minimum_link_m"])
        np.testing.assert_array_equal(vertices.max(axis=0), collider["maximum_link_m"])


def _compare_cooked_geometry(expected, expected_hulls, actual, actual_hulls):
    excluded = ("colliders", "sha256")
    if ({key: value for key, value in expected.items() if key not in excluded}
            != {key: value for key, value in actual.items() if key not in excluded}):
        raise ValueError("标准与当前PhysX几何结构不同")
    if len(expected["colliders"]) != len(actual["colliders"]):
        raise ValueError("标准与当前PhysX碰撞体数量不同")
    maximum_vertex_error = maximum_bound_error = 0.
    excluded_collider = ("vertices_link_sha256", "minimum_link_m", "maximum_link_m")
    for index, (left, right) in enumerate(zip(expected["colliders"], actual["colliders"], strict=True)):
        if ({key: value for key, value in left.items() if key not in excluded_collider}
                != {key: value for key, value in right.items() if key not in excluded_collider}):
            raise ValueError("标准与当前PhysX碰撞体结构不同")
        before, after = expected_hulls[f"hull_{index}"], actual_hulls[f"hull_{index}"]
        if before.shape != after.shape:
            raise ValueError("标准与当前PhysX顶点形状不同")
        vertex_error = float(np.max(np.abs(before - after)))
        bound_error = max(float(np.max(np.abs(np.asarray(left[key]) - np.asarray(right[key]))))
                          for key in ("minimum_link_m", "maximum_link_m"))
        maximum_vertex_error = max(vertex_error, maximum_vertex_error)
        maximum_bound_error = max(bound_error, maximum_bound_error)
        if vertex_error > 1e-10 or bound_error > 1e-10:
            raise ValueError("标准与当前PhysX顶点或边界误差超过1e-10m")
    return maximum_vertex_error, maximum_bound_error


class IsaacBackend:
    def __init__(self, output: Path, device="cuda:0", pose_ids=tuple(range(8)),
                 source_env_ids=tuple(range(8)), render=False):
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.pose_ids = tuple(pose_ids)
        self.source_env_ids = tuple(source_env_ids)
        self.count = len(self.pose_ids)
        if (not 1 <= self.count <= 8 or len(self.source_env_ids) != self.count
                or any(type(value) is not int or not 0 <= value < 8 for value in self.pose_ids)
                or any(type(value) is not int or not 0 <= value < 4096 for value in self.source_env_ids)):
            raise ValueError("Isaac组合运行需要1至8个有效初态和对应的来源环境编号")
        self._render_enabled = render
        self.direct = None
        self.parameter_report = {}
        self._initialized = False
        self._closed = False
        self._faulted = False
        self._control_steps = 0
        self._physics_steps = 0
        self._previous_action = np.zeros((self.count, 6), dtype=np.float32)

    @torch.inference_mode()
    def initialize(self):
        if self._initialized or self._closed:
            raise RuntimeError("每次连续Isaac尝试只能初始化一次")
        from recovery.randomized_multi_pose_env import RandomizedMultiPoseRecoveryEnv, build_randomized_multi_pose_cfg
        import recovery.randomized_multi_pose_env as source_module

        if not Path(source_module.__file__).resolve().is_relative_to(FROZEN):
            raise ValueError("连续Isaac后端必须导入来源检查点的冻结恢复源码")
        for name, module in tuple(sys.modules.items()):
            if (name.startswith(("recovery.", "supermimic_isaac.")) and getattr(module, "__file__", None)
                    and not Path(module.__file__).resolve().is_relative_to(FROZEN)):
                raise ValueError(f"组合运行导入了来源部署之外的源码：{name}")
        original, saved, self.source_identity = _load_source()
        self.source_identity.update(source_environment_ids=list(self.source_env_ids),
            selected_pose_ids=list(self.pose_ids), sampling="explicit_source_environment_ids_and_pose_ids")
        config = deepcopy(original)
        config.update(num_envs=self.count, device=self.device, run_dir=str(self.output / "runtime"))
        config["environment"]["run_dir"] = config["run_dir"]
        cfg = build_randomized_multi_pose_cfg(config)
        cfg.viewer.origin_type, cfg.viewer.env_index = "env", 0
        cfg.viewer.resolution = (640, 360)
        self.direct = RandomizedMultiPoseRecoveryEnv(cfg, render_mode="rgb_array" if self._render_enabled else None)
        direct = self.direct
        if direct.cfg.sim.dt != .005 or direct.cfg.decimation != 4 or direct.step_dt != DT:
            raise ValueError("连续Isaac必须保持5ms物理步与20ms控制周期")
        self.inertial_validation = _restore_parameters(direct, saved, self.source_env_ids)
        indices = torch.arange(self.count, device=direct.device)
        self.initial_validation = direct.reset_to_pose_ids(indices, torch.tensor(self.pose_ids, device=direct.device))
        self._joint_names = tuple(direct.robot.joint_names)
        self._body_names = tuple(direct.robot.body_names)
        if set(direct.contacts.body_names) != set(self._body_names):
            raise ValueError("真实接触读回没有包含全部27个具名刚体")
        self._contact_order = [direct.contacts.body_names.index(name) for name in self._body_names]
        self._control_ids = [self._joint_names.index(name) for name in JOINTS]
        self._knee_ids = [self._joint_names.index(name) for name in ("jOP", "jGH")]
        source = torch.tensor(self.source_env_ids, dtype=torch.long)
        self._source_effort = _numpy(saved["effort_limits"].cpu().index_select(0, source))
        self._source_stiffness = _numpy(saved["stiffness"].cpu().index_select(0, source))
        self._source_damping = _numpy(saved["damping"].cpu().index_select(0, source))
        self._source_friction = _numpy(saved["friction"].cpu().index_select(0, source))
        self._source_masses = _numpy(saved["inertial_parameters"]["masses"].index_select(0, source))
        self._source_inertias = _numpy(saved["inertial_parameters"]["inertias"].index_select(0, source))
        self._source_coms = _numpy(saved["inertial_parameters"]["coms"].index_select(0, source))
        self._source_all_effort = _numpy(direct.robot.root_physx_view.get_dof_max_forces())
        self._check_constraints()
        self._check_fixed_parameters()
        self._initial_reset_counts = _numpy(direct._pose_reset_counts)
        self._initial_pose_ids = _numpy(direct.pose_ids)
        self._initial_sim_time = float(direct.sim.current_time)
        self._initial_sim_step = int(direct._sim_step_counter)
        self._initial_native_sim_step = int(direct.sim.current_time_step_index)
        self.parameter_report = direct.parameter_readback()
        self.parameter_report.update(backend="isaac", source_environment_ids=list(self.source_env_ids),
            selected_pose_ids=list(self.pose_ids), checkpoint_identity=self.source_identity,
            initialization_validation=self.initial_validation, inertial_validation=self.inertial_validation,
            manual_continuous_stepping=True, automatic_reset_enabled=False,
            control_dt_s=DT, physics_dt_s=.005, pace_dt_s=.005,
            joint_limits_rad={name: direct._joint_limits[0, self._joint_names.index(name)].cpu().tolist()
                              for name in ("jOP", "jGH")},
            unbounded_joint_names=[name for name in self._joint_names if name not in ("jOP", "jGH")],
            actual_environment_module=str(Path(source_module.__file__).resolve()))
        self.parameter_report["joint_limit_and_effort_contract"] = self.audit_parameters()["joint_limit_and_effort_contract"]
        self.parameter_report["cooked_geometry_export"] = _export_cooked_geometry(direct, self.output)
        write_json(self.output / "parameters.json", self.parameter_report)
        self._initialized = True
        initial, initial_diagnostics = self._snapshot_and_physics()
        if any(initial_diagnostics["failure_reasons"]):
            self._faulted = True
            write_json(self.output / "initialization_failure.json", initial_diagnostics)
            torch.save({"snapshot": vars(initial), "diagnostics": initial_diagnostics},
                       self.output / "initialization_failure.pt")
            raise ValueError("完整初态未通过连续Isaac物理检查")
        return initial

    def _check_constraints(self):
        direct, view = self.direct, self.direct.robot.root_physx_view
        check_limits(self._joint_names, _numpy(view.get_dof_limits()))
        native = _numpy(view.get_dof_max_forces())[:, self._control_ids]
        check_effort(native, self._source_effort)
        np.testing.assert_allclose(_numpy(view.get_dof_max_forces()), self._source_all_effort, atol=1e-5, rtol=0)
        np.testing.assert_allclose(_numpy(direct._effort_limits), self._source_effort, atol=1e-5, rtol=0)
        if (view.get_dof_stiffnesses() != 0).any() or (view.get_dof_dampings() != 0).any():
            raise ValueError("连续Isaac的原生关节PD不再为零")
        for group in ("legs", "wheels"):
            actuator = direct.robot.actuators[group]
            columns = [JOINTS.index(name) for name in actuator.joint_names]
            for field, source in (("effort_limit", self._source_effort), ("effort_limit_sim", self._source_effort),
                                  ("stiffness", self._source_stiffness), ("damping", self._source_damping)):
                np.testing.assert_allclose(_numpy(getattr(actuator, field)), source[:, columns], atol=1e-5, rtol=0)
        expected_armature = np.full((self.count, 26), .005)
        expected_armature[:, self._control_ids] = .05
        np.testing.assert_allclose(_numpy(view.get_dof_armatures()), expected_armature, atol=1e-8, rtol=0)

    @torch.inference_mode()
    def audit_parameters(self):
        if self.direct is None or self._closed:
            raise RuntimeError("Isaac参数读回需要已创建且尚未关闭的环境")
        self._check_constraints()
        self._check_fixed_parameters()
        view = self.direct.robot.root_physx_view
        limits = _numpy(view.get_dof_limits())
        serial_limits = [[[float(value) if np.isfinite(value) and abs(value) != np.finfo(np.float32).max else None
                           for value in bounds] for bounds in row] for row in limits]
        result = self.direct.parameter_readback()
        result["joint_limit_and_effort_contract"] = {
            "joint_names": list(self._joint_names), "limited_joint_names": list(KNEES),
            "hard_limits_deg": np.rad2deg(KNEE_LIMITS).tolist(), "hard_limits_rad": serial_limits,
            "nominal_effort_limits_nm": NOMINAL_EFFORT.tolist(),
            "source_effort_limits_nm": self._source_effort.tolist(),
            "native_effort_limits_nm": _numpy(view.get_dof_max_forces())[:, self._control_ids].tolist(),
            "source_checkpoint_sha256": _CHECKPOINT_SHA256,
            "source_environment_ids": list(self.source_env_ids),
            "software_effort_limits_nm": _numpy(self.direct._effort_limits).tolist(),
            "all_26_native_stiffness": _numpy(view.get_dof_stiffnesses()).tolist(),
            "all_26_native_damping": _numpy(view.get_dof_dampings()).tolist(),
            "all_26_armature_kg_m2": _numpy(view.get_dof_armatures()).tolist(),
            "unbounded_limits_serialization": "null", "verified": True}
        result.update(frame_id=self._control_steps, physics_step=self._physics_steps, time_s=self._physics_steps * .005,
            source_environment_ids=list(self.source_env_ids), selected_pose_ids=list(self.pose_ids),
            parameters_unchanged_from_source=True,
            pace={name: {"pointer": int(self.direct.robot.actuators[name].response.pointer),
                         "steps": _numpy(self.direct.robot.actuators[name].response.steps).tolist()}
                  for name in ("legs", "wheels")})
        return result

    def _check_fixed_parameters(self):
        view = self.direct.robot.root_physx_view
        np.testing.assert_allclose(_numpy(view.get_masses()), self._source_masses, atol=1e-7, rtol=1e-6)
        np.testing.assert_allclose(_numpy(view.get_inertias()), self._source_inertias, atol=1e-9, rtol=1e-5)
        np.testing.assert_allclose(_numpy(view.get_coms())[..., :3], self._source_coms[..., :3], atol=1e-7, rtol=0)
        materials = _numpy(view.get_material_properties())
        for column in (0, 1):
            np.testing.assert_allclose(materials[..., column],
                                       np.broadcast_to(self._source_friction[:, None], materials[..., column].shape),
                                       atol=1e-6, rtol=0)

    def _motor_state(self):
        direct = self.direct
        computed, applied = np.zeros((self.count, 6)), np.zeros((self.count, 6))
        pace = {}
        for group in ("legs", "wheels"):
            actuator = direct.robot.actuators[group]
            columns = [JOINTS.index(name) for name in actuator.joint_names]
            computed[:, columns] = _numpy(actuator.computed_effort)
            applied[:, columns] = _numpy(actuator.applied_effort)
            response = actuator.response
            pace[group] = {"pointer": int(response.pointer), "steps": _numpy(response.steps),
                "history": _numpy(response.history), "last_targets": _numpy(response.last_targets),
                "last_delayed_targets": _numpy(response.last_delayed_targets),
                "last_joint_position": _numpy(response.last_joint_pos),
                "last_joint_velocity": _numpy(response.last_joint_vel)}
        actual = _numpy(direct.robot.data.applied_torque)[:, self._control_ids]
        if not np.isfinite(computed).all() or not np.isfinite(applied).all() or not np.isfinite(actual).all():
            raise FloatingPointError("连续Isaac电机输出出现非有限数值")
        np.testing.assert_allclose(actual, applied, atol=1e-5, rtol=0)
        if np.any(np.abs(actual) > self._source_effort + 1e-5):
            raise ValueError("连续Isaac电机输出超过来源实际上限")
        return {"computed_motor_torque_nm": computed, "applied_motor_torque_nm": actual,
                "motor_saturation": np.abs(computed) >= self._source_effort - 1e-5, "pace": pace}

    def _submit_control(self, action):
        """提交当前控制目标并返回来源执行器的审计状态。"""
        direct = self.direct
        direct.robot.set_joint_position_target(direct._leg_targets, joint_ids=direct._leg_ids)
        direct.robot.set_joint_velocity_target(direct._wheel_targets * direct._wheel_signs,
                                               joint_ids=direct._wheel_ids)
        before_pace = {name: direct.robot.actuators[name].response.steps.clone()
                       for name in ("legs", "wheels")}
        direct.scene.write_data_to_sim()
        motor = self._motor_state()
        if any(not torch.equal(direct.robot.actuators[name].response.steps, before_pace[name] + 1)
               for name in before_pace):
            raise RuntimeError("每个5ms子步必须恰好推进一次PACE目标历史")
        return motor

    def _snapshot_and_physics(self):
        direct, data = self.direct, self.direct.robot.data
        native = {"joint_position": data.joint_pos, "joint_velocity": data.joint_vel,
            "root_link_pose_w": torch.cat((data.root_link_pos_w, data.root_link_quat_w), -1),
            "root_com_position_w": data.root_com_pos_w, "root_com_velocity_w": data.root_com_lin_vel_w,
            "root_angular_velocity_w": data.root_link_ang_vel_w,
            "body_link_pose_w": torch.cat((data.body_link_pos_w, data.body_link_quat_w), -1),
            "body_com_velocity_w": data.body_com_vel_w,
            "contact_force_w": direct.contacts.data.net_forces_w[:, self._contact_order]}
        if any(not torch.isfinite(value).all() for value in native.values()):
            self._faulted = True
            torch.save({"physics_step": self._physics_steps,
                        "state": {name: value.detach().cpu().clone() for name, value in native.items()}},
                       self.output / "fault_nonfinite_native_state.pt")
            raise FloatingPointError("连续Isaac真实物理状态出现非有限数值，已保存现场")
        values = {name: _numpy(value) for name, value in native.items()}
        loops = _numpy(direct._geometry.loop_errors(data.body_link_pos_w, data.body_link_quat_w))
        minimum = _numpy(direct._geometry.minimum_height(data.body_link_pos_w, data.body_link_quat_w,
                                                         direct.scene.env_origins))
        if not np.isfinite(loops).all() or not np.isfinite(minimum).all():
            raise FloatingPointError("连续Isaac真实几何检查出现非有限数值")
        linear = np.linalg.norm(values["body_com_velocity_w"][..., :3], axis=-1).max(axis=1)
        angular = np.linalg.norm(values["body_com_velocity_w"][..., 3:], axis=-1).max(axis=1)
        speed = np.abs(values["joint_velocity"]).max(axis=1)
        bounds = _numpy(direct._joint_limits)[:, self._knee_ids]
        knees = values["joint_position"][:, self._knee_ids]
        violation = np.maximum(bounds[..., 0] - knees, knees - bounds[..., 1]).clip(min=0.).max(axis=1)
        checks = {"loop_closure": loops.max(axis=1) > .005, "ground_penetration": minimum < -.01,
            "joint_limit": violation > .005, "body_linear_speed": linear > 50.,
            "body_angular_speed": angular > 200., "joint_speed": speed > 1000.}
        reasons = [[name for name, flags in checks.items() if flags[index]] for index in range(self.count)]
        diagnostics = {"failure_reasons": ["|".join(row) for row in reasons],
            "failure_reason_lists": reasons, "maximum_body_linear_speed_m_s": linear.tolist(),
            "maximum_body_angular_speed_rad_s": angular.tolist(), "maximum_joint_speed_rad_s": speed.tolist(),
            "maximum_loop_error_m": loops.max(axis=1).tolist(), "minimum_collision_height_m": minimum.tolist(),
            "maximum_joint_limit_violation_rad": violation.tolist()}
        snapshot = PhysicalSnapshot(frame_id=self._control_steps, physics_step=self._physics_steps,
            time_s=float(direct.sim.current_time) - self._initial_sim_time,
            joint_names=self._joint_names, body_names=self._body_names,
            **values, loop_error_m=loops, minimum_collision_height_m=minimum,
            total_mass_kg=self._source_masses.sum(axis=1), origin_w=_numpy(direct.scene.env_origins),
            previous_action=self._previous_action)
        return snapshot, diagnostics

    @torch.inference_mode()
    def step(self, action):
        if not self._initialized or self._closed or self._faulted:
            raise RuntimeError("连续Isaac后端尚未初始化、已经关闭或故障锁存")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.count, 6) or not np.isfinite(action).all():
            raise ValueError("连续Isaac动作必须是有限[N,6]原始动作")
        direct = self.direct
        self._check_fixed_parameters()
        tensor = torch.as_tensor(action, device=direct.device)
        self._previous_action = action.copy()
        direct._previous_previous_action.copy_(direct._previous_action)
        direct._previous_action.copy_(direct._action)
        direct._action.copy_(tensor)
        direct._leg_targets.copy_(direct._q_reference + .35 * tensor[:, :4])
        direct._wheel_targets.copy_(25. * tensor[:, 4:])
        substeps, motor_steps, diagnostics_steps = [], [], []
        for _ in range(4):
            self._check_constraints()
            motor = self._submit_control(action)
            direct.sim.step(render=False)
            direct.scene.update(dt=.005)
            direct._sim_step_counter += 1
            self._physics_steps += 1
            snapshot, diagnostics = self._snapshot_and_physics()
            substeps.append(snapshot)
            motor_steps.append(motor)
            diagnostics_steps.append(diagnostics)
            if any(diagnostics["failure_reasons"]):
                self._faulted = True
                break
        self._control_steps += 1
        direct.common_step_counter += 1
        direct.episode_length_buf += 1
        if (not np.array_equal(_numpy(direct._pose_reset_counts), self._initial_reset_counts)
                or not np.array_equal(_numpy(direct.pose_ids), self._initial_pose_ids)):
            raise RuntimeError("连续Isaac阶段运行期间发生了额外物理重置")
        elapsed = float(direct.sim.current_time) - self._initial_sim_time
        time_tolerance = max(1e-6, np.finfo(np.float32).eps * max(1., elapsed))
        if (direct._sim_step_counter != self._initial_sim_step + self._physics_steps
                or int(direct.sim.current_time_step_index) != self._initial_native_sim_step + self._physics_steps
                or abs(elapsed - self._physics_steps * .005) > time_tolerance):
            raise RuntimeError("连续Isaac物理子步或仿真时间计数不同")
        snapshot.frame_id = self._control_steps
        reasons = [sorted({reason for row in diagnostics_steps for reason in row["failure_reason_lists"][index]})
                   for index in range(self.count)]
        diag = {"failure_reasons": ["|".join(row) for row in reasons], "failure_reason_lists": reasons,
            "completed_physics_substeps": len(substeps), "substeps": diagnostics_steps,
            "physical_substep_states": [row.arrays() for row in substeps],
            "leg_targets_rad": _numpy(direct._leg_targets),
            "wheel_targets_rad_s": _numpy(direct._wheel_targets * direct._wheel_signs),
            "computed_motor_torque_nm": np.stack([row["computed_motor_torque_nm"] for row in motor_steps], axis=1),
            "applied_motor_torque_nm": np.stack([row["applied_motor_torque_nm"] for row in motor_steps], axis=1),
            "motor_saturation": np.stack([row["motor_saturation"] for row in motor_steps], axis=1),
            "pace": [row["pace"] for row in motor_steps],
            "source_effort_limits_nm": self._source_effort.copy(),
            "limits_and_effort_readback_verified": True, "reset_counts_unchanged": True,
            "physics_state_written_after_initialization": False}
        for name in ("maximum_body_linear_speed_m_s", "maximum_body_angular_speed_rad_s",
                     "maximum_joint_speed_rad_s", "maximum_loop_error_m", "maximum_joint_limit_violation_rad"):
            diag[name] = np.max([row[name] for row in diagnostics_steps], axis=0)
        diag["minimum_collision_height_m"] = np.min([row["minimum_collision_height_m"] for row in diagnostics_steps], axis=0)
        if self._faulted:
            torch.save({"snapshot": vars(snapshot), "diagnostics": diag}, self.output / "fault_substep.pt")
        return snapshot, diag

    def render(self):
        if not self._initialized or self._closed or not self._render_enabled:
            raise RuntimeError("连续Isaac相机没有启用或环境已经关闭")
        before = self.direct.robot.data.joint_pos.clone()
        root = self.direct.robot.data.root_link_state_w.clone()
        time_before = float(self.direct.sim.current_time)
        physics_before = int(self.direct.sim.current_time_step_index)
        # 先创建RGB读取器，再显式刷新一次图像；渲染本身不推进物理。
        if not hasattr(self.direct, "_rgb_annotator"):
            self.direct.render(recompute=True)
        self.direct.sim.render()
        image = self.direct.render(recompute=True)
        if (not torch.equal(before, self.direct.robot.data.joint_pos)
                or not torch.equal(root, self.direct.robot.data.root_link_state_w)
                or float(self.direct.sim.current_time) != time_before
                or int(self.direct.sim.current_time_step_index) != physics_before):
            raise RuntimeError("相机渲染修改了连续Isaac物理状态")
        if image is None or image.shape != (360, 640, 3):
            raise ValueError("连续Isaac实际相机输出尺寸不同")
        return image.copy()

    def close(self):
        if self._closed:
            return
        if self.direct is not None:
            self.direct.close()
        self._closed = True
