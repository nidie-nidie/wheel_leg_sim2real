from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from policy_switching.contracts import JOINTS, ROOT, check_limits, write_json
from policy_switching.motor_transmission.geometry import MotorTransmission
from policy_switching.motor_transmission.control import MOTOR_JOINTS, TransmissionController, make_encoder_histories
from policy_switching.backends.isaac import IsaacBackend, _numpy


class IsaacTransmissionBackend(IsaacBackend):
    def __init__(self, output: Path, device="cuda:0", pose_ids=tuple(range(8)),
                 source_env_ids=tuple(range(8)), render=False, control_mode="chassis_mapped_ideal",
                 geometry_mjcf_path=None):
        if control_mode not in ("chassis_mapped_ideal", "chassis_mapped_legacy_pace"):
            raise ValueError("Isaac传动后端只支持两个底盘实际电机模式；虚拟直驱基线使用MuJoCo")
        super().__init__(output, device=device, pose_ids=pose_ids, source_env_ids=source_env_ids,
                         render=render)
        self.control_mode = control_mode
        self.geometry_mjcf_path = Path(geometry_mjcf_path).resolve() if geometry_mjcf_path else (
            ROOT / "artifacts/switch_common_nonwheel60_mujoco_all8_20261123_a/models/environment_00/model.xml")
        self.geometry = None
        self.transmission = None
        self._transmission_configured = False
        self._needs_prime = True
        self._transmission_steps = []
        self._source_native_effort = None
        self._mapped_native_effort = None

    def _verify_geometry_source(self):
        manifest_path = self.geometry_mjcf_path.with_name("manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest.get("model_sha256")
        actual = self.geometry_mjcf_path.read_bytes()
        actual_sha = hashlib.sha256(actual).hexdigest()
        if expected != actual_sha:
            raise ValueError("Isaac传动几何模型摘要与manifest不同")
        return manifest, actual_sha

    @torch.inference_mode()
    def initialize(self):
        initial = super().initialize()
        manifest, model_sha = self._verify_geometry_source()
        self.geometry = MotorTransmission.from_mjcf(self.geometry_mjcf_path)
        if self.geometry.identity["model_sha256"] != model_sha:
            raise ValueError("Isaac传动几何加载后的模型摘要不同")
        self.transmission = TransmissionController(self.geometry, self._source_stiffness,
            self._source_damping, self._source_effort, self.control_mode)
        native = _numpy(self.direct.robot.root_physx_view.get_dof_max_forces())
        self._source_native_effort = native.copy()
        self._mapped_native_effort = native.copy()
        ids = {name: self._joint_names.index(name) for name in self._joint_names}
        self._mapped_native_effort[:, ids["jIJ"]] = self._source_effort[:, JOINTS.index("jOP")]
        self._mapped_native_effort[:, ids["jAB"]] = self._source_effort[:, JOINTS.index("jGH")]
        self._mapped_native_effort[:, ids["jOP"]] = 0.
        self._mapped_native_effort[:, ids["jGH"]] = 0.
        self.direct.robot.write_joint_effort_limit_to_sim(
            torch.as_tensor(self._mapped_native_effort, dtype=torch.float32, device=self.direct.device))
        for group in ("legs", "wheels"):
            self.direct.robot.actuators[group].stiffness.zero_()
            self.direct.robot.actuators[group].damping.zero_()
        self._transmission_configured = True
        self._needs_prime = True
        self.prime_control()
        self.parameter_report = self.audit_parameters()
        self.parameter_report.update(control_mode=self.control_mode,
            geometry_identity=deepcopy(self.geometry.identity), geometry_manifest=manifest,
            source_native_effort_limits_nm=self._source_native_effort.tolist(),
            mapped_native_effort_limits_nm=self._mapped_native_effort.tolist(),
            virtual_motor_joint_names=list(JOINTS), actual_motor_joint_names=list(MOTOR_JOINTS),
            native_pd_submission="zero", full_axis_force_submission=True,
            old_virtual_actuator_output="zeroed_and_overwritten_before_physics",
            source_virtual_stiffness_nm_per_rad=self._source_stiffness.tolist(),
            source_virtual_damping_nm_s_per_rad=self._source_damping.tolist())
        write_json(self.output / "parameters.json", self.parameter_report)
        return initial

    def prime_control(self, snapshot=None):
        if self.transmission is None:
            raise RuntimeError("传动控制器尚未初始化")
        q = _numpy(self.direct.robot.data.joint_pos)
        self.transmission.prime(q, self._joint_names)
        self._needs_prime = False

    def _check_constraints(self):
        if not self._transmission_configured:
            return super()._check_constraints()
        direct, view = self.direct, self.direct.robot.root_physx_view
        check_limits(self._joint_names, _numpy(view.get_dof_limits()))
        native = _numpy(view.get_dof_max_forces())
        np.testing.assert_allclose(native, self._mapped_native_effort, atol=1e-5, rtol=0)
        np.testing.assert_allclose(_numpy(direct._effort_limits), self._source_effort, atol=1e-5, rtol=0)
        if (view.get_dof_stiffnesses() != 0).any() or (view.get_dof_dampings() != 0).any():
            raise ValueError("连续Isaac的原生关节PD不再为零")
        for group in ("legs", "wheels"):
            actuator = direct.robot.actuators[group]
            columns = [JOINTS.index(name) for name in actuator.joint_names]
            for field, source in (("effort_limit", self._source_effort),
                                  ("effort_limit_sim", self._source_effort),
                                  ("stiffness", np.zeros_like(self._source_stiffness)),
                                  ("damping", np.zeros_like(self._source_damping))):
                np.testing.assert_allclose(_numpy(getattr(actuator, field)), source[:, columns], atol=1e-5, rtol=0)
        expected_armature = np.full((self.count, 26), .005)
        expected_armature[:, self._control_ids] = .05
        np.testing.assert_allclose(_numpy(view.get_dof_armatures()), expected_armature, atol=1e-8, rtol=0)

    def audit_parameters(self):
        if not self._transmission_configured:
            return super().audit_parameters()
        self._check_constraints()
        self._check_fixed_parameters()
        view = self.direct.robot.root_physx_view
        result = deepcopy(self.parameter_report)
        result.update(frame_id=self._control_steps, physics_step=self._physics_steps,
            time_s=self._physics_steps * .005, parameters_unchanged_from_source=False,
            inertial_parameters_unchanged=True, native_pd_unchanged=True,
            actuation_placement_changed=True, effort_limit_placement_changed=True,
            transmission_geometry=deepcopy(self.geometry.identity), control_mode=self.control_mode,
            native_effort_limits_nm=_numpy(view.get_dof_max_forces()).tolist(),
            actual_motor_joint_names=list(MOTOR_JOINTS),
            physx_actuation_readback="available" if self._actuation_getter() is not None else "unavailable")
        result["joint_limit_and_effort_contract"] = {
            "joint_names": list(self._joint_names), "limited_joint_names": ["jOP", "jGH"],
            "source_virtual_joint_names": list(JOINTS), "actual_motor_joint_names": list(MOTOR_JOINTS),
            "source_effort_limits_nm": self._source_effort.tolist(),
            "actual_native_effort_limits_nm": _numpy(view.get_dof_max_forces()).tolist(),
            "all_26_native_stiffness": _numpy(view.get_dof_stiffnesses()).tolist(),
            "all_26_native_damping": _numpy(view.get_dof_dampings()).tolist(),
            "all_26_armature_kg_m2": _numpy(view.get_dof_armatures()).tolist(),
            "source_checkpoint_sha256": self.source_identity["checkpoint_sha256"], "verified": True}
        return result

    def _actuation_getter(self):
        view = self.direct.robot.root_physx_view
        if hasattr(view, "get_dof_actuation_forces"):
            return view.get_dof_actuation_forces
        physics_view = getattr(view, "_physics_view", None)
        if physics_view is not None and hasattr(physics_view, "get_dof_actuation_forces"):
            return physics_view.get_dof_actuation_forces
        return None

    def _submit_control(self, action):
        direct = self.direct
        direct.robot.set_joint_position_target(direct._leg_targets, joint_ids=direct._leg_ids)
        direct.robot.set_joint_velocity_target(direct._wheel_targets * direct._wheel_signs,
                                               joint_ids=direct._wheel_ids)
        before_pace = {name: direct.robot.actuators[name].response.steps.clone()
                       for name in ("legs", "wheels")}
        direct.scene.write_data_to_sim()
        if any(not torch.equal(direct.robot.actuators[name].response.steps, before_pace[name] + 1)
               for name in before_pace):
            raise RuntimeError("每个5ms子步必须恰好推进一次PACE目标历史")
        if self._needs_prime:
            self.prime_control()
        effort, audit = self.transmission.compute(action, _numpy(direct.robot.data.joint_pos),
            _numpy(direct.robot.data.joint_vel), self._joint_names)
        full = np.zeros((self.count, len(self._joint_names)), dtype=np.float32)
        ids = {name: self._joint_names.index(name) for name in self._joint_names}
        for column, name in enumerate(MOTOR_JOINTS):
            full[:, ids[name]] = effort[:, column]
        command = torch.as_tensor(full, dtype=torch.float32, device=direct.device)
        direct.robot.root_physx_view.set_dof_actuation_forces(command, direct.robot._ALL_INDICES)
        getter = self._actuation_getter()
        if getter is None:
            readback, readback_status = None, "unavailable"
        else:
            readback = _numpy(getter())
            np.testing.assert_allclose(readback, full, atol=1e-5, rtol=0)
            readback_status = "verified"
        audit["full26_submitted_effort_nm"] = full.copy()
        audit["physx_actuation_readback_effort_nm"] = None if readback is None else readback.copy()
        audit["physx_actuation_readback"] = readback_status
        audit["computed_motor_torque_nm"] = audit["unclipped_motor_effort_nm"].copy()
        audit["applied_motor_torque_nm"] = audit["applied_motor_effort_nm"].copy()
        audit["pace"] = {name: {"pointer": int(direct.robot.actuators[name].response.pointer),
                                 "steps": _numpy(direct.robot.actuators[name].response.steps)}
                         for name in ("legs", "wheels")}
        self._transmission_steps.append(audit)
        return audit

    def make_observation_histories(self):
        return make_encoder_histories(self, self.control_mode)

    def make_sensor_encoder_transform(self):
        if self.control_mode == MODES[0]:
            return None

        def transform(snapshot):
            motor_ids = [snapshot.joint_names.index(name) for name in MOTOR_JOINTS]
            q_motor = snapshot.joint_position[:, motor_ids]
            dq_motor = snapshot.joint_velocity[:, motor_ids]
            q_virtual, jacobian = self.geometry.forward(q_motor[:, :4])
            dq_virtual = np.einsum("nij,nj->ni", jacobian, dq_motor[:, :4])
            return (np.concatenate((q_virtual, q_motor[:, 4:]), axis=1),
                    np.concatenate((dq_virtual, dq_motor[:, 4:]), axis=1))

        return transform

    @torch.inference_mode()
    def step(self, action):
        self._transmission_steps = []
        snapshot, diagnostics = super().step(action)
        diagnostics["transmission"] = self._transmission_steps
        diagnostics["full26_submitted_effort_nm"] = np.stack(
            [row["full26_submitted_effort_nm"] for row in self._transmission_steps], axis=1)
        diagnostics["physx_actuation_readback"] = [row["physx_actuation_readback"]
                                                     for row in self._transmission_steps]
        return snapshot, diagnostics


__all__ = ["IsaacTransmissionBackend"]
