from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np

from policy_switching.backends.mujoco import MujocoBackend
from policy_switching.contracts import JOINTS, ROOT, write_json
from .control import MODES, MOTOR_JOINTS, TransmissionController, make_encoder_histories
from .geometry import MotorTransmission


DEFAULT_GEOMETRY = ROOT / "policy_switching/artifacts/switch_common_nonwheel60_mujoco_all8_20261123_a/models/environment_00/model.xml"


class MujocoTransmissionBackend(MujocoBackend):
    def __init__(self, output, *, control_mode=MODES[1], geometry_mjcf_path=DEFAULT_GEOMETRY, **kwargs):
        if control_mode not in MODES:
            raise ValueError(f"未知传动验证条件：{control_mode}")
        super().__init__(output, motor_joint_names=JOINTS if control_mode == MODES[0] else MOTOR_JOINTS, **kwargs)
        self.control_mode = control_mode
        geometry_mjcf_path = Path(geometry_mjcf_path).resolve()
        manifest_path = geometry_mjcf_path.with_name("manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_sha = hashlib.sha256(geometry_mjcf_path.read_bytes()).hexdigest()
        if manifest.get("model_sha256") != model_sha:
            raise ValueError("传动几何MJCF与manifest摘要不符")
        self.transmission_geometry = MotorTransmission.from_mjcf(geometry_mjcf_path)
        if self.transmission_geometry.identity["model_sha256"] != model_sha:
            raise ValueError("传动几何模型读取后的摘要不符")
        self.controls = [TransmissionController(self.transmission_geometry,
            self.parameters["stiffness"][i:i + 1], self.parameters["damping"][i:i + 1],
            self.parameters["effort_limits"][i:i + 1], control_mode) for i in range(self.num_envs)]
        self.control_primed = False

    def initialize(self):
        snapshot = super().initialize()
        # 基类的geometry保存碰撞体元数据，几何测量继续由基类使用。
        self.collider_geometry = self.geometry
        self.geometry = self.transmission_geometry
        self.prime_control(snapshot)
        self.parameter_report.update({"control_mode": self.control_mode,
            "motor_joint_names": list(self.motor_joint_names), "transmission": self.geometry.identity,
            "parameters_unchanged_from_source": self.control_mode == MODES[0],
            "inertial_parameters_unchanged": True, "native_pd_unchanged": True,
            "actuation_placement_changed": self.control_mode != MODES[0],
            "preserved_mass_com_inertia_limits_armature": True,
            "pace_coordinate_approximation": self.control_mode == MODES[2]})
        write_json(self.output / "parameters.json", self.parameter_report)
        return snapshot

    def prime_control(self, snapshot):
        for index, control in enumerate(self.controls):
            control.prime(snapshot.joint_position[index:index + 1], snapshot.joint_names)
        self.control_primed = True

    def _geometry(self, env_index):
        if not hasattr(self, "collider_geometry"):
            return super()._geometry(env_index)
        geometry = self.geometry
        self.geometry = self.collider_geometry
        try:
            return super()._geometry(env_index)
        finally:
            self.geometry = geometry

    def _compute_effort(self, env_index, targets):
        if not self.control_primed:
            raise RuntimeError("传动控制器尚未按真实初态初始化")
        data, mapping = self.data[env_index], self.maps[env_index]
        effort, audit = self.controls[env_index].compute_targets(np.asarray(targets, dtype=float)[None],
            data.qpos[mapping["qadr"]][None], data.qvel[mapping["vadr"]][None], self.joint_names)
        return effort[0], {"transmission": audit, "targets": targets.tolist(), "groups": {}}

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
