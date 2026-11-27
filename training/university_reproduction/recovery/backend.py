from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import traceback

import torch

from policy_switching.contracts import REFERENCE, digest, write_json
from university_reproduction.common.backend import SharedPhysicsBackend, _identity, _values
from university_reproduction.paths import project_path


PEAK_NAMES = ("maximum_knee_limit_excess_rad", "maximum_body_linear_speed_m_s",
              "maximum_body_angular_speed_rad_s", "maximum_joint_speed_rad_s")


class RecoveryPhysicsBackend(SharedPhysicsBackend):
    def __init__(self, arm, num_envs, device, seed, run_dir, pose_bank, record_guard_events=True,
                 physics_contract=None):
        # 父类构造期间也会分派到reset；这一阶段的站姿不是起身回合。
        self._recovery_phase = "standing_backend_construction"
        super().__init__(arm, num_envs, device, seed, run_dir,
                         record_guard_events=record_guard_events, physics_contract=physics_contract)
        try:
            self._initialize_recovery(pose_bank)
        except BaseException as error:
            # 起身安装失败时构造器尚未返回，必须自行释放调用帧持有的PhysX view和场景。
            traceback.clear_frames(error.__traceback__)
            try:
                self.close()
            except BaseException as cleanup_error:
                error.add_note(f"起身物理初始化清理失败：{type(cleanup_error).__name__}: {cleanup_error}")
            raise

    def _initialize_recovery(self, pose_bank):
        from recovery.multi_pose_bank import POSE_IDS, load_multi_pose_bank

        self.pose_bank_path = project_path(pose_bank)
        self.pose_records, self.pose_bank_identity = load_multi_pose_bank(self.pose_bank_path)
        self.source_pose_ids = tuple(POSE_IDS)
        self.construction_pose_validation = deepcopy(self.initial_pose_validation)
        construction_audit = super().audit()
        construction_readback = json.loads(Path(construction_audit["readback_path"]).read_text(encoding="utf-8"))
        construction_path = self.run_dir / "physical_readback_standing_construction.json"
        write_json(construction_path, construction_readback)
        self._recovery_phase = "recovery_task_initialization"
        reference_report = self._install_action_reference()

        # 参数摘要包含动作合同；仅在尚未控制时建立一次本任务的最终基线。
        if self.control_steps != 0 or self.physics_steps != 0:
            raise ValueError("起身动作参考只能在首个控制步前安装")
        self._parameter_sha = None
        recovery_audit = super().audit()
        recovery_readback = json.loads(Path(recovery_audit["readback_path"]).read_text(encoding="utf-8"))
        before_parameters = deepcopy(construction_readback["parameters"])
        after_parameters = deepcopy(recovery_readback["parameters"])
        before_parameters.pop("action_contract")
        after_parameters.pop("action_contract")
        if _identity(before_parameters) != _identity(after_parameters):
            raise ValueError("起身初始化改变了动作合同之外的真实物理参数")
        self._parameter_sha = recovery_audit["parameters_sha256"]
        self._frozen_parameter_sha = self._parameter_sha
        self._assert_recovery_action()
        self._install_pose_bank()
        self._assert_recovery_action()
        self.last_minimum_height = torch.full((self.count,), torch.inf, device=self.device)
        self.last_maximum_loop = torch.zeros(self.count, device=self.device)
        self.last_peaks = {name: torch.zeros(self.count, device=self.device) for name in PEAK_NAMES}
        self.last_physical_result = None
        self._guard_samples = 0
        ids = torch.arange(self.count, device=self.device)
        self.initial_recovery_pose_validation = self.reset(ids, ids.remainder(8))
        self._initialize_extrema_from_reset()
        final_audit = self.audit()
        self.initialization_report = {
            "schema": "UniversityRecoveryBackendInitializationV1", "arm": self.arm,
            "standing_construction_validation": self.construction_pose_validation,
            "recovery_pose_validation": self.initial_recovery_pose_validation,
            "standing_parameters_sha256": construction_audit["parameters_sha256"],
            "recovery_parameters_sha256": final_audit["parameters_sha256"],
            "physical_parameters_excluding_action_contract_sha256": _identity(after_parameters),
            "physical_parameters_unchanged": True,
            "standing_readback": {"path": str(construction_path), "sha256": digest(construction_path)},
            "recovery_readback": {"path": final_audit["readback_path"],
                                  "sha256": digest(final_audit["readback_path"])},
            "action_reference_change": reference_report,
            "pose_bank_identity": self.pose_bank_identity,
            "physics_advanced": False, "baseline_rebuilt_before_control_only": True,
        }
        write_json(self.run_dir / "recovery_backend_initialization.json", self.initialization_report)
        self._metadata.update({
            "schema": "UniversityRecoveryPhysicsBackendV1", "task": "eight_pose_recovery",
            "action_contract": self.action_contract,
            "pose_bank": {"path": str(self.pose_bank_path), **deepcopy(self.pose_bank_identity)},
            "source_pose_ids": list(self.source_pose_ids),
            "standing_construction_validation": self.construction_pose_validation,
            "initial_recovery_pose_validation": self.initial_recovery_pose_validation,
            "nominal_action_reference": reference_report,
            "parameters_sha256": self._frozen_parameter_sha,
            "initialization_report": {"path": str(self.run_dir / "recovery_backend_initialization.json"),
                                      "sha256": digest(self.run_dir / "recovery_backend_initialization.json")},
            "serial_recovery_model_limitation": (
                "auxiliary_link_inertia_merged_at_reference_configuration_and_collision_approximation"
                if self.arm == "fudan" else None),
        })
        self._recovery_phase = "recovery_runtime"

    def _install_action_reference(self):
        construction_reference = self.action_reference_rad.clone()
        construction_contract = deepcopy(self.action_contract)
        nominal_virtual = torch.as_tensor(REFERENCE, device=self.device, dtype=torch.float32)
        residual_max = 0.
        if self.arm == "scut":
            nominal, effective, projected = self._transmission.inverse(
                nominal_virtual[None], construction_reference[None], project_limits=False)
            if projected.any() or not torch.equal(effective[0], nominal_virtual):
                raise ValueError("起身名义虚拟参考不得经限位投影修改")
            readback, _ = self._transmission.forward(nominal)
            residual = torch.atan2(torch.sin(readback - nominal_virtual), torch.cos(readback - nominal_virtual))
            if not torch.isfinite(residual).all() or residual.abs().gt(1e-5).any():
                raise ValueError("起身名义电机参考的正向回代不满足1e-5rad")
            residual_max = float(residual.abs().amax())
            self.action_reference_rad = nominal[0].clone()
        else:
            self.action_reference_rad = nominal_virtual.clone()
        if not torch.isfinite(self.action_reference_rad).all():
            raise ValueError("起身名义动作参考必须为有限四维角度")
        self.observation_reference_rad = nominal_virtual.clone()
        self.action_contract = deepcopy(construction_contract)
        self.action_contract["action_schema"]["version"] = f"UniversityRecoveryActionV1/{self.arm}"
        self.action_contract["action_schema"]["reference_rad"] = _values(self.action_reference_rad)
        self.action_contract.update({
            "action_reference_rad": _values(self.action_reference_rad),
            "observation_reference_rad": _values(self.observation_reference_rad),
            "task": "eight_pose_recovery",
            "nominal_reference_source": "legacy_recovery_REFERENCE",
            "nominal_inverse_initialization_only": self.arm == "scut",
            "virtual_target_inverse": False, "jacobian_transpose_actuation": False,
        })
        self._metadata["action_contract"] = self.action_contract
        self._frozen_action_reference = self.action_reference_rad.clone()
        self._frozen_observation_reference = self.observation_reference_rad.clone()
        self._frozen_action_contract_sha = _identity(self.action_contract)
        return {
            "standing_action_contract": construction_contract,
            "recovery_action_contract": deepcopy(self.action_contract),
            "standing_actual_reference_rad": _values(construction_reference),
            "recovery_actual_reference_rad": _values(self.action_reference_rad),
            "common_observation_reference_rad": _values(nominal_virtual),
            "inverse_calls_for_nominal_initialization": int(self.arm == "scut"),
            "inverse_limit_projection": False, "maximum_forward_residual_rad": residual_max,
            "transmission_geometry": None if self._transmission is None else deepcopy(self._transmission.identity),
        }

    def _assert_recovery_action(self):
        if not hasattr(self, "_frozen_action_contract_sha"):
            return
        if (not torch.equal(self.action_reference_rad, self._frozen_action_reference)
                or not torch.equal(self.observation_reference_rad, self._frozen_observation_reference)
                or _identity(self.action_contract) != self._frozen_action_contract_sha):
            raise ValueError("起身动作或观测参考在初始化后改变")
        if (hasattr(self, "_frozen_parameter_sha")
                and self._parameter_sha != self._frozen_parameter_sha):
            raise ValueError("起身真实参数基线被重新建立")

    def _install_pose_bank(self):
        joint_values, joint_velocities, root_values, body_values = [], [], [], []
        for pose in self.pose_records:
            if not set(self.joint_names) <= set(pose["joint_names"]) or not set(self.body_names) <= set(pose["body_names"]):
                raise ValueError("起身姿态缺少本机构的真实关节或刚体")
            joint_order = [pose["joint_names"].index(name) for name in self.joint_names]
            body_order = [pose["body_names"].index(name) for name in self.body_names]
            if any(value != 0. for value in (*pose["joint_velocities"], *pose["root_state_wxyz"][7:])):
                raise ValueError("八姿态必须使用文件明确保存的完全零速度")
            joint_values.append([pose["joint_positions"][index] for index in joint_order])
            joint_velocities.append([pose["joint_velocities"][index] for index in joint_order])
            root_values.append(pose["root_state_wxyz"])
            # 源逐体位姿使用XYZW，父类真实FK检查使用WXYZ；位置仍为源环境局部坐标。
            body_values.append([[row[0], row[1], row[2], row[6], row[3], row[4], row[5]]
                                for index in body_order for row in [pose["body_poses_xyzw"][index]]])
        self._bank_q = torch.tensor(joint_values, device=self.device, dtype=torch.float32)
        self._bank_dq = torch.tensor(joint_velocities, device=self.device, dtype=torch.float32)
        self._bank_root = torch.tensor(root_values, device=self.device, dtype=torch.float32)
        self._bank_body = torch.tensor(body_values, device=self.device, dtype=torch.float32)
        if any(not torch.isfinite(value).all() for value in
               (self._bank_q, self._bank_dq, self._bank_root, self._bank_body)):
            raise ValueError("起身姿态张量包含非有限值")

    @torch.inference_mode()
    def reset(self, ids, seed_ids):
        self._assert_recovery_action()
        phase = getattr(self, "_recovery_phase", "standing_backend_construction")
        report = super().reset(ids, seed_ids)
        self._assert_recovery_action()
        if self.record_guard_events and report["environments"]:
            selected = torch.as_tensor(seed_ids, device=self.device, dtype=torch.long)
            event = {
                "schema": "UniversityRecoveryResetEventV1", "phase": phase,
                "recovery_episode_reset": phase not in ("standing_backend_construction", "closure_substep_isolation"),
                "control_step": self.control_steps, "physics_step": self.physics_steps,
                "environment_ids": _values(torch.as_tensor(ids, device=self.device, dtype=torch.long)),
                "source_indices": _values(selected),
                "source_pose_ids": ([self.source_pose_ids[index] for index in _values(selected)]
                                    if hasattr(self, "source_pose_ids") else None),
                "pose_bank_identity_sha256": (self.pose_bank_identity["bank_identity_sha256"]
                                               if hasattr(self, "pose_bank_identity") else None),
                "standing_bank_identity": deepcopy(self.standing_bank) if phase == "standing_backend_construction" else None,
                "validation": report,
            }
            with (self.run_dir / "recovery_reset_events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        return report

    def _initialize_extrema_from_reset(self):
        data = self.robot.data
        loops = self.geometry.loop_errors(data.body_link_pos_w, data.body_link_quat_w)
        if self.geometry.loop_count:
            self.last_maximum_loop.copy_(loops.amax(-1))
        self.last_minimum_height.copy_(self.geometry.collider_minimum_heights(
            data.body_link_pos_w, data.body_link_quat_w, self.origins).amin(-1))
        self.last_peaks["maximum_body_linear_speed_m_s"].copy_(data.body_com_vel_w[..., :3].norm(dim=-1).amax(-1))
        self.last_peaks["maximum_body_angular_speed_rad_s"].copy_(data.body_com_vel_w[..., 3:].norm(dim=-1).amax(-1))
        self.last_peaks["maximum_joint_speed_rad_s"].copy_(data.joint_vel.abs().amax(-1))

    def _isolate_loop_environments(self, ids, new_fault_record):
        phase = self._recovery_phase
        self._recovery_phase = "closure_substep_isolation"
        try:
            super()._isolate_loop_environments(ids, new_fault_record)
        finally:
            self._recovery_phase = phase

    def _guard(self, before, inputs):
        failures, loop, minimum, peaks = super()._guard(before, inputs)
        self.last_minimum_height.copy_(torch.minimum(self.last_minimum_height, minimum))
        self.last_maximum_loop.copy_(torch.maximum(self.last_maximum_loop, loop))
        for name, value in peaks.items():
            self.last_peaks[name].copy_(torch.maximum(self.last_peaks[name], value))
        self._guard_samples += 1
        return failures, loop, minimum, peaks

    @torch.inference_mode()
    def step(self, action):
        self._assert_recovery_action()
        self.last_minimum_height.fill_(torch.inf)
        self.last_maximum_loop.zero_()
        for value in self.last_peaks.values():
            value.zero_()
        self._guard_samples = 0
        self.last_physical_result = None
        result = super().step(action)
        if self._guard_samples != 4:
            raise ValueError("起身逐环境物理极值没有覆盖四个真实子步")
        self._assert_recovery_action()
        self.last_physical_result = result
        return result

    def audit(self):
        self._assert_recovery_action()
        return super().audit()
