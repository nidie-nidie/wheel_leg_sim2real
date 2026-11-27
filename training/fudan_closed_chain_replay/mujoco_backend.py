from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from mujoco_sim2sim.backend import Backend as PairedBackend
from policy_switching.contracts import digest, write_json

from .geometry import bind_geometry, check_geometry
from .response import MappedResponse


def _reference(value, label):
    result = torch.as_tensor(value, dtype=torch.float32)
    if result.shape != (4,) or not torch.isfinite(result).all():
        raise ValueError(f"{label}必须为四个有限参考角")
    return result.clone()


class MuJoCoBackend(PairedBackend):
    def __init__(self, case, output):
        self._replay_identity = None
        self.replay_case = deepcopy(case)
        policy_arm, physical = case["policy_arm"], case["physical_case"]
        if policy_arm not in ("fudan", "scut") or case["mechanism"] != "scut":
            raise ValueError("闭链回放必须明确策略来源和完整华工机构")
        for key in ("task", "num_envs", "env_indices"):
            if case[key] != physical[key]:
                raise ValueError(f"策略与完整机构试次选择不同：{key}")
        if physical["arm"] != "scut":
            raise ValueError("MuJoCo闭链回放需要完整scut物理来源")
        selected_tasks = {"walking", "recovery"} if case["task"] == "switch" else {case["task"]}
        if set(case["sources"]) != selected_tasks:
            raise ValueError("闭链回放策略集合不完整")
        for task, source in case["sources"].items():
            if source["arm"] != policy_arm or source["task"] != task:
                raise ValueError("闭链回放策略身份与外层case不同")

        # 基类先按冻结完整机构验证模型、参数、全部关节初态和真实FK。
        super().__init__(physical, Path(output))
        try:
            self._configure_replay(case, physical, policy_arm)
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:
                error.add_note(f"MuJoCo回放适配初始化失败后的清理失败：{type(cleanup_error).__name__}: {cleanup_error}")
            raise

    def _configure_replay(self, case, physical, policy_arm):
        self.policy_arm = policy_arm
        self.physical_case = deepcopy(physical)
        self.solver_substeps = 20
        task = "walking" if case["task"] == "walking" else "recovery"
        source = case["sources"][task]
        self.action_reference_rad = _reference(source["action_reference_rad"], "策略动作参考")
        self.observation_reference_rad = _reference(
            source["action_contract"]["observation_reference_rad"], "策略观测参考")
        for other in case["sources"].values():
            torch.testing.assert_close(self.observation_reference_rad,
                _reference(other["action_contract"]["observation_reference_rad"], "策略观测参考"),
                atol=0., rtol=0.)
        asset = self.source["metadata"]["asset"]["path"]
        binding = bind_geometry(asset, self._transmission, self.geometry, self.output)
        motor_positions = []
        for index, mapping in enumerate(self.maps):
            position = torch.tensor(self.data[index].qpos[mapping["active_qadr"]], dtype=torch.float32)[None]
            motor_positions.append(position[:, :4])
            if policy_arm == "fudan":
                response = MappedResponse(self.response[index], self._transmission)
                response.prime(position)
                response.clear_records()
                self.response[index] = response
        contracts = [response.contract() for response in self.response]
        if any(contract != contracts[0] for contract in contracts[1:]):
            raise ValueError("MuJoCo逐环境执行器响应合同不同")
        self._replay_identity = {
            "schema": "FudanClosedChainMuJoCoAdaptationV1", "policy_arm": policy_arm,
            "mechanism": "scut", "physical_case": self.physical_case,
            "policy_checkpoints": {key: row["checkpoint"] for key, row in case["sources"].items()},
            "source_training_assets": {key: row["asset"] for key, row in case["sources"].items()},
            "runtime_asset": self.source["metadata"]["asset"], "geometry_binding": binding,
            "physical_parameters_sha256": self.source["parameters_sha256"],
            "selected_environment_indices": self.source["indices"].tolist(),
            "action_reference_rad": self.action_reference_rad.tolist(),
            "observation_reference_rad": self.observation_reference_rad.tolist(),
            "control_path": "virtual_response_JT_actual_loss_limits" if policy_arm == "fudan"
                else "actual_MIT_response_actual_loss_limits",
            "response": contracts[0], "training_physics_equivalent": False,
            "hardware_verified": False, "mapping_force_records": "response_compute_before_actual_friction_and_limits",
        }
        write_json(self.output / "adaptation.json", self._replay_identity)
        write_json(self.output / "geometry_math.json", check_geometry(self._transmission, torch.cat(motor_positions)))
        self._state_cache = None

    def audit(self):
        result = super().audit()
        if self._replay_identity is not None:
            result["replay_adaptation"] = deepcopy(self._replay_identity)
        return result

    def _save_fault(self, index, failures, loop, minimum, peaks, warnings, contacts, substep):
        seal = super()._save_fault(index, failures, loop, minimum, peaks, warnings, contacts, substep)
        if self.policy_arm == "fudan":
            path = self.output / f"mapping_fault_{index:03d}_{self.per_environment_physics_steps[index]:08d}.pt"
            with path.open("xb") as stream:
                torch.save({"schema": "FudanClosedChainMuJoCoMappingFailureV1",
                    "physics_fault": deepcopy(seal), "environment": index,
                    "records": self.response[index].records,
                    "actual_friction_parameters": {"dry_nm": self.dry[index], "viscous_nm_s_per_rad": self.viscous[index]},
                    "actual_requested_nm": self.last_unclipped_effort[index],
                    "actual_limited_nm": self.last_effort[index],
                    "saved_before_retirement": True}, stream)
            seal["mapping_evidence"] = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}
        return seal

    @torch.inference_mode()
    def step(self, action, live):
        mapped = self.policy_arm == "fudan"
        if mapped:
            for response in self.response:
                response.clear_records()
        before = self.per_environment_physics_steps.copy()
        result = super().step(action, live)
        if not mapped:
            return result

        rows = [response.records for response in self.response]
        expected = (self.per_environment_physics_steps - before + 4) // 5
        if any(len(records) != int(count) or len(records) > 4
               for records, count in zip(rows, expected, strict=True)):
            raise ValueError("MuJoCo映射记录与真实5ms响应次数不同")
        fields = self.response[0].evidence()
        recorded = torch.zeros((self.count, 4), dtype=torch.bool)
        for key, template in fields.items():
            if template.shape[0] != 1 or not template.is_floating_point():
                raise ValueError("逐环境映射证据必须包含一个浮点状态")
            values = torch.full((self.count, 4, *template.shape[1:]), torch.nan, dtype=template.dtype)
            for index, records in enumerate(rows):
                for substep, record in enumerate(records):
                    if record.keys() != fields.keys() or record[key].shape != template.shape:
                        raise ValueError("MuJoCo映射记录字段或维度发生变化")
                    if not torch.isfinite(record[key]).all():
                        raise FloatingPointError("真实映射响应记录包含非有限值")
                    values[index, substep] = record[key][0]
                    recorded[index, substep] = True
            result[key] = values
        dq = result["mapping_motor_velocity"]
        loss, requested, limited = (torch.full_like(dq, torch.nan) for _ in range(3))
        # 使用原施力函数相同的单环境维度重算，保留录像逐项精确配对。
        for index, records in enumerate(rows):
            for substep, record in enumerate(records):
                velocity = record["mapping_motor_velocity"][0]
                friction = self.dry[index] * torch.tanh(velocity / .05) + self.viscous[index] * velocity
                raw = record["mapping_motor_effort_nm"][0] - friction
                loss[index, substep], requested[index, substep] = friction, raw
                limited[index, substep] = raw.clamp(-self.effort_limits[index], self.effort_limits[index])
        result.update(mapping_actual_friction_nm=loss, mapping_actual_requested_nm=requested,
            mapping_actual_limited_nm=limited, mapping_recorded=recorded,
            mapping_physics_step=torch.full((self.count, 4), -1, dtype=torch.int64))
        for index, records in enumerate(rows):
            count = len(records)
            if count:
                result["mapping_physics_step"][index, :count] = torch.as_tensor(
                    before[index] + 5 * np.arange(count), dtype=torch.int64)
                torch.testing.assert_close(requested[index, count - 1], self.last_unclipped_effort[index], atol=0., rtol=0.)
                torch.testing.assert_close(limited[index, count - 1], self.last_effort[index], atol=0., rtol=0.)
        return result
