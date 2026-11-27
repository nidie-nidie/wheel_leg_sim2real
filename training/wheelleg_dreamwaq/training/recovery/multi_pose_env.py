from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import torch

from .contracts import write_json
from .multi_pose_bank import POSE_IDS, load_multi_pose_bank
from .single_pose_config import build_single_pose_cfg
from .single_pose_env import SinglePoseRecoveryEnv


MULTI_POSE_VERSION = "multi_pose.v1"
_COUNT_NAMES = ("initializations", "completed_episodes", "successful_episodes", "failed_episodes", "samples")


def build_multi_pose_cfg(config: dict, *, gate_config: dict | None = None):
    if config.get("schema_version") != "MultiPoseRecoveryConfigV1":
        raise ValueError("多姿态配置版本无效")
    multi = config.get("multi_pose")
    if not isinstance(multi, dict) or set(multi) != {"bank_path", "bank_sha256"}:
        raise ValueError("多姿态配置必须明确固定姿态库路径和SHA256")
    poses, identity = load_multi_pose_bank(multi["bank_path"])
    if identity["bank_file_sha256"] != str(multi["bank_sha256"]).lower():
        raise ValueError("配置中的多姿态库SHA256不一致")
    original = Path(poses[0]["bank_record_path"])
    if Path(config["pose_path"]).resolve() != original:
        raise ValueError("多姿态基础初态必须指向库中的original完整姿态")
    single = deepcopy(config)
    single["schema_version"] = "SinglePoseRecoveryConfigV2"
    single.pop("multi_pose")
    cfg = build_single_pose_cfg(single, gate_config=config if gate_config is None else gate_config)
    # 仅复用物理构造器，运行配置和存档始终保留新任务身份。
    cfg.config = deepcopy(config)
    return cfg


class MultiPoseRecoveryEnv(SinglePoseRecoveryEnv):
    TASK_VERSION = MULTI_POSE_VERSION

    def __init__(self, cfg, render_mode=None, **kwargs):
        self._bank_records, self.pose_bank_identity = load_multi_pose_bank(cfg.config["multi_pose"]["bank_path"])
        if self.pose_bank_identity["bank_file_sha256"] != cfg.config["multi_pose"]["bank_sha256"].lower():
            raise ValueError("创建环境前姿态库发生变化")
        super().__init__(cfg, render_mode, **kwargs)
        names, bodies = self.robot.joint_names, self.robot.body_names
        if any(set(pose["joint_names"]) != set(names) or set(pose["body_names"]) != set(bodies)
               for pose in self._bank_records):
            raise ValueError("姿态库完整关节或刚体集合与实际资产不一致")
        self._bank_q = torch.tensor([[pose["joint_positions"][pose["joint_names"].index(name)] for name in names]
                                     for pose in self._bank_records], device=self.device, dtype=torch.float32)
        self._bank_root = torch.tensor([pose["root_state_wxyz"] for pose in self._bank_records],
                                       device=self.device, dtype=torch.float32)
        self._bank_bodies = torch.tensor([[pose["body_poses_xyzw"][pose["body_names"].index(name)] for name in bodies]
                                          for pose in self._bank_records], device=self.device, dtype=torch.float32)
        seed = int.from_bytes(hashlib.sha256(f"multi_pose.v1|{self.config['seed']}|poses".encode()).digest()[:8], "little")
        self._pose_generator = torch.Generator(device=self.device).manual_seed(seed & ((1 << 63) - 1))
        self.pose_ids = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self._pose_reset_counts = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._pose_initial_counts = torch.zeros(8, device=self.device, dtype=torch.long)
        self._pose_random_counts = torch.zeros_like(self._pose_initial_counts)
        self._pose_resume_counts = torch.zeros_like(self._pose_initial_counts)
        self._pose_total_counts = torch.zeros((8, len(_COUNT_NAMES)), device=self.device, dtype=torch.long)
        self._pose_rollout_counts = torch.zeros_like(self._pose_total_counts)
        self._pending_resume_pose_ids = None
        self.last_multi_pose_record = None
        self.multi_pose_reset_statistics = {"validated_states": 0, "body_position_max_abs_error_m": 0.,
                                             "body_rotation_max_error_deg": 0.}
        write_json(self._run_dir / "multi_pose_identity.json", self.pose_bank_identity)

    def parameter_readback(self):
        result = super().parameter_readback()
        result.update(version=self.TASK_VERSION, base_physics_version="single_pose.v2",
                      pose_bank_identity=deepcopy(self.pose_bank_identity))
        return result

    def _indices(self, values, upper, name):
        raw = torch.as_tensor(values, device=self.device)
        if raw.ndim != 1 or raw.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"多姿态{name}必须为一维整数")
        result = raw.to(torch.long)
        if result.numel() and ((result < 0).any() or (result >= upper).any()):
            raise ValueError(f"多姿态{name}超出范围")
        return result

    @torch.inference_mode()
    def reset_to_pose_ids(self, env_ids, pose_ids):
        ids = self._indices(env_ids, self.num_envs, "环境编号")
        selected = self._indices(pose_ids, 8, "初态编号")
        if ids.shape != selected.shape or ids.unique().numel() != ids.numel():
            raise ValueError("待重置环境与姿态必须一一对应，环境不得重复")
        if ids.numel() == 0:
            return {"environments": 0, "pose_ids": []}
        source = {"joint_names": list(self.robot.joint_names), "joint_positions": self._bank_q[selected],
                  "joint_velocities": torch.zeros((len(ids), 26), device=self.device),
                  "root_state_wxyz": self._bank_root[selected]}
        # 完整写入由公共实现完成，包括零速度、PACE prime、历史和前次动作清零。
        report = super().set_restored_pose(source, ids)
        expected = self._bank_bodies[selected]
        actual_positions = self.robot.data.body_link_pos_w[ids]
        actual_quaternions = self.robot.data.body_link_quat_w[ids].to(torch.float64)
        expected_positions = expected[..., :3] + self.scene.env_origins[ids, None]
        xyzw = expected[..., 3:]
        expected_quaternions = xyzw[..., [3, 0, 1, 2]].to(torch.float64)
        actual_quaternions /= actual_quaternions.norm(dim=-1, keepdim=True)
        expected_quaternions /= expected_quaternions.norm(dim=-1, keepdim=True)
        dot = (actual_quaternions * expected_quaternions).sum(-1).abs().clamp(0., 1.)
        angles = 2. * torch.acos(dot) * (180. / math.pi)
        body_error = (actual_positions - expected_positions).abs().amax()
        rotation_error = angles.amax()
        if (not torch.isfinite(body_error) or not torch.isfinite(rotation_error)
                or body_error > 1e-4 or rotation_error > .1):
            torch.save({"version": self.TASK_VERSION, "env_ids": ids.cpu(), "pose_ids": selected.cpu(),
                        "expected_bodies_xyzw": expected.cpu(), "actual": self.readback_state(ids, tensors=True)},
                       self._run_dir / "fault_multi_pose_reset.pt")
            raise ValueError("多姿态重置的完整27刚体位置或朝向与真实来源不同")
        initial = self._pose_reset_counts[ids] == 0
        self._pose_initial_counts += torch.bincount(selected[initial], minlength=8)
        self._pose_reset_counts[ids] += 1
        self.pose_ids[ids] = selected
        started = torch.bincount(selected, minlength=8)
        self._pose_total_counts[:, 0] += started
        self._pose_rollout_counts[:, 0] += started
        report.update(pose_ids=selected.cpu().tolist(), pose_names=[POSE_IDS[i] for i in selected.cpu().tolist()],
                      body_position_max_abs_error_m=float(body_error), body_rotation_max_error_deg=float(rotation_error))
        self.reset_validation_statistics["body_position_max_abs_error_m"] = max(
            self.reset_validation_statistics["body_position_max_abs_error_m"], float(body_error))
        stats = self.multi_pose_reset_statistics
        stats["validated_states"] += len(ids)
        stats["body_position_max_abs_error_m"] = max(stats["body_position_max_abs_error_m"], float(body_error))
        stats["body_rotation_max_error_deg"] = max(stats["body_rotation_max_error_deg"], float(rotation_error))
        return report

    @torch.inference_mode()
    def set_restored_pose(self, state=None, env_ids=None):
        if state is not None:
            raise ValueError("多姿态环境只接受姿态库完整重置；请调用reset_to_pose_ids")
        ids = self._indices(self.robot._ALL_INDICES if env_ids is None else env_ids,
                            self.num_envs, "环境编号")
        if ids.numel() == 0:
            return {"environments": 0, "pose_ids": []}
        if self._pending_resume_pose_ids is not None:
            selected = self._pending_resume_pose_ids[ids]
            self._pose_resume_counts += torch.bincount(selected, minlength=8)
        else:
            initial = self._pose_reset_counts[ids] == 0
            selected = ids.remainder(8)
            amount = int((~initial).sum())
            if amount:
                selected[~initial] = torch.randint(8, (amount,), device=self.device, generator=self._pose_generator)
                self._pose_random_counts += torch.bincount(selected[~initial], minlength=8)
        return self.reset_to_pose_ids(ids, selected)

    def _get_dones(self):
        result = super()._get_dones()
        if (self.pose_ids < 0).any():
            raise RuntimeError("多姿态环境在完整初始化前执行了控制步")
        done = self._success | self._failure
        counts = torch.stack((torch.zeros(8, device=self.device, dtype=torch.long),
            torch.bincount(self.pose_ids[done], minlength=8),
            torch.bincount(self.pose_ids[self._success], minlength=8),
            torch.bincount(self.pose_ids[self._failure], minlength=8),
            torch.bincount(self.pose_ids, minlength=8)), dim=1)
        # 此时自动重置尚未发生，归属始终为刚结束回合的起始姿态。
        self._pose_total_counts += counts
        self._pose_rollout_counts += counts
        return result

    def readback_state(self, env_ids=None, *, tensors=False):
        result = super().readback_state(env_ids, tensors=tensors)
        result["version"] = self.TASK_VERSION
        result["pose_bank_identity_sha256"] = self.pose_bank_identity["bank_identity_sha256"]
        if hasattr(self, "pose_ids"):
            ids = torch.as_tensor(self.robot._ALL_INDICES if env_ids is None else env_ids,
                                  device=self.device, dtype=torch.long)
            selected = self.pose_ids[ids].detach().cpu().clone()
            if tensors:
                result["pose_ids"] = selected
            else:
                result["pose_ids"] = selected.tolist()
                result["pose_names"] = [POSE_IDS[i] if i >= 0 else None for i in selected.tolist()]
                result["multi_pose_reset_statistics"] = dict(self.multi_pose_reset_statistics)
        return result

    def rollout_barrier(self):
        steps = self._rollout_steps
        super().rollout_barrier()
        if not steps:
            return
        counts = self._pose_rollout_counts.cpu().tolist()
        totals = self._pose_total_counts.cpu().tolist()
        allocations = torch.stack((self._pose_initial_counts, self._pose_random_counts,
                                   self._pose_resume_counts), dim=1).cpu().tolist()
        groups = {}
        for index, name in enumerate(POSE_IDS):
            row, total = counts[index], totals[index]
            value = {**dict(zip(_COUNT_NAMES, row)),
                     "success_rate": None if row[1] == 0 else row[2] / row[1],
                     "totals": dict(zip(_COUNT_NAMES, total)),
                     "total_success_rate": None if total[1] == 0 else total[2] / total[1],
                     "initial_allocation_count": allocations[index][0],
                     "random_reset_count": allocations[index][1],
                     "resume_initialization_count": allocations[index][2]}
            groups[name] = value
            for field in (*_COUNT_NAMES, "success_rate", "total_success_rate", "initial_allocation_count",
                          "random_reset_count", "resume_initialization_count"):
                if value[field] is not None:
                    self._writer.add_scalar(f"Pose/{name}/{field}", value[field],
                                            self._metrics_stream.statistics["written_rollouts"])
        record = {"version": self.TASK_VERSION, "pose_bank_identity_sha256": self.pose_bank_identity["bank_identity_sha256"],
                  "rollout": self._metrics_stream.statistics["written_rollouts"],
                  "control_steps": self._metrics_stream.statistics["control_steps"], "environments": self.num_envs,
                  "transitions": steps * self.num_envs, "success_rate_denominator": "completed_episodes",
                  "groups": groups}
        with (self._run_dir / "multi_pose_metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self._writer.flush()
        self.last_multi_pose_record = record
        self._pose_rollout_counts.zero_()

    def environment_state_dict(self):
        state = super().environment_state_dict()
        state.update(version=self.TASK_VERSION, pose_bank_identity=deepcopy(self.pose_bank_identity),
                     pose_ids=self.pose_ids.cpu().clone(), pose_reset_counts=self._pose_reset_counts.cpu().clone(),
                     pose_rng_state=self._pose_generator.get_state().cpu().clone(),
                     pose_total_counts=self._pose_total_counts.cpu().clone(),
                     pose_initial_counts=self._pose_initial_counts.cpu().clone(),
                     pose_random_counts=self._pose_random_counts.cpu().clone(),
                     pose_resume_counts=self._pose_resume_counts.cpu().clone(),
                     multi_pose_reset_statistics=dict(self.multi_pose_reset_statistics),
                     resume_semantics="fresh_episodes_saved_pose_ids_preserve_pose_rng")
        return state

    @torch.inference_mode()
    def restore_environment_state(self, state):
        if (state.get("version") != self.TASK_VERSION or state.get("num_envs") != self.num_envs
                or state.get("pose_sha256") != self.pose_sha256
                or state.get("pose_bank_identity") != self.pose_bank_identity):
            raise ValueError("恢复环境的任务版本、完整姿态库或环境数量不同")
        restored_ids = self._indices(state["pose_ids"], 8, "存档初态编号")
        if restored_ids.shape != (self.num_envs,):
            raise ValueError("恢复环境的姿态数量不同")
        saved_counts = {}
        for attr, key in (("_pose_reset_counts", "pose_reset_counts"), ("_pose_total_counts", "pose_total_counts"),
                ("_pose_initial_counts", "pose_initial_counts"), ("_pose_random_counts", "pose_random_counts"),
                ("_pose_resume_counts", "pose_resume_counts")):
            target = getattr(self, attr)
            value = torch.as_tensor(state[key], device=self.device)
            if value.shape != target.shape or value.dtype != torch.long or (value < 0).any():
                raise ValueError(f"恢复环境的{key}维度、类型或计数无效")
            saved_counts[attr] = value.clone()
        if (saved_counts["_pose_reset_counts"] == 0).any():
            raise ValueError("同版本存档包含从未完成初始化的环境")
        totals = saved_counts["_pose_total_counts"]
        physics = state["physics_statistics"]
        expected_episodes = torch.tensor([physics[key] for key in (
            "completed_episodes", "successful_episodes", "failed_episodes")], device=self.device)
        if (not torch.equal(totals[:, 1], totals[:, 2] + totals[:, 3])
                or not torch.equal(totals[:, 1:4].sum(dim=0), expected_episodes)
                or totals[:, 0].sum() != saved_counts["_pose_reset_counts"].sum()):
            raise ValueError("恢复环境的分组回合、初始化或整体计数不一致")
        for attr, key in (("_stiffness", "stiffness"), ("_damping", "damping"),
                          ("_effort_limits", "effort_limits"), ("_friction", "friction")):
            target = getattr(self, attr)
            value = torch.as_tensor(state[key], device=self.device)
            if value.shape != target.shape or not torch.isfinite(value).all() or (value < 0).any():
                raise ValueError(f"恢复环境参数{key}无效")
            target.copy_(value)
        if set(state["parameter_rng_states"]) != set(self._parameter_generators):
            raise ValueError("恢复环境参数随机数流不同")
        self._apply_parameters()
        for name, rng_state in state["parameter_rng_states"].items():
            self._parameter_generators[name].set_state(rng_state.cpu())
        self._pose_generator.set_state(state["pose_rng_state"].cpu())
        self._metrics_stream.statistics = dict(state["statistics"])
        self.reset_validation_statistics = dict(state["reset_validation_statistics"])
        self.multi_pose_reset_statistics = dict(state["multi_pose_reset_statistics"])
        for attr, value in saved_counts.items():
            getattr(self, attr).copy_(value)
        self._pose_rollout_counts.zero_()
        self._rollout_sums.clear()
        self._rollout_steps = 0
        self._rollout_episode_counts.zero_()
        self._rollout_episode_reward.zero_()
        self._rollout_episode_length.zero_()
        self._failure_counts.zero_()
        self.pose_ids.copy_(restored_ids)
        self._physics_inspections = int(physics["inspected_states"])
        self._physics_peaks.copy_(torch.tensor([physics[key] for key in ("maximum_loop_error_m", "maximum_ground_penetration_m",
            "maximum_body_linear_speed_m_s", "maximum_body_angular_speed_rad_s", "maximum_joint_speed_rad_s")],
            device=self.device, dtype=torch.float64))
        self._total_episode_counts.copy_(expected_episodes)
        self._total_episode_length.fill_(physics["completed_episode_length_sum"])
        self._total_failure_counts.copy_(torch.tensor([physics["failure_counts"][key] for key in (
            "loop_closure", "ground_penetration", "joint_limit", "excess_velocity", "timeout")], device=self.device))
        # 重启保存时的同一初态；历史重新prime，不恢复中途轨迹，也不消耗姿态随机数。
        self._pending_resume_pose_ids = restored_ids
        try:
            return self.reset()
        finally:
            self._pending_resume_pose_ids = None


MultiPoseEnv = MultiPoseRecoveryEnv
