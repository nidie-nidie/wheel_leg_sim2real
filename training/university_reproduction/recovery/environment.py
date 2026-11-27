from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.tensorboard import SummaryWriter

from policy_switching.training.sources import WORKSPACE_PROFILE, use_training_sources

use_training_sources({"source_profile": WORKSPACE_PROFILE})

from recovery.contracts import write_json
from recovery.multi_pose_bank import POSE_IDS
from recovery.multi_pose_env import MultiPoseRecoveryEnv
from recovery.observations import HistoryBuffer, build_actor_frame
from recovery.performance import RecoveryPerformance
from recovery.single_pose_config import REFERENCE
from wheelleg_dreamwaq.schemas.frames import quat_rotate_wxyz

from .backend import RecoveryPhysicsBackend
from .prepare import SCHEMA, TASK_VERSION
from university_reproduction.paths import config_paths


_FAILURE_NAMES = ("loop_closure", "ground_penetration", "joint_limit", "excess_velocity", "timeout")
_STATISTIC_NAMES = ("control_steps", "physical_substeps", "resets", "written_rollouts",
                   "completed_episodes", "successful_episodes", "failed_episodes", "written_jsonl_records")
_POSE_COUNTS = {"_pose_reset_counts": "pose_reset_counts", "_pose_total_counts": "pose_total_counts",
                "_pose_initial_counts": "pose_initial_counts", "_pose_random_counts": "pose_random_counts",
                "_pose_resume_counts": "pose_resume_counts"}


class ComparisonRecoveryEnvironment(MultiPoseRecoveryEnv):
    TASK_VERSION = TASK_VERSION

    def __init__(self, config, run_dir):
        self.backend = None
        self._writer = None
        self._closed = False
        self._started = False
        try:
            self._initialize(config, run_dir)
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:
                error.add_note(f"起身环境初始化清理失败：{type(cleanup_error).__name__}: {cleanup_error}")
            raise

    def _initialize(self, config, run_dir):
        if config.get("schema") != SCHEMA or config.get("arm") not in ("fudan", "scut"):
            raise ValueError("起身环境必须使用明确机构的实验配置")
        if config.get("run_kind") not in ("preflight", "capacity", "train"):
            raise ValueError("起身环境运行类型无效")
        if type(config.get("num_envs")) is not int or config["num_envs"] < 8 or config["num_envs"] % 8:
            raise ValueError("起身环境数量必须为不小于八的八整数倍")
        identity = config.get("identity_sha256")
        if not isinstance(identity, str) or len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
            raise ValueError("起身实验身份必须为SHA256")
        self.comparison_config = deepcopy(config)
        self.config = config_paths(deepcopy(config["legacy"]))
        self._run_dir = Path(run_dir).resolve()
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self.config.update(num_envs=config["num_envs"], seed=config["seed"], device="cuda:0",
                           run_dir=str(self._run_dir))
        self.config["environment"].update(device="cuda:0", run_dir=str(self._run_dir))
        self.resolved_config = self.config
        self.contract = SimpleNamespace(**self.config["contract"])
        self.cfg = SimpleNamespace(sim=SimpleNamespace(dt=.005), decimation=4, episode_length_s=8.,
            is_finite_horizon=True, action_space=6, observation_space=110, state_space=34,
            num_actions=None, num_observations=None, num_states=None)
        self.render_mode = None
        self.clip_actions = None
        self.backend = RecoveryPhysicsBackend(config["arm"], config["num_envs"], "cuda:0", config["seed"],
            self._run_dir / "physics", pose_bank=self.config["multi_pose"]["bank_path"],
            record_guard_events=config["run_kind"] != "train", physics_contract=config["physics_contract"])
        self.sim, self.scene = self.backend.sim, self.backend.scene
        self.robot, self.contacts = self.backend.robot, self.backend.contacts
        self._configure_gym_env_spaces()
        self._performance = RecoveryPerformance(self.device)
        self.common_step_counter = 0
        self._sim_step_counter = 0
        self.extras = {}
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._action = torch.zeros((self.num_envs, 6), device=self.device)
        self._raw_action = torch.zeros_like(self._action)
        self._previous_action = torch.zeros_like(self._action)
        self._previous_previous_action = torch.zeros_like(self._action)
        self._q_reference = self._action.new_tensor(REFERENCE).expand(self.num_envs, -1)
        if not torch.equal(self._q_reference[0], self._action.new_tensor(self.contract.q_nominal)):
            raise ValueError("原起身观测和奖励参考角与配置不同")
        self._effort_limits = self.backend.effort_limits
        self._weight = self.backend.weight
        self._knee_ids = self.backend.knee_ids
        self._joint_limits = self.robot.root_physx_view.get_dof_limits().to(self.device)
        self._wheel_contact_ids = [self.contacts.body_names.index(name) for name in ("jwheel_left", "jwheel_right")]
        self._nonwheel_contact_ids = [i for i in range(len(self.contacts.body_names)) if i not in self._wheel_contact_ids]
        self._previous_potential = self._action.new_zeros(self.num_envs)
        self._prior_count = torch.zeros_like(self.episode_length_buf)
        self._hold_steps = torch.zeros_like(self.episode_length_buf)
        self._success = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._failure = torch.zeros_like(self._success)
        self._learning_valid = torch.ones_like(self._success)
        self._learning_invalid_transitions = 0
        self._loop_failure_task_resets = 0
        self._failure_reasons = torch.zeros_like(self.episode_length_buf)
        self._substep_reasons = torch.zeros_like(self.episode_length_buf)
        self._minimum_height = self._action.new_full((self.num_envs,), float("inf"))
        self._maximum_loop = self._action.new_zeros(self.num_envs)
        self._history = HistoryBuffer(self.num_envs, device=self.device)
        self._history_frame_step = None
        self._observation_cache = None
        self._reward_terms = {}
        self._rollout_steps = 0
        self._rollout_sums = {}
        self._episode_reward = self._action.new_zeros(self.num_envs)
        self._rollout_episode_counts = torch.zeros(3, device=self.device, dtype=torch.long)
        self._total_episode_counts = torch.zeros_like(self._rollout_episode_counts)
        self._rollout_episode_reward = torch.zeros((), device=self.device, dtype=torch.float64)
        self._rollout_episode_length = torch.zeros_like(self._rollout_episode_reward)
        self._total_episode_length = torch.zeros_like(self._rollout_episode_reward)
        self._failure_counts = torch.zeros(5, device=self.device, dtype=torch.long)
        self._total_failure_counts = torch.zeros_like(self._failure_counts)
        self._physics_inspections = 0
        self._physics_peaks = torch.zeros(5, device=self.device, dtype=torch.float64)
        self._metrics_stream = SimpleNamespace(statistics={name: 0 for name in _STATISTIC_NAMES})
        self.last_rollout_record = None
        self.last_multi_pose_record = None
        self.last_transition_validation = None
        self.pose_bank_identity = deepcopy(self.backend.pose_bank_identity)
        self.pose_sha256 = self.pose_bank_identity["bank_file_sha256"]
        seed = int.from_bytes(hashlib.sha256(f"multi_pose.v1|{config['seed']}|poses".encode()).digest()[:8], "little")
        self._pose_generator = torch.Generator(device=self.device).manual_seed(seed & ((1 << 63) - 1))
        self.pose_ids = torch.full_like(self.episode_length_buf, -1)
        self._pose_reset_counts = torch.zeros_like(self.episode_length_buf)
        self._pose_initial_counts = torch.zeros(8, device=self.device, dtype=torch.long)
        self._pose_random_counts = torch.zeros_like(self._pose_initial_counts)
        self._pose_resume_counts = torch.zeros_like(self._pose_initial_counts)
        self._pose_total_counts = torch.zeros((8, 5), device=self.device, dtype=torch.long)
        self._pose_rollout_counts = torch.zeros_like(self._pose_total_counts)
        self._pending_resume_pose_ids = None
        self.reset_validation_statistics = {"validated_states": 0, "joint_position_max_abs_error": 0.,
            "joint_velocity_max_abs_error": 0., "body_position_max_abs_error_m": 0.,
            "root_pose_max_abs_error": 0., "com_height_max_abs_error_m": 0.,
            "maximum_loop_error_m": 0., "minimum_collision_height_m": None}
        self.multi_pose_reset_statistics = {"validated_states": 0, "body_position_max_abs_error_m": 0.,
                                             "body_rotation_max_error_deg": 0.}
        self.reset_validation_reports = []
        self._last_inspected_control = self.backend.control_steps
        audit = self.backend.audit()
        self._parameter_sha = audit["parameters_sha256"]
        self._metadata = {"schema": "UniversityRecoveryServiceV2", "version": self.TASK_VERSION,
            "arm": config["arm"],
            "identity_sha256": identity, "num_envs": self.num_envs, "dt": .02, "physics_dt": .005,
            "decimation": 4, "frame_dim": 22, "history_length": 5, "actor_input_dim": 110,
            "critic_dim": 34, "action_dim": 6, "train_world_model": False,
            "parameters_sha256": self._parameter_sha, "pose_bank_identity": deepcopy(self.pose_bank_identity),
            "task_source": "recovery.multi_pose_env.MultiPoseRecoveryEnv",
            "learner_source": "university_reproduction.recovery.guarded_ppo.GuardedRecoveryPPORunner",
            "physics_contract": deepcopy(config["physics_contract"]),
            "actor_privileged_inputs": [], "critic_only_inputs": ["linear_velocity", "height", "torque",
                "success_hold_fraction", "remaining_episode_fraction"],
            "action_contract": deepcopy(self.backend.action_contract), "backend": self.backend.metadata(),
            "resume_semantics": "fresh_episodes_saved_pose_ids_preserve_pose_rng"}
        self._writer = SummaryWriter(str(self._run_dir / "tensorboard"))
        write_json(self._run_dir / "service_metadata.json", self._metadata)

    def metadata(self):
        return deepcopy(self._metadata)

    def _read_state(self):
        return self.backend.state()

    def _root_com_position_w(self):
        return self.backend.state()["task_com_position_w"]

    def _root_com_linear_velocity_w(self):
        return self.backend.state()["task_com_velocity_w"]

    def _root_com_linear_velocity_b(self):
        return self.backend.state()["linear_velocity"]

    def _inspect_physics(self):
        if self.backend.control_steps != self._last_inspected_control + 1:
            raise RuntimeError("起身物理统计必须对应一个新完成的真实控制步")
        result = self.backend.last_physical_result
        minimum, loop = self.backend.last_minimum_height, self.backend.last_maximum_loop
        peaks = self.backend.last_peaks
        values = {"minimum_height": minimum, "maximum_loop": loop, **peaks}
        if any(value.shape != (self.num_envs,) for value in values.values()):
            raise ValueError("起身物理极值必须保存每个真实环境")
        self._assert_finite(values)
        self._minimum_height.copy_(minimum)
        self._maximum_loop.copy_(loop)
        self._substep_reasons.zero_()
        for bit, name in enumerate(("loop_closure", "penetration", "joint_limit", "excess_velocity")):
            mask = result["failures"][name]
            if mask.shape != self._success.shape or mask.dtype != torch.bool:
                raise ValueError("共同后端物理失败位无效")
            self._substep_reasons |= mask.long() << bit
        real_peaks = torch.stack((loop.amax(), (-minimum.amin()).clamp_min(0.),
            peaks["maximum_body_linear_speed_m_s"].amax(), peaks["maximum_body_angular_speed_rad_s"].amax(),
            peaks["maximum_joint_speed_rad_s"].amax())).to(torch.float64)
        self._physics_peaks.copy_(torch.maximum(self._physics_peaks, real_peaks))
        self._physics_inspections += 4
        self._metrics_stream.statistics["physical_substeps"] += 4
        self._last_inspected_control = self.backend.control_steps
        return loop[:, None], minimum

    @torch.inference_mode()
    def reset_to_pose_ids(self, env_ids, pose_ids):
        ids = self._indices(env_ids, self.num_envs, "环境编号")
        selected = self._indices(pose_ids, 8, "初态编号")
        if ids.shape != selected.shape or ids.unique().numel() != ids.numel():
            raise ValueError("待重置环境与姿态必须一一对应")
        if not ids.numel():
            return {"environments": 0, "pose_ids": []}
        report = self.backend.reset(ids, selected)
        if report.get("strict_passed") is not True:
            raise ValueError("起身初态未通过真实物理重置核验")
        measured = self._read_state()
        expected_root = self.backend._bank_root[selected].clone()
        expected_root[:, :3] += self.scene.env_origins[ids]
        actual_root = self.robot.data.root_link_state_w[ids]
        sign = torch.where((actual_root[:, 3:7] * expected_root[:, 3:7]).sum(-1, keepdim=True) < 0., -1., 1.)
        root_error = torch.maximum((actual_root[:, :3] - expected_root[:, :3]).abs().amax(),
            (actual_root[:, 3:7] - expected_root[:, 3:7] * sign).abs().amax())
        expected_com = expected_root[:, :3] + quat_rotate_wxyz(expected_root[:, 3:7], self.backend._task_com_local[ids])
        com_error = (measured["task_com_position_w"][ids] - expected_com).abs().amax()
        if not torch.isfinite(root_error) or not torch.isfinite(com_error) or root_error > 1e-4 or com_error > 1e-4:
            torch.save({"env_ids": ids.cpu(), "pose_ids": selected.cpu(), "expected_root": expected_root.cpu(),
                "actual_root": actual_root.cpu(), "expected_com": expected_com.cpu(),
                "actual_com": measured["task_com_position_w"][ids].cpu()}, self._run_dir / "fault_reset_reference.pt")
            raise ValueError("真实重置根姿态或共同COM测点与完整来源不同")
        self.episode_length_buf[ids] = 0
        for tensor in (self._action, self._raw_action, self._previous_action, self._previous_previous_action):
            tensor[ids] = 0.
        for tensor in (self._prior_count, self._hold_steps, self._failure_reasons, self._substep_reasons):
            tensor[ids] = 0
        self._success[ids] = False
        self._failure[ids] = False
        self._episode_reward[ids] = 0.
        frame = build_actor_frame(measured["angular_velocity"][ids], measured["projected_gravity"][ids],
            measured["joint_position"][ids], measured["joint_velocity"][ids], self._action[ids], self._q_reference[ids])
        self._history.reset(ids, frame[:, None].expand(-1, 5, -1).clone())
        self._previous_potential[ids] = (1. - measured["projected_gravity"][ids, 2]) * .5
        self._observation_cache = None
        initial = self._pose_reset_counts[ids] == 0
        started = torch.bincount(selected, minlength=8)
        self._pose_initial_counts += torch.bincount(selected[initial], minlength=8)
        self._pose_reset_counts[ids] += 1
        self.pose_ids[ids] = selected
        self._pose_total_counts[:, 0] += started
        self._pose_rollout_counts[:, 0] += started
        self._metrics_stream.statistics["resets"] += len(ids)
        position_error = report["full_body_position_max_error_m"]
        angle_error = report["full_body_angle_max_error_rad"] * 180. / torch.pi
        stats = self.reset_validation_statistics
        stats["validated_states"] += len(ids)
        for key, value in (("joint_position_max_abs_error", report["joint_position_max_error_rad"]),
                ("joint_velocity_max_abs_error", report["joint_velocity_max_error_rad_s"]),
                ("body_position_max_abs_error_m", position_error),
                ("root_pose_max_abs_error", float(root_error)),
                ("com_height_max_abs_error_m", float(com_error)),
                ("maximum_loop_error_m", report["maximum_loop_error_m"])):
            stats[key] = max(stats[key], float(value))
        previous = stats["minimum_collision_height_m"]
        stats["minimum_collision_height_m"] = (report["minimum_collision_height_m"] if previous is None
                                               else min(previous, report["minimum_collision_height_m"]))
        multi = self.multi_pose_reset_statistics
        multi["validated_states"] += len(ids)
        multi["body_position_max_abs_error_m"] = max(multi["body_position_max_abs_error_m"], position_error)
        multi["body_rotation_max_error_deg"] = max(multi["body_rotation_max_error_deg"], angle_error)
        report = {**report, "pose_ids": selected.cpu().tolist(), "pose_names": [POSE_IDS[i] for i in selected.cpu().tolist()],
            "body_position_max_abs_error_m": position_error, "body_rotation_max_error_deg": angle_error,
            "root_pose_max_abs_error": float(root_error), "com_height_max_abs_error_m": float(com_error),
            "task_identity_sha256": self.comparison_config["identity_sha256"]}
        if len(self.reset_validation_reports) < 16:
            self.reset_validation_reports.append(report)
        return report

    def _reset_idx(self, env_ids):
        return self.set_restored_pose(env_ids=env_ids)

    @torch.inference_mode()
    def reset(self, seed=None, options=None):
        if self._closed:
            raise RuntimeError("已关闭的起身环境不能重置")
        if seed is not None and seed != self.comparison_config["seed"]:
            raise ValueError("起身随机种子必须与冻结配置一致")
        if options:
            raise ValueError("起身重置不接受未声明选项")
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        self._started = True
        self.extras = {}
        self.obs_buf = self._get_observations()
        return self.obs_buf, self.extras

    @torch.inference_mode()
    def step(self, actions):
        if self._closed or not self._started:
            raise RuntimeError("起身step必须位于真实reset和close之间")
        if (not isinstance(actions, torch.Tensor) or actions.shape != self._action.shape
                or actions.device != self._action.device or actions.dtype != self._action.dtype
                or not torch.isfinite(actions).all()):
            raise ValueError("起身动作必须为同device有限未裁剪float32[N,6]")
        self._previous_potential.copy_((1. - self._read_state()["projected_gravity"][:, 2]) * .5)
        self._previous_previous_action.copy_(self._previous_action)
        self._previous_action.copy_(self._action)
        self._action.copy_(actions)
        self._raw_action.copy_(actions)
        self._observation_cache = None
        self.extras = {}
        self._performance.begin_physics_interval()
        physical = self.backend.step(self._action)
        self._learning_valid.copy_(physical.get("learning_valid", torch.ones_like(self._success)))
        self._learning_invalid_transitions += int((~self._learning_valid).sum())
        self._sim_step_counter += 4
        self.episode_length_buf += 1
        self.common_step_counter += 1
        terminated, truncated = self._get_dones()
        reward = self._get_rewards()
        terminal = self._get_observations()
        extras = {**self.extras, "terminal_observations": terminal,
            "success": self._success.clone(), "failure": self._failure.clone(),
            "failure_reasons": self._failure_reasons.clone(), "pose_ids": self.pose_ids.clone(),
            "reward_terms": {name: value.clone() for name, value in self._reward_terms.items()},
            "learning_valid": self._learning_valid.clone(),
            "terminal_observation_valid": self._learning_valid.clone(),
            "physical": {name: value for name, value in physical.items() if name not in ("failures", "learning_valid")},
            "physical_failure_masks": {name: value.clone() for name, value in physical["failures"].items()}}
        terminated, truncated, reward = terminated.clone(), truncated.clone(), reward.clone()
        if self.comparison_config["run_kind"] != "train":
            self.last_transition_validation = {
                "state": {name: value.clone() for name, value in self._read_state().items()},
                "action": self._action.clone(), "previous_action": self._previous_action.clone(),
                "previous_previous_action": self._previous_previous_action.clone(),
                "previous_potential": self._previous_potential.clone(), "prior_count": self._prior_count.clone(),
                "hold_steps": self._hold_steps.clone(), "episode_steps": self.episode_length_buf.clone(),
                "pose_ids": self.pose_ids.clone(), "success": self._success.clone(), "failure": self._failure.clone(),
                "failure_reasons": self._failure_reasons.clone(), "terminated": terminated.clone(),
                "truncated": truncated.clone(), "reward": reward.clone(),
                "reward_terms": {name: value.clone() for name, value in self._reward_terms.items()},
                "terminal_observations": {name: value.clone() for name, value in terminal.items()},
                "effort_limits": self._effort_limits.clone(), "weight": self._weight.clone(),
                "knee_q": self.robot.data.joint_pos[:, self._knee_ids].clone(),
                "knee_bounds": self._joint_limits[:, self._knee_ids].clone(),
                "contact_forces_w": self.contacts.data.net_forces_w.clone(),
                "physical_failure_masks": {name: value.clone() for name, value in physical["failures"].items()}}
            self.last_transition_validation["learning_valid"] = self._learning_valid.clone()
            self.last_transition_validation["terminal_observation_valid"] = self._learning_valid.clone()
        physical_done = torch.stack(tuple(physical["failures"].values())).any(dim=0)
        done = terminated | truncated
        if (physical_done & ~done).any():
            raise RuntimeError("真实物理失败未进入原起身任务终态")
        if ((~self._learning_valid) & ~physical["failures"]["loop_closure"]).any():
            raise RuntimeError("学习排除位缺少真实闭链失败来源")
        reset_ids = done.nonzero().flatten()
        reset_report = self._reset_idx(reset_ids) if reset_ids.numel() else None
        self._loop_failure_task_resets += int((~self._learning_valid).sum())
        extras["physical_guard_reset_count"] = int(physical_done.sum())
        extras["reset_report"] = reset_report
        if self.last_transition_validation is not None:
            self.last_transition_validation["reset_report"] = deepcopy(reset_report)
        self.obs_buf = self._get_observations()
        extras["observations"] = {name: value.clone() for name, value in self.obs_buf.items()}
        self.extras = extras
        self.reward_buf, self.reset_terminated, self.reset_time_outs = reward, terminated, truncated
        self.reset_buf = done
        return self.obs_buf, reward, terminated, truncated, extras

    def _add_rollout(self, name, tensor):
        # 物理故障极值另行保留；普通状态均值只累计真实有效行。
        if name.startswith("reward/") or name in ("mean_step_reward", "maximum_loop_error_m", "minimum_collision_height_m"):
            return super()._add_rollout(name, tensor)
        valid = self._learning_valid
        count = int(valid.sum())
        if count:
            super()._add_rollout(name, tensor[valid] * (self.num_envs / count))
        else:
            super()._add_rollout(name, torch.zeros_like(tensor))

    @property
    def physics_statistics(self):
        return {**super().physics_statistics,
            "loop_isolated_control_transitions": self.backend.loop_isolated_control_transitions,
            "loop_isolation_resets": self.backend.loop_isolation_resets,
            "loop_failure_task_resets": self._loop_failure_task_resets,
            "learning_invalid_transitions": self._learning_invalid_transitions,
            "state_metrics_exclude_loop_isolation": True,
            "state_metric_mean_semantics": "mean_of_control_step_valid_row_means_zero_when_no_valid_rows",
            "reward_metric_mean_semantics": "all_task_rewards_including_excluded_physics_failure_placeholders",
            "episode_reward_includes_physics_failure_placeholders": True}

    def readback_state(self, env_ids=None, *, tensors=False):
        ids = self._indices(self.robot._ALL_INDICES if env_ids is None else env_ids, self.num_envs, "环境编号")
        if not ids.numel():
            raise ValueError("起身状态回读需要至少一个环境")
        state = self.backend.state()
        data = self.robot.data
        root = data.root_link_state_w[ids].clone()
        root[:, :3] -= self.scene.env_origins[ids]
        positions, orientations = data.body_link_pos_w, data.body_link_quat_w
        loops = self.backend.geometry.loop_errors(positions, orientations)[ids]
        minimum = self.backend.geometry.minimum_height(positions, orientations, self.scene.env_origins)[ids]
        values = {"schema_version": "UniversityRecoveryReadbackV1", "version": self.TASK_VERSION,
            "identity_sha256": self.comparison_config["identity_sha256"], "arm": self.comparison_config["arm"],
            "joint_names": list(self.robot.joint_names), "body_names": list(self.robot.body_names),
            "root_state_wxyz": root, "joint_positions": data.joint_pos[ids], "joint_velocities": data.joint_vel[ids],
            "body_link_pos_w": positions[ids], "body_link_quat_w": orientations[ids],
            "com_height_m": state["height"][ids], "task_com_position_w": state["task_com_position_w"][ids],
            "task_com_velocity_w": state["task_com_velocity_w"][ids],
            "virtual_joint_positions": state["joint_position"][ids], "virtual_joint_velocities": state["joint_velocity"][ids],
            "motor_effort_nm": self.backend.last_effort[ids], "contact_forces_w": self.backend.contact_forces[ids],
            "loop_errors_m": loops, "geometry_minimum_height_m": minimum,
            "episode_steps": self.episode_length_buf[ids], "hold_steps": self._hold_steps[ids],
            "success": self._success[ids], "failure": self._failure[ids], "failure_reasons": self._failure_reasons[ids],
            "pose_ids": self.pose_ids[ids], "reset_generation": self.backend._reset_generation[ids],
            "pose_bank_identity_sha256": self.pose_bank_identity["bank_identity_sha256"]}
        result = {key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value for key, value in values.items()}
        if tensors:
            return result
        tensor_keys = [key for key, value in result.items() if isinstance(value, torch.Tensor)]
        return {"schema_version": result["schema_version"], "version": self.TASK_VERSION,
            "identity_sha256": result["identity_sha256"], "arm": result["arm"], "num_envs": len(ids),
            "pose_bank_identity_sha256": result["pose_bank_identity_sha256"],
            "reset_validation_statistics": deepcopy(self.reset_validation_statistics),
            "multi_pose_reset_statistics": deepcopy(self.multi_pose_reset_statistics),
            "physics_statistics": self.physics_statistics,
            "com_height_range_m": [float(state["height"][ids].min()), float(state["height"][ids].max())],
            "maximum_loop_error_m": 0. if not loops.numel() else float(loops.max()),
            "minimum_collision_height_m": float(minimum.min()),
            "pose_names": [POSE_IDS[i] if i >= 0 else None for i in self.pose_ids[ids].cpu().tolist()],
            "env0": {key: result[key][0].tolist() for key in tensor_keys},
            "joint_names": result["joint_names"], "body_names": result["body_names"]}

    def audit(self):
        report = self.backend.audit()
        if report["parameters_sha256"] != self._parameter_sha:
            raise ValueError("起身开始控制后真实物理参数发生改变")
        return {**report, "identity_sha256": self.comparison_config["identity_sha256"],
                "pose_bank_identity": deepcopy(self.pose_bank_identity), "task_control_steps": self.common_step_counter}

    def environment_state_dict(self):
        self.rollout_barrier()
        self.audit()
        if not self._started or (self.pose_ids < 0).any():
            raise RuntimeError("未完成真实起身初始化不能保存检查点")
        return {"schema": "UniversityRecoveryEnvironmentStateV1", "version": self.TASK_VERSION,
            "identity_sha256": self.comparison_config["identity_sha256"], "arm": self.comparison_config["arm"],
            "parameters_sha256": self._parameter_sha, "pose_bank_identity": deepcopy(self.pose_bank_identity),
            "num_envs": self.num_envs, "physical_state": self.readback_state(tensors=True),
            "common_step_counter": self.common_step_counter, "sim_step_counter": self._sim_step_counter,
            "backend_control_steps": self.backend.control_steps, "backend_physics_steps": self.backend.physics_steps,
            "backend_reset_generation": self.backend._reset_generation.detach().cpu().clone(),
            "pose_ids": self.pose_ids.cpu().clone(), "pose_rng_state": self._pose_generator.get_state().cpu().clone(),
            **{key: getattr(self, attr).cpu().clone() for attr, key in _POSE_COUNTS.items()},
            "statistics": deepcopy(self._metrics_stream.statistics), "physics_statistics": self.physics_statistics,
            "reset_validation_statistics": deepcopy(self.reset_validation_statistics),
            "multi_pose_reset_statistics": deepcopy(self.multi_pose_reset_statistics),
            "history": self._history.flattened().cpu().clone(), "actions": self._action.cpu().clone(),
            "previous_action": self._previous_action.cpu().clone(),
            "previous_previous_action": self._previous_previous_action.cpu().clone(),
            "resume_semantics": "fresh_episodes_saved_pose_ids_preserve_pose_rng"}

    @torch.inference_mode()
    def restore_environment_state(self, state):
        expected = {"schema": "UniversityRecoveryEnvironmentStateV1", "version": self.TASK_VERSION,
            "identity_sha256": self.comparison_config["identity_sha256"], "arm": self.comparison_config["arm"],
            "parameters_sha256": self._parameter_sha, "pose_bank_identity": self.pose_bank_identity,
            "num_envs": self.num_envs, "resume_semantics": "fresh_episodes_saved_pose_ids_preserve_pose_rng"}
        if any(state.get(key) != value for key, value in expected.items()):
            raise ValueError("起身恢复的任务、动作、机构、姿态库或真实参数身份不同")
        self.audit()
        pose_ids = self._indices(state["pose_ids"], 8, "存档初态编号")
        if pose_ids.shape != (self.num_envs,):
            raise ValueError("存档初态编号数量无效")
        counts = {}
        for attr, key in _POSE_COUNTS.items():
            value = torch.as_tensor(state[key], device=self.device)
            if value.shape != getattr(self, attr).shape or value.dtype != torch.long or (value < 0).any():
                raise ValueError(f"起身恢复{key}形状、类型或数值无效")
            counts[attr] = value.clone()
        if (counts["_pose_reset_counts"] == 0).any():
            raise ValueError("存档包含未初始化环境")
        physics = state["physics_statistics"]
        guard_names = ("loop_isolated_control_transitions", "loop_isolation_resets",
                       "loop_failure_task_resets", "learning_invalid_transitions")
        guard_counts = {name: physics[name] for name in guard_names}
        isolated = guard_counts["loop_isolated_control_transitions"]
        if (any(type(value) is not int or value < 0 for value in guard_counts.values())
                or isolated != guard_counts["learning_invalid_transitions"]
                or isolated != guard_counts["loop_failure_task_resets"]
                or isolated != physics["failure_counts"]["loop_closure"]
                or guard_counts["loop_isolation_resets"] < isolated):
            raise ValueError("存档闭链隔离、任务重置与学习排除计数不一致")
        episode_counts = torch.tensor([physics[name] for name in (
            "completed_episodes", "successful_episodes", "failed_episodes")], device=self.device, dtype=torch.long)
        totals = counts["_pose_total_counts"]
        if (not torch.equal(totals[:, 1], totals[:, 2] + totals[:, 3])
                or not torch.equal(totals[:, 1:4].sum(0), episode_counts)
                or totals[:, 0].sum() != counts["_pose_reset_counts"].sum()):
            raise ValueError("存档分组与总体回合计数不一致")
        statistics = state["statistics"]
        if (set(statistics) != set(_STATISTIC_NAMES)
                or any(type(value) is not int or value < 0 for value in statistics.values())):
            raise ValueError("存档真实日志计数无效")
        clocks = {name: state[name] for name in ("common_step_counter", "sim_step_counter",
                                               "backend_control_steps", "backend_physics_steps")}
        if (any(type(value) is not int or value < 0 for value in clocks.values())
                or clocks["common_step_counter"] != clocks["backend_control_steps"]
                or clocks["sim_step_counter"] != 4 * clocks["common_step_counter"]
                or clocks["backend_physics_steps"] != clocks["sim_step_counter"]
                or statistics["control_steps"] != clocks["common_step_counter"]
                or statistics["physical_substeps"] != clocks["sim_step_counter"]):
            raise ValueError("存档控制和物理时钟不一致")
        generations = torch.as_tensor(state["backend_reset_generation"], device=self.device)
        if generations.shape != (self.num_envs,) or generations.dtype != torch.long or (generations <= 0).any():
            raise ValueError("存档真实重置代数无效")
        failure_counts = torch.tensor([physics["failure_counts"][name] for name in _FAILURE_NAMES],
                                      device=self.device, dtype=torch.long)
        peak = torch.tensor([physics[name] for name in ("maximum_loop_error_m", "maximum_ground_penetration_m",
            "maximum_body_linear_speed_m_s", "maximum_body_angular_speed_rad_s", "maximum_joint_speed_rad_s")],
            device=self.device, dtype=torch.float64)
        if (not torch.isfinite(peak).all() or (peak < 0).any() or (failure_counts < 0).any()
                or (episode_counts < 0).any() or episode_counts[0] != episode_counts[1:].sum()):
            raise ValueError("存档真实物理统计无效")
        rng = state["pose_rng_state"]
        if not isinstance(rng, torch.Tensor) or rng.dtype != torch.uint8 or rng.ndim != 1:
            raise ValueError("存档姿态随机数状态无效")
        self._pose_generator.set_state(rng.cpu())
        for attr, value in counts.items():
            getattr(self, attr).copy_(value)
        self._metrics_stream.statistics = deepcopy(statistics)
        self._total_episode_counts.copy_(episode_counts)
        self._total_episode_length.fill_(physics["completed_episode_length_sum"])
        self._total_failure_counts.copy_(failure_counts)
        self.backend.loop_isolated_control_transitions = isolated
        self.backend.loop_isolation_resets = guard_counts["loop_isolation_resets"]
        self._learning_invalid_transitions = guard_counts["learning_invalid_transitions"]
        self._loop_failure_task_resets = guard_counts["loop_failure_task_resets"]
        self._physics_peaks.copy_(peak)
        self._physics_inspections = int(physics["inspected_states"])
        self.reset_validation_statistics = deepcopy(state["reset_validation_statistics"])
        self.multi_pose_reset_statistics = deepcopy(state["multi_pose_reset_statistics"])
        self.common_step_counter = clocks["common_step_counter"]
        self._sim_step_counter = clocks["sim_step_counter"]
        self.backend.control_steps = clocks["backend_control_steps"]
        self.backend.physics_steps = clocks["backend_physics_steps"]
        self.backend._reset_generation.copy_(generations)
        self._last_inspected_control = self.backend.control_steps
        self._pose_rollout_counts.zero_()
        self._rollout_sums.clear()
        self._rollout_steps = 0
        self._rollout_episode_counts.zero_()
        self._rollout_episode_reward.zero_()
        self._rollout_episode_length.zero_()
        self._failure_counts.zero_()
        self._history = HistoryBuffer(self.num_envs, device=self.device)
        self._history_frame_step = None
        self._observation_cache = None
        self._pending_resume_pose_ids = pose_ids
        try:
            observation = self.reset()
        finally:
            self._pending_resume_pose_ids = None
        if not torch.equal(self._pose_generator.get_state().cpu(), rng.cpu()):
            raise RuntimeError("同姿态恢复消耗了姿态随机数")
        return observation

    def close(self):
        if getattr(self, "_closed", True):
            return
        self._closed = True
        writer = getattr(self, "_writer", None)
        try:
            if writer is not None:
                self.rollout_barrier()
        finally:
            try:
                if writer is not None:
                    writer.close()
                self._writer = None
            finally:
                if self.backend is not None:
                    self.backend.close()
                self.robot = self.contacts = self.scene = self.sim = None
