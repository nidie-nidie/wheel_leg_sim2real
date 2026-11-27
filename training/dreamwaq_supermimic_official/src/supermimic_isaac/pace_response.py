from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

from .control_profile import SERIAL_JOINTS, SERIAL_PROFILE, configured_control_profile


PACE_PROFILE = "pace_provisional_serial.v1"
MODEL_PATH = "outputs/pace_audit_20261124/fitted_model/diagnostic_ignore_can_pace_model.json"
MODEL_SHA256 = "6679571e1ebfed9acc394706ed6f59a90e8336a2272d21eea1cd08407474003e"
MODEL_SCHEMA = "wheel_leg_pace/provisional_response_model/v1"
SOURCE_INDICES = (1, 0, 2, 3, 4, 5)
SOURCE_NAMES = ("L_front", "L_rear", "R_rear", "R_front", "L_wheel", "R_wheel")
CAPTURE_JOINTS = ("jIJ", "jIO", "jAG", "jAB", "jwheel_left", "jwheel_right")
PHYSICS_DT = .005
ACTUATOR_MODEL_SCHEMA = "wheel_leg_motor_pace/actuator_model/v1"


def pace_model_path() -> Path:
    return Path(__file__).resolve().parents[3] / MODEL_PATH


def _finite_number(value, name, *, positive=False, nonnegative=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"PACE {name} 必须为有限数值")
    if positive and value <= 0 or nonnegative and value < 0:
        raise ValueError(f"PACE {name} 数值范围无效")


def _normalize_actuator_model(raw: dict) -> dict:
    """Adapt the PACE fitter's actuator artifact to the runtime response contract.

    The fitter intentionally reports effective joint-space parameters.  It does not
    identify a separate response gain or mounted transmission, so the runtime uses
    a neutral leg gain/bias and keeps that limitation explicit in the status fields.
    The raw artifact remains the hashed source of truth.
    """
    if raw.get("schema_version") != ACTUATOR_MODEL_SCHEMA:
        return raw
    source = raw.get("source_session")
    motors = raw.get("motors")
    if not isinstance(source, dict) or not isinstance(motors, list) or len(motors) != 6:
        raise ValueError("PACE actuator artifact 的来源或六轴列表无效")
    channels = []
    for index, motor in enumerate(motors):
        if motor.get("canonical_index") != index:
            raise ValueError("PACE actuator artifact 的 canonical 顺序无效")
        family = motor.get("actuator_family")
        model = motor.get("model")
        if not isinstance(model, dict):
            raise ValueError("PACE actuator artifact 缺少电机模型")
        is_leg = index < 4
        if is_leg and family != "leg_dm":
            raise ValueError("PACE actuator artifact 的腿部通道类型无效")
        if not is_leg and family != "wheel_lk":
            raise ValueError("PACE actuator artifact 的轮部通道类型无效")
        response_model = {
            "type": ("pd_current_telemetry_affine_target_delay/v1" if is_leg
                     else "wheel_velocity_first_order_command_delay/v1"),
        }
        if is_leg:
            controller = model.get("controller", {})
            response_model.update({
                "effort_gain": 1.0,
                "effort_bias_nm": 0.0,
                "target_delay_s": model.get("delay_s"),
                "identification_kp": controller.get("kp"),
                "identification_kd": controller.get("kd"),
                "status": "effective_joint_space_fit",
                "effort_gain_status": "effective_joint_space_fit",
                "effort_bias_status": "effective_joint_space_fit",
                "target_delay_status": "identified_in_capture_range",
                "semantics": "effective joint-space initializer; gain and bias not separately identified",
            })
        else:
            velocity = model.get("velocity_mode", {})
            response_model.update({
                "command_gain": velocity.get("command_gain"),
                "command_delay_s": velocity.get("delay_s"),
                "time_constant_s": velocity.get("time_constant_s"),
                "gain_status": "identified_in_capture_range",
                "delay_status": "identified_in_capture_range",
                "time_constant_status": "resolution_limited",
                "sampling_resolution_s": velocity.get("identification_sample_period_s", .004),
            })
        channels.append({
            "canonical_index": index,
            "motor_name": motor.get("name"),
            "motor_type": motor.get("motor_type"),
            "coordinate_system": "PACE fitter effective joint-space coordinate; mounted zero and transmission unverified",
            "capture_isaac_joint": motor.get("isaac_joint"),
            "armature": None,
            "viscous_friction": None,
            "coulomb_friction": None,
            "encoder_bias_rad": None,
            "physical_parameter_status": "unidentified",
            "physical_parameter_reason": "fitter parameters are effective joint-space values; mounted load and transmission are not independently verified",
            "response_model": response_model,
            "training_source": "20261124_usb_batch03/round_03_validation_holdout",
            "held_out": [],
        })
    source_sha256 = {
        key: source[key] for key in (
            "raw_sha256", "metadata_sha256", "calibration_sha256", "firmware_binary_sha256")
        if isinstance(source.get(key), str)
    }
    return {
        "schema": MODEL_SCHEMA,
        "model_maturity": "provisional",
        "formal_quality_passed": False,
        "independent_output_torque_calibrated": False,
        "motor_zero_and_transmission_verified": False,
        "seed": None,
        "source_sha256": source_sha256,
        "versions": {"raw_schema": ACTUATOR_MODEL_SCHEMA, "adapter": "v1"},
        "fitting_method": "explicit_adapter_from_wheel_leg_motor_pace_actuator_model_v1",
        "fitting_tool": "wheel_leg_motor_PACE_PC/tools/fit_session.py",
        "code_dependency_sha256": source.get("raw_sha256", "unverified"),
        "signal_contract": {"quality_mode": source.get("quality_mode"),
                            "ignored_can_issue_counts": source.get("ignored_can_issue_counts", {})},
        "usage": {"raw_model_schema": ACTUATOR_MODEL_SCHEMA,
                  "raw_model_sha256": source.get("raw_sha256"),
                  "quality_mode": source.get("quality_mode"),
                  "formal_fit_allowed": False},
        "source_session": source,
        "channels": channels,
    }


def validate_pace_model(model: dict) -> None:
    if not isinstance(model, dict) or model.get("schema") != MODEL_SCHEMA:
        raise ValueError("PACE 模型 schema 无效")
    if model.get("model_maturity") != "provisional":
        raise ValueError("PACE 模型成熟度必须为 provisional")
    for key in ("formal_quality_passed", "independent_output_torque_calibrated",
                "motor_zero_and_transmission_verified"):
        if model.get(key) is not False:
            raise ValueError(f"PACE {key} 必须明确为 false")
    sources = model.get("source_sha256")
    if (not isinstance(sources, dict) or not sources
            or any(not isinstance(v, str) or len(v) != 64
                   or any(c not in "0123456789abcdef" for c in v) for v in sources.values())):
        raise ValueError("PACE 来源摘要无效")
    channels = model.get("channels")
    if not isinstance(channels, list) or len(channels) != 6:
        raise ValueError("PACE 模型必须包含六个 canonical 通道")
    for index, channel in enumerate(channels):
        if (channel.get("canonical_index") != index or type(channel.get("canonical_index")) is not int
                or channel.get("motor_name") != SOURCE_NAMES[index]
                or channel.get("motor_type") != ("DM8009" if index < 4 else "LK9025")
                or channel.get("capture_isaac_joint") != CAPTURE_JOINTS[index]
                or channel.get("physical_parameter_status") != "unidentified"):
            raise ValueError(f"PACE canonical 通道身份无效：{index}")
        unknown = ("armature", "viscous_friction", "coulomb_friction")
        if index < 4:
            unknown += ("encoder_bias_rad",)
        if any(key not in channel or channel[key] is not None for key in unknown):
            raise ValueError(f"PACE 未辨识参数必须保留 null：{index}")
        response = channel.get("response_model")
        expected_type = ("pd_current_telemetry_affine_target_delay/v1" if index < 4
                         else "wheel_velocity_first_order_command_delay/v1")
        if not isinstance(response, dict) or response.get("type") != expected_type:
            raise ValueError(f"PACE 响应类型无效：{index}")
        delay_key = "target_delay_s" if index < 4 else "command_delay_s"
        _finite_number(response.get(delay_key), delay_key, nonnegative=True)
        if response[delay_key] > .1:
            raise ValueError("PACE 目标延迟超出接入合同")
        if index < 4:
            for key in ("effort_gain", "identification_kp", "identification_kd"):
                _finite_number(response.get(key), key, positive=True)
            _finite_number(response.get("effort_bias_nm"), "effort_bias_nm")
            if (response.get("status") not in ("identified_in_capture_range", "effective_joint_space_fit")
                    or response.get("effort_gain_status") not in ("identified_in_capture_range", "effective_joint_space_fit")
                    or response.get("effort_bias_status") not in ("identified_in_capture_range", "effective_joint_space_fit")
                    or response.get("target_delay_status") != "identified_in_capture_range"):
                raise ValueError("PACE 腿部辨识状态无效")
        else:
            for key in ("command_gain", "time_constant_s", "sampling_resolution_s"):
                _finite_number(response.get(key), key, positive=True)
            if (response.get("time_constant_status") != "resolution_limited"
                    or response.get("gain_status") != "identified_in_capture_range"
                    or response.get("delay_status") != "identified_in_capture_range"):
                raise ValueError("PACE 轮部辨识状态无效")


def load_pace_model(path: Path | None = None) -> dict:
    path = pace_model_path() if path is None else Path(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MODEL_SHA256:
        raise ValueError("PACE 模型 SHA256 与批准来源不一致")
    model = _normalize_actuator_model(json.loads(raw))
    validate_pace_model(model)
    return model


def configured_actuator_profile(config: dict) -> str | None:
    profile = config.get("actuator_profile")
    if profile is None:
        return None
    if profile != PACE_PROFILE:
        raise ValueError(f"未知执行器配置：{profile!r}")
    if configured_control_profile(config) != SERIAL_PROFILE:
        raise ValueError("PACE 执行器要求 serial_position.v1")
    task = config.get("task", {})
    if task.get("physics_dt") != PHYSICS_DT or task.get("decimation") != 4:
        raise ValueError("PACE 执行器要求 5ms 物理步与四次 decimation")
    return profile


def pace_contract(profile=PACE_PROFILE) -> dict:
    if profile != PACE_PROFILE:
        raise ValueError(f"未知执行器配置：{profile!r}")
    model = load_pace_model()
    return {
        "version": PACE_PROFILE, "model_path": MODEL_PATH, "model_sha256": MODEL_SHA256,
        "model_schema": MODEL_SCHEMA, "maturity": "provisional", "formal_quality_passed": False,
        "independent_output_torque_calibrated": False, "motor_zero_and_transmission_verified": False,
        "joint_names": list(SERIAL_JOINTS), "control_to_source_canonical_index": list(SOURCE_INDICES),
        "capture_isaac_joint": [CAPTURE_JOINTS[i] for i in SOURCE_INDICES], "transfer_sign": [1.] * 6,
        "physics_dt": PHYSICS_DT, "control_dt": .02, "decimation": 4,
        "units": {"joint_position": "rad", "joint_velocity": "rad/s", "effort": "Nm",
                  "delay": "s", "stiffness": "Nm/rad", "damping": "Nm*s/rad"},
        "leg_formula": "g*(Kp*(q_delayed-q_now)+Kd*(dq_delayed-dq_now)+ff_delayed)+b",
        "wheel_formula": "Kd*(g*dq_delayed-dq_now)+ff_delayed",
        "delay": {"version": "causal_linear_fractional.v1", "input": "q_target,dq_target,ff",
                  "feedback_delayed": False, "physics_substep": True,
                  "formula": "(1-a)*u[k-floor(d/dt)]+a*u[k-floor(d/dt)-1]",
                  "semantics": "causal interpolation approximation; capture delay includes recording timing"},
        "wheel_time_constant_applied": False,
        "wheel_time_constant_reason": "resolution_limited below capture and physics sampling period",
        "unknown_physical_parameters": {"armature": None, "viscous_friction": None,
                                        "coulomb_friction": None, "encoder_bias_rad": None},
        "parameter_provenance": {"physical_parameters": "asset_nominal_unchanged",
                                 "response_channels": model["channels"],
                                 "source_sha256": model["source_sha256"],
                                 "fitting_method": model["fitting_method"],
                                 "fitting_tool": model["fitting_tool"],
                                 "code_dependency_sha256": model["code_dependency_sha256"]},
        "extrapolation": {"leg_pd_nominal": [120., 4.], "wheel_kd_nominal": .6,
                          "leg_gain_regime": "outside capture PD gains",
                          "wheel_speed_regime": "targets may exceed capture range",
                          "cross_coordinate_joints": ["jOP", "jGH"],
                          "mounted_zero_and_transmission": "unverified equivalent-axis approximation"},
        "reset": "selected rows primed after actual reset and projection; q=actual q,dq=0,ff=0",
        "native_pd": "zero stiffness and damping on six active joints; randomized software gains only",
        "applied_effort_semantics": "last physics substep effort after per-environment hardware saturation",
    }


def parameters_for_joint_names(joint_names) -> tuple[list[int], dict]:
    names = tuple(joint_names)
    if (len(set(names)) != len(names) or set(names) not in (
            set(SERIAL_JOINTS[:4]), set(SERIAL_JOINTS[4:]))):
        raise ValueError(f"PACE 执行器组必须包含全部四腿或双轮：{names}")
    indices = [SOURCE_INDICES[SERIAL_JOINTS.index(name)] for name in names]
    model = load_pace_model()
    return indices, model


def response_effort(delayed_targets, joint_pos, joint_vel, stiffness, damping, gain, bias, is_leg):
    q_target, dq_target, feedforward = delayed_targets.unbind(-1)
    leg = gain * (stiffness * (q_target - joint_pos) + damping * (dq_target - joint_vel)
                  + feedforward) + bias
    wheel = damping * (gain * dq_target - joint_vel) + feedforward
    return torch.where(is_leg, leg, wheel)


class PaceResponse:
    def __init__(self, joint_names, num_envs, device="cpu", dtype=torch.float32, physics_dt=PHYSICS_DT):
        if type(num_envs) is not int or num_envs <= 0:
            raise ValueError("PACE 环境数量必须为正整数")
        if physics_dt != PHYSICS_DT or dtype not in (torch.float32, torch.float64):
            raise ValueError("PACE 时间步或浮点类型不符合合同")
        self.joint_names = tuple(joint_names)
        self.source_indices, model = parameters_for_joint_names(self.joint_names)
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.dtype = dtype
        self.physics_dt = physics_dt
        self.shape = (num_envs, len(self.joint_names))
        responses = [model["channels"][i]["response_model"] for i in self.source_indices]
        self.is_leg = torch.tensor([i < 4 for i in self.source_indices], device=device)
        self.gain = torch.tensor([r["effort_gain"] if i < 4 else r["command_gain"]
                                  for i, r in zip(self.source_indices, responses)], device=device, dtype=dtype)
        self.bias = torch.tensor([r["effort_bias_nm"] if i < 4 else 0.
                                  for i, r in zip(self.source_indices, responses)], device=device, dtype=dtype)
        delay = [r["target_delay_s"] if i < 4 else r["command_delay_s"]
                 for i, r in zip(self.source_indices, responses)]
        self.delay_s = torch.tensor(delay, device=device, dtype=torch.float64)
        fractions = [d / physics_dt for d in delay]
        self.delay_steps = torch.tensor([math.floor(d) for d in fractions], device=device)
        self.alpha = torch.tensor([d - math.floor(d) for d in fractions], device=device, dtype=dtype)
        self.history = torch.zeros((max(math.floor(d) for d in fractions) + 2, *self.shape, 3),
                                   device=device, dtype=dtype)
        self.pointer = -1
        self.primed = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.steps = torch.zeros(num_envs, device=device, dtype=torch.int64)
        self.last_joint_pos = torch.zeros(self.shape, device=device, dtype=dtype)
        self.last_joint_vel = torch.zeros_like(self.last_joint_pos)
        self.last_targets = torch.zeros((*self.shape, 3), device=device, dtype=dtype)
        self.last_delayed_targets = torch.zeros_like(self.last_targets)
        self.computed_effort = torch.zeros_like(self.last_joint_pos)
        self.applied_effort = torch.zeros_like(self.last_joint_pos)
        self.last_stiffness = torch.zeros_like(self.last_joint_pos)
        self.last_damping = torch.zeros_like(self.last_joint_pos)
        self.last_effort_limit = torch.zeros_like(self.last_joint_pos)
        self._columns = torch.arange(self.shape[1], device=device)

    def _check_tensor(self, tensor, shape, label):
        if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape
                or tensor.device != self.device or tensor.dtype != self.dtype):
            raise ValueError(f"PACE {label} 的形状、device 或 dtype 不一致")

    def _env_ids(self, env_ids):
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        if isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            ids = torch.as_tensor(env_ids, device=self.device)
            if ids.dtype == torch.bool:
                if tuple(ids.shape) != (self.num_envs,):
                    raise ValueError("PACE 环境 bool 索引形状无效")
                ids = ids.nonzero().flatten()
            elif ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("PACE 环境索引必须为整数")
        if ids.ndim != 1 or (ids < 0).any() or (ids >= self.num_envs).any():
            raise ValueError("PACE 环境索引越界")
        if ids.unique().numel() != ids.numel():
            raise ValueError("PACE 环境索引重复")
        return ids.long()

    @torch.no_grad()
    def reset(self, env_ids=None):
        ids = self._env_ids(env_ids)
        self.history[:, ids] = 0
        self.primed[ids] = False
        self.steps[ids] = 0
        for tensor in (self.last_joint_pos, self.last_joint_vel, self.last_targets,
                       self.last_delayed_targets, self.computed_effort, self.applied_effort,
                       self.last_stiffness, self.last_damping, self.last_effort_limit):
            tensor[ids] = 0

    @torch.no_grad()
    def prime(self, joint_pos, env_ids=None):
        self._check_tensor(joint_pos, self.shape, "prime joint_pos")
        ids = self._env_ids(env_ids)
        if not torch.isfinite(joint_pos[ids]).all():
            raise ValueError("PACE 重置角度包含非有限值")
        self.reset(ids)
        self.history[:, ids, :, 0] = joint_pos[ids].unsqueeze(0)
        self.last_joint_pos[ids] = joint_pos[ids]
        self.primed[ids] = True

    @torch.no_grad()
    def compute(self, targets, joint_pos, joint_vel, stiffness, damping, effort_limit):
        self._check_tensor(targets, (*self.shape, 3), "targets")
        for tensor, label in ((joint_pos, "joint_pos"), (joint_vel, "joint_vel"),
                              (stiffness, "stiffness"), (damping, "damping"),
                              (effort_limit, "effort_limit")):
            self._check_tensor(tensor, self.shape, label)
        if not self.primed.all():
            raise ValueError("PACE compute 前必须使用实际重置角度 prime 所有环境")
        values = torch.cat((targets.flatten(1), joint_pos, joint_vel, stiffness, damping, effort_limit), -1)
        if not torch.isfinite(values).all() or (stiffness < 0).any() or (damping < 0).any():
            raise ValueError("PACE 输入必须有限，软件 K/D 不得为负")
        if (effort_limit <= 0).any():
            raise ValueError("PACE 硬件力矩上限必须为正")
        self.pointer = (self.pointer + 1) % self.history.shape[0]
        self.history[self.pointer].copy_(targets)
        recent = (self.pointer - self.delay_steps) % self.history.shape[0]
        older = (recent - 1) % self.history.shape[0]
        delayed = ((1. - self.alpha)[None, :, None]
                   * self.history[recent, :, self._columns, :].transpose(0, 1)
                   + self.alpha[None, :, None]
                   * self.history[older, :, self._columns, :].transpose(0, 1))
        self.last_targets.copy_(targets)
        self.last_delayed_targets.copy_(delayed)
        self.last_joint_pos.copy_(joint_pos)
        self.last_joint_vel.copy_(joint_vel)
        self.last_stiffness.copy_(stiffness)
        self.last_damping.copy_(damping)
        self.last_effort_limit.copy_(effort_limit)
        raw = response_effort(delayed, joint_pos, joint_vel, stiffness, damping,
                              self.gain, self.bias, self.is_leg)
        if not torch.isfinite(raw).all():
            raise ValueError("PACE 计算力矩包含非有限值")
        self.computed_effort.copy_(raw)
        self.applied_effort.copy_(torch.clamp(raw, min=-effort_limit, max=effort_limit))
        self.steps += 1
        return self.applied_effort
