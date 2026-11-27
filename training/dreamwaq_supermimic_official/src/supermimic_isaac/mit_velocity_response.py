from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch


PROFILE = "actual_mit_velocity_20261124"
MODEL_PATH = "outputs/pace_audit_20261124/fitted_model/mit_velocity_model.json"
MODEL_SHA256 = "eed84e538375a41239246503868b5398eb138e020079ce5c2a829d01a284e8b4"
MODEL_SCHEMA = "wheel_leg_pace/provisional_mit_velocity_model/v1"
MOTOR_JOINTS = ("jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right")
CAPTURE_JOINTS = ("jIJ", "jIO", "jAG", "jAB", "jwheel_left", "jwheel_right")
SOURCE_INDICES = (1, 0, 2, 3, 4, 5)
PHYSICS_DT = .005
DM_DELAY = "quantized_target_before_actual_motor_pd_feedback_undelayed"
LK_DELAY = "quantized_velocity_target_before_torque_state_feedback_undelayed"
KP = 163. * 500. / 4095.
KD = 491. * 5. / 4095.
ZERO_DQ = 2047. * 90. / 4095. - 45.
ZERO_FF = 2047. * 108. / 4095. - 54.


def model_path():
    return Path(__file__).resolve().parents[3] / MODEL_PATH


def _number(value, label, *, low=None, high=None):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or low is not None and value < low or high is not None and value > high):
        raise ValueError(f"MIT/速度PACE参数无效：{label}")
    return value


def resample_arx(a, b, c, identification_dt, runtime_dt):
    _number(a, "a", low=0., high=.9999)
    _number(b, "b", low=0.)
    _number(c, "c")
    _number(identification_dt, "identification_dt", low=1e-12)
    _number(runtime_dt, "runtime_dt", low=1e-12)
    if a == 0.:
        return 0., b, c
    a_runtime = math.exp(math.log(a) * runtime_dt / identification_dt)
    factor = (1. - a_runtime) / (1. - a)
    return a_runtime, factor * b, factor * c


def load_model(path=None):
    location = model_path() if path is None else Path(path)
    raw = location.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MODEL_SHA256:
        raise ValueError("MIT/速度PACE模型SHA256不同")
    model = json.loads(raw)
    if (model.get("schema") != MODEL_SCHEMA or model.get("profile") != PROFILE
            or model.get("model_maturity") != "provisional"
            or any(model.get(key) is not False for key in ("formal_quality_passed",
                "independent_output_torque_calibrated", "motor_zero_and_transmission_verified",
                "independent_session_validation_passed"))):
        raise ValueError("MIT/速度PACE模型版本或验证身份无效")
    if (model.get("capture_joint_names") != list(CAPTURE_JOINTS)
            or model.get("runtime_joint_names") != list(MOTOR_JOINTS)
            or model.get("runtime_to_capture_canonical_index") != list(SOURCE_INDICES)):
        raise ValueError("MIT/速度PACE轴顺序无效")
    source = model.get("source_session", {})
    if (source.get("quality_mode") != "diagnostic_ignore_can" or source.get("used_for_fitting") is not True
            or source.get("whole_session_independent_holdout") is not False):
        raise ValueError("MIT/速度PACE来源必须保留诊断和本轮拟合身份")
    contract = model.get("runtime_contract", {})
    if (contract.get("physics_dt_s") != PHYSICS_DT or contract.get("DM_delay_semantics") != DM_DELAY
            or contract.get("LK_delay_semantics") != LK_DELAY or contract.get("feedback_delayed") is not False
            or contract.get("capability_clamp_owner") != "caller_after_additional_friction"
            or contract.get("nominal_actual_effort_limits_nm") != [18., 18., 18., 18., 2.42, 2.42]
            or contract.get("physical_velocity_or_position_overwrite") is not False
            or contract.get("mounted_effective_armature_friction_encoder_bias_applied") is not False):
        raise ValueError("MIT/速度PACE运行合同无效")
    quantization = model.get("quantization", {})
    if quantization.get("rounding") != "truncate_toward_zero_after_float32_firmware_order":
        raise ValueError("MIT/速度PACE协议量化约定无效")
    specifications = {"dm_position": (-12.5, 12.5, 16), "dm_velocity": (-45., 45., 12),
                      "dm_torque": (-54., 54., 12), "dm_kp": (0., 500., 12), "dm_kd": (0., 5., 12)}
    for key, expected in specifications.items():
        spec = quantization.get(key, {})
        if tuple(spec.get(name) for name in ("minimum", "maximum", "bits")) != expected:
            raise ValueError(f"MIT协议量化参数不同：{key}")
    lk = quantization.get("lk_velocity", {})
    if (lk.get("minimum_code") != -2147483648 or lk.get("maximum_code") != 2147483647
            or lk.get("codes_per_degree_per_second") != 100.
            or lk.get("rad_to_deg_float32") != 57.295780181884766
            or not math.isclose(lk.get("radians_per_code", 0.), math.pi / 18000., rel_tol=0., abs_tol=1e-15)):
        raise ValueError("LK速度协议量化参数不同")
    channels = model.get("channels")
    if not isinstance(channels, list) or len(channels) != 6:
        raise ValueError("MIT/速度PACE必须提供六个真实通道")
    for index, channel in enumerate(channels):
        if (channel.get("canonical_index") != index or channel.get("actual_joint") != CAPTURE_JOINTS[index]
                or channel.get("source_mode") != ("DM_internal_MIT_position" if index < 4 else "LK_internal_velocity")
                or channel.get("independent_output_torque_calibrated") is not False
                or channel.get("validation_scope") != "same_session_preassigned_segments_not_independent_session"):
            raise ValueError(f"MIT/速度PACE通道身份无效：{index}")
        if set(channel.get("fit_segments", ())) & set(channel.get("validation_segments", ())):
            raise ValueError("MIT/速度PACE拟合和片段验证发生混用")
        response = channel.get("response", {})
        _number(response.get("delay_s"), "delay_s", low=0., high=.1)
        period = _number(response.get("identification_sample_period_s"), "identification_period")
        if not math.isclose(period, .004, rel_tol=0., abs_tol=1e-12):
            raise ValueError("MIT/速度PACE来源采样周期不同")
        if response.get("delay_resolution_limited") is not True:
            raise ValueError("MIT/速度PACE不得声明精确执行延迟")
        if index < 4:
            if (response.get("type") != "affine_actual_MIT_target_delay/v1"
                    or response.get("delay_semantics") != DM_DELAY):
                raise ValueError("DM目标延迟与位置反馈合同无效")
            _number(response.get("gain"), "DM_gain", low=.01, high=2.)
            _number(response.get("bias_nm"), "DM_bias_nm")
            controller = channel.get("controller", {})
            for key, expected in (("kp_nm_per_rad", KP), ("kd_nm_s_per_rad", KD),
                                  ("quantized_zero_velocity_rad_s", ZERO_DQ),
                                  ("quantized_zero_feedforward_nm", ZERO_FF)):
                value = _number(controller.get(key), key)
                if not math.isclose(value, expected, rel_tol=0., abs_tol=1e-12):
                    raise ValueError("DM量化增益或名义零命令与真实采集不同")
            if any(controller.get(key) != expected for key, expected in (("kp_raw", 163), ("kd_raw", 491),
                    ("zero_velocity_raw", 2047), ("zero_feedforward_raw", 2047),
                    ("nominal_target_velocity_rad_s", 0.), ("nominal_feedforward_nm", 0.))):
                raise ValueError("DM实际协议编码与采集合同不同")
        else:
            if (response.get("type") != "stable_velocity_error_torque_arx/v1"
                    or response.get("delay_semantics") != LK_DELAY or channel.get("internal_PID_parameters") is not None
                    or response.get("initial_torque_state_nm") != 0.
                    or response.get("initial_target_history_rad_s") != 0.):
                raise ValueError("LK速度模式递推合同无效")
            a, b, c = (response.get(key) for key in ("a", "b_nm_s_per_rad", "c_nm"))
            values = resample_arx(a, b, c, period, PHYSICS_DT)
            for key, expected in zip(("runtime_a", "runtime_b_nm_s_per_rad", "runtime_c_nm"), values):
                value = _number(response.get(key), key)
                if not math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError("LK运行周期换算参数不一致")
            time_scale = 0. if a == 0. else -period / math.log(a)
            if response.get("resolution_limited") is not (time_scale < period):
                raise ValueError("LK亚采样时间尺度标记不一致")
    return model


def response_contract():
    model = load_model()
    return {"version": PROFILE, "model_path": MODEL_PATH, "model_sha256": MODEL_SHA256,
            "model_schema": MODEL_SCHEMA, "motor_joint_names": list(MOTOR_JOINTS),
            "capture_joint_names": list(CAPTURE_JOINTS), "runtime_to_capture_canonical_index": list(SOURCE_INDICES),
            "physics_dt_s": PHYSICS_DT, "model_maturity": "provisional",
            "runtime_contract": model["runtime_contract"], "quantization": model["quantization"],
            "source_session": model["source_session"], "source_sha256": model["source_sha256"],
            "channels": [model["channels"][index] for index in SOURCE_INDICES],
            "formal_quality_passed": False, "independent_output_torque_calibrated": False,
            "motor_zero_and_transmission_verified": False, "independent_session_validation_passed": False,
            "limitations": model["limitations"]}


class MitVelocityResponse:
    def __init__(self, num_envs, device="cpu", dtype=torch.float32, physics_dt=PHYSICS_DT):
        if type(num_envs) is not int or num_envs <= 0:
            raise ValueError("MIT/速度PACE环境数量必须为正整数")
        if physics_dt != PHYSICS_DT or dtype not in (torch.float32, torch.float64):
            raise ValueError("MIT/速度PACE使用5ms物理周期和浮点张量")
        model = load_model()
        channels = [model["channels"][index] for index in SOURCE_INDICES]
        self.device, self.dtype = torch.empty(0, device=device).device, dtype
        self.num_envs, self.shape, self.joint_names = num_envs, (num_envs, 6), MOTOR_JOINTS
        self.kp = torch.tensor([channel["controller"]["kp_nm_per_rad"] for channel in channels[:4]],
                               device=self.device, dtype=dtype)
        self.kd = torch.tensor([channel["controller"]["kd_nm_s_per_rad"] for channel in channels[:4]],
                               device=self.device, dtype=dtype)
        self.zero_velocity = torch.tensor([channel["controller"]["quantized_zero_velocity_rad_s"]
                                          for channel in channels[:4]], device=self.device, dtype=dtype)
        self.zero_feedforward = torch.tensor([channel["controller"]["quantized_zero_feedforward_nm"]
                                             for channel in channels[:4]], device=self.device, dtype=dtype)
        self.gain = torch.tensor([channel["response"]["gain"] for channel in channels[:4]], device=self.device, dtype=dtype)
        self.bias = torch.tensor([channel["response"]["bias_nm"] for channel in channels[:4]], device=self.device, dtype=dtype)
        coefficients = [resample_arx(channel["response"]["a"], channel["response"]["b_nm_s_per_rad"],
                         channel["response"]["c_nm"], channel["response"]["identification_sample_period_s"], physics_dt)
                        for channel in channels[4:]]
        self.wheel_a, self.wheel_b, self.wheel_c = (torch.tensor([values[column] for values in coefficients],
            device=self.device, dtype=dtype) for column in range(3))
        self.delay_s = torch.tensor([channel["response"]["delay_s"] for channel in channels],
                                     device=self.device, dtype=torch.float64)
        delay_counts = [channel["response"]["delay_s"] / physics_dt for channel in channels]
        self.delay_steps = torch.tensor([math.floor(value) for value in delay_counts], device=self.device)
        self.alpha = torch.tensor([value - math.floor(value) for value in delay_counts], device=self.device, dtype=dtype)
        self.history = torch.zeros((max(math.floor(value) for value in delay_counts) + 2, *self.shape),
                                     device=self.device, dtype=dtype)
        self.pointer = -1
        self._columns = torch.arange(6, device=self.device)
        self.primed = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self.steps = torch.zeros(num_envs, device=self.device, dtype=torch.int64)
        self.wheel_state = torch.zeros((num_envs, 2), device=self.device, dtype=dtype)
        self.last_delayed_targets = torch.zeros(self.shape, device=self.device, dtype=dtype)
        self.last_quantized_targets = torch.zeros_like(self.last_delayed_targets)
        self.last_mit_effort = torch.zeros_like(self.last_delayed_targets)
        self.computed_effort = torch.zeros_like(self.last_delayed_targets)
        self.target_clipped = torch.zeros(self.shape, device=self.device, dtype=torch.bool)

    def _check(self, value, label):
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != self.shape
                or value.device != self.device or value.dtype != self.dtype or not torch.isfinite(value).all()):
            raise ValueError(f"MIT/速度PACE {label}必须为同device/dtype的有限[N,6]张量")

    def _ids(self, env_ids):
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[slice(None) if env_ids is None else env_ids]
        else:
            ids = torch.as_tensor(env_ids, device=self.device)
            if ids.dtype == torch.bool:
                if tuple(ids.shape) != (self.num_envs,):
                    raise ValueError("MIT/速度PACE布尔环境索引维度无效")
                ids = ids.nonzero().flatten()
            elif ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("MIT/速度PACE环境索引必须为整数")
        if ids.ndim != 1 or (ids < 0).any() or (ids >= self.num_envs).any() or ids.unique().numel() != ids.numel():
            raise ValueError("MIT/速度PACE环境索引越界或重复")
        return ids.long()

    def quantize_targets(self, targets):
        self._check(targets, "实际轴目标")
        # 与真实C编码相同，乘法在除法之前，编码阶段采用float32并向零截断。
        positions = targets[:, :4].to(torch.float32).clamp(-12.5, 12.5)
        position_codes = torch.trunc((positions + 12.5) * 65535. / 25.)
        speeds = targets[:, 4:].to(torch.float32)
        speed_raw = ((speeds * 57.295780181884766) * 100.).to(torch.float64)
        speed_codes = torch.trunc(speed_raw.clamp(-2147483648., 2147483647.))
        result = torch.empty_like(targets)
        result[:, :4] = position_codes.to(self.dtype) * 25. / 65535. - 12.5
        result[:, 4:] = (speed_codes * (math.pi / 18000.)).to(self.dtype)
        if not torch.isfinite(result).all():
            raise FloatingPointError("MIT/速度协议量化产生非有限目标")
        return result

    @torch.no_grad()
    def reset(self, env_ids=None):
        ids = self._ids(env_ids)
        self.history[:, ids] = 0.
        self.wheel_state[ids] = 0.
        self.primed[ids] = False
        self.steps[ids] = 0
        for value in (self.last_delayed_targets, self.last_quantized_targets, self.last_mit_effort, self.computed_effort):
            value[ids] = 0.
        self.target_clipped[ids] = False

    @torch.no_grad()
    def prime(self, motor_position, env_ids=None):
        self._check(motor_position, "重置实际轴角度")
        ids = self._ids(env_ids)
        self.reset(ids)
        initial = motor_position.clone()
        initial[:, 4:] = 0.
        initial = self.quantize_targets(initial)
        self.history[:, ids] = initial[ids]
        self.last_delayed_targets[ids] = initial[ids]
        self.last_quantized_targets[ids] = initial[ids]
        self.primed[ids] = True

    @torch.no_grad()
    def compute(self, targets, motor_position, motor_velocity):
        for value, label in ((targets, "实际轴目标"), (motor_position, "实际轴角度"), (motor_velocity, "实际轴速度")):
            self._check(value, label)
        if not self.primed.all():
            raise ValueError("MIT/速度PACE计算前必须使用实际角度初始化全部环境")
        quantized = self.quantize_targets(targets)
        self.pointer = (self.pointer + 1) % self.history.shape[0]
        self.history[self.pointer].copy_(quantized)
        recent = (self.pointer - self.delay_steps) % self.history.shape[0]
        older = (recent - 1) % self.history.shape[0]
        delayed_targets = ((1. - self.alpha) * self.history[recent, :, self._columns].transpose(0, 1)
                           + self.alpha * self.history[older, :, self._columns].transpose(0, 1))
        mit_effort = (self.kp * (delayed_targets[:, :4] - motor_position[:, :4])
                      + self.kd * (self.zero_velocity - motor_velocity[:, :4]) + self.zero_feedforward)
        wheel_state = (self.wheel_a * self.wheel_state
                       + self.wheel_b * (delayed_targets[:, 4:] - motor_velocity[:, 4:]) + self.wheel_c)
        output = torch.cat((self.gain * mit_effort + self.bias, wheel_state), dim=-1)
        if not torch.isfinite(output).all():
            raise FloatingPointError("MIT/速度PACE产生非有限实际轴力矩")
        self.last_delayed_targets.copy_(delayed_targets)
        self.last_quantized_targets.copy_(quantized)
        self.last_mit_effort[:, :4].copy_(mit_effort)
        self.last_mit_effort[:, 4:] = 0.
        self.wheel_state.copy_(wheel_state)
        self.computed_effort.copy_(output)
        self.target_clipped[:, :4] = (targets[:, :4] < -12.5) | (targets[:, :4] > 12.5)
        raw_speed = ((targets[:, 4:].to(torch.float32) * 57.295780181884766) * 100.).to(torch.float64)
        self.target_clipped[:, 4:] = (raw_speed < -2147483648.) | (raw_speed > 2147483647.)
        self.steps += 1
        return self.computed_effort

    def contract(self):
        return response_contract()
