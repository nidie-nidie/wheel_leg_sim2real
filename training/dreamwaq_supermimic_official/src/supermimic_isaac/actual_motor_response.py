from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch


MODEL_PATH = "outputs/pace_audit_20261124/fitted_model/actual_motor_response.json"
MODEL_SHA256 = "6bb82429c9167cd0981ed402ef2e762c39defee2be45c01ab7e17c2f4b4595cd"
MODEL_SCHEMA = "wheel_leg_pace/provisional_actual_motor_response/v1"
PROFILE = "actual_motor_proxy_20261124"
MOTOR_JOINTS = ("jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right")
CAPTURE_JOINTS = ("jIJ", "jIO", "jAG", "jAB", "jwheel_left", "jwheel_right")
SOURCE_INDICES = (1, 0, 2, 3, 4, 5)
DELAY_SEMANTICS = "whole_motor_effort_request_after_mapping_before_affine"
PHYSICS_DT = .005
NOMINAL_LIMITS = (18., 18., 18., 18., 2.42, 2.42)


def model_path():
    return Path(__file__).resolve().parents[3] / MODEL_PATH


def _number(value, label, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or positive and value <= 0:
        raise ValueError(f"实际轴PACE参数必须为有限有效数值：{label}")


def load_actual_motor_model(path=None):
    location = model_path() if path is None else Path(path)
    raw = location.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MODEL_SHA256:
        raise ValueError("实际轴PACE模型SHA256与配置不同")
    model = json.loads(raw)
    if (model.get("schema") != MODEL_SCHEMA or model.get("model_maturity") != "provisional"
            or model.get("formal_quality_passed") is not False
            or model.get("independent_output_torque_calibrated") is not False
            or model.get("motor_zero_and_transmission_verified") is not False):
        raise ValueError("实际轴PACE模型身份或质量标记无效")
    if (model.get("capture_joint_names") != list(CAPTURE_JOINTS)
            or model.get("runtime_joint_names") != list(MOTOR_JOINTS)
            or model.get("runtime_to_capture_canonical_index") != list(SOURCE_INDICES)):
        raise ValueError("实际轴PACE模型电机顺序无效")
    contract = model.get("runtime_contract", {})
    if (contract.get("delay_semantics") != DELAY_SEMANTICS
            or contract.get("physics_dt_s") != PHYSICS_DT
            or contract.get("mounted_effective_armature_friction_encoder_bias_applied") is not False
            or contract.get("nominal_actual_effort_limits_nm") != list(NOMINAL_LIMITS)):
        raise ValueError("实际轴PACE运行合同无效")
    if model.get("source_session", {}).get("quality_mode") != "diagnostic_ignore_can":
        raise ValueError("实际轴PACE来源必须保留忽略CAN的诊断标记")
    channels = model.get("channels")
    if not isinstance(channels, list) or len(channels) != 6:
        raise ValueError("实际轴PACE需要全部六个通道")
    for index, channel in enumerate(channels):
        if (channel.get("canonical_index") != index or channel.get("actual_joint") != CAPTURE_JOINTS[index]
                or channel.get("source_mode") != ("DM_MIT_position" if index < 4 else "LK_torque")
                or channel.get("external_torque_path_transfer_verified") is not False
                or channel.get("independent_output_torque_calibrated") is not False):
            raise ValueError(f"实际轴PACE通道身份无效：{index}")
        response = channel.get("response", {})
        if (response.get("type") != "affine_whole_motor_effort_delay_proxy/v1"
                or response.get("delay_semantics") != DELAY_SEMANTICS
                or response.get("resolution_limited") is not True):
            raise ValueError(f"实际轴PACE响应定义无效：{index}")
        _number(response.get("gain"), "gain", positive=True)
        _number(response.get("bias_nm"), "bias_nm")
        _number(response.get("delay_s"), "delay_s")
        if not 0. <= response["delay_s"] <= .1:
            raise ValueError("实际轴PACE延迟超出合同范围")
        for role in ("fit_range", "validation_range"):
            bounds = channel.get(role, {}).get("request_nm", {})
            for key in ("minimum", "maximum"):
                _number(bounds.get(key), f"{role}.{key}")
            if bounds["minimum"] >= bounds["maximum"]:
                raise ValueError("实际轴PACE真实请求范围无效")
    return model


def actual_motor_response_contract():
    model = load_actual_motor_model()
    return {"version": PROFILE, "model_path": MODEL_PATH, "model_sha256": MODEL_SHA256,
            "model_schema": MODEL_SCHEMA, "motor_joint_names": list(MOTOR_JOINTS),
            "capture_joint_names": list(CAPTURE_JOINTS), "runtime_to_capture_canonical_index": list(SOURCE_INDICES),
            "physics_dt_s": PHYSICS_DT, "input": model["runtime_contract"]["input"],
            "output": "unclipped_affine_telemetry_proxy_effort_nm", "delay_semantics": DELAY_SEMANTICS,
            "formula": "gain*causal_fractional_delay(actual_motor_effort_request)+bias_nm",
            "final_capability_clamp_owner": "caller_after_response_before_physics_effort_write",
            "nominal_actual_effort_limits_nm": list(NOMINAL_LIMITS),
            "capability_source": model["runtime_contract"]["capability_source"],
            "source_sha256": model["source_sha256"], "source_session": model["source_session"],
            "fitting_tool": model["fitting_tool"], "fitting_method": model["fitting_method"],
            "channels": [model["channels"][i] for i in SOURCE_INDICES],
            "training_virtual_pd": model["training_virtual_pd"],
            "formal_quality_passed": False, "independent_output_torque_calibrated": False,
            "external_torque_path_transfer_verified": False, "motor_zero_and_transmission_verified": False,
            "mounted_effective_armature_friction_encoder_bias_applied": False,
            "limitations": model["limitations"]}


class ActualMotorResponse:
    def __init__(self, num_envs, device="cpu", dtype=torch.float32, physics_dt=PHYSICS_DT):
        if type(num_envs) is not int or num_envs <= 0:
            raise ValueError("实际轴PACE环境数量必须为正整数")
        if physics_dt != PHYSICS_DT or dtype not in (torch.float32, torch.float64):
            raise ValueError("实际轴PACE需要5ms物理步长和浮点张量")
        model = load_actual_motor_model()
        channels = [model["channels"][i] for i in SOURCE_INDICES]
        self.device, self.dtype = torch.empty(0, device=device).device, dtype
        self.num_envs, self.shape = num_envs, (num_envs, 6)
        self.joint_names = MOTOR_JOINTS
        self.gain = torch.tensor([c["response"]["gain"] for c in channels], device=self.device, dtype=dtype)
        self.bias = torch.tensor([c["response"]["bias_nm"] for c in channels], device=self.device, dtype=dtype)
        self.delay_s = torch.tensor([c["response"]["delay_s"] for c in channels], device=self.device, dtype=torch.float64)
        fractions = [c["response"]["delay_s"] / physics_dt for c in channels]
        self.delay_steps = torch.tensor([math.floor(value) for value in fractions], device=self.device)
        self.alpha = torch.tensor([value - math.floor(value) for value in fractions], device=self.device, dtype=dtype)
        self.history = torch.zeros((max(math.floor(v) for v in fractions) + 2, *self.shape), device=self.device, dtype=dtype)
        self.pointer = -1
        self.primed = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self.steps = torch.zeros(num_envs, device=self.device, dtype=torch.int64)
        self.last_input = torch.zeros(self.shape, device=self.device, dtype=dtype)
        self.last_delayed_input = torch.zeros_like(self.last_input)
        self.computed_effort = torch.zeros_like(self.last_input)
        self.input_extrapolation = torch.zeros(self.shape, device=self.device, dtype=torch.bool)
        self._columns = torch.arange(6, device=self.device)
        self._minimum = torch.tensor([min(c[r]["request_nm"]["minimum"] for r in ("fit_range", "validation_range"))
                                      for c in channels], device=self.device, dtype=dtype)
        self._maximum = torch.tensor([max(c[r]["request_nm"]["maximum"] for r in ("fit_range", "validation_range"))
                                      for c in channels], device=self.device, dtype=dtype)

    def _check(self, value, label):
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != self.shape
                or value.device != self.device or value.dtype != self.dtype or not torch.isfinite(value).all()):
            raise ValueError(f"实际轴PACE {label}需要同device/dtype的有限[N,6]张量")

    def _ids(self, env_ids):
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[slice(None) if env_ids is None else env_ids]
        else:
            ids = torch.as_tensor(env_ids, device=self.device)
            if ids.dtype == torch.bool:
                if tuple(ids.shape) != (self.num_envs,):
                    raise ValueError("实际轴PACE环境布尔索引形状无效")
                ids = ids.nonzero().flatten()
            elif ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("实际轴PACE环境索引必须为整数")
        if ids.ndim != 1 or (ids < 0).any() or (ids >= self.num_envs).any() or ids.unique().numel() != ids.numel():
            raise ValueError("实际轴PACE环境索引越界或重复")
        return ids.long()

    @torch.no_grad()
    def reset(self, env_ids=None):
        ids = self._ids(env_ids)
        self.history[:, ids] = 0.
        self.primed[ids] = False
        self.steps[ids] = 0
        for value in (self.last_input, self.last_delayed_input, self.computed_effort):
            value[ids] = 0.
        self.input_extrapolation[ids] = False

    @torch.no_grad()
    def prime(self, env_ids=None):
        ids = self._ids(env_ids)
        self.reset(ids)
        self.primed[ids] = True

    @torch.no_grad()
    def compute(self, motor_effort_request):
        self._check(motor_effort_request, "实际电机请求")
        if not self.primed.all():
            raise ValueError("实际轴PACE compute之前必须prime全部环境")
        self.pointer = (self.pointer + 1) % self.history.shape[0]
        self.history[self.pointer].copy_(motor_effort_request)
        recent = (self.pointer - self.delay_steps) % self.history.shape[0]
        older = (recent - 1) % self.history.shape[0]
        delayed = ((1. - self.alpha) * self.history[recent, :, self._columns].transpose(0, 1)
                   + self.alpha * self.history[older, :, self._columns].transpose(0, 1))
        computed = self.gain * delayed + self.bias
        if not torch.isfinite(computed).all():
            raise FloatingPointError("实际轴PACE响应产生非有限力矩")
        self.last_input.copy_(motor_effort_request)
        self.last_delayed_input.copy_(delayed)
        self.computed_effort.copy_(computed)
        self.input_extrapolation.copy_((motor_effort_request < self._minimum) | (motor_effort_request > self._maximum))
        self.steps += 1
        return self.computed_effort

    def contract(self):
        return actual_motor_response_contract()
