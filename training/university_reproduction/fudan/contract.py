from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from .upstream import task_config, training_config, verify_sources


JOINT_NAMES = ("jIO", "jOP", "jwheel_left", "jAG", "jGH", "jwheel_right")
BODY_NAMES = ("base_link", "jIO", "jOP", "jwheel_left", "jAG", "jGH", "jwheel_right")
LEG_INDICES = (0, 1, 3, 4)
WHEEL_INDICES = (2, 5)


@dataclass(frozen=True)
class HardwareContract:
    schema: str
    joint_names: tuple[str, ...]
    default_q_rad: tuple[float, ...]
    stiffness_nm_rad: tuple[float, ...]
    damping_nm_s_rad: tuple[float, ...]
    effort_limit_nm: tuple[float, ...]
    lower_limit_rad: tuple[float, ...]
    upper_limit_rad: tuple[float, ...]
    initial_root_position_m: tuple[float, ...]
    initial_root_quaternion_wxyz: tuple[float, ...]
    serial_asset_sha256: str
    geometry_identity: str
    coordinate_verified_in_simulation: bool
    hardware_calibration_verified: bool

    def validate(self) -> None:
        if self.schema != "fudan-own-serial-hardware-v1" or self.joint_names != JOINT_NAMES:
            raise ValueError("硬件合同schema或轴顺序不匹配")
        for name in ("default_q_rad", "stiffness_nm_rad", "damping_nm_s_rad", "effort_limit_nm"):
            values = getattr(self, name)
            if len(values) != 6 or not all(math.isfinite(v) for v in values):
                raise ValueError(f"硬件合同字段必须有六个有限值: {name}")
        for name in ("lower_limit_rad", "upper_limit_rad"):
            values = getattr(self, name)
            if len(values) != 6 or any(math.isnan(v) for v in values):
                raise ValueError(f"关节限制必须有六个有效值: {name}")
        if any(v <= 0 for v in self.effort_limit_nm):
            raise ValueError("力矩限制必须为正")
        if any(v < 0 for v in self.stiffness_nm_rad + self.damping_nm_s_rad):
            raise ValueError("PD增益必须非负")
        if any(self.stiffness_nm_rad[i] != 0 for i in WHEEL_INDICES):
            raise ValueError("轮子采用速度目标，位置Kp必须为零")
        if any(lo >= hi or q < lo or q > hi for lo, hi, q in zip(
                self.lower_limit_rad, self.upper_limit_rad, self.default_q_rad)):
            raise ValueError("关节上下界或默认角不合法")
        if len(self.initial_root_position_m) != 3 or len(self.initial_root_quaternion_wxyz) != 4:
            raise ValueError("根部初态尺寸不正确")
        if not all(math.isfinite(v) for v in self.initial_root_position_m + self.initial_root_quaternion_wxyz):
            raise ValueError("根部初态存在非有限值")
        if abs(sum(v * v for v in self.initial_root_quaternion_wxyz) - 1) > 1e-5:
            raise ValueError("初始四元数必须归一化")
        if len(self.serial_asset_sha256) != 64 or not self.geometry_identity:
            raise ValueError("必须提供资产摘要和几何身份")

    def identity(self) -> str:
        self.validate()
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, allow_nan=False).encode()).hexdigest()

    def to_dict(self) -> dict:
        data = asdict(self)
        for name in ("lower_limit_rad", "upper_limit_rad"):
            data[name] = [value if math.isfinite(value) else None for value in data[name]]
        return data


def load_hardware(path: str | Path) -> HardwareContract:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for name, unbounded in (("lower_limit_rad", -math.inf), ("upper_limit_rad", math.inf)):
        data[name] = [unbounded if value is None else value for value in data[name]]
    tuple_fields = {"joint_names", "default_q_rad", "stiffness_nm_rad", "damping_nm_s_rad",
                    "effort_limit_nm", "lower_limit_rad", "upper_limit_rad",
                    "initial_root_position_m", "initial_root_quaternion_wxyz"}
    data = {key: tuple(value) if key in tuple_fields else value for key, value in data.items()}
    result = HardwareContract(**data)
    result.validate()
    return result


def frozen_contract(hardware: HardwareContract | None = None) -> dict:
    source = verify_sources()
    return {
        "schema": "fudan-serial-task-v1", "upstream_sha256": source["aggregate_sha256"],
        "backend": "IsaacLab port of Isaac Gym Preview 4; physical equivalence requires validation",
        "joint_names": JOINT_NAMES, "body_names": BODY_NAMES,
        "num_obs": 25, "history_frames": 5, "history_dim": 125,
        "num_privileged_obs": 141, "latent_dim": 3, "critic_input_dim": 144,
        "physics_dt_s": 0.005, "control_decimation": 2, "policy_dt_s": 0.01,
        "task": task_config(), "training": training_config(),
        "hardware": hardware.to_dict() if hardware is not None else None,
        "hardware_contract_sha256": hardware.identity() if hardware is not None else None,
        "training_started": False,
    }
