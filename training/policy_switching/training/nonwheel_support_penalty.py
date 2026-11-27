import math
from numbers import Real

import torch


CONFIG = {
    "version": "CommonWalkingNonwheelSupportV1",
    "weight_per_second": 60.0,
    "support_fraction_tolerance": 0.05,
    "gate_start_height_m": 0.10,
    "gate_full_height_m": 0.18,
    "control_dt_s": 0.02,
}


def compute_nonwheel_support_penalty(force_n, weight_n, height_m):
    values = (force_n, weight_n, height_m)
    if any(not isinstance(value, torch.Tensor) for value in values):
        raise TypeError("非轮承重惩罚输入必须为Tensor")
    if any(not value.is_floating_point() for value in values):
        raise TypeError("非轮承重惩罚输入必须为浮点Tensor")
    if any(value.ndim != 1 or value.shape != force_n.shape for value in values):
        raise ValueError("非轮承重惩罚输入必须为相同形状的一维Tensor")
    if any(value.device != force_n.device or value.dtype != force_n.dtype for value in values):
        raise ValueError("非轮承重惩罚输入必须使用相同设备和dtype")
    if not torch.isfinite(torch.stack(values)).all():
        raise FloatingPointError("非轮承重惩罚输入包含非有限值")
    if (force_n < 0).any() or (weight_n <= 0).any():
        raise ValueError("非轮接触力必须非负且实际重量必须严格为正")
    for key in ("weight_per_second", "support_fraction_tolerance", "gate_start_height_m",
                "gate_full_height_m", "control_dt_s"):
        value = CONFIG[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError("非轮承重惩罚配置必须为有限值")
    fraction = force_n / weight_n
    load = ((fraction - CONFIG["support_fraction_tolerance"])
            / (1. - CONFIG["support_fraction_tolerance"])).clamp(0., 1.)
    x = ((height_m - CONFIG["gate_start_height_m"])
         / (CONFIG["gate_full_height_m"] - CONFIG["gate_start_height_m"])).clamp(0., 1.)
    gate = x.square() * (3. - 2. * x)
    penalty = (-CONFIG["control_dt_s"] * CONFIG["weight_per_second"] * gate * load).to(force_n.dtype)
    if not torch.isfinite(torch.stack((penalty, fraction, gate))).all():
        raise FloatingPointError("非轮承重惩罚结果包含非有限值")
    return penalty, fraction, gate
