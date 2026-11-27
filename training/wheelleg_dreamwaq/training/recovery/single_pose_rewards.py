from __future__ import annotations

import math
from numbers import Real

import torch


def default_nonwheel_support_penalty_config() -> dict[str, float]:
    return {
        "weight_per_second": 20.0,
        "support_fraction_tolerance": 0.05,
        "gate_start_height_m": 0.10,
        "gate_full_height_m": 0.18,
    }


def compute_nonwheel_support_penalty(
    force_n: torch.Tensor,
    weight_n: torch.Tensor,
    height_m: torch.Tensor,
    *,
    control_dt_s: float,
    weight_per_second: float,
    support_fraction_tolerance: float,
    gate_start_height_m: float,
    gate_full_height_m: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tensors = (force_n, weight_n, height_m)
    if any(not isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("非轮承重惩罚输入必须为Tensor")
    if any(not value.is_floating_point() for value in tensors):
        raise TypeError("非轮承重惩罚输入必须为浮点Tensor")
    if any(value.ndim != 1 or value.shape != force_n.shape for value in tensors):
        raise ValueError("非轮承重惩罚输入必须为相同形状的一维Tensor")
    if any(value.device != force_n.device or value.dtype != force_n.dtype for value in tensors):
        raise ValueError("非轮承重惩罚输入必须使用相同设备和dtype")

    parameters = (control_dt_s, weight_per_second, support_fraction_tolerance,
                  gate_start_height_m, gate_full_height_m)
    if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
           for value in parameters):
        raise ValueError("非轮承重惩罚参数必须为有限实数")
    if control_dt_s <= 0 or weight_per_second <= 0:
        raise ValueError("非轮承重惩罚的时间与权重必须为正数")
    if not math.isfinite(control_dt_s * weight_per_second):
        raise ValueError("非轮承重惩罚的时间与权重乘积必须有限")
    if not 0 <= support_fraction_tolerance < 1:
        raise ValueError("非轮承重容差必须位于[0,1)")
    if gate_full_height_m <= gate_start_height_m:
        raise ValueError("非轮承重门控终点必须大于起点")

    finite = torch.isfinite(force_n) & torch.isfinite(weight_n) & torch.isfinite(height_m)
    if not finite.all():
        raise FloatingPointError("非轮承重惩罚输入包含非有限数值")
    if ((force_n < 0) | (weight_n <= 0)).any():
        raise ValueError("非轮接触力必须非负且实际重量必须严格为正")

    fraction = force_n / weight_n
    load = ((fraction - support_fraction_tolerance)
            / (1 - support_fraction_tolerance)).clamp(0., 1.)
    x = ((height_m - gate_start_height_m)
         / (gate_full_height_m - gate_start_height_m)).clamp(0., 1.)
    gate = x.square() * (3 - 2 * x)
    penalty = -control_dt_s * weight_per_second * gate * load
    if not (torch.isfinite(penalty) & torch.isfinite(fraction) & torch.isfinite(gate)).all():
        raise FloatingPointError("非轮承重惩罚结果超出输入dtype的有限范围")
    return penalty, fraction, gate
