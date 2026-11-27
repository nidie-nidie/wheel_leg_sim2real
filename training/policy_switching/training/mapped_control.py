from __future__ import annotations

import math
from pathlib import Path

import torch

from policy_switching.contracts import JOINTS, REFERENCE, ROOT
from policy_switching.motor_transmission.control import MOTOR_JOINTS
from policy_switching.motor_transmission.geometry import MotorTransmission


DEFAULT_GEOMETRY = ROOT / "policy_switching/artifacts/switch_common_nonwheel60_mujoco_all8_20261123_a/models/environment_00/model.xml"


def _rotate(angle, vector):
    cosine, sine = torch.cos(angle), torch.sin(angle)
    return torch.stack((cosine * vector[0] - sine * vector[1],
                        sine * vector[0] + cosine * vector[1]), dim=-1)


def _perpendicular(vector):
    return torch.stack((-vector[..., 1], vector[..., 0]), dim=-1)


def _circle(center_a, derivative_a, radius_a, center_b, derivative_b, radius_b, branch):
    delta = center_b - center_a
    distance = torch.linalg.vector_norm(delta, dim=-1)
    if (not torch.isfinite(distance).all()) or (distance <= 1e-8).any():
        raise ValueError("闭链圆交点距离进入奇异范围")
    along = (radius_a * radius_a - radius_b * radius_b + distance.square()) / (2. * distance)
    height_sq = radius_a * radius_a - along.square()
    direction = delta / distance.unsqueeze(-1)
    point = (center_a + along.unsqueeze(-1) * direction
             + branch * torch.sqrt(height_sq.clamp_min(0.)).unsqueeze(-1)
             * _perpendicular(direction))
    u, v = point - center_a, point - center_b
    determinant = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    if (not torch.isfinite(determinant).all()) or determinant.abs().le(1e-8).any():
        raise ValueError("闭链圆交点雅可比进入奇异范围")
    rhs_a = torch.einsum("ni,nij->nj", u, derivative_a)
    rhs_b = torch.einsum("ni,nij->nj", v, derivative_b)
    dx = (v[..., 1].unsqueeze(-1) * rhs_a - u[..., 1].unsqueeze(-1) * rhs_b) / determinant.unsqueeze(-1)
    dz = (-v[..., 0].unsqueeze(-1) * rhs_a + u[..., 0].unsqueeze(-1) * rhs_b) / determinant.unsqueeze(-1)
    return point, torch.stack((dx, dz), dim=1)


def _rigid_target(anchor, derivative_anchor, direction, derivative_direction, reference, target):
    vector = direction - anchor
    norm_sq = torch.einsum("ni,ni->n", vector, vector)
    if (not torch.isfinite(norm_sq).all()) or norm_sq.le(1e-12).any():
        raise ValueError("闭链刚性连杆方向进入奇异范围")
    angle = torch.atan2(vector[..., 1], vector[..., 0]) - math.atan2(reference[1], reference[0])
    delta = derivative_direction - derivative_anchor
    dangle = ((vector[..., 0].unsqueeze(-1) * delta[..., 1, :]
               - vector[..., 1].unsqueeze(-1) * delta[..., 0, :]) / norm_sq.unsqueeze(-1))
    arm = _rotate(angle, target)
    derivative = derivative_anchor + _perpendicular(arm).unsqueeze(-1) * dangle.unsqueeze(-2)
    return anchor + arm, derivative, dangle


class TorchTransmissionGeometry:
    def __init__(self, geometry_mjcf_path: Path = DEFAULT_GEOMETRY, device="cuda:0", dtype=torch.float32):
        source = MotorTransmission.from_mjcf(Path(geometry_mjcf_path).resolve())
        self.identity = source.identity
        self.device = torch.device(device)
        self.dtype = dtype
        self._legs = []
        for side in ("left", "right"):
            leg = self.identity["legs"][side]
            cpu_vectors = {name: torch.tensor(vector, dtype=self.dtype)
                           for name, vector in leg["vectors_m"].items()}
            vectors = {name: vector.to(device=self.device) for name, vector in cpu_vectors.items()}
            reference_lk = vectors["MK"] - vectors["ML"]
            cpu_reference_lk = cpu_vectors["MK"] - cpu_vectors["ML"]
            self._legs.append({
                "vectors": vectors,
                "knee_sign": float(leg["knee_sign"]),
                "radii": {name: torch.linalg.vector_norm(vectors[name])
                          for name in ("IJ", "JM", "ML", "KN", "PN")},
                "angles": {name: math.atan2(cpu_vectors[name][1], cpu_vectors[name][0])
                           for name in ("IJ", "ML", "PN")},
                "reference_lk": reference_lk,
                "radius_lk": torch.linalg.vector_norm(reference_lk),
                "angle_lk": math.atan2(cpu_reference_lk[1], cpu_reference_lk[0]),
            })
        self._knee_lower = torch.tensor([-92.5, -3.], device=self.device, dtype=self.dtype) * (math.pi / 180.)
        self._knee_upper = torch.tensor([3., 92.5], device=self.device, dtype=self.dtype) * (math.pi / 180.)

    @staticmethod
    def _cached_rigid_target(anchor, derivative_anchor, direction, derivative_direction, reference_angle, target):
        vector = direction - anchor
        norm_sq = torch.einsum("ni,ni->n", vector, vector)
        if (not torch.isfinite(norm_sq).all()) or norm_sq.le(1e-12).any():
            raise ValueError("闭链刚性连杆方向进入奇异范围")
        angle = torch.atan2(vector[..., 1], vector[..., 0]) - reference_angle
        delta = derivative_direction - derivative_anchor
        dangle = ((vector[..., 0].unsqueeze(-1) * delta[..., 1, :]
                   - vector[..., 1].unsqueeze(-1) * delta[..., 0, :]) / norm_sq.unsqueeze(-1))
        arm = _rotate(angle, target)
        derivative = derivative_anchor + _perpendicular(arm).unsqueeze(-1) * dangle.unsqueeze(-2)
        return anchor + arm, derivative, dangle

    def _leg(self, q, leg):
        vectors, knee_sign, radii = leg["vectors"], leg["knee_sign"], leg["radii"]
        qr, qf = q.unbind(-1)
        point_j = _rotate(qf, vectors["IJ"])
        point_l = _rotate(qr, vectors["IL"])
        point_p = _rotate(qr, vectors["IP"])
        derivative_j = torch.zeros((*q.shape[:-1], 2, 2), device=q.device, dtype=q.dtype)
        derivative_l = torch.zeros_like(derivative_j)
        derivative_p = torch.zeros_like(derivative_j)
        derivative_j[..., :, 1] = _perpendicular(point_j)
        derivative_l[..., :, 0] = _perpendicular(point_l)
        derivative_p[..., :, 0] = _perpendicular(point_p)
        point_m, derivative_m = _circle(point_j, derivative_j, radii["JM"],
                                         point_l, derivative_l, radii["ML"], 1.)
        point_k, derivative_k, _ = self._cached_rigid_target(point_m, derivative_m, point_l, derivative_l,
                                                             leg["angles"]["ML"], vectors["MK"])
        point_n, derivative_n = _circle(point_k, derivative_k, radii["KN"],
                                         point_p, derivative_p, radii["PN"], -1.)
        _, _, dbeta = self._cached_rigid_target(point_p, derivative_p, point_n, derivative_n,
                                                leg["angles"]["PN"], vectors["PN"])
        jacobian = torch.zeros((*q.shape[:-1], 2, 2), device=q.device, dtype=q.dtype)
        jacobian[..., 0, 0] = 1.
        jacobian[..., 1, 0] = knee_sign * (dbeta[..., 0] - 1.)
        jacobian[..., 1, 1] = knee_sign * dbeta[..., 1]
        knee = knee_sign * torch.atan2(torch.sin(
            torch.atan2(point_n[..., 1] - point_p[..., 1], point_n[..., 0] - point_p[..., 0])
            - leg["angles"]["PN"] - qr), torch.cos(
                torch.atan2(point_n[..., 1] - point_p[..., 1], point_n[..., 0] - point_p[..., 0])
                - leg["angles"]["PN"] - qr))
        return torch.stack((qr, knee), dim=-1), jacobian

    def forward(self, motor_q):
        if motor_q.ndim != 2 or motor_q.shape[-1] != 4:
            raise ValueError("Torch传动几何需要[N,4]实际腿部电机角度")
        values, jacobians = [], []
        for index, leg in enumerate(self._legs):
            value, jacobian = self._leg(motor_q[:, index * 2:index * 2 + 2], leg)
            values.append(value)
            jacobians.append(jacobian)
        jacobian = torch.zeros((motor_q.shape[0], 4, 4), device=motor_q.device, dtype=motor_q.dtype)
        jacobian[:, :2, :2] = jacobians[0]
        jacobian[:, 2:, 2:] = jacobians[1]
        virtual = torch.cat(values, dim=-1)
        if not torch.isfinite(virtual).all() or not torch.isfinite(jacobian).all():
            raise ValueError("传动几何输出包含非有限值")
        return virtual, jacobian

    def _check_inverse_input(self, value, label):
        if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[1] != 4 or value.shape[0] == 0:
            raise ValueError(f"{label}必须为非空[N,4]张量")
        device = self._legs[0]["vectors"]["IJ"].device
        if value.device != device or value.dtype != self.dtype or self.dtype not in (torch.float32, torch.float64):
            raise ValueError(f"{label}的设备和精度必须与传动几何一致，且采用float32或float64")
        if not torch.isfinite(value).all():
            raise ValueError(f"{label}包含非有限值")

    @staticmethod
    def _negative_circle(center_a, radius_a, center_b, radius_b):
        delta = center_b - center_a
        distance = torch.linalg.vector_norm(delta, dim=-1)
        if (not torch.isfinite(distance).all()) or distance.le(1e-8).any():
            raise ValueError("逆解圆交点距离进入奇异范围")
        if (distance.ge(radius_a + radius_b - 1e-8)
                | distance.le(torch.abs(radius_a - radius_b) + 1e-8)).any():
            raise ValueError("逆解圆交点不可达或相切")
        along = (radius_a.square() - radius_b.square() + distance.square()) / (2. * distance)
        height_sq = radius_a.square() - along.square()
        if (not torch.isfinite(height_sq).all()) or height_sq.le(1e-16).any():
            raise ValueError("逆解圆交点高度进入奇异范围")
        direction = delta / distance.unsqueeze(-1)
        point = (center_a + along.unsqueeze(-1) * direction
                 - torch.sqrt(height_sq).unsqueeze(-1) * _perpendicular(direction))
        u, v = point - center_a, point - center_b
        determinant = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
        if (not torch.isfinite(determinant).all()) or determinant.abs().le(1e-8).any():
            raise ValueError("逆解圆交点雅可比进入奇异范围")
        return point

    def inverse(self, virtual_target, motor_reference, project_limits=True):
        self._check_inverse_input(virtual_target, "虚拟目标")
        self._check_inverse_input(motor_reference, "实际电机参考角度")
        if virtual_target.shape != motor_reference.shape:
            raise ValueError("虚拟目标和实际电机参考角度必须具有相同形状")
        if not isinstance(project_limits, bool):
            raise ValueError("目标限位投影开关必须为布尔值")
        effective = virtual_target.clone()
        if project_limits:
            effective[:, 1::2] = torch.clamp(effective[:, 1::2], self._knee_lower, self._knee_upper)
        projection_mask = effective != virtual_target
        targets = []
        for index, leg in enumerate(self._legs):
            vectors, radii = leg["vectors"], leg["radii"]
            qr, knee = effective[:, index * 2:index * 2 + 2].unbind(-1)
            point_l = _rotate(qr, vectors["IL"])
            point_p = _rotate(qr, vectors["IP"])
            point_n = point_p + _rotate(qr + leg["knee_sign"] * knee, vectors["PN"])
            point_k = self._negative_circle(point_l, leg["radius_lk"], point_n, radii["KN"])
            theta = torch.atan2(point_k[..., 1] - point_l[..., 1], point_k[..., 0] - point_l[..., 0]) - leg["angle_lk"]
            point_m = point_l - _rotate(theta, vectors["ML"])
            point_j = self._negative_circle(point_m, radii["JM"], torch.zeros_like(point_m), radii["IJ"])
            qf = torch.atan2(point_j[..., 1], point_j[..., 0]) - leg["angles"]["IJ"]
            targets.append(torch.stack((qr, qf), dim=-1))
        principal_target = torch.cat(targets, dim=-1)
        difference = principal_target - motor_reference
        motor_target = motor_reference + torch.atan2(torch.sin(difference), torch.cos(difference))
        readback, jacobian = self.forward(motor_target)
        # 每腿雅可比为[[1,0],[a,b]]，解析计算最小奇异值以避免逐步SVD。
        slope_a = torch.stack((jacobian[:, 1, 0], jacobian[:, 3, 2]), dim=-1)
        slope_b = torch.stack((jacobian[:, 1, 1], jacobian[:, 3, 3]), dim=-1)
        norm_sq = 1. + slope_a.square() + slope_b.square()
        discriminant = (norm_sq.square() - 4. * slope_b.square()).clamp_min(0.)
        smallest_squared = 2. * slope_b.square() / (norm_sq + torch.sqrt(discriminant))
        if (not torch.isfinite(smallest_squared).all()) or smallest_squared.le(1e-8).any():
            raise ValueError("逆解目标的虚拟关节雅可比进入奇异范围")
        residual = torch.atan2(torch.sin(readback - effective), torch.cos(readback - effective))
        if (not torch.isfinite(residual).all()) or residual.abs().gt(1e-5).any():
            raise ValueError("固定装配支路逆解的正解回环残差超过1e-5rad")
        return motor_target, effective, projection_mask

    def assert_assembly(self, motor_q):
        self._check_inverse_input(motor_q, "实际电机角度")
        virtual, _ = self.forward(motor_q)
        recovered, _, _ = self.inverse(virtual, motor_q, project_limits=False)
        residual = torch.atan2(torch.sin(recovered - motor_q), torch.cos(recovered - motor_q))
        if residual.abs().gt(1e-5).any():
            raise ValueError("实际电机角度不符合K负/J负固定装配支路")


class TorchMappedController:
    def __init__(self, geometry, stiffness, damping, effort_limits, device, dtype=torch.float32,
                 response_profile="legacy"):
        if stiffness.shape != damping.shape or stiffness.shape != effort_limits.shape or stiffness.shape[1] != 6:
            raise ValueError("mapped控制器需要[N,6]软件增益和能力")
        if response_profile not in ("legacy", "actual_motor_proxy_20261124"):
            raise ValueError(f"未知mapped执行器响应配置：{response_profile}")
        self.geometry = geometry
        self.device = torch.device(device)
        self.dtype = dtype
        self.response_profile = response_profile
        self.stiffness = stiffness.to(device=self.device, dtype=dtype)
        self.damping = damping.to(device=self.device, dtype=dtype)
        self.effort_limits = effort_limits.to(device=self.device, dtype=dtype)
        self.motor_response = None
        if response_profile == "legacy":
            from supermimic_isaac.pace_response import PaceResponse

            self.responses = (PaceResponse(JOINTS[:4], stiffness.shape[0], device=self.device, dtype=dtype),
                              PaceResponse(JOINTS[4:], stiffness.shape[0], device=self.device, dtype=dtype))
        else:
            from supermimic_isaac.actual_motor_response import ActualMotorResponse

            self.responses = ()
            self.motor_response = ActualMotorResponse(stiffness.shape[0], device=self.device, dtype=dtype)
        self.last_virtual_effort = torch.zeros_like(self.effort_limits)
        self.last_unclipped_motor_effort = torch.zeros_like(self.effort_limits)
        self.last_response_motor_effort = torch.zeros_like(self.effort_limits)
        self.last_motor_effort = torch.zeros_like(self.effort_limits)
        self.last_virtual_position = torch.zeros_like(self.effort_limits)
        self.last_virtual_velocity = torch.zeros_like(self.effort_limits)
        self.last_jacobian = torch.zeros((stiffness.shape[0], 4, 4), device=self.device, dtype=dtype)
        self.steps = 0

    def response_contract(self):
        if self.motor_response is not None:
            return self.motor_response.contract()
        from supermimic_isaac.pace_response import pace_contract

        return pace_contract()

    def prime(self, full_position, joint_names, env_ids=None):
        motor_ids = [joint_names.index(name) for name in MOTOR_JOINTS]
        motor = full_position[:, motor_ids]
        virtual, jacobian = self.geometry.forward(motor[:, :4])
        if self.motor_response is None:
            self.responses[0].prime(virtual, env_ids)
            self.responses[1].prime(motor[:, 4:], env_ids)
        else:
            self.motor_response.prime(env_ids)
        selected = slice(None) if env_ids is None else env_ids
        self.last_virtual_effort[selected] = 0.
        self.last_unclipped_motor_effort[selected] = 0.
        self.last_response_motor_effort[selected] = 0.
        self.last_motor_effort[selected] = 0.
        self.last_virtual_position[selected] = torch.cat((virtual, motor[:, 4:]), dim=-1)[selected]
        self.last_virtual_velocity[selected] = 0.
        self.last_jacobian[selected] = jacobian[selected]
        if env_ids is None:
            self.steps = 0

    @torch.inference_mode()
    def compute(self, action, full_position, full_velocity, joint_names):
        motor_ids = [joint_names.index(name) for name in MOTOR_JOINTS]
        motor_position = full_position[:, motor_ids]
        motor_velocity = full_velocity[:, motor_ids]
        virtual_position, jacobian = self.geometry.forward(motor_position[:, :4])
        virtual_velocity = torch.bmm(jacobian, motor_velocity[:, :4].unsqueeze(-1)).squeeze(-1)
        feedback_position = torch.cat((virtual_position, motor_position[:, 4:]), dim=-1)
        feedback_velocity = torch.cat((virtual_velocity, motor_velocity[:, 4:]), dim=-1)
        targets = torch.zeros((*action.shape, 3), device=self.device, dtype=self.dtype)
        targets[:, :4, 0] = torch.as_tensor(REFERENCE, device=self.device, dtype=self.dtype) + .35 * action[:, :4]
        targets[:, 4:, 1] = 25. * action[:, 4:] * targets.new_tensor([1., -1.])
        virtual_effort = torch.zeros_like(self.effort_limits)
        if self.motor_response is None:
            virtual_effort[:, :4] = self.responses[0].compute(
                targets[:, :4], feedback_position[:, :4], feedback_velocity[:, :4],
                self.stiffness[:, :4], self.damping[:, :4], torch.full_like(self.effort_limits[:, :4], 1e30))
            virtual_effort[:, 4:] = self.responses[1].compute(
                targets[:, 4:], feedback_position[:, 4:], feedback_velocity[:, 4:],
                self.stiffness[:, 4:], self.damping[:, 4:], torch.full_like(self.effort_limits[:, 4:], 1e30))
        else:
            virtual_effort[:, :4] = (self.stiffness[:, :4] * (targets[:, :4, 0] - feedback_position[:, :4])
                                     - self.damping[:, :4] * feedback_velocity[:, :4])
            virtual_effort[:, 4:] = self.damping[:, 4:] * (targets[:, 4:, 1] - feedback_velocity[:, 4:])
        motor_effort = virtual_effort.clone()
        motor_effort[:, :4] = torch.bmm(jacobian.transpose(1, 2), virtual_effort[:, :4].unsqueeze(-1)).squeeze(-1)
        self.last_unclipped_motor_effort.copy_(motor_effort)
        if self.motor_response is not None:
            motor_effort = self.motor_response.compute(motor_effort).clone()
        self.last_response_motor_effort.copy_(motor_effort)
        motor_effort[:, 0] = torch.clamp(motor_effort[:, 0], -self.effort_limits[:, 0], self.effort_limits[:, 0])
        motor_effort[:, 1] = torch.clamp(motor_effort[:, 1], -self.effort_limits[:, 1], self.effort_limits[:, 1])
        motor_effort[:, 2] = torch.clamp(motor_effort[:, 2], -self.effort_limits[:, 2], self.effort_limits[:, 2])
        motor_effort[:, 3] = torch.clamp(motor_effort[:, 3], -self.effort_limits[:, 3], self.effort_limits[:, 3])
        motor_effort[:, 4:] = torch.clamp(motor_effort[:, 4:], -self.effort_limits[:, 4:], self.effort_limits[:, 4:])
        self.last_virtual_effort.copy_(virtual_effort)
        self.last_motor_effort.copy_(motor_effort)
        if (not torch.isfinite(virtual_effort).all() or not torch.isfinite(self.last_unclipped_motor_effort).all()
                or not torch.isfinite(self.last_response_motor_effort).all()
                or not torch.isfinite(motor_effort).all()
                or virtual_effort.abs().amax() > 1e4 or motor_effort.abs().amax() > 1e4):
            raise FloatingPointError("mapped PACE力矩超出有限安全范围")
        self.last_virtual_position.copy_(feedback_position)
        self.last_virtual_velocity.copy_(feedback_velocity)
        self.last_jacobian.copy_(jacobian)
        self.steps += 1
        return motor_effort

