from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


MOTOR_JOINTS = ("jIO", "jIJ", "jAG", "jAB")
VIRTUAL_JOINTS = ("jIO", "jOP", "jAG", "jGH")
_DISTANCE_EPS = 1e-10
_AREA_EPS = 1e-12


class TransmissionGeometryError(ValueError):
    def __init__(self, reason, sample_indices):
        self.reason = reason
        self.sample_indices = np.asarray(sample_indices, dtype=int).tolist()
        super().__init__(f"传动几何无效：{reason}；样本{self.sample_indices[:16]}")


def _check_rows(mask, reason):
    indices = np.flatnonzero(mask)
    if indices.size:
        raise TransmissionGeometryError(reason, indices)


def _input(value, label):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 4 or array.shape[0] == 0:
        raise ValueError(f"{label}必须为非空[N,4]数组")
    _check_rows(~np.isfinite(array).all(axis=1), f"{label}包含非有限数值")
    return array


def _wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def _rotate(angle, vector):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((c * vector[0] - s * vector[1], s * vector[0] + c * vector[1]), axis=-1)


def _perpendicular(vector):
    return np.stack((-vector[..., 1], vector[..., 0]), axis=-1)


def _circle(a, da, radius_a, b, db, radius_b, branch, label):
    delta = b - a
    distance = np.linalg.norm(delta, axis=1)
    _check_rows(distance <= _DISTANCE_EPS, label + ":圆心重合")
    _check_rows((distance > radius_a + radius_b) | (distance < abs(radius_a - radius_b)),
                label + ":圆交点不可达")
    _check_rows((np.abs(distance - radius_a - radius_b) <= _DISTANCE_EPS)
                | (np.abs(distance - abs(radius_a - radius_b)) <= _DISTANCE_EPS),
                label + ":相切或交点高度退化")
    along = (radius_a**2 - radius_b**2 + distance**2) / (2. * distance)
    height_sq = radius_a**2 - along**2
    _check_rows(height_sq <= _DISTANCE_EPS**2, label + ":相切或交点高度退化")
    height = np.sqrt(height_sq)
    direction = delta / distance[:, None]
    point = a + along[:, None] * direction + branch * height[:, None] * _perpendicular(direction)
    u, v = point - a, point - b
    determinant = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    _check_rows(np.abs(determinant) <= _AREA_EPS, label + ":圆交点隐式雅可比奇异")
    rhs_a = np.einsum("ni,nij->nj", u, da)
    rhs_b = np.einsum("ni,nij->nj", v, db)
    dx = (v[:, 1, None] * rhs_a - u[:, 1, None] * rhs_b) / determinant[:, None]
    dz = (-v[:, 0, None] * rhs_a + u[:, 0, None] * rhs_b) / determinant[:, None]
    return point, np.stack((dx, dz), axis=1), height, determinant


def _rigid_target(anchor, derivative_anchor, direction, derivative_direction, reference, target):
    vector = direction - anchor
    norm_sq = np.einsum("ni,ni->n", vector, vector)
    _check_rows(norm_sq <= _DISTANCE_EPS**2, "刚体方向向量退化")
    angle = np.arctan2(vector[:, 1], vector[:, 0]) - np.arctan2(reference[1], reference[0])
    delta_derivative = derivative_direction - derivative_anchor
    dangle = (vector[:, 0, None] * delta_derivative[:, 1]
              - vector[:, 1, None] * delta_derivative[:, 0]) / norm_sq[:, None]
    arm = _rotate(angle, target)
    derivative = derivative_anchor + _perpendicular(arm)[:, :, None] * dangle[:, None, :]
    return anchor + arm, derivative, angle, dangle


def _numbers(element, attribute, count, default=None):
    text = element.get(attribute)
    if text is None:
        if default is None:
            raise ValueError(f"MJCF缺少{element.tag}/{element.get('name')}/{attribute}")
        return np.asarray(default, dtype=float)
    value = np.fromstring(text, sep=" ")
    if value.shape != (count,) or not np.isfinite(value).all():
        raise ValueError(f"MJCF属性无效：{element.get('name')}/{attribute}")
    return value


def _same(actual, expected, label, tolerance=2e-6):
    if not np.allclose(actual, expected, atol=tolerance, rtol=0):
        raise ValueError(f"当前MJCF的{label}不符合已审核坐标：{actual}")


@dataclass(frozen=True)
class _Leg:
    name: str
    vectors: dict[str, np.ndarray]
    knee_sign: float

    def evaluate(self, q):
        # 两列依次对应底盘后支路qr、前支路qf，所有导数均为双精度解析值。
        qr, qf = q.T
        vectors = self.vectors
        point_j = _rotate(qf, vectors["IJ"])
        point_l = _rotate(qr, vectors["IL"])
        point_p = _rotate(qr, vectors["IP"])
        dj = np.zeros((len(q), 2, 2))
        dl, dp = np.zeros_like(dj), np.zeros_like(dj)
        dj[:, :, 1] = _perpendicular(point_j)
        dl[:, :, 0] = _perpendicular(point_l)
        dp[:, :, 0] = _perpendicular(point_p)
        m, dm, height_m, determinant_m = _circle(point_j, dj, np.linalg.norm(vectors["JM"]),
            point_l, dl, np.linalg.norm(vectors["ML"]), 1., self.name + "/M")
        k, dk, _, _ = _rigid_target(m, dm, point_l, dl, vectors["ML"], vectors["MK"])
        n, dn, height_n, determinant_n = _circle(k, dk, np.linalg.norm(vectors["KN"]),
            point_p, dp, np.linalg.norm(vectors["PN"]), -1., self.name + "/N")
        _, _, beta, dbeta = _rigid_target(point_p, dp, n, dn, vectors["PN"], vectors["PN"])
        knee = self.knee_sign * _wrap(beta - qr)
        jacobian = np.zeros((len(q), 2, 2))
        jacobian[:, 0, 0] = 1.
        jacobian[:, 1] = self.knee_sign * (dbeta - np.array([1., 0.]))
        virtual = np.stack((qr, knee), axis=1)
        return virtual, jacobian, {"intersection_height_m": np.stack((height_m, height_n), axis=1),
            "closure_determinant_m2": np.stack((determinant_m, determinant_n), axis=1),
            "beta_rad": _wrap(beta), "beta_derivative": dbeta}


def _read_leg(root, side):
    rear, front, knee, jm_name, mk_name, kn_name, first, second = (
        ("jIO", "jIJ", "jOP", "jJM", "jMK", "jKN", "mk_io", "kn_op") if side == "left" else
        ("jAG", "jAB", "jGH", "jBE", "jEC", "jCF", "ec_ag", "cf_gh"))
    base = root.find("worldbody/body[@name='base_link']")
    if base is None:
        raise ValueError("当前MJCF缺少base_link")
    rear_body, front_body = (base.find(f"body[@name='{name}']") for name in (rear, front))
    if rear_body is None or front_body is None:
        raise ValueError("电机关节必须直接连接base_link")
    _same(_numbers(rear_body, "pos", 3), _numbers(front_body, "pos", 3), side + "同轴髋轴", 1e-9)
    for body in (rear_body, front_body):
        quaternion = _numbers(body, "quat", 4)
        _same(quaternion / np.linalg.norm(quaternion), [2**-.5, 0., 0., 2**-.5], side + "底盘参考旋转")
        _same(_numbers(body.find("joint"), "axis", 3), [0., -1., 0.], side + "电机轴")
    knee_body = rear_body.find(f"body[@name='{knee}']")
    jm = front_body.find(f"body[@name='{jm_name}']")
    mk = jm.find(f"body[@name='{mk_name}']") if jm is not None else None
    kn = mk.find(f"body[@name='{kn_name}']") if mk is not None else None
    if any(body is None for body in (knee_body, jm, mk, kn)):
        raise ValueError("当前MJCF缺少完整双闭链树")
    for body in (knee_body, jm, mk, kn):
        _same(_numbers(body, "quat", 4, [1., 0., 0., 0.]), [1., 0., 0., 0.], side + "连杆参考旋转")
        _same(_numbers(body.find("joint"), "pos", 3, [0., 0., 0.]), [0., 0., 0.], side + "关节原点")
    _same(_numbers(knee_body.find("joint"), "axis", 3), [0., -1. if side == "left" else 1., 0.], side + "膝轴")

    def anchor(body, prefix, suffix):
        positions = []
        for number in (1, 2):
            site = body.find(f"site[@name='site_{prefix}_{suffix}{number}']")
            if site is None:
                raise ValueError("双闭链缺少两个真实轴向锚点")
            positions.append(_numbers(site, "pos", 3))
        _same((positions[1] - positions[0])[[0, 2]], [0., 0.], side + "闭链锚点轴向", 2e-8)
        for number in (1, 2):
            matches = [node for node in root.findall("equality/connect")
                       if {node.get("site1"), node.get("site2")} ==
                       {f"site_{prefix}_a{number}", f"site_{prefix}_b{number}"}]
            if len(matches) != 1:
                raise ValueError("当前MJCF缺少对应闭链equality")
        return np.mean(positions, axis=0)[[0, 2]]

    vectors = {"IJ": _numbers(jm, "pos", 3)[[0, 2]], "IL": anchor(rear_body, first, "b"),
        "IP": _numbers(knee_body, "pos", 3)[[0, 2]], "JM": _numbers(mk, "pos", 3)[[0, 2]],
        "ML": anchor(mk, first, "a"), "MK": _numbers(kn, "pos", 3)[[0, 2]],
        "KN": anchor(kn, second, "a"), "PN": anchor(knee_body, second, "b")}
    if any(np.linalg.norm(vector) <= _DISTANCE_EPS for vector in vectors.values()):
        raise ValueError("当前MJCF含退化连杆向量")
    return _Leg(side, vectors, 1. if side == "left" else -1.)


class MotorTransmission:
    def __init__(self, legs, identity):
        self.legs = tuple(legs)
        self.identity = identity

    @classmethod
    def from_mjcf(cls, path):
        path = Path(path).resolve()
        raw = path.read_bytes()
        root = ET.fromstring(raw)
        compiler = root.find("compiler")
        if compiler is None or compiler.get("angle") != "radian":
            raise ValueError("当前MJCF必须显式使用弧度")
        legs = [_read_leg(root, side) for side in ("left", "right")]
        identity = {"schema_version": "MotorTransmissionGeometryV1", "model_path": str(path),
            "model_sha256": hashlib.sha256(raw).hexdigest(), "motor_joint_names": list(MOTOR_JOINTS),
            "virtual_joint_names": list(VIRTUAL_JOINTS), "plane": "common_hip_local_X_Z",
            "branches": {"M": 1, "N": -1}, "legs": {leg.name: {"vectors_m": {
                name: vector.tolist() for name, vector in leg.vectors.items()}, "knee_sign": leg.knee_sign}
                for leg in legs}, "distance_epsilon_m": _DISTANCE_EPS, "area_epsilon_m2": _AREA_EPS}
        result = cls(legs, identity)
        q0, _ = result.forward(np.zeros((1, 4)))
        identity["zero_motor_virtual_q_rad"] = q0[0].tolist()
        return result

    def _evaluate(self, motor_q):
        motor_q = _input(motor_q, "电机角度")
        virtual, jacobian = np.zeros_like(motor_q), np.zeros((len(motor_q), 4, 4))
        leg_details = []
        for index, leg in enumerate(self.legs):
            start = index * 2
            value, derivative, details = leg.evaluate(motor_q[:, start:start + 2])
            virtual[:, start:start + 2] = value
            jacobian[:, start:start + 2, start:start + 2] = derivative
            leg_details.append(details)
        _check_rows(~np.isfinite(jacobian).all(axis=(1, 2)), "雅可比包含非有限数值")
        singular_values = np.linalg.svd(jacobian, compute_uv=False)
        _check_rows(singular_values[:, -1] <= 1e-10, "虚拟关节雅可比退化")
        details = {"intersection_height_m": np.stack([row["intersection_height_m"] for row in leg_details], axis=1),
            "closure_determinant_m2": np.stack([row["closure_determinant_m2"] for row in leg_details], axis=1),
            "beta_rad": np.stack([row["beta_rad"] for row in leg_details], axis=1),
            "singular_values": singular_values, "minimum_singular_value": singular_values[:, -1],
            "condition_number": singular_values[:, 0] / singular_values[:, -1]}
        return virtual, jacobian, details

    def forward(self, motor_q):
        virtual, jacobian, _ = self._evaluate(motor_q)
        return virtual, jacobian

    def diagnostics(self, motor_q):
        return self._evaluate(motor_q)[2]

    def velocity(self, motor_q, motor_dq):
        motor_dq = _input(motor_dq, "电机角速度")
        _, jacobian = self.forward(motor_q)
        if len(motor_dq) != len(jacobian):
            raise ValueError("电机角度和角速度样本数量不一致")
        return np.einsum("nij,nj->ni", jacobian, motor_dq)

    def map_torque(self, motor_q, virtual_torque):
        virtual_torque = _input(virtual_torque, "虚拟关节力矩")
        _, jacobian = self.forward(motor_q)
        if len(virtual_torque) != len(jacobian):
            raise ValueError("电机角度和虚拟力矩样本数量不一致")
        return np.einsum("nij,ni->nj", jacobian, virtual_torque)
