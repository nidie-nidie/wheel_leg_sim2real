from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .contracts import JOINTS, ROOT, digest


GEOMETRY = ROOT / "policy_switching/models/imu_encoder_geometry.json"
GEOMETRY_SHA256 = "7c098434ab821720d5b34848b8d2cf8fe461dcf6da17e72cd106b68dc10aa6e0"


@dataclass(frozen=True)
class SensorReadings:
    encoder_names: tuple[str, ...]
    position_rad: np.ndarray
    velocity_rad_s: np.ndarray
    gravity_direction_base: np.ndarray
    angular_velocity_base_rad_s: np.ndarray

    def __post_init__(self):
        if tuple(self.encoder_names) != JOINTS:
            raise ValueError("编码器必须使用已标定的六关节native顺序")
        count = len(self.position_rad)
        for name, shape in (("position_rad", (count, 6)), ("velocity_rad_s", (count, 6)),
                            ("gravity_direction_base", (count, 3)),
                            ("angular_velocity_base_rad_s", (count, 3))):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"传感器字段必须为有限数组：{name}，要求{shape}")
            object.__setattr__(self, name, value.copy())
        if count == 0 or not np.allclose(np.linalg.norm(self.gravity_direction_base, axis=1), 1., atol=1e-5, rtol=0):
            raise ValueError("融合IMU重力方向必须为单位向量且批次非空")


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    cross = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
    sine, cosine = np.sin(angle)[..., None, None], np.cos(angle)[..., None, None]
    return np.eye(3) + sine * cross + (1. - cosine) * (cross @ cross)


class ImuEncoderEstimator:
    def __init__(self, geometry_path=GEOMETRY):
        self.path = Path(geometry_path)
        if digest(self.path) != GEOMETRY_SHA256:
            raise ValueError("IMU编码器几何标定SHA256不符")
        self.geometry = json.loads(self.path.read_text(encoding="utf-8"))
        if (self.geometry["schema_version"] != "ImuEncoderGeometryV1"
                or tuple(self.geometry["encoder_names"]) != JOINTS):
            raise ValueError("IMU编码器几何标定版本或关节名称不符")
        self.com = np.asarray(self.geometry["nominal_root_com_m"], dtype=float)
        self.identity = {"schema_version": "ImuEncoderEstimatorV1", "geometry_path": str(self.path),
                         "geometry_sha256": digest(self.path), "nominal_root_com_m": self.com.tolist(),
                         "support_assumption": "flat_ground_both_wheels_no_slip",
                         "sensors": "ideal_simulated_fused_imu_and_six_joint_encoders",
                         "unknown_randomized_com": True,
                         "unobserved_colliders": self.geometry["unobserved_colliders"]}

    def forward(self, readings):
        count = len(readings.position_rad)
        transforms = {"base_link": (np.broadcast_to(np.eye(3), (count, 3, 3)), np.zeros((count, 3)))}
        wheels = []
        for chain in self.geometry["chains"]:
            parent_rotation, parent_position = transforms["base_link"]
            axes, anchors, rates = [], [], []
            for entry in chain["joints"]:
                index = JOINTS.index(entry["name"])
                r0, r1 = np.asarray(entry["rotation_parent"]), np.asarray(entry["rotation_child"])
                p0, p1 = np.asarray(entry["position_parent"]), np.asarray(entry["position_child"])
                axes.append(parent_rotation @ (r0 @ np.asarray(entry["axis"])))
                anchors.append(parent_position + parent_rotation @ p0)
                rates.append(readings.velocity_rad_s[:, index])
                relative_rotation = r0 @ rotation(entry["axis"], readings.position_rad[:, index]) @ r1.T
                child_position = parent_position + np.einsum("nij,nj->ni", parent_rotation,
                                                             p0 - relative_rotation @ p1)
                child_rotation = parent_rotation @ relative_rotation
                transforms[entry["name"]] = (child_rotation, child_position)
                parent_rotation, parent_position = child_rotation, child_position
            center = parent_position + parent_rotation @ p1
            axes, anchors, rates = np.stack(axes, axis=1), np.stack(anchors, axis=1), np.stack(rates, axis=1)
            center_velocity = (np.cross(axes, center[:, None] - anchors) * rates[..., None]).sum(axis=1)
            angular_velocity = (axes * rates[..., None]).sum(axis=1)
            wheels.append({"rotation": parent_rotation, "center": center, "axis": axes[:, -1],
                           "center_velocity": center_velocity, "angular_velocity": angular_velocity,
                           "envelope": np.asarray(chain["wheel_axial_radial_m"])})
        return transforms, wheels

    def estimate(self, readings):
        if not isinstance(readings, SensorReadings):
            raise TypeError("估计器仅接受SensorReadings")
        transforms, wheels = self.forward(readings)
        up = -readings.gravity_direction_base
        gyro = readings.angular_velocity_base_rad_s
        com_height_offset = up @ self.com
        heights, velocities, centers = [], [], []
        for wheel in wheels:
            axial_up = np.einsum("ni,ni->n", up, wheel["axis"])
            radial_up = up - axial_up[:, None] * wheel["axis"]
            radial_norm = np.linalg.norm(radial_up, axis=1)
            # 轮轴近乎竖直时支撑包络仍有效，但无滑动速度假设缺少约束。
            radial_direction = radial_up / np.maximum(radial_norm[:, None], 1e-12)
            envelope = wheel["envelope"]
            support = axial_up[:, None] * envelope[None, :, 0] - radial_norm[:, None] * envelope[None, :, 1]
            selected = support.argmin(axis=1)
            offset = (envelope[selected, :1] * wheel["axis"]
                      - envelope[selected, 1:] * radial_direction)
            bottom = np.einsum("ni,ni->n", up, wheel["center"] + offset)
            heights.append(com_height_offset - bottom)
            center_from_com = wheel["center"] - self.com
            velocity = -(wheel["center_velocity"] + np.cross(gyro, center_from_com)
                         + np.cross(gyro + wheel["angular_velocity"], offset))
            velocity -= np.einsum("ni,ni->n", velocity, up)[:, None] * up
            velocities.append(velocity)
            centers.append(wheel["center"])
        height_sides = np.stack(heights, axis=1)
        velocity_sides = np.stack(velocities, axis=1)
        height = height_sides.mean(axis=1)
        height_difference = np.abs(height_sides[:, 0] - height_sides[:, 1])
        clearance = np.full(len(height), np.inf)
        for collider in self.geometry["known_colliders"]:
            matrix, position = transforms[collider["body_name"]]
            points = np.asarray(collider["vertices"])
            up_local = np.einsum("nji,nj->ni", matrix, up)
            bottom = (up_local @ points.T).min(axis=1) + np.einsum("ni,ni->n", up, position)
            clearance = np.minimum(clearance, bottom + height - com_height_offset)
        disagreement = np.linalg.norm(velocity_sides[:, 0] - velocity_sides[:, 1], axis=1)
        xy_speed = np.linalg.norm(velocity_sides.mean(axis=1), axis=1)
        angular_speed = np.linalg.norm(gyro, axis=1)
        tilt = np.arccos(np.clip(up[:, 2], -1., 1.))
        axis_ok = np.stack([np.abs(np.einsum("ni,ni->n", up, w["axis"])) < .9 for w in wheels], axis=1).all(axis=1)
        consistent = (height_difference <= .015) & (clearance >= .003) & (disagreement <= .1) & axis_ok
        ready = ((np.abs(height - .2) <= .02) & (tilt <= np.deg2rad(10.))
                 & (xy_speed <= .1) & (angular_speed <= .5) & consistent)
        return {"height": height, "tilt": tilt, "xy_speed": xy_speed, "angular_speed": angular_speed,
                "ready": ready, "height_sides": height_sides, "wheel_height_difference": height_difference,
                "known_nonwheel_clearance": clearance, "velocity_disagreement": disagreement,
                "support_geometry_consistent": consistent, "wheel_centers_base": np.stack(centers, axis=1),
                "velocity_sides_base": velocity_sides}
