from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
import hashlib
import json

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RECOVERY_RUN = ROOT / "wheelleg_dreamwaq/recovery/artifacts/multi-pose-randomized-5070ti-4096-5000-20261122"
WALKING_RUN = ROOT / "dreamwaq_supermimic_official/runs/pace_serial_walking_8192_seed42_1000it_5070ti_20261120"
FROZEN = RECOVERY_RUN / "runtime/workspace"
JOINTS = ("jIO", "jOP", "jAG", "jGH", "jwheel_left", "jwheel_right")
ALL_JOINTS = ("jIJ", "jIO", "jAB", "jAG", "jwheel_left", "jwheel_right", "jOP",
              "jIO_dummy_child_link1", "jIO_dummy_child_link2", "jGH",
              "jAG_dummy_child_link1", "jAG_dummy_child_link2", "jJM", "jMK", "jKN",
              "jKN_dummy_child_link1", "jKN_dummy_child_link2", "jMK_dummy_child1", "jMK_dummy_child2",
              "jBE", "jEC", "jCF", "jCF_dummy_child_link1", "jCF_dummy_child_link2",
              "jEC_dummy_child_link1", "jEC_dummy_child_link2")
REFERENCE = np.array([.33367157, -.37150037, .33367112, .37148619])
NOMINAL_EFFORT = np.array([18., 18., 18., 18., 2.42, 2.42])
KNEES = ("jOP", "jGH")
KNEE_LIMITS = np.deg2rad([[-92.5, 3.], [-3., 92.5]])
DT = .02
SCHEDULE = ((4., (.35, 0., .20)), (6., (0., 0., .20)), (10., (-.35, 0., .20)),
            (13., (0., .5, .20)), (16., (0., -.5, .20)),
            (18., (0., 0., .22)), (20., (0., 0., .18)))


def digest(path):
    with Path(path).open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_effort(actual, source):
    actual, source = np.asarray(actual), np.asarray(source)
    if actual.shape != source.shape or source.shape[-1] != 6 or not np.isfinite(actual).all():
        raise ValueError("电机能力必须为同形状有限六维数组")
    if not np.isfinite(source).all() or np.any(source < .95 * NOMINAL_EFFORT - 1e-5) or np.any(source > NOMINAL_EFFORT + 1e-5):
        raise ValueError("来源电机能力超出恢复与行走共同训练范围")
    np.testing.assert_allclose(actual, source, atol=1e-5, rtol=0)


def check_limits(names, limits):
    limits = np.asarray(limits, dtype=float)
    if len(names) != 26 or set(names) != set(ALL_JOINTS) or limits.shape[-2:] != (26, 2):
        raise ValueError("必须核验全部26个具名关节限位")
    for index, name in enumerate(names):
        bounds = limits[..., index, :]
        if name in KNEES:
            np.testing.assert_allclose(bounds, np.broadcast_to(KNEE_LIMITS[KNEES.index(name)], bounds.shape), atol=1e-6, rtol=0)
        else:
            infinity = np.isneginf(bounds[..., 0]) & np.isposinf(bounds[..., 1])
            maximum = np.finfo(np.float32).max
            encoded = (bounds[..., 0] == -maximum) & (bounds[..., 1] == maximum)
            if not np.all(infinity | encoded):
                raise ValueError(f"训练中无界的关节出现额外限位：{name}")


@dataclass
class PhysicalSnapshot:
    frame_id: int
    physics_step: int
    time_s: float
    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    root_link_pose_w: np.ndarray
    root_com_position_w: np.ndarray
    root_com_velocity_w: np.ndarray
    root_angular_velocity_w: np.ndarray
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    body_link_pose_w: np.ndarray
    body_com_velocity_w: np.ndarray
    contact_force_w: np.ndarray
    loop_error_m: np.ndarray
    minimum_collision_height_m: np.ndarray
    total_mass_kg: np.ndarray
    origin_w: np.ndarray
    previous_action: np.ndarray

    def __post_init__(self):
        count = len(self.root_link_pose_w)
        expected = {"root_link_pose_w": (count, 7), "root_com_position_w": (count, 3),
                    "root_com_velocity_w": (count, 3), "root_angular_velocity_w": (count, 3),
                    "joint_position": (count, 26), "joint_velocity": (count, 26),
                    "body_link_pose_w": (count, 27, 7), "body_com_velocity_w": (count, 27, 6),
                    "contact_force_w": (count, 27, 3), "minimum_collision_height_m": (count,),
                    "total_mass_kg": (count,), "origin_w": (count, 3), "previous_action": (count, 6)}
        for name, shape in expected.items():
            value = np.asarray(getattr(self, name))
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"真实物理字段无效：{name}，要求{shape}，实际{value.shape}")
            setattr(self, name, value.copy())
        if (len(self.joint_names) != 26 or len(set(self.joint_names)) != 26
                or len(self.body_names) != 27 or len(set(self.body_names)) != 27
                or set(self.joint_names) != set(ALL_JOINTS)):
            raise ValueError("真实关节或刚体名称不完整")
        if self.loop_error_m.shape[0] != count or not np.isfinite(self.loop_error_m).all():
            raise ValueError("闭链误差无效")
        np.testing.assert_allclose(np.linalg.norm(self.root_link_pose_w[:, 3:7], axis=-1), 1., atol=1e-5, rtol=0)

    def arrays(self):
        return {entry.name: getattr(self, entry.name) for entry in fields(self)
                if isinstance(getattr(self, entry.name), np.ndarray)}
