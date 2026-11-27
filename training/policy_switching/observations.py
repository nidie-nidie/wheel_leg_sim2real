from dataclasses import dataclass

import numpy as np
import torch

from .bootstrap import require_frozen, use_frozen_sources
from .contracts import JOINTS, REFERENCE, PhysicalSnapshot

use_frozen_sources()
import recovery.observations as recovery_observations
import wheelleg_dreamwaq.schemas.normalization as normalization_module
import wheelleg_dreamwaq.schemas.frames as frames_module
import wheelleg_dreamwaq.tasks.direct.wheelleg_flat.observations as walking_observations
from wheelleg_dreamwaq.schemas.normalization import RawActionNormalizationV1
from wheelleg_dreamwaq.schemas.frames import transform_usd_vector_to_control
from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.observations import PhysicalActorFieldsV1, normalize_actor_fields

require_frozen(recovery_observations)
require_frozen(normalization_module)
require_frozen(frames_module)
require_frozen(walking_observations)


def rotate_inverse(quaternion, vector):
    xyz = -quaternion[..., 1:]
    cross = 2. * np.cross(xyz, vector)
    return vector + quaternion[..., :1] * cross + np.cross(xyz, cross)


def physical_fields(snapshot):
    indices = [snapshot.joint_names.index(name) for name in JOINTS]
    quaternion = snapshot.root_link_pose_w[:, 3:7]
    down = np.broadcast_to([0., 0., -1.], (len(quaternion), 3))
    gyro = torch.as_tensor(rotate_inverse(quaternion, snapshot.root_angular_velocity_w), dtype=torch.float32)
    gravity = torch.as_tensor(rotate_inverse(quaternion, down), dtype=torch.float32)
    return (transform_usd_vector_to_control(gyro), transform_usd_vector_to_control(gravity),
            torch.as_tensor(snapshot.joint_position[:, indices], dtype=torch.float32),
            torch.as_tensor(snapshot.joint_velocity[:, indices] * [1, 1, 1, 1, 1, -1], dtype=torch.float32),
            torch.as_tensor(snapshot.previous_action, dtype=torch.float32))


def frames(snapshot, command):
    gyro, gravity, q, dq, previous = physical_fields(snapshot)
    reference = torch.as_tensor(REFERENCE, dtype=torch.float32)
    recovery = recovery_observations.build_actor_frame(gyro, gravity, q, dq, previous, reference)
    fields = PhysicalActorFieldsV1(gyro, gravity, torch.as_tensor(command, dtype=torch.float32), q[:, :4] - reference, dq, previous)
    walking = normalize_actor_fields(fields, RawActionNormalizationV1())
    return recovery.numpy(), walking.numpy()


@dataclass(frozen=True)
class PolicyInputs:
    frame_id: int
    recovery: np.ndarray
    walking: np.ndarray
    command: np.ndarray


class Histories:
    def __init__(self):
        self.last = None
        self.names = None

    def observe(self, snapshot: PhysicalSnapshot, command):
        command = np.asarray(command, dtype=np.float32)
        if command.shape != (len(snapshot.previous_action), 3) or not np.isfinite(command).all():
            raise ValueError("指令必须为每环境有限三维数组")
        if self.last is not None:
            if snapshot.frame_id == self.last.frame_id:
                if not np.array_equal(command, self.last.command):
                    raise ValueError("同一物理帧不能替换指令")
                return self.last
            if snapshot.frame_id != self.last.frame_id + 1 or self.names != snapshot.joint_names:
                raise ValueError("物理历史跳步或关节名称变化")
        r, w = frames(snapshot, command)
        if self.last is None:
            self.r = np.repeat(r[:, None], 5, axis=1)
            self.w = np.repeat(w[:, None], 5, axis=1)
            self.names = snapshot.joint_names
        else:
            self.r = np.concatenate((self.r[:, 1:], r[:, None]), axis=1)
            self.w = np.concatenate((self.w[:, 1:], w[:, None]), axis=1)
        self.last = PolicyInputs(snapshot.frame_id, self.r.reshape(len(r), 110).copy(), self.w.reshape(len(w), 125).copy(), command.copy())
        return self.last
