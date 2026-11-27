import numpy as np

from .contracts import JOINTS
from .controller import Controller
from .observations import rotate_inverse
from .sensor_estimation import ImuEncoderEstimator, SensorReadings


def simulated_readings(snapshot, encoder_transform=None):
    if encoder_transform is None:
        indices = [snapshot.joint_names.index(name) for name in JOINTS]
        positions = snapshot.joint_position[:, indices]
        velocities = snapshot.joint_velocity[:, indices]
    else:
        positions, velocities = encoder_transform(snapshot)
        positions = np.asarray(positions, dtype=float)
        velocities = np.asarray(velocities, dtype=float)
        expected = (len(snapshot.joint_position), len(JOINTS))
        if positions.shape != expected or velocities.shape != expected:
            raise ValueError(f"映射编码器必须还原为{expected}的虚拟六关节数组")
    quaternion = snapshot.root_link_pose_w[:, 3:7]
    down = np.broadcast_to([0., 0., -1.], (len(quaternion), 3))
    return SensorReadings(JOINTS, positions, velocities,
                          rotate_inverse(quaternion, down),
                          rotate_inverse(quaternion, snapshot.root_angular_velocity_w))


class SensorController(Controller):
    def __init__(self, policies, count, histories=None, encoder_transform=None):
        super().__init__(policies, count, histories=histories)
        self.estimator = ImuEncoderEstimator()
        self.encoder_transform = encoder_transform

    def control_measurements(self, snapshot):
        return self.estimator.estimate(simulated_readings(snapshot, self.encoder_transform))
