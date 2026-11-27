from functools import lru_cache

import numpy as np

from .models.usd_geometry import USD_ENTRY, load_usd_libraries
from .observations import rotate_inverse


@lru_cache(maxsize=1)
def anchors():
    load_usd_libraries()
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(USD_ENTRY))
    if stage is None:
        raise ValueError("当前训练USD无法读取")
    result = []
    root = str(stage.GetDefaultPrim().GetPath())
    for joint_name, body_name in (("jIJ", "base_link"), ("jAB", "base_link"),
                                   ("jwheel_left", "jwheel_left"), ("jwheel_right", "jwheel_right")):
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(root + "/joints/" + joint_name))
        if not joint:
            raise ValueError(f"当前USD缺少虚拟腿几何关节：{joint_name}")
        candidates = []
        for relation, position in ((joint.GetBody0Rel(), joint.GetLocalPos0Attr()), (joint.GetBody1Rel(), joint.GetLocalPos1Attr())):
            targets = relation.GetTargets()
            if len(targets) == 1 and targets[0].name == body_name:
                candidates.append(np.asarray(position.Get(), dtype=float))
        if len(candidates) != 1:
            raise ValueError("当前USD虚拟腿锚点所属刚体不唯一")
        result.append((body_name, candidates[0]))
    return result


def virtual_leg_angle(arrays, body_names):
    world = []
    for body, local in anchors():
        pose = arrays["body_link_pose_w"][..., body_names.index(body), :]
        conjugate = pose[..., 3:7].copy()
        conjugate[..., 1:] *= -1
        world.append(pose[..., :3] + rotate_inverse(conjugate, np.broadcast_to(local, pose[..., :3].shape)))
    q = arrays["root_link_pose_w"][..., 3:7]
    angles = []
    for side in range(2):
        body_vector = rotate_inverse(q, world[side + 2] - world[side])
        angles.append(np.arctan2(-body_vector[..., 2], body_vector[..., 1]))
    return np.stack(angles, axis=-1)
