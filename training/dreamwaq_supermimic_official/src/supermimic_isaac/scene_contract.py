import re

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics


GROUND_PATH = "/World/ground/terrain/collision_mesh"
ROBOT_COLLIDER = re.compile(r"/World/envs/env_([0-9]+)/Robot/(.+)")


def _rigid_ancestors(prim):
    while prim and not prim.IsPseudoRoot():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            yield prim
        prim = prim.GetParent()


def apply_wheel_only_collision(stage: Usd.Stage) -> None:
    paths = [prim.GetPath() for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
             if prim.HasAPI(UsdPhysics.CollisionAPI) and ROBOT_COLLIDER.fullmatch(str(prim.GetPath()))]
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        ancestor = prim
        while ancestor and not ancestor.IsPseudoRoot():
            if ancestor.IsInstance():
                ancestor.SetInstanceable(False)
                prim = stage.GetPrimAtPath(path)
            ancestor = ancestor.GetParent()
        body = next(_rigid_ancestors(prim), None)
        if body is None:
            raise ValueError(f"碰撞体缺少刚体：{path}")
        enabled = body.GetName() in ("jwheel_left", "jwheel_right")
        UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(enabled)


def validate_scene_geometry(stage: Usd.Stage, num_envs: int, wheel_only: bool = False) -> dict:
    if type(num_envs) is not int or num_envs < 1:
        raise ValueError("环境数量必须为正整数")
    colliders = [set() for _ in range(num_envs)]
    ground_found = False
    transforms = UsdGeom.XformCache()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        path = str(prim.GetPath())
        if path == GROUND_PATH:
            if any(UsdPhysics.RigidBodyAPI(body).GetRigidBodyEnabledAttr().Get()
                   for body in _rigid_ancestors(prim)):
                raise ValueError("唯一静态地面不得属于动态或运动学刚体")
            if not prim.IsA(UsdGeom.Mesh):
                raise ValueError("唯一静态地面必须为网格")
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            faces = mesh.GetFaceVertexCountsAttr().Get()
            if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not faces:
                raise ValueError("零高度地面必须具有非空顶点和面")
            world = np.column_stack((points, np.ones(len(points)))) @ np.asarray(
                transforms.GetLocalToWorldTransform(prim))
            if not np.isfinite(world).all() or not np.allclose(world[:, 2], 0., atol=1e-6, rtol=0.):
                raise ValueError("静态地面必须位于世界零高度且坐标有限")
            ground_found = True
            continue
        match = ROBOT_COLLIDER.fullmatch(path)
        if match is None:
            raise ValueError(f"场景存在额外碰撞体：{path}")
        index, relative_path = int(match[1]), match[2]
        if index >= num_envs:
            raise ValueError(f"碰撞体环境编号超出范围：{path}")
        body = next(_rigid_ancestors(prim), None)
        robot_path = Sdf.Path(f"/World/envs/env_{index}/Robot")
        if body is None or not body.GetPath().HasPrefix(robot_path):
            raise ValueError(f"机器人包含静态或运动学支撑体：{path}")
        api = UsdPhysics.RigidBodyAPI(body)
        if not api.GetRigidBodyEnabledAttr().Get() or api.GetKinematicEnabledAttr().Get():
            raise ValueError(f"机器人包含静态或运动学支撑体：{path}")
        colliders[index].add(relative_path)
    if not ground_found:
        raise ValueError("场景缺少唯一零高度地面")
    if any(not paths for paths in colliders):
        raise ValueError("场景缺少环境或机器人碰撞体")
    if any(paths != colliders[0] for paths in colliders[1:]):
        raise ValueError("各环境机器人碰撞体集合不一致")
    if wheel_only:
        expected = {f"{name}/collisions/collision_0/child_0" for name in ("jwheel_left", "jwheel_right")}
        if colliders[0] != expected:
            raise ValueError("轮碰撞配置必须恰好保留左右轮碰撞体")
    result = {"version": "single_ground.v1", "ground_path": GROUND_PATH, "ground_height_m": 0.,
            "checked_environments": num_envs, "robot_collision_paths": sorted(colliders[0]),
            "robot_colliders_per_environment": len(colliders[0])}
    if wheel_only:
        result["collision_policy"] = "wheel_only_701.v1"
    return result
