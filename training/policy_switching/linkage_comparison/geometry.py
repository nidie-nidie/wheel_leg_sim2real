from __future__ import annotations

import hashlib
import json

import numpy as np
import torch


IMPLEMENTATION = "SinglePosePhysxCookedGeometryV1"
BODY_COUNT = 27
COLLIDER_COUNT = 14
LOOP_COUNT = 4


class SinglePoseGeometry:
    def __init__(self, stage, root_path, body_names, device, *, loop_joint_type="PhysicsRevoluteJoint"):
        import omni.physx
        from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
        from pxr import PhysicsSchemaTools, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

        if loop_joint_type not in ("PhysicsRevoluteJoint", "PhysicsSphericalJoint"):
            raise ValueError("闭合关节类型必须显式选择Revolute或Spherical")
        self.device = torch.empty(0, device=device).device
        self.body_names = tuple(body_names)
        if (len(self.body_names) != BODY_COUNT or len(set(self.body_names)) != BODY_COUNT
                or any(not isinstance(name, str) or not name for name in self.body_names)):
            raise ValueError("几何模块需要27个唯一且非空的真实刚体名称")
        root = Sdf.Path(root_path)
        if not root.IsAbsolutePath() or not root.IsPrimPath():
            raise ValueError("机器人根路径必须是绝对prim路径")
        root_prim = stage.GetPrimAtPath(root)
        if not root_prim.IsValid() or not root_prim.IsActive() or not root_prim.IsLoaded():
            raise ValueError("机器人根prim必须有效、启用并完成加载")
        if (UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z
                or not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0, atol=1e-12, rtol=0.0)):
            raise ValueError("几何模块要求Z轴向上且USD长度单位为米")
        prims = tuple(Usd.PrimRange(root_prim))
        rigid_prims = tuple(prim for prim in prims if prim.HasAPI(UsdPhysics.RigidBodyAPI))
        names = [prim.GetName() for prim in rigid_prims]
        if (len(rigid_prims) != BODY_COUNT or len(set(names)) != BODY_COUNT
                or set(names) != set(self.body_names)):
            raise ValueError("USD真实刚体与PhysX刚体名称不一致")
        body_indices = {str(prim.GetPath()): self.body_names.index(prim.GetName()) for prim in rigid_prims}
        xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
        for prim in rigid_prims:
            linear = np.asarray(xforms.GetLocalToWorldTransform(prim), dtype=np.float64)[:3, :3]
            if (not np.isfinite(linear).all()
                    or not np.allclose(linear @ linear.T, np.eye(3), atol=1e-6, rtol=0.0)
                    or not np.isclose(np.linalg.det(linear), 1.0, atol=1e-6, rtol=0.0)):
                raise ValueError(f"刚体link坐标必须使用无缩放的刚性变换：{prim.GetPath()}")

        collision_prims = tuple(sorted((prim for prim in prims
            if prim.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()),
            key=lambda prim: str(prim.GetPath())))
        if len(collision_prims) != COLLIDER_COUNT:
            raise ValueError(f"机器人应有14个启用的碰撞形状，实际为{len(collision_prims)}")
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        if stage_id <= 0:
            raise ValueError("当前USD场景尚未注册到PhysX使用的StageCache")
        cooking = omni.physx.get_physx_cooking_interface()
        self.hulls = []
        collider_indices = []
        collider_identity = []
        for prim in collision_prims:
            path = str(prim.GetPath())
            if not prim.IsA(UsdGeom.Mesh):
                raise ValueError(f"碰撞形状必须是已验证的Mesh：{path}")
            owner = prim
            while owner.IsValid() and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                owner = owner.GetParent()
            if not owner.IsValid() or str(owner.GetPath()) not in body_indices:
                raise ValueError(f"碰撞形状缺少已验证的刚体所属关系：{path}")
            responses = []

            def on_representation(result, convexes):
                hulls = []
                if result == PhysxCollisionRepresentationResult.RESULT_VALID:
                    hulls = [np.asarray([[point.x, point.y, point.z] for point in convex.vertices],
                                        dtype=np.float64) for convex in convexes]
                responses.append((result, hulls))

            cooking.request_convex_collision_representation(
                stage_id=stage_id, collision_prim_id=PhysicsSchemaTools.sdfPathToInt(path),
                run_asynchronously=False, on_result=on_representation)
            if (len(responses) != 1 or responses[0][0] != PhysxCollisionRepresentationResult.RESULT_VALID
                    or not responses[0][1]):
                raise RuntimeError(f"PhysX没有返回有效的同步凸包碰撞表示：{path}")
            hulls = responses[0][1]
            if any(vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4
                   or not np.isfinite(vertices).all() for vertices in hulls):
                raise ValueError(f"PhysX碰撞凸包顶点无效：{path}")
            relative = np.asarray(xforms.GetLocalToWorldTransform(prim)
                                  * xforms.GetLocalToWorldTransform(owner).GetInverse(), dtype=np.float64)
            vertices = np.concatenate(hulls) @ relative[:3, :3] + relative[3, :3]
            if not np.isfinite(vertices).all():
                raise ValueError(f"碰撞凸包转换到刚体link坐标后包含无效数值：{path}")
            vertices = np.ascontiguousarray(vertices, dtype="<f8")
            body_index = body_indices[str(owner.GetPath())]
            collider_indices.append(body_index)
            self.hulls.append(torch.as_tensor(vertices, dtype=torch.float64, device=self.device))
            collider_identity.append({
                "path": path, "body_path": str(owner.GetPath()), "body_name": self.body_names[body_index],
                "body_index": body_index, "convex_count": len(hulls),
                "convex_vertex_counts": [len(hull) for hull in hulls], "vertex_count": len(vertices),
                "vertices_link_sha256": hashlib.sha256(vertices.tobytes()).hexdigest(),
                "minimum_link_m": vertices.min(axis=0).tolist(),
                "maximum_link_m": vertices.max(axis=0).tolist(),
            })
        self.collider_indices = torch.tensor(collider_indices, dtype=torch.long, device=self.device)

        loop_prims = []
        for prim in prims:
            if prim.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(prim)
                if joint.GetJointEnabledAttr().Get() and joint.GetExcludeFromArticulationAttr().Get():
                    if prim.GetTypeName() != loop_joint_type:
                        raise ValueError(f"闭链约束类型与显式合同{loop_joint_type}不同：{prim.GetPath()}")
                    loop_prims.append(prim)
        loop_prims.sort(key=lambda prim: str(prim.GetPath()))
        if len(loop_prims) != LOOP_COUNT:
            raise ValueError(f"机器人应有4个启用的闭链约束，实际为{len(loop_prims)}")
        loop_indices, loop_local, loop_identity = [], [], []
        for prim in loop_prims:
            joint = UsdPhysics.Joint(prim)
            indices, positions, sides = [], [], []
            for relation, attribute in ((joint.GetBody0Rel(), joint.GetLocalPos0Attr()),
                                        (joint.GetBody1Rel(), joint.GetLocalPos1Attr())):
                targets = relation.GetTargets()
                if len(targets) != 1 or str(targets[0]) not in body_indices:
                    raise ValueError(f"闭链锚点必须连接一个已验证刚体：{prim.GetPath()}")
                position = np.asarray(attribute.Get(), dtype=np.float64)
                if position.shape != (3,) or not np.isfinite(position).all():
                    raise ValueError(f"闭链锚点坐标无效：{prim.GetPath()}")
                index = body_indices[str(targets[0])]
                indices.append(index)
                positions.append(position)
                sides.append({"body_path": str(targets[0]), "body_name": self.body_names[index],
                              "body_index": index, "local_position_m": position.tolist()})
            if indices[0] == indices[1]:
                raise ValueError(f"闭链约束不能连接同一个刚体：{prim.GetPath()}")
            loop_indices.append(indices)
            loop_local.append(positions)
            loop_identity.append({"path": str(prim.GetPath()), "sides": sides})
        self.loop_indices = torch.tensor(loop_indices, dtype=torch.long, device=self.device)
        self.loop_local = torch.as_tensor(np.asarray(loop_local), dtype=torch.float64, device=self.device)
        self.identity = {
            "implementation": IMPLEMENTATION, "root_path": str(root), "body_names": list(self.body_names),
            "collision_representation": "PhysX_cooked_convex_vertices_in_body_link_coordinates",
            "collider_count": len(collider_identity), "colliders": collider_identity,
            "loop_count": len(loop_identity), "loops": loop_identity,
            "quaternion_order": "wxyz", "length_unit": "m", "arithmetic": "float64",
            "minimum_height_reference": "world_z_minus_environment_origin_z",
        }
        if loop_joint_type != "PhysicsRevoluteJoint":
            self.identity["experimental_loop_joint_type"] = loop_joint_type
        self.identity["sha256"] = hashlib.sha256(json.dumps(self.identity, sort_keys=True,
            ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()

    def _validate_poses(self, positions, quaternions_wxyz):
        if (not isinstance(positions, torch.Tensor) or not isinstance(quaternions_wxyz, torch.Tensor)
                or positions.device != self.device or quaternions_wxyz.device != self.device
                or positions.dtype not in (torch.float32, torch.float64)
                or quaternions_wxyz.dtype != positions.dtype
                or positions.ndim != 3 or positions.shape[1:] != (BODY_COUNT, 3)
                or quaternions_wxyz.shape != (*positions.shape[:2], 4) or len(positions) == 0):
            raise ValueError("几何输入必须为同一device的[N,27,3]位置和[N,27,4]WXYZ四元数")
        p, q = positions.double(), quaternions_wxyz.double()
        finite = torch.isfinite(p).all() & torch.isfinite(q).all()
        unit = ((q.square().sum(dim=-1) - 1.0).abs() <= 4e-5).all()
        if not bool(finite & unit):
            raise ValueError("全部真实刚体位姿必须有限且四元数近似单位")
        return p, q

    @torch.no_grad()
    def minimum_height(self, positions, quaternions_wxyz, origins):
        p, q = self._validate_poses(positions, quaternions_wxyz)
        if (not isinstance(origins, torch.Tensor) or origins.device != self.device
                or origins.dtype != positions.dtype or origins.shape != (len(positions), 3)
                or not bool(torch.isfinite(origins).all())):
            raise ValueError("环境origin必须是同一device和dtype的有限[N,3]世界坐标")
        selected_q = q[:, self.collider_indices]
        w, x, y, z = selected_q.unbind(dim=-1)
        # 世界Z轴在link坐标中的方向；每个凸包只分配[N,顶点数]投影。
        directions = torch.stack((2 * (x*z - y*w), 2 * (y*z + x*w),
                                  1 - 2 * (x*x + y*y)), dim=-1)
        translations = p[:, self.collider_indices, 2] - origins.double()[:, 2:3]
        minimum = torch.full((len(positions),), torch.inf, dtype=torch.float64, device=self.device)
        for index, hull in enumerate(self.hulls):
            projection = directions[:, index] @ hull.T
            minimum = torch.minimum(minimum, translations[:, index] + projection.amin(dim=1))
        if not bool(torch.isfinite(minimum).all()):
            raise ValueError("真实碰撞最低点计算产生非有限数值")
        return minimum

    @torch.no_grad()
    def loop_errors(self, positions, quaternions_wxyz):
        p, q = self._validate_poses(positions, quaternions_wxyz)
        selected_q = q[:, self.loop_indices]
        imaginary = selected_q[..., 1:]
        local = self.loop_local[None].expand(len(positions), -1, -1, -1)
        doubled = 2 * torch.linalg.cross(imaginary, local, dim=-1)
        anchors = (p[:, self.loop_indices] + local + selected_q[..., :1] * doubled
                   + torch.linalg.cross(imaginary, doubled, dim=-1))
        errors = torch.linalg.vector_norm(anchors[:, :, 0] - anchors[:, :, 1], dim=-1)
        if not bool(torch.isfinite(errors).all()):
            raise ValueError("真实闭链锚点计算产生非有限数值")
        return errors
