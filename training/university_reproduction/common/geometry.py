from __future__ import annotations

import hashlib
import json

import numpy as np
import torch


class MechanismGeometry:
    def __init__(self, stage, root_path, body_names, device, *, collider_count, loop_count):
        import omni.physx
        from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
        from pxr import PhysicsSchemaTools, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

        self.device = torch.empty(0, device=device).device
        self.body_names = tuple(body_names)
        self.body_count = len(self.body_names)
        if (self.body_count, collider_count, loop_count) not in ((7, 7, 0), (27, 14, 4)):
            raise ValueError("机构几何必须明确使用七体串联或27体球闭链合同")
        if len(set(self.body_names)) != self.body_count:
            raise ValueError("真实刚体名称存在重复")
        root = Sdf.Path(root_path)
        prim = stage.GetPrimAtPath(root)
        if not root.IsAbsolutePath() or not prim.IsValid() or not prim.IsActive() or not prim.IsLoaded():
            raise ValueError("机器人根prim必须有效、启用并完成加载")
        if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z or UsdGeom.GetStageMetersPerUnit(stage) != 1.:
            raise ValueError("物理几何要求米和Z轴向上")
        prims = tuple(Usd.PrimRange(prim))
        bodies = tuple(p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI))
        if len(bodies) != self.body_count or {p.GetName() for p in bodies} != set(self.body_names):
            raise ValueError("USD与PhysX实际刚体集合不同")
        body_indices = {str(p.GetPath()): self.body_names.index(p.GetName()) for p in bodies}
        xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
        for body in bodies:
            linear = np.asarray(xforms.GetLocalToWorldTransform(body), dtype=np.float64)[:3, :3]
            if (not np.isfinite(linear).all() or not np.allclose(linear @ linear.T, np.eye(3), atol=1e-6, rtol=0.)
                    or not np.isclose(np.linalg.det(linear), 1., atol=1e-6, rtol=0.)):
                raise ValueError(f"刚体坐标必须是无缩放刚性变换：{body.GetPath()}")
        colliders = sorted((p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)
                            and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()),
                           key=lambda p: str(p.GetPath()))
        if len(colliders) != collider_count:
            raise ValueError("真实启用碰撞数量与机构合同不同")
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        if stage_id <= 0:
            raise ValueError("场景尚未注册到PhysX StageCache")
        cooking = omni.physx.get_physx_cooking_interface()
        self.hulls, collider_ids, collider_records = [], [], []
        for collider in colliders:
            if not collider.IsA(UsdGeom.Mesh):
                raise ValueError(f"碰撞类型必须为真实Mesh：{collider.GetPath()}")
            owner = collider
            while owner.IsValid() and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                owner = owner.GetParent()
            if not owner.IsValid() or str(owner.GetPath()) not in body_indices:
                raise ValueError("碰撞形状缺少已核验的刚体所属关系")
            responses = []

            def receive(result, convexes):
                hulls = []
                if result == PhysxCollisionRepresentationResult.RESULT_VALID:
                    hulls = [np.asarray([[v.x, v.y, v.z] for v in convex.vertices], dtype=np.float64)
                             for convex in convexes]
                responses.append((result, hulls))

            cooking.request_convex_collision_representation(stage_id=stage_id,
                collision_prim_id=PhysicsSchemaTools.sdfPathToInt(str(collider.GetPath())),
                run_asynchronously=False, on_result=receive)
            if (len(responses) != 1 or responses[0][0] != PhysxCollisionRepresentationResult.RESULT_VALID
                    or not responses[0][1]):
                raise RuntimeError(f"PhysX未提供有效同步凸包：{collider.GetPath()}")
            hulls = responses[0][1]
            if any(v.ndim != 2 or v.shape[1] != 3 or len(v) < 4 or not np.isfinite(v).all() for v in hulls):
                raise ValueError("PhysX返回的真实凸包顶点无效")
            relative = np.asarray(xforms.GetLocalToWorldTransform(collider)
                                  * xforms.GetLocalToWorldTransform(owner).GetInverse(), dtype=np.float64)
            vertices = np.ascontiguousarray(np.concatenate(hulls) @ relative[:3, :3] + relative[3, :3], dtype="<f8")
            body_index = body_indices[str(owner.GetPath())]
            self.hulls.append(torch.tensor(vertices, device=self.device, dtype=torch.float64))
            collider_ids.append(body_index)
            collider_records.append({"path": str(collider.GetPath()), "body_name": owner.GetName(),
                "body_index": body_index, "convex_count": len(hulls), "vertex_count": len(vertices),
                "vertices_link_sha256": hashlib.sha256(vertices.tobytes()).hexdigest(),
                "minimum_link_m": vertices.min(0).tolist(), "maximum_link_m": vertices.max(0).tolist()})
        self.collider_indices = torch.tensor(collider_ids, device=self.device, dtype=torch.long)
        closures = sorted((p for p in prims if p.IsA(UsdPhysics.Joint)
                           and UsdPhysics.Joint(p).GetJointEnabledAttr().Get()
                           and UsdPhysics.Joint(p).GetExcludeFromArticulationAttr().Get()),
                          key=lambda p: str(p.GetPath()))
        if len(closures) != loop_count or any(p.GetTypeName() != "PhysicsSphericalJoint" for p in closures):
            raise ValueError("真实闭合关节数量或球关节类型与机构合同不同")
        loop_ids, loop_local, loop_records = [], [], []
        for closure in closures:
            joint = UsdPhysics.Joint(closure)
            ids, positions, sides = [], [], []
            for relationship, attribute in ((joint.GetBody0Rel(), joint.GetLocalPos0Attr()),
                                             (joint.GetBody1Rel(), joint.GetLocalPos1Attr())):
                targets = relationship.GetTargets()
                if len(targets) != 1 or str(targets[0]) not in body_indices:
                    raise ValueError("闭合关节必须连接两个已核验的刚体")
                local = np.asarray(attribute.Get(), dtype=np.float64)
                if local.shape != (3,) or not np.isfinite(local).all():
                    raise ValueError("闭合锚点位置无效")
                index = body_indices[str(targets[0])]
                ids.append(index)
                positions.append(local)
                sides.append({"body_name": self.body_names[index], "local_position_m": local.tolist()})
            if ids[0] == ids[1]:
                raise ValueError("闭合关节的两个刚体必须不同")
            loop_ids.append(ids)
            loop_local.append(positions)
            loop_records.append({"path": str(closure.GetPath()), "sides": sides})
        self.loop_count = loop_count
        self.loop_indices = torch.tensor(loop_ids, device=self.device, dtype=torch.long).reshape(loop_count, 2)
        self.loop_local = torch.tensor(np.asarray(loop_local), device=self.device, dtype=torch.float64).reshape(loop_count, 2, 3)
        self.identity = {"schema": "CommonMechanismCookedGeometryV1", "body_names": self.body_names,
            "body_count": self.body_count, "collider_count": collider_count, "colliders": collider_records,
            "loop_count": loop_count, "loops": loop_records, "length_unit": "m", "quaternion_order": "wxyz",
            "collision_representation": "PhysX_cooked_convex_vertices_in_link_coordinates"}
        self.identity["sha256"] = hashlib.sha256(json.dumps(self.identity, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def _poses(self, positions, quaternions):
        if (positions.shape[1:] != (self.body_count, 3) or quaternions.shape != (*positions.shape[:2], 4)
                or positions.device != self.device or quaternions.device != self.device
                or not torch.isfinite(positions).all() or not torch.isfinite(quaternions).all()
                or (quaternions.square().sum(-1) - 1.).abs().amax() > 4e-5):
            raise ValueError("真实几何输入位姿的维度、数值或四元数无效")
        return positions.double(), quaternions.double()

    @torch.no_grad()
    def collider_minimum_heights(self, positions, quaternions, origins):
        p, q = self._poses(positions, quaternions)
        if origins.shape != (len(p), 3) or origins.device != self.device or not torch.isfinite(origins).all():
            raise ValueError("环境原点必须为同device的有限N×3数组")
        w, x, y, z = q[:, self.collider_indices].unbind(-1)
        directions = torch.stack((2 * (x*z-y*w), 2 * (y*z+x*w), 1-2 * (x*x+y*y)), -1)
        translations = p[:, self.collider_indices, 2] - origins.double()[:, 2:3]
        minimum = p.new_empty((len(p), len(self.hulls)))
        for index, hull in enumerate(self.hulls):
            minimum[:, index] = translations[:, index] + (directions[:, index] @ hull.T).amin(-1)
        if not torch.isfinite(minimum).all():
            raise FloatingPointError("真实碰撞最低点出现非有限值")
        return minimum

    @torch.no_grad()
    def minimum_height(self, positions, quaternions, origins):
        return self.collider_minimum_heights(positions, quaternions, origins).amin(-1)

    @torch.no_grad()
    def loop_errors(self, positions, quaternions):
        p, q = self._poses(positions, quaternions)
        if self.loop_count == 0:
            return p.new_empty((len(p), 0))
        selected = q[:, self.loop_indices]
        imaginary = selected[..., 1:]
        local = self.loop_local[None].expand(len(p), -1, -1, -1)
        doubled = 2 * torch.linalg.cross(imaginary, local, dim=-1)
        anchors = (p[:, self.loop_indices] + local + selected[..., :1] * doubled
                   + torch.linalg.cross(imaginary, doubled, dim=-1))
        errors = (anchors[:, :, 0] - anchors[:, :, 1]).norm(dim=-1)
        if not torch.isfinite(errors).all():
            raise FloatingPointError("真实闭链误差出现非有限值")
        return errors
