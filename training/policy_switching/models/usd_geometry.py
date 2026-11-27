from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import site
import sys

import numpy as np
from scipy.spatial import ConvexHull

from policy_switching.contracts import FROZEN, RECOVERY_RUN, ROOT, digest


USD_ENTRY = FROZEN / "dreamwaq_supermimic_official/assets/limited_mass_robot.usda"
COOKED_DIRECTORY = ROOT / "policy_switching/artifacts/source_geometry"
REFERENCE_PARAMETERS = RECOVERY_RUN / "video_1400_final/parameters.json"
_DLL_HANDLES = []


def load_usd_libraries():
    # 仅加载安装包中的USD库；不创建Kit、SimulationApp或物理进程。
    if "pxr.Usd" not in sys.modules:
        configured = os.environ.get("WHEELLEG_USD_LIBRARIES")
        libraries = None
        if configured:
            libraries = Path(configured).expanduser().resolve(strict=True)
            if not (libraries / "pxr/Usd/__init__.py").is_file():
                raise FileNotFoundError("WHEELLEG_USD_LIBRARIES必须指向包含pxr/Usd的官方USD库目录")
        elif importlib.util.find_spec("pxr") is None:
            packages = {Path(value).resolve() for value in (*sys.path, *site.getsitepackages()) if value}
            candidates = {path.parents[2] for package in packages
                          for path in (package / "isaacsim/extscache").glob("omni.usd.libs-*/pxr/Usd/__init__.py")}
            if len(candidates) != 1:
                raise FileNotFoundError("当前Python环境无法唯一确定官方USD库；请设置WHEELLEG_USD_LIBRARIES为包含pxr/Usd的目录")
            libraries = candidates.pop()
        if libraries is not None:
            sys.path.insert(0, str(libraries))
            if os.name == "nt":
                _DLL_HANDLES.append(os.add_dll_directory(str(libraries / "bin")))
    from pxr import Usd, UsdGeom, UsdPhysics
    return Usd, UsdGeom, UsdPhysics


def _vertex_sha(vertices):
    return hashlib.sha256(np.ascontiguousarray(vertices, dtype="<f8").tobytes()).hexdigest()


def _source_layers(stage):
    deployment = json.loads((RECOVERY_RUN / "deployment_manifest.json").read_text(encoding="utf-8"))
    records = {(RECOVERY_RUN / item["path"]).resolve(): item for item in deployment["files"]}
    layers = []
    for layer in stage.GetUsedLayers():
        if not layer.realPath:
            continue
        path = Path(layer.realPath).resolve()
        if path not in records:
            raise ValueError(f"USD依赖没有在恢复训练部署清单中冻结：{path}")
        record = records[path]
        actual = digest(path)
        if path.stat().st_size != record["bytes"] or actual != record["sha256"].lower():
            raise ValueError(f"USD依赖与冻结部署清单不符：{path}")
        layers.append({"path": str(path), "bytes": path.stat().st_size, "sha256": actual})
    return sorted(layers, key=lambda item: item["path"])


@lru_cache(maxsize=1)
def read_source_geometry():
    Usd, UsdGeom, UsdPhysics = load_usd_libraries()
    stage = Usd.Stage.Open(str(USD_ENTRY))
    if stage is None:
        raise ValueError("当前冻结训练USD无法打开")
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z or UsdGeom.GetStageMetersPerUnit(stage) != 1.:
        raise ValueError("当前USD必须为米制Z轴向上")
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    root_inverse = cache.GetLocalToWorldTransform(root).GetInverse()
    prims = tuple(Usd.PrimRange(root))
    bodies = {prim.GetName(): prim for prim in prims if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
    if len(bodies) != 27:
        raise ValueError("当前USD必须包含27个具名真实刚体")
    transforms = {name: np.asarray(cache.GetLocalToWorldTransform(prim) * root_inverse,
                                   dtype=np.float64) for name, prim in bodies.items()}
    colliders = []
    for prim in sorted(prims, key=lambda value: str(value.GetPath())):
        if not (prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
            continue
        if not prim.IsA(UsdGeom.Mesh) or UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "convexHull":
            raise ValueError(f"碰撞体必须为训练资产的单凸包Mesh：{prim.GetPath()}")
        owner = prim
        while owner.IsValid() and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        if not owner.IsValid() or owner.GetName() not in bodies:
            raise ValueError("碰撞体没有唯一真实刚体")
        relative = np.asarray(cache.GetLocalToWorldTransform(prim)
                              * cache.GetLocalToWorldTransform(owner).GetInverse(), dtype=np.float64)
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
        points = points @ relative[:3, :3] + relative[3, :3]
        # QHull用于CPU诊断；正式模型优先使用PhysX实际烹饪顶点。
        convex = ConvexHull(points)
        vertices = np.ascontiguousarray(points[convex.vertices], dtype=np.float64)
        colliders.append({"usd_path": str(prim.GetPath()), "body_name": owner.GetName(),
                          "raw_vertices": vertices})
    if len(colliders) != 14:
        raise ValueError("当前训练USD启用碰撞体必须为14个")
    joints, loops = {}, []
    for prim in prims:
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        if not joint.GetJointEnabledAttr().Get():
            continue
        sides = []
        for relation, position, rotation in ((joint.GetBody0Rel(), joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
                                             (joint.GetBody1Rel(), joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr())):
            paths = relation.GetTargets()
            if len(paths) != 1 or paths[0].name not in bodies:
                raise ValueError(f"关节所属刚体无效：{prim.GetPath()}")
            quaternion = rotation.Get()
            sides.append({"body_name": paths[0].name, "local_position_m": list(position.Get()),
                          "local_quaternion_wxyz": [quaternion.GetReal(), *quaternion.GetImaginary()]})
        record = {"name": prim.GetName(), "usd_path": str(prim.GetPath()), "sides": sides,
                  "axis": str(joint.GetAxisAttr().Get())}
        if joint.GetExcludeFromArticulationAttr().Get():
            loops.append(record)
        else:
            bounds = [float(joint.GetLowerLimitAttr().Get()), float(joint.GetUpperLimitAttr().Get())]
            record["limits_deg"] = [value if np.isfinite(value) else None for value in bounds]
            joints[prim.GetName()] = record
    if len(joints) != 26 or len(loops) != 4:
        raise ValueError("当前训练资产应有26树关节及4个闭链关节")
    reference = json.loads(REFERENCE_PARAMETERS.read_text(encoding="utf-8"))["geometry"]
    by_body = {item["body_name"]: item for item in reference["colliders"]}
    if set(by_body) != {item["body_name"] for item in colliders}:
        raise ValueError("当前USD碰撞所属关系与真实PhysX录制不符")
    return {"layers": _source_layers(stage), "body_transforms": transforms,
            "joints": joints, "loops": sorted(loops, key=lambda item: item["name"]),
            "colliders": colliders, "recorded_geometry": reference}


def collider_vertices(*, cooked_geometry=None, allow_raw_diagnostic=False):
    source = read_source_geometry()
    path = Path(cooked_geometry) if cooked_geometry else COOKED_DIRECTORY / "physx_cooked_geometry.npz"
    identity_path = path.with_name("geometry_identity.json")
    reference = {item["body_name"]: item for item in source["recorded_geometry"]["colliders"]}
    exact = path.is_file() and identity_path.is_file()
    if not exact and not allow_raw_diagnostic:
        raise FileNotFoundError(f"正式模型需要实际PhysX烹饪顶点及身份清单：{path}")
    values, provenance = [], {"exact_physx_vertices": exact}
    if exact:
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        if identity.get("collider_count") != 14 or len(identity["colliders"]) != 14:
            raise ValueError("实际PhysX几何清单不包含14个碰撞体")
        with np.load(path, allow_pickle=False) as arrays:
            cooked = {}
            for index, record in enumerate(identity["colliders"]):
                vertices = np.asarray(arrays[f"hull_{index}"], dtype=np.float64)
                if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                    raise ValueError("实际PhysX顶点数组无效")
                body = record["body_name"]
                if body in cooked or body not in reference:
                    raise ValueError("实际PhysX碰撞体所属关系不唯一或与训练不符")
                sha = _vertex_sha(vertices)
                if sha != record["vertices_link_sha256"] or sha != reference[body]["vertices_link_sha256"]:
                    raise ValueError(f"实际PhysX碰撞体顶点与1400录制不符：{body}")
                if record.get("convex_count") != 1:
                    raise ValueError("当前训练碰撞体应为单凸包")
                cooked[body] = vertices.copy()
        provenance.update({"npz_path": str(path.resolve()), "npz_sha256": digest(path),
                           "identity_path": str(identity_path.resolve()), "identity_sha256": digest(identity_path)})
    for collider in source["colliders"]:
        body = collider["body_name"]
        vertices = cooked[body] if exact else collider["raw_vertices"].copy()
        ref = reference[body]
        error = float(np.max(np.abs(np.r_[vertices.min(0), vertices.max(0)]
            - np.r_[ref["minimum_link_m"], ref["maximum_link_m"]])))
        if exact and error > 1e-12:
            raise ValueError("实际PhysX碰撞体边界与录制不符")
        values.append({"body_name": body, "usd_path": collider["usd_path"], "vertices": vertices,
                       "vertices_link_sha256": _vertex_sha(vertices), "physx_aabb_max_error_m": error,
                       "physx_recorded_vertex_count": ref["vertex_count"]})
    return values, provenance
