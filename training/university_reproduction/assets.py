from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "university_reproduction"
ROBOT = "/wheel_leg_urdf4"
SOURCE = ROOT / "dreamwaq_supermimic_official/assets/limited_mass_robot.usda"
BASELINE_HASHES = {
    "dreamwaq_supermimic_official/assets/limited_mass_robot.usda":
        "cc2530a0b336fc9a02d5a66936114aaf1b8bace736b9fc34dd7100e433bdf28f",
    "wheel_leg_urdf4_usd_joint_limits_20261119/wheel_leg_urdf4/wheel_leg_urdf4.usd":
        "fe9d5e141081044b39eaaf7c2cef4b412c003c40f7ca8ecb8bd55aadc43022ba",
    "wheel_leg_urdf4_usd_joint_limits_20261119/wheel_leg_urdf4/configuration/wheel_leg_urdf4_base.usd":
        "d980be2205d0078aa7845aee7c22b5c7f04fd5a05e79d327fc7e3ed28066c28e",
    "wheel_leg_urdf4_usd_joint_limits_20261119/wheel_leg_urdf4/configuration/wheel_leg_urdf4_physics.usd":
        "a8f67b6bdd1210d13ae4bd1254be8bb87662312bc713046e5cb9478a8c0a2ce5",
    "wheel_leg_urdf4_usd_joint_limits_20261119/wheel_leg_urdf4/configuration/wheel_leg_urdf4_robot.usd":
        "81415c4fb375daec1a8ddfd0fe5ceab6a1904fb77f29050149ded24c1f3436a1",
    "wheel_leg_urdf4_usd_joint_limits_20261119/wheel_leg_urdf4/configuration/wheel_leg_urdf4_sensor.usd":
        "d31e77e5c105470304de4f5d8caa9b3db2a4d70ecc245510ad96c53f185a8314",
}
MAIN_BODIES = tuple(f"{ROBOT}/{name}" for name in (
    "base_link", "jIO", "jOP", "jwheel_left", "jAG", "jGH", "jwheel_right",
))
MAIN_JOINTS = tuple(f"{ROBOT}/joints/{name}" for name in (
    "jIO", "jOP", "jwheel_left", "jAG", "jGH", "jwheel_right",
))
CLOSURES = frozenset((
    f"{ROBOT}/jIO/jIO_loop_closure", f"{ROBOT}/jKN/jKN_loop_closure",
    f"{ROBOT}/jEC/jAG_loop_closure", f"{ROBOT}/jCF/jCF_revolute_joint",
))
SPHERE_ATTRIBUTES = frozenset((
    "physics:lowerLimit", "physics:upperLimit",
    "physics:coneAngle0Limit", "physics:coneAngle1Limit",
))
MASS_ATTRIBUTES = ("physics:mass", "physics:centerOfMass",
                   "physics:diagonalInertia", "physics:principalAxes")
TOLERANCES = {"mass_absolute_kg": 2e-6, "com_absolute_m": 2e-6,
              "inertia_absolute_kg_m2": 2e-6, "inertia_relative": 2e-5}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Sdf.AssetPath):
        return {"asset": value.resolvedPath or value.path}
    if isinstance(value, (Gf.Quatf, Gf.Quatd, Gf.Quath)):
        return [float(value.GetReal()), *map(float, value.GetImaginary())]
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if hasattr(value, "__iter__"):
        return [plain(item) for item in value]
    return str(value)


def open_stage(path):
    stage = Usd.Stage.Open(str(path))
    if stage is None or stage.GetCompositionErrors():
        raise ValueError(f"USD组合错误：{path}")
    if str(stage.GetDefaultPrim().GetPath()) != ROBOT:
        raise ValueError(f"默认机器人prim错误：{path}")
    if (UsdGeom.GetStageMetersPerUnit(stage) != 1.
            or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z):
        raise ValueError("机器人必须使用米和Z轴向上")
    return stage


def source_layers(stage):
    rows = {}
    for layer in stage.GetUsedLayers():
        if layer.anonymous:
            continue
        path = Path(layer.realPath).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"USD来源层必须位于工作区：{path}")
        rows[path.relative_to(ROOT).as_posix()] = digest(path)
    if rows != BASELINE_HASHES:
        raise ValueError(f"六层USD来源身份与基线不一致：{rows}")
    return [{"path": str(ROOT / path), "sha256": value}
            for path, value in sorted(rows.items())]


def composed_snapshot(stage):
    result = {}
    for prim in stage.Traverse():
        result[str(prim.GetPath())] = {
            "type_name": prim.GetTypeName(), "active": prim.IsActive(),
            "api_schemas": list(prim.GetAppliedSchemas()),
            "attributes": {
                str(attr.GetName()): {
                    "type_name": str(attr.GetTypeName()), "value": plain(attr.Get()),
                    "connections": plain(attr.GetConnections()),
                    "samples": [(time, plain(attr.Get(time))) for time in attr.GetTimeSamples()],
                } for attr in prim.GetAttributes()
            },
            "relationships": {str(rel.GetName()): plain(rel.GetTargets())
                              for rel in prim.GetRelationships()},
        }
    return result


def layer_snapshot(layer):
    result = {}

    def visit(path):
        spec = layer.GetObjectAtPath(path)
        if spec is not None:
            result[str(path)] = {key: plain(spec.GetInfo(key))
                                 for key in sorted(spec.ListInfoKeys())}

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return result


def compare_layers(before, after, allowed):
    differences = []
    for path in sorted(set(before) | set(after)):
        left, right = before.get(path, {}), after.get(path, {})
        for field in sorted(set(left) | set(right)):
            if left.get(field) != right.get(field):
                if not allowed(path, field):
                    raise ValueError(f"副本出现未授权变化：{path}:{field}")
                differences.append({"path": path, "field": field,
                                    "before": left.get(field), "after": right.get(field)})
    return {"specs_compared": len(set(before) | set(after)),
            "allowed_differences": differences, "unexpected_difference_count": 0}


def rotation(matrix):
    result = np.asarray(matrix, dtype=np.float64)[:3, :3]
    if (not np.isfinite(result).all()
            or not np.allclose(result @ result.T, np.eye(3), rtol=0., atol=2e-6)
            or not np.isclose(np.linalg.det(result), 1., rtol=0., atol=2e-6)):
        raise ValueError("质量合并参考构型不支持缩放、反射或非刚体变换")
    return result


def check_inertia(tensor):
    if not np.isfinite(tensor).all() or not np.allclose(tensor, tensor.T, atol=1e-12):
        raise ValueError("惯量张量必须为有限对称矩阵")
    values = np.linalg.eigvalsh(tensor)
    if values[0] <= 0.:
        raise ValueError(f"惯量张量必须正定：{values}")
    tolerance = max(1e-12, float(values[-1]) * 2e-6)
    if values[-1] > values[0] + values[1] + tolerance:
        raise ValueError(f"惯量主值违反三角不等式：{values}")
    return values


def read_mass(prim):
    if not prim.HasAPI(UsdPhysics.MassAPI):
        raise ValueError(f"刚体缺少显式质量：{prim.GetPath()}")
    api = UsdPhysics.MassAPI(prim)
    mass = float(api.GetMassAttr().Get())
    com = np.asarray(api.GetCenterOfMassAttr().Get(), dtype=np.float64)
    diagonal = np.asarray(api.GetDiagonalInertiaAttr().Get(), dtype=np.float64)
    quaternion = api.GetPrincipalAxesAttr().Get()
    values = np.asarray(plain(quaternion), dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if (not math.isfinite(mass) or mass <= 0. or not np.isfinite(com).all()
            or not np.isfinite(diagonal).all() or np.any(diagonal <= 0.)
            or not math.isfinite(norm) or abs(norm - 1.) > 2e-5):
        raise ValueError(f"无效质量属性：{prim.GetPath()}")
    normalized = values / norm
    principal_to_body_row = np.asarray(Gf.Matrix3d(1.).SetRotate(
        Gf.Quatd(float(normalized[0]), Gf.Vec3d(*map(float, normalized[1:])))))
    tensor = principal_to_body_row.T @ np.diag(diagonal) @ principal_to_body_row
    eigenvalues = check_inertia(tensor)
    return {"mass": mass, "com": com, "tensor": tensor,
            "authored": {"mass_kg": mass, "center_of_mass_m": com.tolist(),
                         "diagonal_inertia_kg_m2": diagonal.tolist(),
                         "principal_axes_wxyz": values.tolist(),
                         "principal_axes_quaternion_norm": norm,
                         "inertia_body_kg_m2": tensor.tolist(),
                         "inertia_eigenvalues_kg_m2": eigenvalues.tolist()}}


def body_paths(stage):
    return sorted(str(prim.GetPath()) for prim in stage.Traverse()
                  if prim.HasAPI(UsdPhysics.RigidBodyAPI)
                  and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get())


def endpoints(joint):
    targets = [rel.GetTargets() for rel in (joint.GetBody0Rel(), joint.GetBody1Rel())]
    if any(len(items) != 1 for items in targets):
        raise ValueError(f"关节必须有两个确定刚体：{joint.GetPath()}")
    return tuple(str(items[0]) for items in targets)


def joint_graph(stage, bodies):
    parents = {}
    tree_paths = []
    closures = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        if not joint.GetJointEnabledAttr().Get():
            continue
        parent, child = endpoints(joint)
        if parent not in bodies or child not in bodies:
            raise ValueError(f"启用关节连接了停用或无效刚体：{joint.GetPath()}")
        if joint.GetExcludeFromArticulationAttr().Get():
            closures.append(str(prim.GetPath()))
            continue
        if not prim.IsA(UsdPhysics.RevoluteJoint) or child in parents:
            raise ValueError("树关节类型或单父节点条件错误")
        parents[child] = parent
        tree_paths.append(str(prim.GetPath()))
    roots = set(bodies) - set(parents)
    if roots != {f"{ROBOT}/base_link"} or len(tree_paths) != len(bodies) - 1:
        raise ValueError("关节图必须形成以base_link为根的完整树")
    for path in bodies:
        visited = set()
        current = path
        while current in parents:
            if current in visited:
                raise ValueError("关节树包含环路")
            visited.add(current)
            current = parents[current]
    return parents, sorted(tree_paths), sorted(closures)


def closure_records(stage, paths):
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    rows = {}
    for path in paths:
        joint = UsdPhysics.Joint(stage.GetPrimAtPath(path))
        sides = []
        anchors = []
        for index, body in enumerate(endpoints(joint)):
            position = (joint.GetLocalPos0Attr(), joint.GetLocalPos1Attr())[index].Get()
            quaternion = (joint.GetLocalRot0Attr(), joint.GetLocalRot1Attr())[index].Get()
            world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body))
            anchors.append(np.asarray(world.Transform(Gf.Vec3d(*position))))
            sides.append({"body": body, "local_position_m": plain(position),
                          "local_rotation_wxyz": plain(quaternion)})
        prim = joint.GetPrim()
        row = {"type": prim.GetTypeName(), "sides": sides,
               "axis": prim.GetAttribute("physics:axis").Get(),
               "joint_enabled": joint.GetJointEnabledAttr().Get(),
               "exclude_from_articulation": joint.GetExcludeFromArticulationAttr().Get(),
               "reference_anchor_distance_m": float(np.linalg.norm(anchors[0] - anchors[1]))}
        if prim.IsA(UsdPhysics.SphericalJoint):
            row["cone_limits_deg"] = [prim.GetAttribute(name).Get() for name in
                                      ("physics:coneAngle0Limit", "physics:coneAngle1Limit")]
        rows[path] = row
    return rows


def inventory(stage):
    bodies = body_paths(stage)
    _, tree, closures = joint_graph(stage, bodies)
    for path in bodies:
        read_mass(stage.GetPrimAtPath(path))
    collision_paths = sorted(str(prim.GetPath()) for prim in stage.Traverse()
                             if prim.HasAPI(UsdPhysics.CollisionAPI)
                             and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
    enabled = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Joint)
               and UsdPhysics.Joint(prim).GetJointEnabledAttr().Get()]
    limits = {}
    for name, expected in (("jOP", [-92.5, 3.]), ("jGH", [-3., 92.5])):
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{ROBOT}/joints/{name}"))
        limits[name] = [joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
        if limits[name] != expected:
            raise ValueError(f"膝关节限位发生变化：{name}")
    return {"enabled_rigid_body_count": len(bodies), "enabled_body_paths": bodies,
            "enabled_tree_dof_count": len(tree), "enabled_tree_joint_paths": tree,
            "enabled_joint_types": dict(Counter(prim.GetTypeName() for prim in enabled)),
            "enabled_closure_count": len(closures), "closures": closure_records(stage, closures),
            "enabled_collider_count": len(collision_paths), "enabled_collider_paths": collision_paths,
            "knee_limits_deg": limits, "composition_errors": []}


def parallel_axis(offset):
    return np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset)


def system_mass(stage):
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    parts = []
    for path in body_paths(stage):
        body = stage.GetPrimAtPath(path)
        record = read_mass(body)
        world = cache.GetLocalToWorldTransform(body)
        row_rotation = rotation(world)
        com = np.asarray(world.Transform(Gf.Vec3d(*map(float, record["com"]))))
        tensor = row_rotation.T @ record["tensor"] @ row_rotation
        parts.append((record["mass"], com, tensor))
    total = sum(mass for mass, _, _ in parts)
    com = sum(mass * position for mass, position, _ in parts) / total
    tensor = sum(inertia + mass * parallel_axis(position - com)
                 for mass, position, inertia in parts)
    check_inertia(tensor)
    return {"mass_kg": total, "center_of_mass_m": com.tolist(),
            "inertia_about_system_com_kg_m2": tensor.tolist(),
            "inertia_eigenvalues_kg_m2": np.linalg.eigvalsh(tensor).tolist(),
            "reference_frame": "USD world at Usd.TimeCode.Default()"}


def compare_system(before, after):
    mass_error = abs(before["mass_kg"] - after["mass_kg"])
    com_error = float(np.linalg.norm(np.subtract(before["center_of_mass_m"], after["center_of_mass_m"])))
    original = np.asarray(before["inertia_about_system_com_kg_m2"])
    replacement = np.asarray(after["inertia_about_system_com_kg_m2"])
    inertia_error = float(np.linalg.norm(original - replacement, ord="fro"))
    relative_error = inertia_error / float(np.linalg.norm(original, ord="fro"))
    if (mass_error > TOLERANCES["mass_absolute_kg"] or com_error > TOLERANCES["com_absolute_m"]
            or inertia_error > TOLERANCES["inertia_absolute_kg_m2"]
            or relative_error > TOLERANCES["inertia_relative"]):
        raise ValueError(f"参考构型质量属性未保持：{mass_error}, {com_error}, {inertia_error}")
    return {"mass_absolute_error_kg": mass_error, "com_distance_error_m": com_error,
            "inertia_frobenius_error_kg_m2": inertia_error,
            "inertia_relative_frobenius_error": relative_error,
            "tolerances": TOLERANCES, "passed": True}


def merge_groups(stage, bodies, parents):
    groups = defaultdict(list)
    for path in bodies:
        ancestor = path
        while ancestor not in MAIN_BODIES:
            ancestor = parents[ancestor]
        groups[ancestor].append(path)
    if set(groups) != set(MAIN_BODIES):
        raise ValueError("质量归属没有覆盖七个主刚体")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    result = {}
    for ancestor, members in sorted(groups.items()):
        ancestor_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ancestor))
        parts = []
        for path in members:
            prim = stage.GetPrimAtPath(path)
            mass = read_mass(prim)
            relative = cache.GetLocalToWorldTransform(prim) * ancestor_world.GetInverse()
            row_rotation = rotation(relative)
            com = np.asarray(relative.Transform(Gf.Vec3d(*map(float, mass["com"]))))
            tensor = row_rotation.T @ mass["tensor"] @ row_rotation
            parts.append((mass["mass"], com, tensor))
        total = sum(mass for mass, _, _ in parts)
        center = sum(mass * com for mass, com, _ in parts) / total
        tensor = sum(inertia + mass * parallel_axis(com - center) for mass, com, inertia in parts)
        values, vectors = np.linalg.eigh(tensor)
        check_inertia(tensor)
        if np.linalg.det(vectors) < 0.:
            vectors[:, -1] *= -1.
        quaternion = Gf.Matrix3d(*map(float, vectors.T.ravel())).ExtractRotation().GetQuat()
        if quaternion.GetReal() < 0.:
            quaternion = -quaternion
        result[ancestor] = {"members": sorted(members), "mass_kg": total,
                            "center_of_mass_m": center.tolist(), "inertia_body_kg_m2": tensor.tolist(),
                            "diagonal_inertia_kg_m2": values.tolist(),
                            "principal_axes_wxyz": plain(quaternion)}
    return result


def apply_serial(stage, bodies, tree, groups):
    disabled_bodies = sorted(set(bodies) - set(MAIN_BODIES))
    disabled_joints = sorted((set(tree) - set(MAIN_JOINTS)) | CLOSURES)
    for path in disabled_joints:
        UsdPhysics.Joint(stage.GetPrimAtPath(path)).CreateJointEnabledAttr(False)
    for path, group in groups.items():
        if len(group["members"]) == 1:
            continue
        api = UsdPhysics.MassAPI(stage.GetPrimAtPath(path))
        api.GetMassAttr().Set(group["mass_kg"])
        api.GetCenterOfMassAttr().Set(Gf.Vec3f(*group["center_of_mass_m"]))
        api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*group["diagonal_inertia_kg_m2"]))
        quaternion = group["principal_axes_wxyz"]
        api.GetPrincipalAxesAttr().Set(Gf.Quatf(quaternion[0], Gf.Vec3f(*quaternion[1:])))
    for path in disabled_bodies:
        stage.GetPrimAtPath(path).SetActive(False)

    def allowed(path, field):
        if path in disabled_bodies:
            return field == "active"
        if path in {f"{joint}.physics:jointEnabled" for joint in disabled_joints}:
            return field in ("default", "typeName", "custom", "variability")
        for body, group in groups.items():
            if len(group["members"]) > 1 and path in {f"{body}.{attr}" for attr in MASS_ATTRIBUTES}:
                return field == "default"
        return False

    return allowed, disabled_bodies, disabled_joints


def apply_spherical(stage):
    for path in sorted(CLOSURES):
        prim = stage.GetPrimAtPath(path)
        prim.SetTypeName("PhysicsSphericalJoint")
        for name in ("physics:lowerLimit", "physics:upperLimit"):
            prim.CreateAttribute(name, Sdf.ValueTypeNames.Float, custom=False).Block()
        joint = UsdPhysics.SphericalJoint(prim)
        joint.CreateConeAngle0LimitAttr(-1.)
        joint.CreateConeAngle1LimitAttr(-1.)

    def allowed(path, field):
        if path in CLOSURES:
            return field == "typeName"
        return any(path == f"{joint}.{attr}" for joint in CLOSURES for attr in SPHERE_ATTRIBUTES)

    return allowed


def assert_independent(stage):
    layer = stage.GetRootLayer()
    if layer.subLayerPaths:
        raise ValueError("副本不允许包含物理来源sublayer")
    for prim in stage.TraverseAll():
        if prim.HasAuthoredReferences() or prim.HasAuthoredPayloads():
            raise ValueError(f"Flatten副本仍包含外部引用：{prim.GetPath()}")
    files = [item for item in stage.GetUsedLayers() if not item.anonymous]
    if len(files) != 1 or files[0].identifier != layer.identifier:
        raise ValueError("Flatten副本必须只消费自身USD层")
    return {"physical_usd_layer_count": 1, "authored_reference_count": 0,
            "authored_payload_count": 0, "sublayer_count": 0}


def build_assets():
    source = open_stage(SOURCE)
    before_layers = source_layers(source)
    original_inventory = inventory(source)
    if (original_inventory["enabled_rigid_body_count"] != 27
            or original_inventory["enabled_tree_dof_count"] != 26
            or original_inventory["enabled_closure_count"] != 4
            or original_inventory["enabled_collider_count"] != 14
            or set(original_inventory["closures"]) != CLOSURES):
        raise ValueError("原资产机构或碰撞基线发生变化")
    if any(row["type"] != "PhysicsRevoluteJoint" for row in original_inventory["closures"].values()):
        raise ValueError("原资产四个闭合约束必须保持Revolute")
    bodies = body_paths(source)
    parents, tree, _ = joint_graph(source, bodies)
    original_mass = {path: read_mass(source.GetPrimAtPath(path))["authored"] for path in bodies}
    original_system = system_mass(source)
    flat_layer = source.Flatten()
    flat_stage = Usd.Stage.Open(flat_layer)
    pruned_inactive = sorted(str(prim.GetPath()) for prim in source.TraverseAll()
                             if not prim.IsActive() and not flat_stage.GetPrimAtPath(prim.GetPath()))
    if composed_snapshot(source) != composed_snapshot(flat_stage):
        raise ValueError("原生Flatten改变了组合后的prim、属性或关系")
    before_snapshot = layer_snapshot(flat_layer)
    groups = merge_groups(source, bodies, parents)
    variants = {}
    destinations = {
        "fudan_training_serial": OUTPUT / "fudan/assets/training_serial.usdc",
        "fudan_replay_closed_chain": OUTPUT / "fudan/assets/replay_closed_chain.usdc",
        "scut_training_closed_chain": OUTPUT / "scut/assets/training_closed_chain.usdc",
    }
    for name, path in destinations.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        expected_layer = Sdf.Layer.CreateAnonymous("university-variant.usda")
        expected_layer.TransferContent(flat_layer)
        expected_stage = Usd.Stage.Open(expected_layer)
        if name == "fudan_training_serial":
            allowed, disabled_bodies, disabled_joints = apply_serial(expected_stage, bodies, tree, groups)
        else:
            allowed = apply_spherical(expected_stage)
        expected_snapshot = layer_snapshot(expected_layer)
        if path.exists():
            stage = open_stage(path)
        else:
            if not expected_layer.Export(str(path)):
                raise RuntimeError(f"无法导出独立USD：{path}")
            stage = open_stage(path)
        # 保存后重新打开，所有验收使用实际文件中的float32质量属性。
        stage.Reload()
        independence = assert_independent(stage)
        actual_snapshot = layer_snapshot(stage.GetRootLayer())
        if actual_snapshot != expected_snapshot:
            raise ValueError(f"实际副本与确定性生成结果不同：{path}")
        comparison = compare_layers(before_snapshot, actual_snapshot, allowed)
        counts = inventory(stage)
        expected = (7, 6, 0, 7) if name == "fudan_training_serial" else (27, 26, 4, 14)
        actual = tuple(counts[key] for key in ("enabled_rigid_body_count", "enabled_tree_dof_count",
                                              "enabled_closure_count", "enabled_collider_count"))
        if actual != expected:
            raise ValueError(f"副本机构数量错误：{name}:{actual}")
        if name != "fudan_training_serial":
            if any(row["type"] != "PhysicsSphericalJoint" or row["cone_limits_deg"] != [-1., -1.]
                   for row in counts["closures"].values()):
                raise ValueError("完整副本必须采用四个无锥角限位球关节")
            for closure in CLOSURES:
                for attr in ("physics:lowerLimit", "physics:upperLimit"):
                    value = stage.GetPrimAtPath(closure).GetAttribute(attr)
                    if value.Get() is not None or not value.GetResolveInfo().ValueIsBlocked():
                        raise ValueError("球关节必须阻断原Revolute限位")
        current_system = system_mass(stage)
        result = {"asset_path": str(path), "sha256": digest(path), "byte_count": path.stat().st_size,
                  **counts, "independence": independence, "comparison": comparison,
                  "system_mass_properties": current_system,
                  "reference_mass_preservation": compare_system(original_system, current_system)}
        if name == "fudan_training_serial":
            result.update({"disabled_body_subtrees": disabled_bodies, "disabled_joint_paths": disabled_joints,
                           "mass_merge_groups": groups, "all_configuration_inertial_equivalence": False,
                           "approximation": "仅在USD参考构型保持总质量、系统COM和完整惯量；运动辅助连杆的构型相关惯量使用固定合并近似。"})
        variants[name] = result
    after_layers = source_layers(source)
    if before_layers != after_layers:
        raise ValueError("原始USD来源层在生成期间发生变化")
    manifest = {"schema": "university-reproduction-assets-v1", "source": str(SOURCE),
                "source_layers": before_layers, "source_inventory": original_inventory,
                "source_body_mass_properties": original_mass, "source_system_mass_properties": original_system,
                "flatten_active_composed_snapshot_preserved": True,
                "flatten_pruned_inactive_prim_paths": pruned_inactive, "variants": variants,
                "source_layers_unchanged": True, "static_verification_passed": True,
                "dynamic_verification_performed": False, "training_started": False,
                "generator": {"path": str(Path(__file__).resolve()), "sha256": digest(__file__),
                              "usd_version": list(Usd.GetVersion()), "numpy_version": np.__version__}}
    manifest_path = OUTPUT / "asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="生成并原生验证两所大学独立机器人USD副本")
    parser.parse_args()
    manifest = build_assets()
    print(json.dumps({"manifest": str(OUTPUT / "asset_manifest.json"),
                      "source_layers_unchanged": manifest["source_layers_unchanged"],
                      "variants": {name: {key: row[key] for key in
                                   ("asset_path", "sha256", "enabled_rigid_body_count",
                                    "enabled_tree_dof_count", "enabled_closure_count", "enabled_collider_count",
                                    "reference_mass_preservation")}
                                   for name, row in manifest["variants"].items()}}, indent=2))


if __name__ == "__main__":
    main()
