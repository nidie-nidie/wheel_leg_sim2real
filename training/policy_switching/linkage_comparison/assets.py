from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "dreamwaq_supermimic_official/assets/limited_mass_robot.usda"
SOURCE_SHA256 = "cc2530a0b336fc9a02d5a66936114aaf1b8bace736b9fc34dd7100e433bdf28f"
CLOSURES = frozenset((
    "/wheel_leg_urdf4/jIO/jIO_loop_closure",
    "/wheel_leg_urdf4/jKN/jKN_loop_closure",
    "/wheel_leg_urdf4/jEC/jAG_loop_closure",
    "/wheel_leg_urdf4/jCF/jCF_revolute_joint",
))
TYPE_ATTRIBUTES = frozenset((
    "physics:lowerLimit", "physics:upperLimit",
    "physics:coneAngle0Limit", "physics:coneAngle1Limit",
))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _open(path):
    stage = Usd.Stage.Open(str(path))
    if stage is None or stage.GetCompositionErrors():
        raise ValueError(f"USD 组合无效：{path}")
    if str(stage.GetDefaultPrim().GetPath()) != "/wheel_leg_urdf4":
        raise ValueError("诊断资产必须保留原机器人根 prim")
    if (UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z
            or UsdGeom.GetStageMetersPerUnit(stage) != 1.):
        raise ValueError("诊断资产必须采用米和 Z 轴向上")
    return stage


def _layers(stage):
    result = []
    for layer in stage.GetUsedLayers():
        if layer.anonymous:
            continue
        path = Path(layer.realPath).resolve()
        if not path.is_file() or not path.is_relative_to(ROOT):
            raise ValueError(f"来源 USD 层不在工作区：{path}")
        result.append({"path": str(path), "sha256": digest(path)})
    return sorted(result, key=lambda row: row["path"])


def _property(attribute):
    return {
        "type_name": str(attribute.GetTypeName()),
        "custom": attribute.IsCustom(),
        "variability": str(attribute.GetVariability()),
        "metadata": attribute.GetAllMetadata(),
        "value": attribute.Get(),
        "connections": attribute.GetConnections(),
        "samples": [(time, attribute.Get(time)) for time in attribute.GetTimeSamples()],
    }


def _prim(prim):
    # 引用层及 payload 是组合身份；其余 prim 元数据和全部物理属性逐项比较。
    metadata = prim.GetAllMetadata()
    for name in ("references", "payload", "specifier", "typeName"):
        metadata.pop(name, None)
    return {
        "type_name": str(prim.GetTypeName()),
        "active": prim.IsActive(),
        "loaded": prim.IsLoaded(),
        "instanceable": prim.IsInstanceable(),
        "metadata": metadata,
        "attributes": {str(attr.GetName()): _property(attr) for attr in prim.GetAttributes()},
        "relationships": {
            str(rel.GetName()): {"targets": rel.GetTargets(), "metadata": rel.GetAllMetadata()}
            for rel in prim.GetRelationships()
        },
    }


def _closures(stage):
    found = {}
    xforms = UsdGeom.XformCache()
    for prim in stage.TraverseAll():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        if not (joint.GetJointEnabledAttr().Get() and joint.GetExcludeFromArticulationAttr().Get()):
            continue
        path = str(prim.GetPath())
        anchors = []
        sides = []
        for side in (0, 1):
            relation = (joint.GetBody0Rel(), joint.GetBody1Rel())[side].GetTargets()
            if len(relation) != 1:
                raise ValueError(f"闭合约束必须连接两个确定的刚体：{path}")
            body = stage.GetPrimAtPath(relation[0])
            if not body.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(f"闭合约束所属刚体无效：{path}")
            position = (joint.GetLocalPos0Attr(), joint.GetLocalPos1Attr())[side].Get()
            rotation = (joint.GetLocalRot0Attr(), joint.GetLocalRot1Attr())[side].Get()
            anchors.append(xforms.GetLocalToWorldTransform(body).Transform(Gf.Vec3d(*position)))
            sides.append({"body_path": str(relation[0]), "local_position_m": list(position),
                          "local_rotation_wxyz": [rotation.GetReal(), *rotation.GetImaginary()]})
        found[path] = {"type": str(prim.GetTypeName()), "sides": sides,
                       "axis": str(prim.GetAttribute("physics:axis").Get()),
                       "authored_anchor_distance_m": (anchors[0] - anchors[1]).GetLength(),
                       "joint_enabled": True, "exclude_from_articulation": True}
    if set(found) != CLOSURES:
        raise ValueError(f"本轮必须保留指定的四个外部闭合点：{sorted(found)}")
    return found


def _counts(stage):
    body_count = 0
    tree_joint_count = 0
    joint_types = Counter()
    for prim in stage.TraverseAll():
        body_count += bool(prim.HasAPI(UsdPhysics.RigidBodyAPI))
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint_types[str(prim.GetTypeName())] += 1
        joint = UsdPhysics.Joint(prim)
        if joint.GetJointEnabledAttr().Get() and not joint.GetExcludeFromArticulationAttr().Get():
            if not prim.IsA(UsdPhysics.RevoluteJoint):
                raise ValueError("本轮 26 个树关节必须全部保留为 RevoluteJoint")
            tree_joint_count += 1
    if body_count != 27 or tree_joint_count != 26 or sum(joint_types.values()) != 30:
        raise ValueError("诊断副本的刚体或关节数量发生变化")
    return {"rigid_body_count": body_count, "tree_revolute_joint_count": tree_joint_count,
            "joint_types": dict(joint_types)}


def _compare(source, candidate, spherical):
    before = {str(prim.GetPath()): prim for prim in source.TraverseAll()}
    after = {str(prim.GetPath()): prim for prim in candidate.TraverseAll()}
    if set(before) != set(after):
        raise ValueError("诊断副本的完整 prim 集合发生变化")
    changes = []
    attribute_count = 0
    relation_count = 0
    for path in sorted(before):
        left, right = _prim(before[path]), _prim(after[path])
        allowed = spherical and path in CLOSURES
        expected_type = "PhysicsSphericalJoint" if allowed else left["type_name"]
        if right["type_name"] != expected_type:
            raise ValueError(f"诊断副本出现意外 prim 类型：{path}")
        if allowed:
            changes.append({"prim": path, "field": "type_name", "before": left["type_name"],
                            "after": right["type_name"]})
        left.pop("type_name")
        right.pop("type_name")
        attrs_left, attrs_right = left.pop("attributes"), right.pop("attributes")
        if left != right:
            raise ValueError(f"诊断副本的 prim 元数据或关系发生变化：{path}")
        relation_count += len(left["relationships"])
        if allowed:
            for name in sorted(TYPE_ATTRIBUTES):
                original = attrs_left.pop(name, None)
                replacement = attrs_right.pop(name, None)
                changes.append({"prim": path, "field": name,
                                "before": str(original), "after": str(replacement)})
            prim = after[path]
            for name in ("physics:lowerLimit", "physics:upperLimit"):
                attr = prim.GetAttribute(name)
                if attr.Get() is not None or not attr.GetResolveInfo().ValueIsBlocked():
                    raise ValueError(f"球副本必须在本地阻断旧转动关节限位：{path}:{name}")
            for name in ("physics:coneAngle0Limit", "physics:coneAngle1Limit"):
                if prim.GetAttribute(name).Get() != -1.:
                    raise ValueError(f"球副本必须关闭锥角限位：{path}:{name}")
        if attrs_left != attrs_right:
            different = sorted(name for name in set(attrs_left) | set(attrs_right)
                               if attrs_left.get(name) != attrs_right.get(name))
            raise ValueError(f"诊断副本出现意外属性变化：{path}:{different}")
        attribute_count += len(attrs_left)
    return {"all_prims_compared": len(before), "unchanged_attributes_compared": attribute_count,
            "unchanged_relationships_compared": relation_count, "allowed_differences": changes,
            "unexpected_difference_count": 0}


def _create(source, destination, spherical):
    if destination.exists():
        return
    stage = Usd.Stage.CreateNew(str(destination))
    source_root = source.GetDefaultPrim()
    root = stage.DefinePrim(str(source_root.GetPath()), str(source_root.GetTypeName()))
    root.GetReferences().AddReference(SOURCE.as_posix(), source_root.GetPath())
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    if spherical:
        for path in sorted(CLOSURES):
            prim = stage.OverridePrim(path)
            prim.SetTypeName("PhysicsSphericalJoint")
            prim.CreateAttribute("physics:lowerLimit", Sdf.ValueTypeNames.Float, custom=False).Block()
            prim.CreateAttribute("physics:upperLimit", Sdf.ValueTypeNames.Float, custom=False).Block()
            UsdPhysics.SphericalJoint(prim).CreateConeAngle0LimitAttr(-1.)
            UsdPhysics.SphericalJoint(prim).CreateConeAngle1LimitAttr(-1.)
    if not stage.GetRootLayer().Save():
        raise RuntimeError(f"无法保存诊断副本：{destination}")


def build_assets(output_dir):
    output = Path(output_dir).resolve()
    if not output.is_relative_to(ROOT) or output == SOURCE.parent:
        raise ValueError("诊断资产必须写入独立的工作区输出目录")
    output.mkdir(parents=True, exist_ok=True)
    if digest(SOURCE) != SOURCE_SHA256:
        raise ValueError("原机器人资产身份发生变化，必须重新审查实验设计")
    source = _open(SOURCE)
    layers_before = _layers(source)
    counts = _counts(source)
    closures = _closures(source)
    if any(row["type"] != "PhysicsRevoluteJoint" for row in closures.values()):
        raise ValueError("原始四处闭合点必须全部为 RevoluteJoint")
    variants = {}
    for name in ("revolute", "spherical"):
        destination = output / f"{name}.usda"
        _create(source, destination, name == "spherical")
        candidate = _open(destination)
        comparison = _compare(source, candidate, name == "spherical")
        variants[name] = {"asset_path": str(destination), "sha256": digest(destination),
                          **_counts(candidate), "closures": _closures(candidate),
                          "comparison": comparison, "composition_errors": []}
    if layers_before != _layers(source) or any(digest(row["path"]) != row["sha256"] for row in layers_before):
        raise ValueError("原始资产或其引用层在实验副本生成期间发生变化")
    manifest = {"schema_version": "LinkageClosureTrialAssetsV1", "source_asset": str(SOURCE),
                "source_asset_sha256": SOURCE_SHA256, "source_layers": layers_before,
                "source_counts": counts, "source_closures": closures, "variants": variants,
                "source_layers_unchanged": True, "static_verification_passed": True,
                "dynamic_verification_performed": False, "training_started": False}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
                                         encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="创建并严格核查四闭合点球关节实验副本")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/linkage_trials_20261124/assets")
    args = parser.parse_args()
    manifest = build_assets(args.output)
    print(json.dumps({"manifest": str(args.output.resolve() / "manifest.json"),
                      "static_verification_passed": manifest["static_verification_passed"],
                      "variants": {name: {key: row[key] for key in (
                          "asset_path", "sha256", "rigid_body_count", "tree_revolute_joint_count", "joint_types")}
                          for name, row in manifest["variants"].items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
