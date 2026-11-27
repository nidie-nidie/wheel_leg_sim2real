from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from .source_contract import ROOT, sha256, write_json


def physical_inventory(path):
    stage = Usd.Stage.Open(str(path))
    if stage is None or stage.GetCompositionErrors():
        raise ValueError(f"USD无法完整组合：{path}")
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("USD单位或向上轴错误")
    rigid, tree, closures, colliders = [], [], [], []
    cache = UsdGeom.XformCache()
    masses = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get():
            rigid.append(str(prim.GetPath()))
            mass_api = UsdPhysics.MassAPI(prim)
            mass = float(mass_api.GetMassAttr().Get())
            center = mass_api.GetCenterOfMassAttr().Get()
            diagonal = np.array(mass_api.GetDiagonalInertiaAttr().Get())
            principal = np.array(Gf.Matrix3d().SetRotate(mass_api.GetPrincipalAxesAttr().Get()))
            world = cache.GetLocalToWorldTransform(prim)
            rotation = np.array(world)[:3, :3]
            com = np.array(world.Transform(Gf.Vec3d(center)))
            tensor = rotation.T @ principal.T @ np.diag(diagonal) @ principal @ rotation
            if mass <= 0 or diagonal.min() <= 0 or not np.isfinite(tensor).all():
                raise ValueError(f"刚体质量惯量不合法：{prim.GetPath()}")
            masses.append((mass, com, tensor))
        if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            colliders.append(str(prim.GetPath()))
        if prim.IsA(UsdPhysics.Joint) and UsdPhysics.Joint(prim).GetJointEnabledAttr().Get():
            excluded = UsdPhysics.Joint(prim).GetExcludeFromArticulationAttr().Get()
            (closures if excluded else tree).append(str(prim.GetPath()))
    total = sum(mass for mass, _, _ in masses)
    com = sum(mass * center for mass, center, _ in masses) / total
    inertia = np.zeros((3, 3))
    for mass, center, tensor in masses:
        displacement = center - com
        inertia += tensor + mass * (displacement @ displacement * np.eye(3) - np.outer(displacement, displacement))
    limits = {}
    for name in ("jOP", "jGH"):
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"/wheel_leg_urdf4/joints/{name}"))
        limits[name] = [joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
    return stage, {"body_count": len(rigid), "tree_dof_count": len(tree),
        "closure_count": len(closures), "collider_count": len(colliders),
        "closure_types": {name: stage.GetPrimAtPath(name).GetTypeName() for name in closures},
        "limits_deg": limits, "mass_kg": total, "com_w_m": com.tolist(), "inertia_com_w_kg_m2": inertia.tolist()}


def audit():
    manifest = json.loads((ROOT / "university_reproduction/asset_manifest.json").read_text(encoding="utf-8"))
    for row in manifest["source_layers"]:
        if sha256(row["path"]) != row["sha256"]:
            raise ValueError(f"来源SHA改变：{row['path']}")
    source_stage, source = physical_inventory(manifest["source"])
    if tuple(source[key] for key in ("body_count", "tree_dof_count", "closure_count", "collider_count")) != (27, 26, 4, 14):
        raise ValueError("原USD数量偏离基线")
    if set(source["closure_types"].values()) != {"PhysicsRevoluteJoint"}:
        raise ValueError("原USD闭合类型被修改")
    variants = {}
    for name, row in manifest["variants"].items():
        if sha256(row["asset_path"]) != row["sha256"]:
            raise ValueError(f"副本SHA与manifest不一致：{name}")
        stage, inventory = physical_inventory(row["asset_path"])
        expected = (7, 6, 0, 7) if name == "fudan_training_serial" else (27, 26, 4, 14)
        if tuple(inventory[key] for key in ("body_count", "tree_dof_count", "closure_count", "collider_count")) != expected:
            raise ValueError(f"副本数量错误：{name}")
        if inventory["limits_deg"] != {"jOP": [-92.5, 3.0], "jGH": [-3.0, 92.5]}:
            raise ValueError(f"两膝限位错误：{name}")
        for key in ("mass_kg", "com_w_m", "inertia_com_w_kg_m2"):
            np.testing.assert_allclose(inventory[key], source[key], atol=2e-6, rtol=2e-5)
        if name != "fudan_training_serial":
            if set(inventory["closure_types"].values()) != {"PhysicsSphericalJoint"}:
                raise ValueError(f"球关节副本类型错误：{name}")
            for path in inventory["closure_types"]:
                original = UsdPhysics.Joint(source_stage.GetPrimAtPath(path))
                joint = UsdPhysics.SphericalJoint(stage.GetPrimAtPath(path))
                if joint.GetBody0Rel().GetTargets() != original.GetBody0Rel().GetTargets() or joint.GetBody1Rel().GetTargets() != original.GetBody1Rel().GetTargets():
                    raise ValueError(f"球关节连接刚体改变：{path}")
                for getter in ("GetLocalPos0Attr", "GetLocalPos1Attr", "GetLocalRot0Attr", "GetLocalRot1Attr"):
                    if getattr(joint, getter)().Get() != getattr(original, getter)().Get():
                        raise ValueError(f"球关节锚点改变：{path}")
                if joint.GetAxisAttr().Get() != "Y" or joint.GetConeAngle0LimitAttr().Get() != -1 or joint.GetConeAngle1LimitAttr().Get() != -1:
                    raise ValueError(f"球关节参考轴/锥限位错误：{path}")
        variants[name] = inventory
    return {"schema": "IndependentNativeUsdUniversityAuditV1", "source_sha_unchanged": True,
        "source": source, "variants": variants, "native_usd_version": list(Usd.GetVersion()),
        "static_only": True, "isaac_started": False, "training_started": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(result)
