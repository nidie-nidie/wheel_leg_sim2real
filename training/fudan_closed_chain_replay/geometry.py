from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from policy_switching.models.usd_geometry import load_usd_libraries
from policy_switching.motor_transmission.geometry import MOTOR_JOINTS, VIRTUAL_JOINTS, MotorTransmission, _Leg
from university_reproduction.paths import project_path


VECTOR_TOLERANCE_M = 2e-6
FRAME_TOLERANCE = 2e-6
JACOBIAN_TOLERANCE = 1e-5
WORK_TOLERANCE = 1e-10
RUNTIME_COMPARISON_TOLERANCE = 1e-5
_VECTORS = ("IJ", "IL", "IP", "JM", "ML", "MK", "KN", "PN")
_LEGS = {
    "left": {"rear": "jIO", "front": "jIJ", "knee": "jOP", "jm": "jJM", "mk": "jMK", "kn": "jKN",
             "first": "jIO_loop_closure", "second": "jKN_loop_closure", "knee_sign": 1.},
    "right": {"rear": "jAG", "front": "jAB", "knee": "jGH", "jm": "jBE", "mk": "jEC", "kn": "jCF",
              "first": "jAG_loop_closure", "second": "jCF_revolute_joint", "knee_sign": -1.},
}


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _geometry_identity(geometry):
    source = copy.deepcopy(geometry.identity)
    if (source["schema_version"] != "MotorTransmissionGeometryV1"
            or source["motor_joint_names"] != list(MOTOR_JOINTS)
            or source["virtual_joint_names"] != list(VIRTUAL_JOINTS)
            or source["plane"] != "common_hip_local_X_Z"
            or source["branches"] != {"M": 1, "N": -1}
            or set(source["legs"]) != set(_LEGS)):
        raise ValueError("传动 identity 的坐标、轴顺序或装配支路无效")
    for side, expected in _LEGS.items():
        record = source["legs"][side]
        if record["knee_sign"] != expected["knee_sign"] or set(record["vectors_m"]) != set(_VECTORS):
            raise ValueError(f"{side} 传动 identity 的向量或膝轴方向无效")
        vectors = np.asarray([record["vectors_m"][name] for name in _VECTORS], dtype=np.float64)
        if vectors.shape != (8, 2) or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) <= 1e-10):
            raise ValueError(f"{side} 传动 identity 含无效连杆")
    return source


def _float64_geometry(identity):
    legs = [_Leg(side, {name: np.asarray(value, dtype=np.float64)
                       for name, value in identity["legs"][side]["vectors_m"].items()},
                 identity["legs"][side]["knee_sign"]) for side in _LEGS]
    return MotorTransmission(legs, copy.deepcopy(identity))


def _quaternion_matrix(value):
    q = np.asarray([value.GetReal(), *value.GetImaginary()], dtype=np.float64)
    if not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1.) > FRAME_TOLERANCE:
        raise ValueError("USD 关节局部四元数无效")
    w, x, y, z = q / np.linalg.norm(q)
    return q.tolist(), np.asarray([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])


def _write(output, report):
    if output is not None:
        destination = Path(output)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "geometry_binding.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def bind_geometry(asset_path, geometry, runtime_geometry_identity, output=None):
    source = _geometry_identity(geometry)
    asset = project_path(asset_path)
    runtime = copy.deepcopy(runtime_geometry_identity)
    report = {"schema": "FudanClosedChainGeometryBindingV1", "passed": False,
              "asset": {"path": str(asset), "bytes": asset.stat().st_size, "sha256": _digest(asset)},
              "analytic_geometry_identity": source, "analytic_geometry_identity_sha256": _identity(source),
              "runtime_geometry_identity": runtime, "checks": [], "legs": {},
              "tolerances": {"vectors_m": VECTOR_TOLERANCE_M, "frames": FRAME_TOLERANCE},
              "scope": "USD_reference_planar_geometry_and_current_runtime_four_spherical_anchors",
              "legacy_closure_topology_equivalent": False,
              "dynamic_closed_chain_equivalence_verified": False}

    def require(condition, label, actual=None, expected=None):
        report["checks"].append({"name": label, "passed": bool(condition), "actual": actual, "expected": expected})
        if not condition:
            report["failed_check"] = label
            _write(output, report)
            raise ValueError(f"当前 USD 传动几何绑定失败：{label}")

    def same(actual, expected, label, tolerance=VECTOR_TOLERANCE_M):
        left, right = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        require(left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all()
                and np.allclose(left, right, atol=tolerance, rtol=0.), label, left.tolist(), right.tolist())

    require(runtime["schema"] == "CommonMechanismCookedGeometryV1", "运行时几何 schema")
    require(runtime["sha256"] == _identity({k: v for k, v in runtime.items() if k != "sha256"}),
            "运行时几何 identity 摘要")
    require((runtime["body_count"], runtime["collider_count"], runtime["loop_count"]) == (27, 14, 4),
            "运行时完整闭链数量", [runtime["body_count"], runtime["collider_count"], runtime["loop_count"]], [27, 14, 4])
    require(runtime["length_unit"] == "m" and runtime["quaternion_order"] == "wxyz", "运行时几何单位")
    legacy = Path(source["model_path"])
    require(legacy.is_file() and _digest(legacy) == source["model_sha256"], "解析几何来源文件摘要")
    Usd, UsdGeom, UsdPhysics = load_usd_libraries()
    stage = Usd.Stage.Open(str(asset))
    require(stage is not None, "USD 能够独立打开")
    root = stage.GetDefaultPrim()
    require(root.IsValid() and root.IsLoaded() and root.IsActive(), "USD 默认根节点")
    require(UsdGeom.GetStageMetersPerUnit(stage) == 1. and UsdGeom.GetStageUpAxis(stage) == "Z", "USD 米制 Z 轴向上")
    layers = [Path(layer.realPath).resolve() for layer in stage.GetUsedLayers() if layer.realPath]
    report["layers"] = [{"path": str(path), "bytes": path.stat().st_size, "sha256": _digest(path)}
                        for path in sorted(layers)]
    prims = tuple(Usd.PrimRange(root))
    composition_errors = [str(error) for prim in prims for error in prim.GetPrimIndex().localErrors]
    require(not composition_errors, "USD 组合依赖完整", composition_errors, [])
    bodies = {prim.GetName(): prim for prim in prims if prim.HasAPI(UsdPhysics.RigidBodyAPI)
              and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()}
    require(len(bodies) == 27 and set(bodies) == set(runtime["body_names"]), "USD 与运行时刚体集合")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    transforms = {name: np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64).T
                  for name, prim in bodies.items()}
    for name, transform in transforms.items():
        same(transform[3], [0., 0., 0., 1.], name + " 刚性齐次变换", FRAME_TOLERANCE)
        same(transform[:3, :3].T @ transform[:3, :3], np.eye(3), name + " 无缩放旋转", FRAME_TOLERANCE)
        require(abs(np.linalg.det(transform[:3, :3]) - 1.) <= FRAME_TOLERANCE, name + " 正旋转")
    joints, loops = {}, {}
    for prim in prims:
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        if not joint.GetJointEnabledAttr().Get():
            continue
        sides = []
        for relation, position, rotation in ((joint.GetBody0Rel(), joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
                                             (joint.GetBody1Rel(), joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr())):
            targets = relation.GetTargets()
            require(len(targets) == 1 and targets[0].name in bodies, str(prim.GetPath()) + " 真实刚体所属")
            name = targets[0].name
            local = np.asarray(position.Get(), dtype=np.float64)
            require(local.shape == (3,) and np.isfinite(local).all(), str(prim.GetPath()) + " 有限锚点")
            quaternion, rotation_matrix = _quaternion_matrix(rotation.Get())
            sides.append({"body_name": name, "local_position_m": local.tolist(),
                          "local_rotation_wxyz": quaternion, "rotation_matrix": rotation_matrix.tolist(),
                          "reference_world_position_m": (transforms[name][:3, :3] @ local + transforms[name][:3, 3]).tolist()})
        record = {"path": str(prim.GetPath()), "type": prim.GetTypeName(), "sides": sides}
        collection = loops if joint.GetExcludeFromArticulationAttr().Get() else joints
        require(prim.GetName() not in collection, prim.GetName() + " 唯一关节名称")
        collection[prim.GetName()] = record
        if collection is loops:
            require(prim.IsA(UsdPhysics.SphericalJoint), prim.GetName() + " 当前真实球闭合关节")
        else:
            require(prim.IsA(UsdPhysics.RevoluteJoint), prim.GetName() + " 树转动关节")
            axis_token = str(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())
            require(axis_token in ("X", "Y", "Z"), prim.GetName() + " 有效转轴")
            axis = np.eye(3)[("X", "Y", "Z").index(axis_token)]
            for side in sides:
                side["axis_body"] = (np.asarray(side["rotation_matrix"]) @ axis).tolist()
            record["axis"] = axis_token
    require(len(joints) == 26 and len(loops) == 4, "USD 26 树关节及四球闭合数量")
    runtime_loops = {item["path"].split("/")[-1]: item for item in runtime["loops"]}
    require(set(runtime_loops) == set(loops), "当前四球名称与运行时一致")
    for name, record in loops.items():
        expected = runtime_loops[name]
        require([s["body_name"] for s in record["sides"]] == [s["body_name"] for s in expected["sides"]], name + " 运行时端点所属")
        require(record["path"].split("/", 2)[-1] == expected["path"].split("/Robot/", 1)[-1], name + " 运行时相对路径")
        for index in (0, 1):
            same(record["sides"][index]["local_position_m"], expected["sides"][index]["local_position_m"],
                 name + f" 运行时端点 {index}", 1e-12)
        anchors = np.asarray([s["reference_world_position_m"] for s in record["sides"]])
        record["reference_anchor_distance_m"] = float(np.linalg.norm(anchors[0] - anchors[1]))
    colliders = [prim for prim in prims if prim.HasAPI(UsdPhysics.CollisionAPI)
                 and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()]
    actual_colliders = []
    for prim in colliders:
        owner = prim
        while owner.IsValid() and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        require(owner.IsValid() and owner.GetName() in bodies, str(prim.GetPath()) + " 碰撞体所属")
        actual_colliders.append((str(prim.GetPath()).split("/", 2)[-1], owner.GetName()))
    expected_colliders = [(item["path"].split("/Robot/", 1)[-1], item["body_name"]) for item in runtime["colliders"]]
    require(len(colliders) == 14 and sorted(actual_colliders) == sorted(expected_colliders), "USD 与运行时碰撞体路径及所属")

    def endpoint(closure, body):
        matches = [s for s in loops[closure]["sides"] if s["body_name"] == body]
        require(len(matches) == 1, closure + "/" + body + " 唯一锚点")
        return np.asarray(matches[0]["local_position_m"])

    for side, names in _LEGS.items():
        rear, front, knee, jm, mk, kn = (names[key] for key in ("rear", "front", "knee", "jm", "mk", "kn"))
        parents = {rear: "base_link", front: "base_link", knee: rear, jm: front, mk: jm, kn: mk}
        leg_report = {"joints": {}, "vectors": {}, "branches": {}, "knee_sign": names["knee_sign"]}
        report["legs"][side] = leg_report
        for child, parent in parents.items():
            joint = joints[child]
            require([s["body_name"] for s in joint["sides"]] == [parent, child], child + " 真实关节父子关系")
            same(joint["sides"][1]["local_position_m"], np.zeros(3), child + " 子体原点位于关节轴")
            same(joint["sides"][0]["reference_world_position_m"], joint["sides"][1]["reference_world_position_m"], child + " 零构型关节锚点")
            axis0 = transforms[parent][:3, :3] @ joint["sides"][0]["axis_body"]
            axis1 = transforms[child][:3, :3] @ joint["sides"][1]["axis_body"]
            same(axis0, axis1, child + " 两侧轴方向一致", FRAME_TOLERANCE)
            axis_hip = transforms[rear][:3, :3].T @ axis1
            if child in (rear, front, knee):
                expected_axis = [0., -names["knee_sign"] if child == knee else -1., 0.]
                same(axis_hip, expected_axis, child + " 解析正方向", FRAME_TOLERANCE)
            else:
                require(abs(abs(axis_hip[1]) - 1.) <= FRAME_TOLERANCE
                        and np.max(np.abs(axis_hip[[0, 2]])) <= FRAME_TOLERANCE, child + " 平行被动转轴")
            leg_report["joints"][child] = {**joint, "axis_common_hip": axis_hip.tolist()}
        same(transforms[rear][:3, 3], transforms[front][:3, 3], side + " 前后电机同轴")
        base_to_hip = transforms["base_link"][:3, :3].T @ transforms[rear][:3, :3]
        same(base_to_hip, [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], side + " 底盘参考旋转", FRAME_TOLERANCE)
        for name in (front, knee, jm, mk, kn):
            same(transforms[rear][:3, :3].T @ transforms[name][:3, :3], np.eye(3), name + " 参考连杆坐标", FRAME_TOLERANCE)
        require({s["body_name"] for s in loops[names["first"]]["sides"]} == {rear, mk}, side + " 第一球闭合所属")
        require({s["body_name"] for s in loops[names["second"]]["sides"]} == {kn, knee}, side + " 第二球闭合所属")
        vectors = {"IJ": joints[jm]["sides"][0]["local_position_m"], "IL": endpoint(names["first"], rear),
                   "IP": joints[knee]["sides"][0]["local_position_m"], "JM": joints[mk]["sides"][0]["local_position_m"],
                   "ML": endpoint(names["first"], mk), "MK": joints[kn]["sides"][0]["local_position_m"],
                   "KN": endpoint(names["second"], kn), "PN": endpoint(names["second"], knee)}
        for name, full in vectors.items():
            full = np.asarray(full, dtype=np.float64)
            actual = full[[0, 2]]
            expected = np.asarray(source["legs"][side]["vectors_m"][name])
            leg_report["vectors"][name] = {"usd_local_xyz_m": full.tolist(), "usd_planar_xz_m": actual.tolist(),
                                            "analytic_xz_m": expected.tolist(), "max_abs_difference_m": float(np.abs(actual - expected).max())}
            same(actual, expected, side + "/" + name + " 向量")
        v = {key: np.asarray(value)[[0, 2]] for key, value in vectors.items()}
        # 支路由当前 USD 零构型位置决定；四球的三维约束单独保留原始端点。
        points = {"J": v["IJ"], "L": v["IL"], "P": v["IP"],
                  "M": v["IJ"] + v["JM"], "K": v["IJ"] + v["JM"] + v["MK"],
                  "N": v["IJ"] + v["JM"] + v["MK"] + v["KN"]}
        for label, a, b, point, expected in (("M", points["J"], points["L"], points["M"], 1),
                                            ("N", points["K"], points["P"], points["N"], -1)):
            delta, arm = b - a, point - a
            signed_area = float(delta[0]*arm[1] - delta[1]*arm[0])
            require(abs(signed_area) > source["area_epsilon_m2"] and np.sign(signed_area) == expected,
                    side + "/" + label + " 当前装配支路", signed_area, expected)
            leg_report["branches"][label] = {"signed_twice_area_m2": signed_area, "branch": expected}
    report["current_spherical_closures"] = list(loops.values())
    report["maximum_vector_difference_m"] = max(row["max_abs_difference_m"]
        for leg in report["legs"].values() for row in leg["vectors"].values())
    report["passed"] = True
    report["binding_sha256"] = _identity(report)
    _write(output, report)
    return report


def check_geometry(geometry, motor_q):
    identity = _geometry_identity(geometry)
    value = motor_q.detach().cpu().numpy() if isinstance(motor_q, torch.Tensor) else motor_q
    q = np.array(value, dtype=np.float64, copy=True)
    if q.ndim != 2 or q.shape[1] != 4 or len(q) == 0 or not np.isfinite(q).all():
        raise ValueError("数学核验需要真实初态的有限 N×4 实际轴角度")
    exact = _float64_geometry(identity)
    virtual, jacobian = exact.forward(q)
    step = 1e-6
    numerical = np.empty_like(jacobian)
    for axis in range(4):
        delta = np.zeros_like(q)
        delta[:, axis] = step
        positive = exact.forward(q + delta)[0]
        negative = exact.forward(q - delta)[0]
        difference = positive - negative
        numerical[:, :, axis] = np.arctan2(np.sin(difference), np.cos(difference)) / (2*step)
    difference = np.abs(jacobian - numerical)
    dq = np.broadcast_to([.37, -.29, .41, -.53], q.shape)
    torque = np.broadcast_to([.19, -.43, .31, .61], q.shape)
    virtual_dq = exact.velocity(q, dq)
    motor_torque = exact.map_torque(q, torque)
    virtual_power = np.einsum("ni,ni->n", torque, virtual_dq)
    motor_power = np.einsum("ni,ni->n", motor_torque, dq)
    work_error = np.abs(virtual_power - motor_power)
    diagnostics = exact.diagnostics(q)
    report = {"schema": "FudanClosedChainGeometryMathematicsV1", "passed": False,
              "sample_count": len(q), "motor_q_float64_sha256": hashlib.sha256(q.astype("<f8").tobytes()).hexdigest(),
              "analytic_geometry_identity_sha256": _identity(identity), "mathematics_dtype": "float64",
              "finite_difference_step_rad": step, "jacobian_tolerance": JACOBIAN_TOLERANCE,
              "maximum_jacobian_absolute_error": float(difference.max()),
              "per_axis_maximum_jacobian_error": difference.max(axis=(0, 1)).tolist(),
              "work_test": {"motor_velocity_direction_rad_s": dq[0].tolist(), "virtual_torque_direction_nm": torque[0].tolist(),
                            "directions_are_mathematical_test_inputs": True,
                            "maximum_power_residual_w": float(work_error.max()), "tolerance_w": WORK_TOLERANCE},
              "minimum_jacobian_singular_value": float(diagnostics["minimum_singular_value"].min()),
              "maximum_jacobian_condition_number": float(diagnostics["condition_number"].max()),
              "minimum_circle_intersection_height_m": float(diagnostics["intersection_height_m"].min()),
              "minimum_closure_absolute_determinant_m2": float(np.abs(diagnostics["closure_determinant_m2"]).min()),
              "dynamic_closed_chain_equivalence_verified": False}
    if hasattr(geometry, "device") and hasattr(geometry, "dtype"):
        tensor = torch.as_tensor(q, device=geometry.device, dtype=geometry.dtype)
        with torch.no_grad():
            rows = [geometry.forward(tensor[index:index + 1]) for index in range(len(tensor))]
            runtime_virtual = torch.cat([row[0] for row in rows]).cpu().double().numpy()
            runtime_jacobian = torch.cat([row[1] for row in rows]).cpu().double().numpy()
        if not np.isfinite(runtime_virtual).all() or not np.isfinite(runtime_jacobian).all():
            raise FloatingPointError("传入运行时传动实现产生非有限值")
        angle_error = np.arctan2(np.sin(runtime_virtual - virtual), np.cos(runtime_virtual - virtual))
        report["runtime_implementation_comparison"] = {
            "dtype": str(geometry.dtype), "device": str(geometry.device), "row_width": 1,
            "maximum_virtual_q_error_rad": float(np.abs(angle_error).max()),
            "maximum_jacobian_error": float(np.abs(runtime_jacobian - jacobian).max()),
            "absolute_tolerance": RUNTIME_COMPARISON_TOLERANCE,
            "comparison_is_float64_reference_not_float32_finite_difference": True}
        if (np.abs(angle_error).max() > RUNTIME_COMPARISON_TOLERANCE
                or np.abs(runtime_jacobian - jacobian).max() > RUNTIME_COMPARISON_TOLERANCE):
            raise ValueError("传入运行时 f/J 与冻结 identity 的双精度结果不符")
    if difference.max() > JACOBIAN_TOLERANCE or work_error.max() > WORK_TOLERANCE:
        raise ValueError(f"传动数学核验失败：Jacobian={difference.max()}，虚功={work_error.max()}")
    report["passed"] = True
    report["report_sha256"] = _identity(report)
    return report
