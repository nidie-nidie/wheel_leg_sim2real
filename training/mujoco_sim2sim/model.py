from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from policy_switching.contracts import JOINTS, ROOT, digest, write_json
from policy_switching.models.usd_geometry import load_usd_libraries
from university_reproduction.paths import project_path


ACTUAL_AXES = ("jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right")
SOLVER = {"name": "Newton", "iterations": 100, "tolerance": 1e-10,
          "integrator": "implicitfast", "physics_dt_s": .001,
          "pace_dt_s": .005, "control_dt_s": .02}


def identity(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def numbers(value):
    return " ".join(format(float(x), ".17g") for x in np.asarray(value).reshape(-1))


def matrix(quaternion):
    q = np.asarray(quaternion, dtype=float)
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def quaternion(rotation):
    return Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]


def named(model, kind, name):
    result = mujoco.mj_name2id(model, kind, name)
    if result < 0:
        raise ValueError(f"MuJoCo模型缺少具名对象：{name}")
    return result


def verify_file(row):
    path = project_path(row["path"])
    if digest(path) != row["sha256"] or "bytes" in row and path.stat().st_size != row["bytes"]:
        raise ValueError(f"冻结来源文件改变：{path}")
    return path


def load_case(case):
    if case["arm"] not in ("fudan", "scut") or case.get("solver", SOLVER) != SOLVER:
        raise ValueError("MuJoCo机构或求解器合同不同")
    source = Path(case["source_case"])
    for row in case["source_records"]:
        verify_file(row)
    metadata = json.loads((source / "backend.json").read_text(encoding="utf-8"))["metadata"]
    readback = json.loads((source / "physics/physical_readback_00000000.json").read_text(encoding="utf-8"))
    parameters = readback["parameters"]
    if identity(parameters) != readback["parameters_sha256"]:
        raise ValueError("Isaac封存物理参数摘要不同")
    if metadata["arm"] != case["arm"] or parameters["arm"] != case["arm"]:
        raise ValueError("配对参数机构身份不同")
    verify_file(metadata["asset"])
    if parameters["geometry"] != metadata["geometry"]:
        raise ValueError("配对几何来源不一致")
    selection = np.asarray(case.get("env_indices", list(range(case["num_envs"]))), dtype=int)
    if (selection.shape != (case["num_envs"],) or len(set(selection.tolist())) != len(selection)
            or np.any(selection < 0) or np.any(selection >= 128)):
        raise ValueError("配对环境必须明确选择128来源中的独立试次")
    with np.load(source / "initial.npz", allow_pickle=False) as archive:
        initial = {key: archive[key].copy() for key in archive.files}
    initial_meta = json.loads((source / "initial.json").read_text(encoding="utf-8"))
    pose_ids = np.asarray(initial_meta["environment_pose_indices"], dtype=int)
    if pose_ids.shape != (128,) or not np.array_equal(pose_ids, np.arange(128) % 8):
        raise ValueError("配对初态必须包含八姿态各16套参数")
    joint_names, body_names = tuple(parameters["joint_names"]), tuple(parameters["body_names"])
    bank = metadata["standing_bank"]
    for row in bank["files"].values():
        verify_file(row)
    if case["task"] == "walking":
        values = bank["source_state"]
        order = [bank["joint_names"].index(name) for name in joint_names]
        body_order = [bank["body_names"].index(name) for name in body_names]
        q = np.asarray(values["joint_position"])[:, order]
        dq = np.asarray(values["joint_velocity"])[:, order]
        root = np.asarray(values["root_link_pose_w"]).copy()
        origins = np.asarray(values["origin_w"])
        root[:, :3] -= origins
        body = np.asarray(values["body_link_pose_w"])[:, body_order].copy()
        body[:, :, :3] -= origins[:, None]
    else:
        from policy_switching.training.sources import use_training_sources, WORKSPACE_PROFILE

        use_training_sources({"source_profile": WORKSPACE_PROFILE})
        from recovery.multi_pose_bank import load_multi_pose_bank

        poses, bank_identity = load_multi_pose_bank(metadata["pose_bank"]["path"])
        if bank_identity != {key: value for key, value in metadata["pose_bank"].items() if key != "path"}:
            raise ValueError("起身来源姿态库身份改变")
        q, dq, root, body = [], [], [], []
        for pose in poses:
            order = [pose["joint_names"].index(name) for name in joint_names]
            body_order = [pose["body_names"].index(name) for name in body_names]
            q.append(np.asarray(pose["joint_positions"])[order])
            dq.append(np.asarray(pose["joint_velocities"])[order])
            root.append(pose["root_state_wxyz"][:7])
            body.append(np.asarray(pose["body_poses_xyzw"])[body_order][:, [0, 1, 2, 6, 3, 4, 5]])
        q, dq, root, body = map(np.asarray, (q, dq, root, body))
    np.testing.assert_allclose(initial["joint_position"], q[pose_ids], atol=1e-6, rtol=0.)
    # Isaac网格间距为2m，居中后的原点可为奇数米；保留真实写入舍入。
    shifts = initial["root_link_state_w"][:, :3] - root[pose_ids, :3]
    grid = np.rint(shifts)
    np.testing.assert_allclose(shifts, grid, atol=3e-6, rtol=0.)
    if np.any(grid[:, 2] != 0.) or np.any(np.remainder(grid[:, :2] - grid[0, :2], 2.) != 0.):
        raise ValueError("来源环境原点不满足2m地面网格合同")
    initial["root_link_state_w"][:, :3] -= grid
    initial["joint_velocity"] = dq[pose_ids].copy()
    initial["source_body_pose"] = body[pose_ids].copy()
    initial["source_root_pose"] = root[pose_ids].copy()
    initial["isaac_origin_w"] = grid
    if any(not np.isfinite(value).all() for value in initial.values()):
        raise ValueError("配对初态包含非有限数据")
    return {"metadata": metadata, "parameters": parameters, "parameters_sha256": readback["parameters_sha256"],
            "initial": {key: value[selection].copy() for key, value in initial.items()},
            "indices": selection, "source_directory": str(source), "joint_names": joint_names, "body_names": body_names}


def read_usd(asset, body_names, joint_names):
    Usd, UsdGeom, UsdPhysics = load_usd_libraries()
    stage = Usd.Stage.Open(str(project_path(asset)))
    if stage is None or UsdGeom.GetStageMetersPerUnit(stage) != 1. or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("训练USD必须能独立打开并采用米制Z轴向上")
    cache = UsdGeom.XformCache()
    prims = tuple(Usd.PrimRange(stage.GetDefaultPrim()))
    bodies = {p.GetName(): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    if set(bodies) != set(body_names):
        raise ValueError("USD启用刚体集合与真实读回不同")
    transforms = {name: np.asarray(cache.GetLocalToWorldTransform(p)).T for name, p in bodies.items()}
    joints = {}
    for prim in prims:
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        if not joint.GetJointEnabledAttr().Get() or joint.GetExcludeFromArticulationAttr().Get():
            continue
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            raise ValueError("树关节必须为转动关节")
        joint = UsdPhysics.RevoluteJoint(prim)
        paths = [joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()]
        if any(len(x) != 1 or x[0].name not in bodies for x in paths):
            raise ValueError("USD树关节所属关系无效")
        rotation = joint.GetLocalRot1Attr().Get()
        q = [rotation.GetReal(), *rotation.GetImaginary()]
        axis = np.eye(3)[("X", "Y", "Z").index(str(joint.GetAxisAttr().Get()))]
        joints[prim.GetName()] = {"parent": paths[0][0].name, "child": paths[1][0].name,
            "position": list(joint.GetLocalPos1Attr().Get()), "axis": matrix(q) @ axis}
    if set(joints) != set(joint_names) or len({r["child"] for r in joints.values()}) != len(joints):
        raise ValueError("USD树关节集合或子体所属不同")
    visuals, empty_visuals = [], []
    for prim in prims:
        if not prim.IsA(UsdGeom.Mesh) or "/visuals/" not in str(prim.GetPath()):
            continue
        owner = prim
        while owner.IsValid() and owner.GetName() not in bodies:
            owner = owner.GetParent()
        if not owner.IsValid():
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        if points is None or len(points) == 0:
            if mesh.GetFaceVertexIndicesAttr().Get() is not None:
                raise ValueError("USD视觉网格包含面索引却缺少顶点")
            empty_visuals.append(str(prim.GetPath()))
            continue
        relative = np.asarray(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(owner).GetInverse())
        vertices = np.asarray(points) @ relative[:3, :3] + relative[3, :3]
        indices, counts = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()), np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        faces, start = [], 0
        for count in counts:
            polygon = indices[start:start + count]
            faces.extend((int(polygon[0]), int(polygon[i]), int(polygon[i + 1])) for i in range(1, int(count) - 1))
            start += int(count)
        if start != len(indices):
            raise ValueError("USD视觉网格面索引无效")
        visuals.append({"body": owner.GetName(), "vertices": vertices, "faces": np.asarray(faces)})
    return {"transforms": transforms, "joints": joints, "visuals": visuals, "empty_visual_mesh_prims": empty_visuals,
            "layers": [{"path": layer.realPath, "sha256": digest(layer.realPath)}
                       for layer in stage.GetUsedLayers() if layer.realPath]}


def load_geometry(case, expected):
    path, identity_path = Path(case["geometry_file"]), Path(case["geometry_identity"])
    complete = json.loads((path.parent / "completion.json").read_text(encoding="utf-8"))
    if complete["completed"] is not True or complete["arm"] != case["arm"]:
        raise ValueError("真实cooked几何导出尚未完成")
    verify_file(complete["geometry"])
    verify_file(complete["identity"])
    geometry = json.loads(identity_path.read_text(encoding="utf-8"))
    if identity({k: v for k, v in geometry.items() if k != "sha256"}) != geometry["sha256"]:
        raise ValueError("cooked几何身份摘要不同")
    if geometry["loops"] != expected["loops"] or geometry["body_names"] != expected["body_names"]:
        raise ValueError("cooked几何所属和闭合锚点不同")
    hulls = []
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {f"hull_{i}" for i in range(expected["collider_count"])}:
            raise ValueError("真实凸包数组数量不同")
        for i, (row, original) in enumerate(zip(geometry["colliders"], expected["colliders"], strict=True)):
            vertices = np.ascontiguousarray(archive[f"hull_{i}"], dtype="<f8")
            if (row["convex_count"] != 1 or vertices.shape != (row["vertex_count"], 3)
                    or hashlib.sha256(vertices.tobytes()).hexdigest() != row["vertices_link_sha256"]):
                raise ValueError("实际凸包顶点身份无效")
            for key in ("body_name", "body_index", "convex_count", "vertex_count"):
                if row[key] != original[key]:
                    raise ValueError("凸包与配对来源结构不同")
            for key, actual in (("minimum_link_m", vertices.min(0)), ("maximum_link_m", vertices.max(0))):
                np.testing.assert_allclose(actual, row[key], atol=1e-12, rtol=0.)
                np.testing.assert_allclose(actual, original[key], atol=1e-9, rtol=0.)
            hulls.append(vertices)
    return geometry, hulls


def _inertia(matrix_values, name):
    value = np.asarray(matrix_values).reshape(3, 3).T
    np.testing.assert_allclose(value, value.T, atol=1e-9, rtol=1e-5)
    value = (value + value.T) * .5
    eigenvalues, rotation = np.linalg.eigh(value)
    if eigenvalues.min() <= 0:
        raise ValueError(f"真实来源惯量非正定：{name}")
    correction = max(0., float(eigenvalues[2] - eigenvalues[0] - eigenvalues[1]))
    if correction:
        if correction > 1e-10 or correction / eigenvalues[2] > 1e-6:
            raise ValueError(f"真实来源惯量三角条件异常：{name}")
        eigenvalues[2] = (eigenvalues[0] + eigenvalues[1]) * (1. - 1e-12)
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1.
    return eigenvalues, quaternion(rotation), correction


def _friction(parameters, index):
    materials = np.asarray(parameters["materials"])[index]
    # PhysX每个碰撞形状使用同一随机摩擦值，静/动摩擦在此来源相等。
    if np.max(np.abs(materials[:, :2] - materials[0, 0])) > 1e-7:
        raise ValueError("配对来源包含未实现的分形状或静动摩擦差异")
    return float(materials[0, 0])


def build_models(case, source, output):
    output = Path(output)
    p, metadata = source["parameters"], source["metadata"]
    geometry, hulls = load_geometry(case, p["geometry"])
    usd = read_usd(metadata["asset"]["path"], source["body_names"], source["joint_names"])
    active = tuple(JOINTS) if case["arm"] == "fudan" else ACTUAL_AXES
    root = ET.Element("mujoco", model="paired_" + case["arm"])
    ET.SubElement(root, "compiler", angle="radian", autolimits="false", inertiafromgeom="false", balanceinertia="false")
    option = ET.SubElement(root, "option", timestep=".001", gravity="0 0 -9.81", solver="Newton",
        iterations="100", tolerance="1e-10", integrator="implicitfast", cone="elliptic")
    ET.SubElement(option, "flag", energy="enable", autoreset="disable")
    ET.SubElement(root, "size", nconmax="256", njmax="2000")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="checker", type="2d", builtin="checker", width="512", height="512",
        rgb1=".25 .27 .29", rgb2=".58 .60 .62")
    ET.SubElement(asset, "material", name="ground", texture="checker", texrepeat="5 5", reflectance="0")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 5", dir="0 0 -1", diffuse=".8 .8 .8")
    ET.SubElement(world, "geom", name="floor", type="plane", size="30 30 .1", material="ground", contype="0", conaffinity="0")
    by_child = {row["child"]: (name, row) for name, row in usd["joints"].items()}
    body_elements = {}
    first = int(source["indices"][0])

    def append_body(name):
        if name in body_elements:
            return body_elements[name]
        if name == "base_link":
            parent, transform = world, np.eye(4)
        else:
            _, joint = by_child[name]
            parent = append_body(joint["parent"])
            transform = np.linalg.inv(usd["transforms"][joint["parent"]]) @ usd["transforms"][name]
        body = ET.SubElement(parent, "body", name=name, pos=numbers(transform[:3, 3]), quat=numbers(quaternion(transform[:3, :3])))
        body_elements[name] = body
        i = source["body_names"].index(name)
        eigenvalues, rotation, _ = _inertia(p["inertias_kg_m2_column_major"][first][i], name)
        ET.SubElement(body, "inertial", pos=numbers(p["com_xyzw"][first][i][:3]),
            mass=numbers([p["masses_kg"][first][i]]), diaginertia=numbers(eigenvalues), quat=numbers(rotation))
        if name == "base_link":
            ET.SubElement(body, "freejoint", name="root_free")
        else:
            joint_name, joint = by_child[name]
            bounds = p["limits_rad"][first][source["joint_names"].index(joint_name)]
            attrs = {"name": joint_name, "type": "hinge", "pos": numbers(joint["position"]),
                     "axis": numbers(joint["axis"]), "limited": "false", "damping": "0", "frictionloss": "0"}
            if joint_name in ("jOP", "jGH"):
                attrs.update(limited="true", range=numbers(bounds))
            elif bounds != [None, None]:
                raise ValueError("实际来源包含额外关节限位")
            ET.SubElement(body, "joint", **attrs)
        return body

    for name in source["body_names"]:
        append_body(name)
    for i, row in enumerate(usd["visuals"]):
        ET.SubElement(asset, "mesh", name=f"visual_mesh_{i}", vertex=numbers(row["vertices"]),
            face=" ".join(map(str, row["faces"].reshape(-1))))
        ET.SubElement(body_elements[row["body"]], "geom", type="mesh", mesh=f"visual_mesh_{i}",
            name=f"visual_{i}", contype="0", conaffinity="0", group="1", rgba=".7 .73 .77 1")
    contact = ET.SubElement(root, "contact")
    friction = _friction(p, first)
    for i, (row, vertices) in enumerate(zip(geometry["colliders"], hulls, strict=True)):
        ET.SubElement(asset, "mesh", name=f"collision_mesh_{i}", vertex=numbers(vertices))
        ET.SubElement(body_elements[row["body_name"]], "geom", name=f"collider_{i}", type="mesh",
            mesh=f"collision_mesh_{i}", contype="0", conaffinity="0", group="3", rgba="1 .5 0 .2", margin="0")
        ET.SubElement(contact, "pair", name=f"floor_collider_{i}", geom1="floor", geom2=f"collider_{i}",
            condim="3", friction=numbers([friction, friction, 0., 0., 0.]),
            solref=".004 1", solimp=".95 .99 .001 .5 2", margin="0", gap="0")
    equality = ET.SubElement(root, "equality")
    for i, loop in enumerate(geometry["loops"]):
        for side_index, side in enumerate(loop["sides"]):
            ET.SubElement(body_elements[side["body_name"]], "site", name=f"closure_{i}_{side_index}",
                pos=numbers(side["local_position_m"]), size=".002", rgba="1 0 0 0", group="4")
        ET.SubElement(equality, "connect", name=f"closure_{i}", site1=f"closure_{i}_0", site2=f"closure_{i}_1",
            solref=".004 1", solimp=".95 .99 .001 .5 2")
    actuator = ET.SubElement(root, "actuator")
    for name in active:
        ET.SubElement(actuator, "motor", name="motor_" + name, joint=name, gear="1", ctrllimited="true",
            ctrlrange="-18 18", forcelimited="true", forcerange="-18 18")
    xml_path = output / "model_template.xml"
    ET.indent(root)
    ET.ElementTree(root).write(xml_path, encoding="utf-8", xml_declaration=True)
    template = mujoco.MjModel.from_xml_path(str(xml_path))
    if (template.nbody - 1, template.njnt - 1, template.neq, template.nu) != (len(source["body_names"]), len(source["joint_names"]), len(geometry["loops"]), 6):
        raise ValueError("真实MuJoCo编译后的机构数量不同")
    models, maps, corrections, collision_errors = [], [], [], []
    for original in source["indices"]:
        model = deepcopy(template)
        bodies = np.array([named(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in source["body_names"]])
        joints = np.array([named(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in source["joint_names"]])
        qadr, vadr = model.jnt_qposadr[joints].copy(), model.jnt_dofadr[joints].copy()
        active_columns = np.array([source["joint_names"].index(name) for name in active])
        correction = []
        for i, body in enumerate(bodies):
            diagonal, q, changed = _inertia(p["inertias_kg_m2_column_major"][original][i], source["body_names"][i])
            model.body_mass[body] = p["masses_kg"][original][i]
            model.body_ipos[body] = p["com_xyzw"][original][i][:3]
            model.body_iquat[body], model.body_inertia[body] = q, diagonal
            correction.append(changed)
        model.dof_armature[vadr] = p["armature_kg_m2"][original]
        model.dof_damping[:] = 0.
        model.dof_frictionloss[:] = 0.
        caps = np.asarray(p["effort_limits_nm"])[original, active_columns]
        if np.any(caps <= 0) or np.any(caps > np.array([18.] * 4 + [2.42] * 2) + 1e-6):
            raise ValueError("实际能力超出训练合同")
        model.actuator_ctrlrange[:] = np.c_[-caps, caps]
        model.actuator_forcerange[:] = np.c_[-caps, caps]
        friction = _friction(p, original)
        model.pair_friction[:] = [friction, friction, 0., 0., 0.]
        model.geom_friction[:] = [friction, 0., 0.]
        temporary = mujoco.MjData(model)
        mujoco.mj_setConst(model, temporary)
        mapping = {"bodies": bodies, "joints": joints, "qadr": qadr, "vadr": vadr,
            "active_columns": active_columns, "active_qadr": qadr[active_columns], "active_vadr": vadr[active_columns],
            "base": named(model, mujoco.mjtObj.mjOBJ_BODY, "base_link"),
            "free": named(model, mujoco.mjtObj.mjOBJ_JOINT, "root_free"),
            "floor": named(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
            "colliders": np.array([named(model, mujoco.mjtObj.mjOBJ_GEOM, f"collider_{i}") for i in range(len(hulls))]),
            "closure_sites": [(named(model, mujoco.mjtObj.mjOBJ_SITE, f"closure_{i}_0"),
                               named(model, mujoco.mjtObj.mjOBJ_SITE, f"closure_{i}_1")) for i in range(len(geometry["loops"]))]}
        maximum_collision_error = 0.
        for i, geom in enumerate(mapping["colliders"]):
            mesh = int(model.geom_dataid[geom])
            address, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            vertices = model.mesh_vert[address:address + count].astype(float)
            restored = vertices @ matrix(model.geom_quat[geom]).T + model.geom_pos[geom]
            error = max(float(cKDTree(restored).query(hulls[i])[0].max()),
                        float(cKDTree(hulls[i]).query(restored)[0].max()))
            maximum_collision_error = max(maximum_collision_error, error)
            if error > 1e-6 or int(model.geom_bodyid[geom]) != int(bodies[geometry["colliders"][i]["body_index"]]):
                raise ValueError("MuJoCo编译碰撞顶点或刚体所属与真实凸包不同")
        collision_errors.append(maximum_collision_error)
        models.append(model)
        maps.append(mapping)
        corrections.append(correction)
    manifest = {"schema": "PairedMuJoCoModelV1", "arm": case["arm"], "solver": SOLVER,
        "source_parameters_sha256": source["parameters_sha256"], "selected_environment_indices": source["indices"].tolist(),
        "asset": metadata["asset"], "usd_layers": usd["layers"], "empty_visual_mesh_prims": usd["empty_visual_mesh_prims"],
        "geometry_sha256": geometry["sha256"],
        "source_geometry_sha256": p["geometry"]["sha256"], "geometry_file_sha256": digest(case["geometry_file"]),
        "template": {"path": str(xml_path), "sha256": digest(xml_path)},
        "counts": {"bodies": template.nbody - 1, "hinges": template.njnt - 1, "colliders": len(hulls), "closures": template.neq},
        "active_axes": list(active), "inertia_triangle_corrections_kg_m2": corrections,
        "compiled_collision_vertex_max_error_m": collision_errors,
        "collision_and_constraint_solver_parameters": {"solref": [.004, 1.], "solimp": [.95, .99, .001, .5, 2.]}}
    write_json(output / "model_manifest.json", manifest)
    return models, maps, manifest, geometry
