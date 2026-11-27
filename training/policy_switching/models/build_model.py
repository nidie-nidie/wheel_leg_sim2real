from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import argparse
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
import torch

from policy_switching.contracts import (JOINTS, KNEES, KNEE_LIMITS, RECOVERY_RUN,
                                        ROOT, check_effort, check_limits, digest, write_json)
from .usd_geometry import collider_vertices, read_source_geometry


CHECKPOINT = RECOVERY_RUN / "training/model_1400.pt"
CHECKPOINT_SHA256 = "d17e5f55c4a4658acde1fd348d0d6c60b7ebb7683ab2b07bb512244f4dbb6e9d"
TEMPLATE = ROOT / "wheelleg_dreamwaq/sim2sim/mujoco/models/wheel_leg_urdf4_v1.xml"
TEMPLATE_SHA256 = "691c607271ed85effa388237e00a7b8f8f41cb66f6ba9c49ea64abd186d803d1"


def _numbers(values):
    return " ".join(format(float(value), ".17g") for value in np.asarray(values).reshape(-1))


def _array(value):
    return value.detach().cpu().numpy().astype(np.float64, copy=True)


@lru_cache(maxsize=1)
def _checkpoint():
    if digest(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("恢复1400检查点SHA256不符")
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if payload["completed_updates"] != 1400 or payload["environment_state"]["version"] != "multi_pose.v2":
        raise ValueError("恢复检查点版本或训练次数不符")
    return payload


def _parameters(source_env_id):
    state = _checkpoint()["environment_state"]
    if type(source_env_id) is not int or not 0 <= source_env_id < state["num_envs"]:
        raise ValueError("来源环境编号必须为恢复1400保存范围内的整数")
    inertial = state["inertial_parameters"]
    bodies = tuple(state["physical_state"]["body_names"])
    order = [inertial["body_names"].index(name) for name in bodies]
    result = {name: _array(state[name][source_env_id]) for name in ("stiffness", "damping", "effort_limits", "friction")}
    result.update({name: _array(inertial[name][source_env_id])[order] for name in ("masses", "inertias", "coms")})
    check_effort(result["effort_limits"], result["effort_limits"])
    if (not all(np.isfinite(value).all() for value in result.values())
            or np.any(result["masses"] <= 0) or result["friction"] <= 0):
        raise ValueError("检查点实际物理参数必须有限且质量和摩擦为正")
    result.update({"body_names": bodies, "joint_names": tuple(state["physical_state"]["joint_names"]),
                   "source_env_id": source_env_id, "parameter_plan_sha256": inertial["parameter_plan_sha256"]})
    return result


def _configure_tree(root, parameters, source):
    compiler = root.find("compiler")
    compiler.attrib.update({"angle": "radian", "autolimits": "false", "inertiafromgeom": "false"})
    compiler.attrib.pop("meshdir", None)
    option = root.find("option")
    option.attrib.update({"timestep": ".001", "gravity": "0 0 -9.81", "solver": "Newton",
                          "iterations": "100", "tolerance": "1e-10", "integrator": "implicitfast"})
    # 旧XML只提供经过核验的树和轴；禁止继承旧驱动、质量、被动阻尼和接触。
    default = root.find("default")
    default.clear()
    ET.SubElement(default, "joint", damping="0", frictionloss="0", armature=".005", limited="false")
    ET.SubElement(default, "geom", contype="0", conaffinity="0", group="1", density="0",
                  friction="1 0 0", solref="0.004 1", solimp="0.95 0.99 0.001 0.5 2")
    for tag in ("contact", "actuator", "keyframe"):
        for node in root.findall(tag):
            root.remove(node)
    base = root.find("worldbody/body")
    base.set("name", "base_link")
    base.set("pos", "0 0 0")
    base.find("freejoint").set("name", "root_free")
    bodies = {body.get("name"): body for body in root.findall(".//body")}
    if set(bodies) != set(parameters["body_names"]) or set(source["joints"]) != set(parameters["joint_names"]):
        raise ValueError("旧树、当前USD和恢复1400真实具名刚体/关节不一致")
    for index, name in enumerate(parameters["body_names"]):
        body = bodies[name]
        old = body.find("inertial")
        if old is not None:
            body.remove(old)
        matrix = parameters["inertias"][index].reshape(3, 3).T
        if not np.allclose(matrix, matrix.T, atol=1e-9, rtol=1e-5) or np.linalg.eigvalsh(matrix).min() <= 0:
            raise ValueError(f"检查点惯量不满足对称正定条件：{name}")
        matrix = (matrix + matrix.T) * .5
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        deficit = float(eigenvalues[2] - eigenvalues[0] - eigenvalues[1])
        if deficit > 0:
            # 保存的float32在薄杆惯量三角边界有约1e-12舍入；不启用全局自动平衡。
            if deficit > 1e-10 or deficit / eigenvalues[2] > 1e-6:
                raise ValueError(f"来源惯量违反物理三角条件，超出浮点舍入范围：{name}")
            eigenvalues[2] = (eigenvalues[0] + eigenvalues[1]) * (1. - 1e-12)
            matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        # PhysX保存的是COM处link坐标完整惯量；不能再叠乘COM主轴四元数。
        inertia = matrix[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        body.insert(0, ET.Element("inertial", pos=_numbers(parameters["coms"][index, :3]),
                                 mass=_numbers([parameters["masses"][index]]), fullinertia=_numbers(inertia)))
        for geometry in list(body.findall("geom")):
            if geometry.get("type") != "mesh":
                body.remove(geometry)
                continue
            geometry.attrib.update({"name": f"visual_{name}_{list(body.findall('geom')).index(geometry)}",
                                    "contype": "0", "conaffinity": "0", "group": "1"})
    bounds = np.full((26, 2), [-np.inf, np.inf])
    for index, name in enumerate(parameters["joint_names"]):
        joint = root.find(f".//joint[@name='{name}']")
        if joint is None:
            raise ValueError(f"旧树缺少当前关节：{name}")
        joint.attrib.update({"type": "hinge", "damping": "0", "frictionloss": "0",
                             "armature": ".05" if name in JOINTS else ".005", "limited": "false"})
        joint.attrib.pop("range", None)
        if name in KNEES:
            limits = KNEE_LIMITS[KNEES.index(name)]
            np.testing.assert_allclose(source["joints"][name]["limits_deg"], np.rad2deg(limits), atol=1e-6, rtol=0)
            joint.attrib.update({"limited": "true", "range": _numbers(limits)})
            bounds[index] = limits
        elif source["joints"][name]["limits_deg"] != [None, None]:
            raise ValueError(f"当前USD存在额外训练限位：{name}")
    check_limits(parameters["joint_names"], bounds)
    return bodies


def _configure_visual_assets(root):
    files = []
    for mesh in root.findall("asset/mesh"):
        path = (TEMPLATE.parent / "meshes" / mesh.get("file")).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        mesh.set("file", path.as_posix())
        files.append({"path": str(path), "sha256": digest(path), "bytes": path.stat().st_size,
                      "role": "rendering_only_not_collision"})
    return files


def _configure_collisions(root, bodies, vertices, friction):
    asset = root.find("asset")
    floor = root.find("worldbody/geom[@name='floor']")
    floor.attrib.update({"contype": "0", "conaffinity": "0", "friction": "1 0 0", "condim": "3"})
    contact = ET.SubElement(root, "contact")
    records = []
    for index, record in enumerate(vertices):
        points = record["vertices"]
        hull = ConvexHull(points)
        faces = hull.simplices.copy()
        for face_index, face in enumerate(faces):
            normal = np.cross(points[face[1]] - points[face[0]], points[face[2]] - points[face[0]])
            if np.dot(normal, hull.equations[face_index, :3]) < 0:
                faces[face_index, [1, 2]] = faces[face_index, [2, 1]]
        mesh_name = "collision_mesh_" + record["body_name"]
        geom_name = f"collider_{record['body_name']}_{index:02d}"
        ET.SubElement(asset, "mesh", name=mesh_name, vertex=_numbers(points),
                      face=" ".join(str(int(value)) for value in faces.reshape(-1)))
        ET.SubElement(bodies[record["body_name"]], "geom", name=geom_name, type="mesh", mesh=mesh_name,
                      contype="0", conaffinity="0", group="3", rgba="1 .55 .05 .15", condim="3",
                      friction=_numbers([friction, 0., 0.]))
        pair_name = "floor_" + geom_name
        ET.SubElement(contact, "pair", name=pair_name, geom1="floor", geom2=geom_name, condim="3",
                      friction=_numbers([friction, friction, 0., 0., 0.]),
                      solref="0.004 1", solimp="0.95 0.99 0.001 0.5 2", margin="0", gap="0")
        records.append({key: value for key, value in record.items() if key != "vertices"}
                       | {"geom_name": geom_name, "mesh_name": mesh_name, "contact_pair_name": pair_name,
                          "vertex_count": len(points), "minimum_link_m": points.min(0).tolist(),
                          "maximum_link_m": points.max(0).tolist()})
    return records


def _configure_motors(root, parameters, motor_joint_names):
    actuator = ET.SubElement(root, "actuator")
    for name, cap in zip(motor_joint_names, parameters["effort_limits"], strict=True):
        ET.SubElement(actuator, "motor", name="motor_" + name, joint=name, gear="1",
                      ctrllimited="true", forcelimited="true", ctrlrange=_numbers([-cap, cap]),
                      forcerange=_numbers([-cap, cap]))


def _loop_manifest(root, source):
    sites = {site.get("name"): {"site_name": site.get("name"), "body_name": body.get("name"),
             "local_position_m": np.fromstring(site.get("pos"), sep=" ").tolist()}
             for body in root.findall(".//body") for site in body.findall("site")}
    connections = []
    for connect in root.findall("equality/connect"):
        sides = [sites[connect.get(key)] for key in ("site1", "site2")]
        connections.append({"name": connect.get("name"), "sides": sides,
                            "solref": connect.get("solref"), "solimp": connect.get("solimp")})
    if len(connections) != 8:
        raise ValueError("闭链树必须保留8个具名连接")
    # 旧文件的部分中点沿轴平移过；以当前USD关节原点/轴重新落两锚点。
    for loop in source["loops"]:
        expected = {side["body_name"]: np.asarray(side["local_position_m"]) for side in loop["sides"]}
        matches = [connection for connection in connections
                   if {side["body_name"] for side in connection["sides"]} == set(expected)]
        if len(matches) != 2:
            raise ValueError("USD闭链关节没有对应的两点连接")
        first_body = loop["sides"][0]["body_name"]
        anchors = [next(side["local_position_m"] for side in connection["sides"] if side["body_name"] == first_body)
                   for connection in matches]
        half_span = float(np.linalg.norm(np.asarray(anchors[1]) - np.asarray(anchors[0])) / 2)
        if not .001 <= half_span <= .01:
            raise ValueError("闭链两点连接的轴向间隔不在已核验范围")
        axis = np.eye(3)["XYZ".index(loop["axis"])]
        for usd_side in loop["sides"]:
            quaternion = np.asarray(usd_side["local_quaternion_wxyz"])
            direction = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).apply(axis)
            for sign, connection in zip((-1, 1), matches, strict=True):
                side = next(value for value in connection["sides"] if value["body_name"] == usd_side["body_name"])
                position = np.asarray(usd_side["local_position_m"]) + sign * half_span * direction
                root.find(f".//site[@name='{side['site_name']}']").set("pos", _numbers(position))
                side["local_position_m"] = position.tolist()
    return connections


def _readback(model, parameters, source, motor_joint_names):
    if (model.nbody, model.njnt, model.nu, model.neq, model.npair) != (28, 27, 6, 8, 14):
        raise ValueError("编译后真实刚体/关节/电机/闭链/接触对数目不符")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body_records, joint_records, errors = [], [], []
    for index, name in enumerate(parameters["body_names"]):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body < 1:
            raise ValueError("编译后具名刚体丢失")
        rotation = Rotation.from_quat(model.body_iquat[body][[1, 2, 3, 0]]).as_matrix()
        full = rotation @ np.diag(model.body_inertia[body]) @ rotation.T
        np.testing.assert_allclose(model.body_mass[body], parameters["masses"][index], atol=1e-9, rtol=1e-6)
        np.testing.assert_allclose(model.body_ipos[body], parameters["coms"][index, :3], atol=1e-9, rtol=0)
        np.testing.assert_allclose(full, parameters["inertias"][index].reshape(3, 3).T, atol=1e-9, rtol=1e-5)
        expected = source["body_transforms"][name]
        errors.append(float(np.max(np.abs(data.xpos[body] - expected[3, :3]))))
        if not np.allclose(data.xmat[body].reshape(3, 3), expected[:3, :3].T, atol=2e-6, rtol=0):
            raise ValueError(f"旧树与当前USD刚体姿态不符：{name}")
        body_records.append({"name": name, "id": body, "parent_name": mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, int(model.body_parentid[body])), "mass_kg": float(model.body_mass[body]),
            "local_com_position_m": model.body_ipos[body].tolist(), "full_inertia_link_kg_m2": full.tolist(),
            "inertia_max_abs_error_kg_m2": float(np.max(np.abs(full - parameters["inertias"][index].reshape(3, 3).T)))})
    if max(errors) > 2e-6:
        raise ValueError(f"旧树与当前USD刚体位置不符：{max(errors)}m")
    limits = np.full((26, 2), [-np.inf, np.inf])
    for index, name in enumerate(parameters["joint_names"]):
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        dof = model.jnt_dofadr[joint]
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.jnt_bodyid[joint]))
        usd_joint = source["joints"][name]
        child = next(side for side in usd_joint["sides"] if side["body_name"] == body_name)
        quaternion = np.asarray(child["local_quaternion_wxyz"])
        expected_axis = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).apply(np.eye(3)["XYZ".index(usd_joint["axis"])])
        np.testing.assert_allclose(model.jnt_axis[joint], expected_axis, atol=1e-6, rtol=0)
        np.testing.assert_allclose(model.jnt_pos[joint], child["local_position_m"], atol=1e-6, rtol=0)
        if model.jnt_limited[joint]:
            limits[index] = model.jnt_range[joint]
        np.testing.assert_allclose(model.dof_damping[dof], 0., atol=0, rtol=0)
        np.testing.assert_allclose(model.dof_armature[dof], .05 if name in JOINTS else .005, atol=0, rtol=0)
        joint_records.append({"name": name, "id": joint, "body_name": mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, int(model.jnt_bodyid[joint])), "axis_local": model.jnt_axis[joint].tolist(),
            "anchor_local_m": model.jnt_pos[joint].tolist(), "qpos_address": int(model.jnt_qposadr[joint]),
            "qvel_address": int(dof), "limits_rad": limits[index].tolist() if name in KNEES else [None, None],
            "damping": float(model.dof_damping[dof]), "armature": float(model.dof_armature[dof])})
    check_limits(parameters["joint_names"], limits)
    motor_records = []
    for index, name in enumerate(motor_joint_names):
        motor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_" + name)
        cap = parameters["effort_limits"][index]
        np.testing.assert_allclose(model.actuator_ctrlrange[motor], [-cap, cap], atol=1e-5, rtol=0)
        np.testing.assert_allclose(model.actuator_forcerange[motor], [-cap, cap], atol=1e-5, rtol=0)
        np.testing.assert_allclose(model.actuator_gear[motor], [1., 0., 0., 0., 0., 0.], atol=0, rtol=0)
        if not model.actuator_ctrllimited[motor] or not model.actuator_forcelimited[motor]:
            raise ValueError("编译后电机必须同时限制输入和输出力矩")
        motor_records.append({"name": "motor_" + name, "joint_name": name, "id": motor,
                              "gear": 1., "ctrlrange_nm": [-float(cap), float(cap)], "forcerange_nm": [-float(cap), float(cap)]})
    np.testing.assert_allclose(model.pair_friction[:, :2], float(parameters["friction"]), atol=1e-12, rtol=0)
    if np.any(model.geom_contype) or np.any(model.geom_conaffinity):
        raise ValueError("只能通过14个明确的地面接触对启用碰撞，不允许自碰撞")
    return {"bodies": body_records, "joints": joint_records, "motors": motor_records,
            "total_mass_kg": float(model.body_mass.sum()), "usd_q0_position_max_error_m": max(errors),
            "mass_com_inertia_verified": True, "limits_and_effort_verified": True,
            "ground_pair_friction_verified": True, "native_pd_zero": True}


def build_model(output_dir: Path, source_env_id: int = 0, *, cooked_geometry: Path | None = None,
                allow_raw_diagnostic: bool = False, motor_joint_names=JOINTS) -> Path:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if digest(TEMPLATE) != TEMPLATE_SHA256:
        raise ValueError("已经核验的27刚体树模板发生变化，须重新核验结构")
    parameters = _parameters(source_env_id)
    motor_joint_names = tuple(motor_joint_names)
    if (len(motor_joint_names) != 6 or len(set(motor_joint_names)) != 6
            or not set(motor_joint_names) <= set(parameters["joint_names"])):
        raise ValueError("实际驱动必须指定六个不同的现有关节")
    source = read_source_geometry()
    vertices, provenance = collider_vertices(cooked_geometry=cooked_geometry, allow_raw_diagnostic=allow_raw_diagnostic)
    tree = ET.parse(TEMPLATE)
    root = tree.getroot()
    root.set("model", f"recovery_walking_source_{source_env_id}")
    bodies = _configure_tree(root, parameters, source)
    visual_files = _configure_visual_assets(root)
    colliders = _configure_collisions(root, bodies, vertices, float(parameters["friction"]))
    _configure_motors(root, parameters, motor_joint_names)
    connections = _loop_manifest(root, source)
    ET.indent(tree, space="  ")
    model_path = output_dir / "model.xml"
    tree.write(model_path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(model_path))
    verification = _readback(model, parameters, source, motor_joint_names)
    geometry_errors = []
    for record, original in zip(colliders, vertices, strict=True):
        geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, record["geom_name"])
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        points = model.mesh_vert[start:start + count].astype(np.float64)
        quaternion = model.geom_quat[geom]
        rotation = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
        points = points @ rotation.T + model.geom_pos[geom]
        error = float(np.max(np.abs(np.r_[points.min(0), points.max(0)]
            - np.r_[original["vertices"].min(0), original["vertices"].max(0)])))
        vertex_error = float(max(cKDTree(points).query(original["vertices"])[0].max(),
                                 cKDTree(original["vertices"]).query(points)[0].max()))
        if error > 1e-6 or vertex_error > 1e-6:
            raise ValueError("MuJoCo编译后的真实碰撞体顶点与输入顶点不符")
        record["compiled_geom_id"] = int(geom)
        record["compiled_aabb_max_error_m"] = error
        record["compiled_vertex_hausdorff_error_m"] = vertex_error
        geometry_errors.append(error)
    verification["compiled_mesh_aabb_max_error_m"] = max(geometry_errors)
    saved_parameters = {key: value.tolist() if isinstance(value, np.ndarray) else list(value) if isinstance(value, tuple) else value
                        for key, value in parameters.items()}
    saved_parameters.update({"schema_version": "PolicySwitchMujocoSourceParametersV1",
        "source_checkpoint": str(CHECKPOINT), "source_checkpoint_sha256": CHECKPOINT_SHA256,
        "action_joint_names": list(JOINTS), "motor_joint_names": list(motor_joint_names),
        "inertia_frame": "at_COM_expressed_in_link_column_major",
        "com_pose_quaternion_order": "xyzw", "native_active_stiffness": 0., "native_active_damping": 0.})
    write_json(output_dir / "source_parameters.json", saved_parameters)
    manifest = {"schema_version": "PolicySwitchMujocoModelV1", "mujoco_version": mujoco.__version__,
        "model_path": str(model_path), "model_sha256": digest(model_path), "source_env_id": source_env_id,
        "source_checkpoint_sha256": CHECKPOINT_SHA256, "body_names": list(parameters["body_names"]),
        "joint_names": list(parameters["joint_names"]), "active_joint_names": list(JOINTS),
        "motor_joint_names": list(motor_joint_names),
        "root_free_joint_name": "root_free", "ground_geom_name": "floor", "colliders": colliders,
        "connects": connections, "usd_loop_anchors": source["loops"], "usd_layers": source["layers"],
        "tree_template": {"path": str(TEMPLATE), "sha256": digest(TEMPLATE)}, "visual_meshes": visual_files,
        "collision_geometry": provenance, "self_collision_enabled": False, "collision_pair_count": 14,
        "friction": {"ground_sliding": 1., "robot_sliding": float(parameters["friction"]),
            "combination": "explicit_contact_pairs", "effective_pair_sliding": [float(parameters["friction"])] * 2,
            "condim": 3, "torsional_and_rolling": [0., 0., 0.]},
        "physics_dt_s": .001, "pace_dt_s": .005, "control_dt_s": .02,
        "source_parameters_sha256": digest(output_dir / "source_parameters.json"), "verification": verification,
        "geometry_verified": provenance["exact_physx_vertices"], "final_policy_acceptance": False}
    write_json(output_dir / "manifest.json", manifest)
    return model_path


def main():
    parser = argparse.ArgumentParser(description="从冻结USD与恢复1400实际参数生成具名MuJoCo模型；仅CPU建模，不推进仿真")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-env-id", type=int, default=0)
    parser.add_argument("--cooked-geometry", type=Path)
    parser.add_argument("--allow-raw-diagnostic", action="store_true")
    args = parser.parse_args()
    print(build_model(args.output_dir, args.source_env_id, cooked_geometry=args.cooked_geometry,
                      allow_raw_diagnostic=args.allow_raw_diagnostic))


if __name__ == "__main__":
    main()
