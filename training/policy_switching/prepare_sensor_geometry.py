import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import JOINTS, ROOT, digest, write_json
from .models.usd_geometry import USD_ENTRY, collider_vertices, load_usd_libraries, read_source_geometry


OUTPUT = ROOT / "policy_switching/models/imu_encoder_geometry.json"


def prepare():
    source = read_source_geometry()
    colliders, provenance = collider_vertices()
    Usd, _, UsdPhysics = load_usd_libraries()
    stage = Usd.Stage.Open(str(USD_ENTRY))
    base = stage.GetPrimAtPath(str(stage.GetDefaultPrim().GetPath()) + "/base_link")
    com = np.asarray(UsdPhysics.MassAPI(base).GetCenterOfMassAttr().Get(), dtype=float)
    if com.shape != (3,) or not np.isfinite(com).all():
        raise ValueError("冻结USD缺少有效标称根COM")
    chains = []
    for names in (("jIO", "jOP", "jwheel_left"), ("jAG", "jGH", "jwheel_right")):
        parent, chain = "base_link", []
        for name in names:
            joint = source["joints"][name]
            first, second = joint["sides"]
            if first["body_name"] != parent or second["body_name"] != name:
                raise ValueError("轮腿串联路径或关节正方向与标定约定不符")
            axis = np.eye(3)[("X", "Y", "Z").index(joint["axis"])]
            entry = {"name": name, "axis": axis.tolist()}
            for suffix, side in (("parent", first), ("child", second)):
                q = np.asarray(side["local_quaternion_wxyz"])
                entry[f"rotation_{suffix}"] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix().tolist()
                entry[f"position_{suffix}"] = side["local_position_m"]
            chain.append(entry)
            parent = second["body_name"]
        wheel = chain[-1]
        axis = np.asarray(wheel["rotation_child"]) @ np.asarray(wheel["axis"])
        anchor = np.asarray(wheel["position_child"])
        vertices = next(item["vertices"] for item in colliders if item["body_name"] == names[-1])
        relative = vertices - anchor
        axial = relative @ axis
        radial = np.linalg.norm(relative - axial[:, None] * axis, axis=1)
        chains.append({"joints": chain, "wheel_axis_child": axis.tolist(),
                       "wheel_axial_radial_m": np.unique(np.c_[axial, radial], axis=0).tolist()})
    visible = {"base_link", *JOINTS[:4]}
    known = [{"body_name": row["body_name"], "vertices": row["vertices"].tolist()}
             for row in colliders if row["body_name"] in visible]
    if {row["body_name"] for row in known} != visible:
        raise ValueError("已知串联刚体碰撞集合不完整")
    result = {"schema_version": "ImuEncoderGeometryV1", "encoder_names": JOINTS,
              "nominal_root_com_m": com.tolist(), "chains": chains, "known_colliders": known,
              "unobserved_colliders": [row["body_name"] for row in colliders
                                       if row["body_name"] not in {*visible, *JOINTS[4:]}],
              "source_layers": source["layers"], "collision_provenance": provenance}
    write_json(OUTPUT, result)
    print({"path": str(OUTPUT), "sha256": digest(OUTPUT), "nominal_root_com_m": com.tolist(),
           "known_colliders": sorted(visible), "unobserved_colliders": result["unobserved_colliders"]})


if __name__ == "__main__":
    prepare()
