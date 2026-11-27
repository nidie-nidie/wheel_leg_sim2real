from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


PROFILE = "joint_limits_mass_20261119.v1"
ENTRY_SHA256 = "fe9d5e141081044b39eaaf7c2cef4b412c003c40f7ca8ecb8bd55aadc43022ba"
FILE_SHA256 = {
    "wheel_leg_urdf4.usd": ENTRY_SHA256,
    "configuration/wheel_leg_urdf4_base.usd":
        "d980be2205d0078aa7845aee7c22b5c7f04fd5a05e79d327fc7e3ed28066c28e",
    "configuration/wheel_leg_urdf4_physics.usd":
        "a8f67b6bdd1210d13ae4bd1254be8bb87662312bc713046e5cb9478a8c0a2ce5",
    "configuration/wheel_leg_urdf4_robot.usd":
        "81415c4fb375daec1a8ddfd0fe5ceab6a1904fb77f29050149ded24c1f3436a1",
    "configuration/wheel_leg_urdf4_sensor.usd":
        "d31e77e5c105470304de4f5d8caa9b3db2a4d70ecc245510ad96c53f185a8314",
}
ENTITY_MASSES_KG = {
    "base_link": 6.600662187252571,
    "jIO": 0.20989185561933288,
    "jOP": 0.342339701655327,
    "jIJ": 0.052502701466446686,
    "jJM": 0.01825575062409209,
    "jMK": 0.053567159493137416,
    "jKN": 0.023235636937778997,
    "jAG": 0.20980274670511914,
    "jGH": 0.34184840057044746,
    "jAB": 0.0525027143736252,
    "jBE": 0.018255750833899607,
    "jEC": 0.05356709260710826,
    "jCF": 0.02322721912746435,
    "jwheel_left": 1.38,
    "jwheel_right": 1.38,
}
DUMMY_BODY_NAMES = (
    "jIO_dummy_child_link1", "jIO_dummy_child_link2",
    "jAG_dummy_child_link1", "jAG_dummy_child_link2",
    "jKN_dummy_child_link1", "jKN_dummy_child_link2",
    "jMK_dummy_child1", "jMK_dummy_child2",
    "jCF_dummy_child_link1", "jCF_dummy_child_link2",
    "jEC_dummy_child_link1", "jEC_dummy_child_link2",
)
PASSIVE_LIMITS_DEG = {"jOP": (-92.5, 3.0), "jGH": (-3.0, 92.5)}
EXPECTED_TOTAL_MASS_KG = 10.87965894676745
MASS_ATOL_KG = 1e-6
TOTAL_MASS_ATOL_KG = 3e-6
LIMIT_ATOL_RAD = 1e-6


def configured_asset_profile(config: dict) -> str | None:
    profile = config.get("asset_profile")
    if profile is not None and (type(profile) is not str or profile != PROFILE):
        raise ValueError(f"未知 asset_profile：{profile!r}")
    return profile


def _require_profile(profile: str) -> None:
    if type(profile) is not str or profile != PROFILE:
        raise ValueError(f"未知 asset_profile：{profile!r}")


def _expected_masses(names: list[str]) -> np.ndarray:
    expected = {name: float(np.float32(value)) for name, value in ENTITY_MASSES_KG.items()}
    expected.update({name: float(np.float32(0.01)) for name in DUMMY_BODY_NAMES})
    if len(names) != 27 or len(set(names)) != 27 or set(names) != set(expected):
        raise ValueError(f"新资产必须包含准确的 27 个刚体名称：{names}")
    return np.array([expected[name] for name in names], dtype=np.float64)


def _validate_masses(values: np.ndarray, names: list[str]) -> None:
    expected = _expected_masses(names)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != len(names):
        raise ValueError(f"实际刚体质量维度错误：{values.shape}")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("实际刚体质量必须全部有限且为正数")
    mismatch = np.abs(values - expected[None]) > MASS_ATOL_KG
    if mismatch.any():
        env_id, body_id = np.argwhere(mismatch)[0]
        raise ValueError(f"实际刚体质量不符合资产：env={env_id}, body={names[body_id]}, "
                         f"actual={values[env_id, body_id]}, expected={expected[body_id]}")
    totals = values.sum(axis=1, dtype=np.float64)
    if (np.abs(totals - EXPECTED_TOTAL_MASS_KG) > TOTAL_MASS_ATOL_KG).any():
        raise ValueError(f"实际机器人总质量不符合资产：{totals.min()}..{totals.max()} kg")


def profile_asset_path(profile: str) -> Path:
    _require_profile(profile)
    from pxr import Usd, UsdGeom, UsdPhysics

    workspace = Path(__file__).resolve().parents[3]
    asset_root = workspace / "wheel_leg_urdf4_usd_joint_limits_20261119/wheel_leg_urdf4"
    expected_paths = set()
    for relative, expected_hash in FILE_SHA256.items():
        path = (asset_root / relative).resolve()
        expected_paths.add(path)
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"新资产 SHA256 不一致：{path}, actual={actual_hash}")
    entry = asset_root / "wheel_leg_urdf4.usd"
    stage = Usd.Stage.Open(entry.as_posix())
    if stage is None:
        raise ValueError(f"新资产 USD 组合失败：{entry}")
    actual_paths = {Path(layer.realPath).resolve() for layer in stage.GetUsedLayers() if layer.realPath}
    if actual_paths != expected_paths:
        raise ValueError(f"新资产 USD 引用文件集合不一致：{actual_paths}")
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("新资产单位必须为米，向上方向必须为 Z")
    bodies = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    names = [prim.GetName() for prim in bodies]
    masses = np.array([[UsdPhysics.MassAPI(prim).GetMassAttr().Get() for prim in bodies]], dtype=np.float64)
    _validate_masses(masses, names)
    for prim in bodies:
        api = UsdPhysics.MassAPI(prim)
        inertia = np.array(api.GetDiagonalInertiaAttr().Get(), dtype=np.float64)
        center = np.array(api.GetCenterOfMassAttr().Get(), dtype=np.float64)
        axes = api.GetPrincipalAxesAttr().Get()
        quaternion = np.array([axes.GetReal(), *axes.GetImaginary()], dtype=np.float64)
        if (inertia.shape != (3,) or not np.isfinite(inertia).all()
                or (inertia <= 0).any() or 2 * inertia.max() > inertia.sum()):
            raise ValueError(f"新资产主惯量必须正定并满足三角条件：{prim.GetPath()}")
        if (center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(quaternion).all()
                or not np.isclose(np.linalg.norm(quaternion), 1.0, rtol=0, atol=1e-5)):
            raise ValueError(f"新资产质心或主轴无效：{prim.GetPath()}")
    for name, expected in PASSIVE_LIMITS_DEG.items():
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"/wheel_leg_urdf4/joints/{name}"))
        if not joint or joint.GetExcludeFromArticulationAttr().Get():
            raise ValueError(f"新资产被动关节必须属于 articulation：{name}")
        limits = (joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get())
        if not np.isfinite(limits).all() or limits != expected:
            raise ValueError(f"新资产被动关节限位错误：{name}, {limits}")
    from .contracts import JOINT_NAMES

    for name in JOINT_NAMES:
        if name in PASSIVE_LIMITS_DEG:
            continue
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"/wheel_leg_urdf4/joints/{name}"))
        if not joint or (joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()) != (-np.inf, np.inf):
            raise ValueError(f"新资产其他关节必须没有角度边界：{name}")
    return entry.resolve()


def _numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _native_unbounded_encoding(limits: np.ndarray) -> dict:
    values = np.asarray(limits, dtype=np.float64)
    if values.ndim != 3 or values.shape[-1] != 2 or values.shape[0] < 1 or values.shape[1] != 24:
        raise ValueError("原生无界限位必须覆盖全部环境的24关节")
    float32_max = float(np.finfo(np.float32).max)
    infinite = np.isneginf(values[..., 0]) & np.isposinf(values[..., 1])
    sentinel = (values[..., 0] == -float32_max) & (values[..., 1] == float32_max)
    if not (infinite | sentinel).all():
        raise ValueError("原生无界限位必须为完整signed无穷或精确signed float32最大值")
    return {"schema": "physx_unbounded_limits.v1", "source": "root_physx_view.get_dof_limits",
            "float32_max": float32_max, "signed_infinity_pair_count": int(infinite.sum()),
            "signed_float32_max_pair_count": int(sentinel.sum()),
            "checked_pair_count": int(infinite.size)}


def profile_readback(robot, profile: str) -> dict:
    _require_profile(profile)
    profile_asset_path(profile)
    body_names = list(robot.body_names)
    joint_names = list(robot.joint_names)
    masses = _numpy(robot.root_physx_view.get_masses())
    limits = _numpy(robot.root_physx_view.get_dof_limits())
    _validate_masses(masses, body_names)
    num_envs = int(robot.num_instances)
    if masses.shape[0] != num_envs:
        raise ValueError(f"实际质量回读未覆盖全部环境：{masses.shape[0]} != {num_envs}")
    if (len(joint_names) != 26 or len(set(joint_names)) != 26
            or limits.shape != (num_envs, 26, 2)):
        raise ValueError(f"实际 articulation 必须包含 26 个关节：{joint_names}, {limits.shape}")
    if np.isnan(limits).any() or (limits[..., 0] > limits[..., 1]).any():
        raise ValueError("实际关节限位包含 NaN 或上下限颠倒")
    unbounded_names = [name for name in joint_names if name not in PASSIVE_LIMITS_DEG]
    unbounded = limits[:, [joint_names.index(name) for name in unbounded_names]]
    try:
        encoding = _native_unbounded_encoding(unbounded)
    except ValueError:
        def diagnostic_number(value):
            return float(value) if np.isfinite(value) else str(float(value))

        float32_max = float(np.finfo(np.float32).max)
        infinite = np.isneginf(unbounded[..., 0]) & np.isposinf(unbounded[..., 1])
        sentinel = (unbounded[..., 0] == -float32_max) & (unbounded[..., 1] == float32_max)
        invalid = np.argwhere(~(infinite | sentinel))
        diagnostic = {
            "checked_environments": num_envs,
            "native_limits_env0": {
                name: [diagnostic_number(value) for value in limits[0, index]]
                for index, name in enumerate(joint_names)},
            "unbounded_limit_ranges": {
                name: {"lower": [diagnostic_number(unbounded[:, index, 0].min()),
                                  diagnostic_number(unbounded[:, index, 0].max())],
                       "upper": [diagnostic_number(unbounded[:, index, 1].min()),
                                  diagnostic_number(unbounded[:, index, 1].max())]}
                for index, name in enumerate(unbounded_names)},
            "invalid_environment_joint_pair_count": len(invalid),
            "invalid_environment_joint_pairs_first16": [
                [int(env_id), unbounded_names[joint_id]] for env_id, joint_id in invalid[:16]],
        }
        raise ValueError("实际PhysX仅允许jOP/jGH存在角度边界："
                         + json.dumps(diagnostic, ensure_ascii=False, allow_nan=False, separators=(",", ":"))) from None
    passive_limits = {}
    for name, degrees in PASSIVE_LIMITS_DEG.items():
        if name not in joint_names:
            raise ValueError(f"实际 articulation 缺少被动关节：{name}")
        values = limits[:, joint_names.index(name)]
        expected = np.deg2rad(np.array(degrees, dtype=np.float64))
        if not np.isfinite(values).all() or not np.allclose(values, expected[None], rtol=0, atol=LIMIT_ATOL_RAD):
            raise ValueError(f"实际 PhysX 被动关节限位不符：{name}, expected={expected.tolist()}")
        passive_limits[name] = values[0].tolist()
    totals = masses.sum(axis=1, dtype=np.float64)
    dummy_ids = [body_names.index(name) for name in DUMMY_BODY_NAMES]
    return {"asset_profile": profile, "entry_sha256": ENTRY_SHA256,
            "checked_environments": num_envs, "body_count": len(body_names), "dummy_count": len(dummy_ids),
            "total_mass_kg": float(totals[0]), "total_mass_kg_range": [float(totals.min()), float(totals.max())],
            "dummy_mass_kg": float(masses[0, dummy_ids].sum()), "passive_joint_limits_rad": passive_limits,
            "limited_joint_names": list(PASSIVE_LIMITS_DEG), "unbounded_joint_names": unbounded_names,
            "native_unbounded_encoding": encoding | {"usd_unbounded_verified": True},
            "body_masses_env0": dict(zip(body_names, masses[0].tolist(), strict=True))}


def solver_readback(env) -> dict:
    from pxr import PhysxSchema, UsdPhysics

    stage = env.sim.stage
    scenes = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
    if len(scenes) != 1:
        raise ValueError(f"必须只有一个实际 PhysicsScene：{[str(prim.GetPath()) for prim in scenes]}")
    scene = PhysxSchema.PhysxSceneAPI(scenes[0])
    solver = scene.GetSolverTypeAttr().Get()
    if solver != "PGS":
        raise ValueError(f"实际求解器必须为 PGS：{solver}")
    paths = list(env.robot.root_physx_view.prim_paths)
    if len(paths) != env.num_envs:
        raise ValueError("实际 articulation 路径未覆盖全部环境")
    for path in paths:
        api = PhysxSchema.PhysxArticulationAPI(stage.GetPrimAtPath(path))
        position = api.GetSolverPositionIterationCountAttr().Get()
        velocity = api.GetSolverVelocityIterationCountAttr().Get()
        if (position, velocity) != (96, 4):
            raise ValueError(f"实际 articulation 求解迭代错误：{path}, position={position}, velocity={velocity}")
    return {"scene_path": str(scenes[0].GetPath()), "solver": solver,
            "position_iterations": 96, "velocity_iterations": 4, "checked_environments": len(paths),
            "source": "stage.PhysxSceneAPI/PhysxArticulationAPI"}
