from __future__ import annotations

from copy import deepcopy
import hashlib

import torch

from supermimic_isaac.asset_profile import DUMMY_BODY_NAMES, ENTITY_MASSES_KG

from .contracts import stable_hash, write_json
from .multi_pose_env import MultiPoseRecoveryEnv, build_multi_pose_cfg


VERSION = "multi_pose.v2"
INERTIAL_CONFIG = {"schema_version": "MultiPoseInertialRandomizationV1",
                   "mass_scale_range": [.8, 1.2], "mass_body_selection": "physical_bodies_exclude_dummy",
                   "base_com_offset_half_extent_fraction": .2, "resample": "creation"}


def build_randomized_multi_pose_cfg(config: dict):
    if (config.get("schema_version") != "MultiPoseRecoveryConfigV2"
            or config.get("inertial_randomization") != INERTIAL_CONFIG):
        raise ValueError("惯性随机化配置必须采用已复核的多姿态V2完整契约")
    shared = deepcopy(config)
    shared["schema_version"] = "MultiPoseRecoveryConfigV1"
    shared.pop("inertial_randomization")
    cfg = build_multi_pose_cfg(shared, gate_config=config)
    cfg.config = deepcopy(config)
    return cfg


class RandomizedMultiPoseRecoveryEnv(MultiPoseRecoveryEnv):
    TASK_VERSION = VERSION

    def __init__(self, cfg, render_mode=None, **kwargs):
        if (cfg.config.get("schema_version") != "MultiPoseRecoveryConfigV2"
                or cfg.config.get("inertial_randomization") != INERTIAL_CONFIG):
            raise ValueError("惯性随机化环境配置版本或完整契约无效")
        self._inertial_ready = False
        self.inertial_randomization_sha256 = stable_hash(INERTIAL_CONFIG).lower()
        super().__init__(cfg, render_mode, **kwargs)
        write_json(self._run_dir / "inertial_readback.json", self._inertial_readback())
        write_json(self._run_dir / "inertial_identity.json", {
            "version": VERSION, "inertial_randomization": deepcopy(INERTIAL_CONFIG),
            "inertial_randomization_sha256": self.inertial_randomization_sha256,
            "parameter_plan_sha256": self._inertial_plan_sha256,
            "pose_bank_identity_sha256": self.pose_bank_identity["bank_identity_sha256"],
            "geometry_sha256": self._geometry.identity["sha256"],
            "body_names": list(self.robot.body_names), "physical_body_names": list(ENTITY_MASSES_KG),
            "dummy_body_names": list(DUMMY_BODY_NAMES), "base_half_extent_m": self._base_half_extent.tolist(),
            "base_com_offset_range_m": self._base_com_bound.tolist()})

    def _initialize_parameters(self):
        super()._initialize_parameters()
        # 此时尚未发生首个reset，基类已取得标称资产证据并创建全部几何与重量成员。
        self._initialize_inertial_parameters()

    def _inertial_generator(self, stream):
        seed = int.from_bytes(hashlib.sha256(f"multi_pose.v2|{self.config['seed']}|{stream}".encode()).digest()[:8], "little")
        generator = torch.Generator(device="cpu").manual_seed(seed & ((1 << 63) - 1))
        self._inertial_generators[stream] = generator
        return generator

    def _initialize_inertial_parameters(self):
        names = self.robot.body_names
        if set(names) != set(ENTITY_MASSES_KG) | set(DUMMY_BODY_NAMES) or len(names) != 27:
            raise ValueError("惯性随机化需要已标定的15个实体刚体和12个dummy刚体")
        self._physical_body_ids = torch.tensor([names.index(name) for name in ENTITY_MASSES_KG], dtype=torch.long)
        self._dummy_body_ids = torch.tensor([names.index(name) for name in DUMMY_BODY_NAMES], dtype=torch.long)
        view = self.robot.root_physx_view
        self._nominal_masses = view.get_masses().detach().cpu().clone()
        self._nominal_inertias = view.get_inertias().detach().cpu().clone()
        self._nominal_coms = view.get_coms().detach().cpu().clone()
        self._check_shapes(self._nominal_masses, self._nominal_inertias, self._nominal_coms)
        for value in (self._nominal_masses, self._nominal_inertias, self._nominal_coms):
            if not torch.equal(value, value[:1].expand_as(value)):
                raise ValueError("环境创建时各环境的标称惯性参数不同")
        self._check_inertias(self._nominal_inertias)
        bounds = [row for row in self._geometry.identity["colliders"] if row["body_name"] == "base_link"]
        if not bounds:
            raise ValueError("底盘缺少真实PhysX cooked碰撞几何")
        lower = torch.tensor([row["minimum_link_m"] for row in bounds], dtype=torch.float64).amin(dim=0)
        upper = torch.tensor([row["maximum_link_m"] for row in bounds], dtype=torch.float64).amax(dim=0)
        self._base_half_extent = (upper - lower) * .5
        if not torch.isfinite(self._base_half_extent).all() or (self._base_half_extent <= 0).any():
            raise ValueError("底盘碰撞几何半尺寸无效")
        self._base_com_bound = self._base_half_extent * .2
        self._inertial_generators = {}
        self._mass_scales = torch.ones((self.num_envs, 27), dtype=torch.float32)
        self._mass_scales[:, self._physical_body_ids] = .8 + .4 * torch.rand(
            (self.num_envs, len(self._physical_body_ids)), generator=self._inertial_generator("mass"), device="cpu")
        self._base_com_offsets = (2. * torch.rand((self.num_envs, 3), generator=self._inertial_generator("base_com"),
                                                 device="cpu", dtype=torch.float64) - 1.) * self._base_com_bound
        self._target_masses = self._nominal_masses * self._mass_scales
        self._target_inertias = self._nominal_inertias * self._mass_scales[..., None]
        self._target_coms = self._nominal_coms.clone()
        self._target_coms[:, self._base_id, :3] = (
            self._nominal_coms[:, self._base_id, :3].double() + self._base_com_offsets).float()
        self._inertial_plan_sha256 = self._plan_sha256()
        self._apply_inertial_parameters()
        self._inertial_ready = True
        self.validate_inertial_parameters()

    def _check_shapes(self, masses, inertias, coms):
        if (masses.shape != (self.num_envs, 27) or inertias.shape != (self.num_envs, 27, 9)
                or coms.shape != (self.num_envs, 27, 7)):
            raise ValueError("PhysX完整质量、惯量或质心维度不符合N×27契约")
        if any(value.device.type != "cpu" or value.dtype != torch.float32 or not torch.isfinite(value).all()
               for value in (masses, inertias, coms)):
            raise ValueError("PhysX惯性参数必须为有限CPU float32张量")
        if (masses <= 0).any() or (coms[..., 3:].square().sum(-1) - 1.).abs().amax() > 5e-5:
            raise ValueError("PhysX质量非正或局部质心四元数无效")

    def _check_inertias(self, inertias):
        matrices = inertias.double().reshape(self.num_envs, 27, 3, 3)
        if not torch.allclose(matrices, matrices.transpose(-1, -2), atol=1e-9, rtol=1e-5):
            raise ValueError("真实惯量矩阵不对称")
        eigenvalues = torch.linalg.eigvalsh(matrices)
        tolerance = eigenvalues[..., 2].abs() * 1e-5 + 1e-10
        if (eigenvalues <= 0).any() or (eigenvalues[..., 2] > eigenvalues[..., :2].sum(-1) + tolerance).any():
            raise ValueError("真实惯量未通过正定或主惯量三角不等式")
        return float(eigenvalues.amin())

    def _plan_sha256(self):
        return stable_hash({"version": VERSION, "randomization_sha256": self.inertial_randomization_sha256,
            "body_names": list(self.robot.body_names), "geometry_sha256": self._geometry.identity["sha256"],
            "masses_kg": self._target_masses.tolist(), "inertias_kg_m2_column_major": self._target_inertias.tolist(),
            "local_com_pose_xyzw": self._target_coms.tolist(), "mass_scales": self._mass_scales.tolist(),
            "base_com_offsets_m": self._base_com_offsets.tolist()}).lower()

    def _invalidate_com(self):
        self._invalidate_pose()
        # set_coms不会推进时间，局部COM和所有派生世界COM缓存均需显式失效。
        for name in ("_body_com_pose_b", "_root_com_state_w", "_root_com_vel_w"):
            value = getattr(self.robot.data, name, None)
            if value is not None and hasattr(value, "timestamp"):
                value.timestamp = -1.

    def _apply_inertial_parameters(self):
        view = self.robot.root_physx_view
        ids = torch.arange(self.num_envs, device="cpu", dtype=torch.int32)
        view.set_masses(self._target_masses, ids)
        view.set_coms(self._target_coms, ids)
        # 惯量位于COM并以link坐标表示，PhysX会据此重新分解主轴。
        view.set_inertias(self._target_inertias, ids)
        self._invalidate_com()
        actual_masses = view.get_masses().to(self.device)
        self._total_mass = actual_masses.sum(dim=1)
        self._weight = self._total_mass * 9.81

    @torch.inference_mode()
    def validate_inertial_parameters(self):
        if not self._inertial_ready:
            raise RuntimeError("惯性参数尚未完成实际PhysX设置")
        view = self.robot.root_physx_view
        masses = view.get_masses().detach().cpu().clone()
        inertias = view.get_inertias().detach().cpu().clone()
        coms = view.get_coms().detach().cpu().clone()
        self._check_shapes(masses, inertias, coms)
        min_eigenvalue = self._check_inertias(inertias)
        physical_scales = masses[:, self._physical_body_ids] / self._nominal_masses[:, self._physical_body_ids]
        if (physical_scales < .8 - 1e-6).any() or (physical_scales > 1.2 + 1e-6).any():
            raise ValueError("实体刚体实际质量超出80%至120%范围")
        if not torch.equal(masses[:, self._dummy_body_ids], self._nominal_masses[:, self._dummy_body_ids]):
            raise ValueError("dummy辅助刚体质量发生变化")
        expected_inertia = self._nominal_inertias * self._mass_scales[..., None]
        if (not torch.allclose(masses, self._target_masses, atol=1e-7, rtol=1e-6)
                or not torch.allclose(inertias, expected_inertia, atol=1e-9, rtol=1e-5)
                or not torch.allclose(coms[..., :3], self._target_coms[..., :3], atol=1e-7, rtol=0)):
            raise ValueError("真实PhysX质量、惯量或局部COM与保存目标计划不同")
        other_ids = [i for i in range(27) if i != self._base_id]
        if not torch.equal(coms[:, other_ids, :3], self._nominal_coms[:, other_ids, :3]):
            raise ValueError("非底盘刚体的局部COM发生变化")
        actual_offsets = coms[:, self._base_id, :3].double() - self._nominal_coms[:, self._base_id, :3].double()
        if (actual_offsets.abs() > self._base_com_bound + 1e-7).any():
            raise ValueError("底盘局部COM偏移超过几何半尺寸20%")
        actual_q = coms[..., 3:].double()
        target_q = self._nominal_coms[..., 3:].double()
        actual_q /= actual_q.norm(dim=-1, keepdim=True)
        target_q /= target_q.norm(dim=-1, keepdim=True)
        principal_error = 2. * torch.acos((actual_q * target_q).sum(-1).abs().clamp(0., 1.)) * (180. / torch.pi)
        # PhysX特征轴允许符号及等效排列，物理一致性使用完整link惯量矩阵。
        self._invalidate_com()
        root = view.get_root_transforms().detach().cpu().double()
        if root.shape != (self.num_envs, 7) or not torch.isfinite(root).all():
            raise ValueError("独立PhysX根变换读回无效")
        q = root[:, 3:7]
        q /= q.norm(dim=1, keepdim=True)
        imaginary, scalar = q[:, :3], q[:, 3:4]
        offset = coms[:, self._base_id, :3].double()
        cross = 2. * torch.linalg.cross(imaginary, offset, dim=1)
        expected_world = root[:, :3] + offset + scalar * cross + torch.linalg.cross(imaginary, cross, dim=1)
        actual_world = self.robot.data.root_com_pos_w.detach().cpu().double()
        world_error = (expected_world - actual_world).abs().amax()
        expected_total = masses.to(self.device).sum(dim=1)
        if (not torch.isfinite(actual_world).all() or world_error > 1e-4
                or not torch.equal(self._total_mass, expected_total)
                or not torch.equal(self._weight, expected_total * 9.81)):
            raise ValueError("世界COM独立重建或实际总质量/重量缓存不一致")
        return {"version": VERSION, "passed": True, "checked_environments": self.num_envs,
            "inertial_randomization_sha256": self.inertial_randomization_sha256,
            "parameter_plan_sha256": self._inertial_plan_sha256,
            "physical_body_count": len(self._physical_body_ids), "dummy_body_count": len(self._dummy_body_ids),
            "mass_scale_range": [float(physical_scales.amin()), float(physical_scales.amax())],
            "mass_max_abs_readback_error_kg": float((masses - self._target_masses).abs().amax()),
            "inertia_max_abs_readback_error_kg_m2": float((inertias - expected_inertia).abs().amax()),
            "local_com_max_abs_readback_error_m": float((coms[..., :3] - self._target_coms[..., :3]).abs().amax()),
            "principal_axes_max_orientation_error_deg": float(principal_error.amax()),
            "principal_axes_equivalence_basis": "complete_link_frame_inertia_tensor",
            "world_com_max_abs_reconstruction_error_m": float(world_error),
            "minimum_inertia_eigenvalue_kg_m2": min_eigenvalue,
            "base_half_extent_m": self._base_half_extent.tolist(), "base_com_offset_bound_m": self._base_com_bound.tolist(),
            "base_com_actual_offset_min_m": actual_offsets.amin(dim=0).tolist(),
            "base_com_actual_offset_max_m": actual_offsets.amax(dim=0).tolist(),
            "total_mass_kg_range": [float(masses.sum(1).amin()), float(masses.sum(1).amax())],
            "dummy_masses_unchanged": True, "other_body_com_positions_unchanged": True,
            "inertia_positive_definite": True, "inertia_triangle_inequality": True,
            "com_quaternion_order": "xyzw", "inertia_frame": "at_COM_expressed_in_link_column_major",
            "parameter_resampling": "creation_only"}

    def _inertial_readback(self):
        check = self.validate_inertial_parameters()
        view = self.robot.root_physx_view
        return {**check, "body_names": list(self.robot.body_names), "nominal_parameters_identical_across_environments": True,
            "nominal_masses_kg": self._nominal_masses[0].tolist(),
            "nominal_inertias_kg_m2_column_major": self._nominal_inertias[0].tolist(),
            "nominal_local_com_pose_xyzw": self._nominal_coms[0].tolist(),
            "actual_masses_kg": view.get_masses().cpu().tolist(),
            "actual_inertias_kg_m2_column_major": view.get_inertias().cpu().tolist(),
            "actual_local_com_pose_xyzw": view.get_coms().cpu().tolist(),
            "mass_scales": self._mass_scales.tolist(), "base_com_sampled_offsets_m": self._base_com_offsets.tolist()}

    def parameter_readback(self):
        result = super().parameter_readback()
        result.update(version=VERSION, inertial_randomization=deepcopy(INERTIAL_CONFIG),
                      inertial_randomization_sha256=self.inertial_randomization_sha256,
                      asset_readback_scope="nominal_asset_before_inertial_randomization")
        result["asset_readback"] = {**result["asset_readback"], "scope": "nominal_asset"}
        result["inertial_parameters"] = self._inertial_readback()
        return result

    def readback_state(self, env_ids=None, *, tensors=False):
        result = super().readback_state(env_ids, tensors=tensors)
        result["version"] = VERSION
        result["inertial_randomization_sha256"] = self.inertial_randomization_sha256
        if self._inertial_ready:
            result["inertial_parameter_plan_sha256"] = self._inertial_plan_sha256
        return result

    def environment_state_dict(self):
        self.validate_inertial_parameters()
        state = super().environment_state_dict()
        state.update(version=VERSION, inertial_parameters={
            "schema_version": "MultiPoseInertialParametersV1", "randomization": deepcopy(INERTIAL_CONFIG),
            "randomization_sha256": self.inertial_randomization_sha256,
            "parameter_plan_sha256": self._inertial_plan_sha256,
            "body_names": list(self.robot.body_names), "geometry_sha256": self._geometry.identity["sha256"],
            "nominal_masses": self._nominal_masses.clone(), "nominal_inertias": self._nominal_inertias.clone(),
            "nominal_coms": self._nominal_coms.clone(), "masses": self._target_masses.clone(),
            "inertias": self._target_inertias.clone(), "coms": self._target_coms.clone(),
            "mass_scales": self._mass_scales.clone(), "base_com_offsets": self._base_com_offsets.clone(),
            "base_half_extent_m": self._base_half_extent.clone(),
            "rng_states": {name: generator.get_state().clone() for name, generator in self._inertial_generators.items()}})
        return state

    @torch.inference_mode()
    def restore_environment_state(self, state):
        if state.get("version") != VERSION or state.get("pose_bank_identity") != self.pose_bank_identity:
            raise ValueError("惯性随机化存档版本或姿态库身份不同")
        parameters = state["inertial_parameters"]
        if (parameters.get("schema_version") != "MultiPoseInertialParametersV1"
                or parameters.get("randomization") != INERTIAL_CONFIG
                or parameters.get("randomization_sha256") != self.inertial_randomization_sha256
                or parameters.get("body_names") != list(self.robot.body_names)
                or parameters.get("geometry_sha256") != self._geometry.identity["sha256"]):
            raise ValueError("惯性随机化存档的完整物理身份不同")
        for name, expected in (("nominal_masses", self._nominal_masses), ("nominal_inertias", self._nominal_inertias),
                                ("nominal_coms", self._nominal_coms), ("base_half_extent_m", self._base_half_extent)):
            value = parameters[name]
            if value.shape != expected.shape or not torch.equal(value.cpu(), expected):
                raise ValueError(f"惯性随机化存档的{name}标称参数不同")
        values = {}
        for key, target in (("masses", self._target_masses), ("inertias", self._target_inertias),
                ("coms", self._target_coms), ("mass_scales", self._mass_scales),
                ("base_com_offsets", self._base_com_offsets)):
            value = parameters[key].detach().cpu()
            if value.shape != target.shape or value.dtype != target.dtype or not torch.isfinite(value).all():
                raise ValueError(f"惯性随机化存档的{key}维度或数值不同")
            values[key] = value.clone()
        if (values["mass_scales"][:, self._physical_body_ids] < .8).any() or (values["mass_scales"][:, self._physical_body_ids] > 1.2).any():
            raise ValueError("恢复的实体质量比例超出已授权范围")
        if (not torch.equal(values["mass_scales"][:, self._dummy_body_ids], torch.ones_like(values["mass_scales"][:, self._dummy_body_ids]))
                or (values["base_com_offsets"].abs() > self._base_com_bound).any()
                or not torch.equal(values["masses"], self._nominal_masses * values["mass_scales"])
                or not torch.equal(values["inertias"], self._nominal_inertias * values["mass_scales"][..., None])):
            raise ValueError("恢复的惯量、dummy比例或COM偏移计划不一致")
        expected_coms = self._nominal_coms.clone()
        expected_coms[:, self._base_id, :3] = (self._nominal_coms[:, self._base_id, :3].double() + values["base_com_offsets"]).float()
        if not torch.equal(values["coms"], expected_coms) or set(parameters["rng_states"]) != set(self._inertial_generators):
            raise ValueError("恢复的完整COM或独立随机数流不同")
        for key, attr in (("masses", "_target_masses"), ("inertias", "_target_inertias"), ("coms", "_target_coms"),
                           ("mass_scales", "_mass_scales"), ("base_com_offsets", "_base_com_offsets")):
            getattr(self, attr).copy_(values[key])
        self._inertial_plan_sha256 = self._plan_sha256()
        if self._inertial_plan_sha256 != parameters["parameter_plan_sha256"]:
            raise ValueError("恢复的惯性参数整体计划SHA256不同")
        for name, rng_state in parameters["rng_states"].items():
            self._inertial_generators[name].set_state(rng_state.cpu())
        self._apply_inertial_parameters()
        self.validate_inertial_parameters()
        result = super().restore_environment_state(state)
        self.validate_inertial_parameters()
        return result
