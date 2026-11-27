from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "university_reproduction/asset_manifest.json"
REFERENCE = Path(__file__).with_name("reference_geometry.json")
REFERENCE_SHA256 = "51130f03107ea303bf7e5b940c2caae2e8e8a7f88adfac462f8ebf0a3392cd1b"
ENTITY_NAMES = ("base_link", "jIO", "jOP", "jIJ", "jJM", "jMK", "jKN", "jAG",
                "jGH", "jAB", "jBE", "jEC", "jCF", "jwheel_left", "jwheel_right")
NOMINAL_EFFORT = (18., 18., 18., 18., 2.42, 2.42)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_digest(value):
    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.tobytes()).hexdigest()


def _readback_inertia_metrics(inertias, coms, planned, body_names):
    from scipy.spatial.transform import Rotation

    if inertias.dtype != np.float32:
        raise ValueError("PhysX惯量回读必须保持原始float32精度")
    tensor = inertias.astype(np.float64).reshape(*inertias.shape[:2], 3, 3).swapaxes(-1, -2)
    reference = planned.astype(np.float64).reshape(tensor.shape).swapaxes(-1, -2)
    if not np.isfinite(tensor).all() or not np.isfinite(reference).all():
        raise ValueError("PhysX惯量回读或安装计划包含非有限值")
    symmetric = .5 * (tensor + tensor.swapaxes(-1, -2))
    norm = np.abs(tensor).sum(-1).max(-1)
    if (norm <= 0.).any():
        raise ValueError("PhysX惯量回读的矩阵范数必须为正")
    maximum = np.abs(inertias).max(-1)
    scale_ulp = np.spacing(maximum).astype(np.float64)
    epsilon = float(np.finfo(inertias.dtype).eps)
    # double计算矩阵最大行绝对和，逐环境逐刚体比较完整link COM惯量。
    plan_norm = np.abs(reference).sum(-1).max(-1)
    if (plan_norm <= 0.).any():
        raise ValueError("惯量安装计划的矩阵范数必须为正")
    difference_norm = np.abs(tensor - reference).sum(-1).max(-1)
    plan_rtol = 1e-5
    plan_bound = plan_rtol * plan_norm
    plan_relative_error = difference_norm / plan_norm
    plan_error_epsilon_units = difference_norm / (epsilon * plan_norm)
    skew = np.abs(tensor - tensor.swapaxes(-1, -2)).max(axis=(-2, -1))
    # 三项矩阵重构的乘加舍入按每体范数界定，预算独立于本次实测残差。
    symmetry_bound = 8. * epsilon * norm
    axes = Rotation.from_quat(coms[..., 3:].reshape(-1, 4)).as_matrix().reshape(tensor.shape)
    principal = axes.swapaxes(-1, -2) @ symmetric @ axes
    diagonal = np.zeros_like(principal)
    diagonal[..., np.arange(3), np.arange(3)] = np.diagonal(principal, axis1=-2, axis2=-1)
    principal_residual = np.abs(principal - diagonal).max(axis=(-2, -1))
    principal_bound = 2e-8 + 5e-5 * np.abs(tensor).max(axis=(-2, -1))
    reconstruction = axes @ diagonal @ axes.swapaxes(-1, -2)
    reconstruction_error = np.abs(reconstruction - symmetric).max(axis=(-2, -1))
    plan_error = np.abs(tensor - reference).max(axis=(-2, -1))
    values = np.linalg.eigvalsh(symmetric)
    rows = []
    for index, name in enumerate(body_names):
        worst = int(np.argmax(plan_error_epsilon_units[:, index]))
        rows.append({"body": name,
            "maximum_skew_kg_m2": float(skew[:, index].max()),
            "maximum_skew_scale_ulps": float((skew / scale_ulp)[:, index].max()),
            "maximum_skew_epsilon_norm_ratio": float((skew / (epsilon * norm))[:, index].max()),
            "maximum_plan_error_kg_m2": float(plan_error[:, index].max()),
            "maximum_plan_error_scale_ulps": float((plan_error / scale_ulp)[:, index].max()),
            "normwise_plan_passed": bool(np.all(difference_norm[:, index] <= plan_bound[:, index])),
            "maximum_plan_difference_infinity_norm_kg_m2": float(difference_norm[:, index].max()),
            "minimum_normwise_plan_bound_kg_m2": float(plan_bound[:, index].min()),
            "maximum_normwise_plan_bound_kg_m2": float(plan_bound[:, index].max()),
            "maximum_relative_plan_error": float(plan_relative_error[:, index].max()),
            "maximum_plan_error_epsilon_units": float(plan_error_epsilon_units[:, index].max()),
            "worst_normwise_environment_id": worst,
            "worst_normwise_error_kg_m2": float(difference_norm[worst, index]),
            "worst_normwise_bound_kg_m2": float(plan_bound[worst, index]),
            "minimum_symmetric_eigenvalue_kg_m2": float(values[:, index].min()),
            "maximum_principal_off_diagonal_kg_m2": float(principal_residual[:, index].max()),
            "maximum_principal_reconstruction_error_kg_m2": float(reconstruction_error[:, index].max())})
    return symmetric, {"raw_dtype": str(inertias.dtype), "machine_epsilon": float(epsilon),
        "roundoff_bound": "8 * float32_epsilon * matrix_infinity_norm_per_body",
        "normwise_plan_comparison": "norm_inf(actual-plan) <= rtol * norm_inf(plan)",
        "normwise_plan_rtol": plan_rtol,
        "normwise_plan_precision_basis": "engineering_relative_precision; epsilon_multiples_are_diagnostic_only",
        "normwise_plan_computation_dtype": "float64",
        "normwise_plan_passed": bool(np.all(difference_norm <= plan_bound)),
        "maximum_plan_difference_infinity_norm_kg_m2": float(difference_norm.max()),
        "minimum_normwise_plan_bound_kg_m2": float(plan_bound.min()),
        "maximum_normwise_plan_bound_kg_m2": float(plan_bound.max()),
        "maximum_relative_plan_error": float(plan_relative_error.max()),
        "maximum_plan_error_epsilon_units": float(plan_error_epsilon_units.max()),
        "roundoff_symmetry_passed": bool(np.all(skew <= symmetry_bound)),
        "principal_axes_passed": bool(np.all(principal_residual <= principal_bound)),
        "maximum_skew_kg_m2": float(skew.max()),
        "maximum_skew_scale_ulps": float((skew / scale_ulp).max()),
        "maximum_skew_epsilon_norm_ratio": float((skew / (epsilon * norm)).max()),
        "maximum_plan_error_kg_m2": float(plan_error.max()),
        "maximum_plan_error_scale_ulps": float((plan_error / scale_ulp).max()),
        "minimum_symmetric_eigenvalue_kg_m2": float(values.min()),
        "maximum_principal_off_diagonal_kg_m2": float(principal_residual.max()),
        "maximum_principal_reconstruction_error_kg_m2": float(reconstruction_error.max()),
        "bodies": rows}


def prepare_reference():
    from pxr import Gf, Usd, UsdGeom
    from university_reproduction.assets import open_stage, rotation, source_layers

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    stage = open_stage(manifest["source"])
    if source_layers(stage) != manifest["source_layers"]:
        raise ValueError("随机化原USD来源与资产清单不同")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    groups = manifest["variants"]["fudan_training_serial"]["mass_merge_groups"]
    members = [member for row in groups.values() for member in row["members"]]
    if len(members) != 27 or set(members) != set(manifest["source_body_mass_properties"]):
        raise ValueError("随机化质量合并归属必须恰好覆盖27个来源刚体")
    transforms = {}
    for retained, group in groups.items():
        target_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(retained))
        for source in group["members"]:
            relative = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(source)) * target_world.GetInverse()
            transforms[source] = {
                "retained_body": Path(retained).name,
                "rotation_source_to_retained": rotation(relative).T.tolist(),
                "translation_source_to_retained_m": list(relative.Transform(Gf.Vec3d(0.))),
            }
    result = {"schema": "shared-source-body-reference-v1", "manifest_sha256": digest(MANIFEST),
              "source_layers": manifest["source_layers"], "reference_time": "USD authored default",
              "source_body_mass_properties": manifest["source_body_mass_properties"],
              "transforms": transforms, "mass_merge_groups": groups,
              "all_configuration_inertial_equivalence": False}
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    return {"path": str(REFERENCE), "sha256": digest(REFERENCE), "sources_verified": True}


def load_reference():
    if digest(REFERENCE) != REFERENCE_SHA256:
        raise ValueError("共同质量随机化参考变换摘要不同")
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if (reference["schema"] != "shared-source-body-reference-v1"
            or digest(MANIFEST) != reference["manifest_sha256"]):
        raise ValueError("共同随机化资产清单或参考版本不同")
    for source in reference["source_layers"]:
        if digest(source["path"]) != source["sha256"]:
            raise ValueError(f"共同随机化原USD层发生变化：{source['path']}")
    return reference


@dataclass(frozen=True)
class InertialPlan:
    arm: str
    body_names: tuple[str, ...]
    masses: object
    coms: object
    inertias: object
    identity: dict


class SharedRandomization:
    def __init__(self, num_envs, seed, base_half_extent_m, device="cpu"):
        import torch
        from policy_switching.training.mit_control import PARAMETER_PRIOR

        if type(num_envs) is not int or num_envs <= 0:
            raise ValueError("共同随机化环境数量必须为正整数")
        self.num_envs, self.seed, self.device = num_envs, int(seed), torch.device(device)
        self._initial_readback_evidence = None
        self.reference = load_reference()
        self.base_half_extent = torch.as_tensor(base_half_extent_m, dtype=torch.float64, device="cpu")
        if (self.base_half_extent.shape != (3,) or not torch.isfinite(self.base_half_extent).all()
                or (self.base_half_extent <= 0.).any()):
            raise ValueError("底盘cooked碰撞几何半尺寸必须为三个正有限长度")
        self.base_com_bound = .2 * self.base_half_extent
        self.source_mass_scales = .8 + .4 * torch.rand(
            (num_envs, 15), generator=self._generator("multi_pose.v2", "mass", "cpu"))
        self.base_com_offsets = (2. * torch.rand((num_envs, 3), dtype=torch.float64,
            generator=self._generator("multi_pose.v2", "base_com", "cpu")) - 1.) * self.base_com_bound
        self.friction = .6 + .8 * torch.rand((num_envs,), device=self.device,
            generator=self._generator("single_pose.v1", "friction", self.device))
        self.effort_limits = (.95 + .05 * torch.rand((num_envs, 6), device=self.device,
            generator=self._generator("single_pose.v1", "effort", self.device))) * torch.tensor(
                NOMINAL_EFFORT, device=self.device)
        generator = torch.Generator(device=self.device).manual_seed(self.seed + 219041)
        for name, key in (("armature", "armature_kg_m2"), ("dry_friction", "dry_friction_nm"),
                          ("viscous_friction", "viscous_friction_nm_s_per_rad")):
            ranges = torch.tensor([PARAMETER_PRIOR[key]["DM8009"]] * 4
                + [PARAMETER_PRIOR[key]["LK9025"]] * 2, device=self.device)
            sample = torch.rand((num_envs, 6), device=self.device, generator=generator)
            setattr(self, name, ranges[:, 0] + sample * (ranges[:, 1] - ranges[:, 0]))
        original_com = self.reference["source_body_mass_properties"]["/wheel_leg_urdf4/base_link"]["center_of_mass_m"]
        self.task_com_local = (torch.tensor(original_com, dtype=torch.float64)
                               + self.base_com_offsets).to(self.device, dtype=torch.float32)
        self.critic_context = torch.cat(((self.source_mass_scales.to(self.device) - 1.) / .2,
            (self.base_com_offsets / self.base_com_bound).to(self.device, dtype=torch.float32),
            torch.zeros((num_envs, 12), device=self.device),
            (self.effort_limits / self.effort_limits.new_tensor(NOMINAL_EFFORT) - .975) / .025,
            ((self.friction - 1.) / .4)[:, None]), dim=-1)
        if self.critic_context.shape != (num_envs, 37) or not torch.isfinite(self.critic_context).all():
            raise ValueError("共同物理上下文必须为有限N×37")
        self.identity = {"schema": "shared-inertial-randomization-v1", "num_envs": num_envs,
            "seed": self.seed, "reference_sha256": REFERENCE_SHA256,
            "mass_factor_body_names": list(ENTITY_NAMES), "base_half_extent_m": self.base_half_extent.tolist(),
            "base_com_bound_m": self.base_com_bound.tolist(),
            "creation_only": True, "dummy_mass_randomized": False,
            "motor_prior": PARAMETER_PRIOR,
            "arrays_sha256": {name: _array_digest(getattr(self, name).detach().cpu().numpy()) for name in (
                "source_mass_scales", "base_com_offsets", "friction", "effort_limits",
                "armature", "dry_friction", "viscous_friction", "critic_context")}}
        raw = json.dumps(self.identity, sort_keys=True, allow_nan=False).encode("utf-8")
        self.shared_parameters_sha256 = hashlib.sha256(raw).hexdigest()

    def _generator(self, prefix, stream, device):
        import torch

        value = int.from_bytes(hashlib.sha256(f"{prefix}|{self.seed}|{stream}".encode()).digest()[:8], "little")
        return torch.Generator(device=device).manual_seed(value & ((1 << 63) - 1))

    def _source_parameters(self, path):
        record = self.reference["source_body_mass_properties"][path]
        name = Path(path).name
        count = self.num_envs
        scale = (self.source_mass_scales[:, ENTITY_NAMES.index(name)].double().numpy()
                 if name in ENTITY_NAMES else np.ones(count, dtype=np.float64))
        mass = float(record["mass_kg"]) * scale
        center = np.broadcast_to(record["center_of_mass_m"], (count, 3)).copy()
        if name == "base_link":
            center += self.base_com_offsets.numpy()
        tensor = np.asarray(record["inertia_body_kg_m2"], dtype=np.float64)[None] * scale[:, None, None]
        return mass, center, tensor

    def plan(self, arm, body_names):
        import torch
        from scipy.spatial.transform import Rotation

        if arm not in ("fudan", "scut"):
            raise ValueError(f"未知共同随机化机构：{arm}")
        names = tuple(body_names)
        source = self.reference["source_body_mass_properties"]
        groups = self.reference["mass_merge_groups"]
        expected = {Path(path).name for path in (groups if arm == "fudan" else source)}
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError("真实后端body名称与对应机构的质量计划不同")
        masses = np.empty((self.num_envs, len(names)), dtype=np.float64)
        centers = np.empty((*masses.shape, 3), dtype=np.float64)
        tensors = np.empty((*masses.shape, 3, 3), dtype=np.float64)
        for column, name in enumerate(names):
            path = f"/wheel_leg_urdf4/{name}"
            if arm == "scut":
                masses[:, column], centers[:, column], tensors[:, column] = self._source_parameters(path)
                continue
            parts = []
            for member in groups[path]["members"]:
                mass, center, tensor = self._source_parameters(member)
                transform = self.reference["transforms"][member]
                if transform["retained_body"] != name:
                    raise ValueError("串联质量归属与参考变换不同")
                matrix = np.asarray(transform["rotation_source_to_retained"], dtype=np.float64)
                translation = np.asarray(transform["translation_source_to_retained_m"], dtype=np.float64)
                converted_center = center @ matrix.T + translation
                converted_tensor = matrix @ tensor @ matrix.T
                parts.append((mass, converted_center, converted_tensor))
            total = sum(part[0] for part in parts)
            center = sum(mass[:, None] * position for mass, position, _ in parts) / total[:, None]
            tensor = np.zeros((self.num_envs, 3, 3), dtype=np.float64)
            for mass, position, intrinsic in parts:
                offset = position - center
                parallel = (offset * offset).sum(axis=-1)[:, None, None] * np.eye(3)
                parallel -= offset[:, :, None] * offset[:, None, :]
                tensor += intrinsic + mass[:, None, None] * parallel
            masses[:, column], centers[:, column], tensors[:, column] = total, center, tensor
        self._check_inertia(tensors)
        eigenvalues, eigenvectors = np.linalg.eigh(tensors)
        negative = np.linalg.det(eigenvectors) < 0.
        eigenvectors[negative, :, -1] *= -1.
        quaternion_xyzw = Rotation.from_matrix(eigenvectors.reshape(-1, 3, 3)).as_quat().reshape(*masses.shape, 4)
        # 完整link惯量作为PhysX输入，主轴四元数只用于完整COM pose初值。
        coms = np.concatenate((centers, quaternion_xyzw), axis=-1)
        column_major = tensors.swapaxes(-1, -2).reshape(*masses.shape, 9)
        arrays = {"masses": torch.tensor(masses, dtype=torch.float32),
                  "coms": torch.tensor(coms, dtype=torch.float32),
                  "inertias": torch.tensor(column_major.copy(), dtype=torch.float32)}
        identity = {"schema": "shared-inertial-plan-v1", "arm": arm, "body_names": list(names),
            "shared_parameters_sha256": self.shared_parameters_sha256, "inertia_frame": "at_COM_expressed_in_link",
            "inertia_storage_order": "column_major",
            "reference_sha256": REFERENCE_SHA256, "arrays_sha256": {
                name: _array_digest(value.numpy()) for name, value in arrays.items()}}
        identity["sha256"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        return InertialPlan(arm, names, **arrays, identity=identity)

    @staticmethod
    def _check_inertia(tensors):
        if not np.isfinite(tensors).all() or not np.allclose(tensors, tensors.swapaxes(-1, -2), atol=1e-12):
            raise ValueError("随机化惯量必须为有限对称矩阵")
        values = np.linalg.eigvalsh(tensors)
        tolerance = np.abs(values[..., -1]) * 1e-5 + 1e-10
        if np.any(values <= 0.) or np.any(values[..., -1] > values[..., :2].sum(-1) + tolerance):
            raise ValueError("随机化惯量正定或三角不等式检查失败")

    def apply(self, view, plan):
        import torch

        self._validate_plan(plan)
        ids = torch.arange(self.num_envs, device="cpu", dtype=torch.int32)
        view.set_masses(plan.masses, ids)
        view.set_coms(plan.coms, ids)
        # PhysX Tensor API接收link坐标下的COM惯量，并据此重新分解主轴。
        view.set_inertias(plan.inertias, ids)
        materials = view.get_material_properties().detach().cpu().clone()
        materials[..., :2] = self.friction.detach().cpu()[:, None, None]
        view.set_material_properties(materials, ids)
        return self.validate(view, plan)

    def _validate_plan(self, plan):
        if (not isinstance(plan, InertialPlan)
                or plan.identity["shared_parameters_sha256"] != self.shared_parameters_sha256
                or plan.masses.shape != (self.num_envs, len(plan.body_names))):
            raise ValueError("随机化安装计划身份或尺寸不同")
        for name in ("masses", "coms", "inertias"):
            if _array_digest(getattr(plan, name).numpy()) != plan.identity["arrays_sha256"][name]:
                raise ValueError("随机化安装计划张量被修改")

    def _save_readback_evidence(self, plan, masses, coms, inertias, materials):
        timestamp = datetime.now(timezone.utc)
        directory = ROOT / "university_reproduction/runs/inertia_readback"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{timestamp.strftime('%Y%m%dT%H%M%S_%fZ')}_{plan.arm}_{uuid4().hex}.npz"
        metadata = {"schema": "actual-physx-inertial-readback-evidence-v1",
            "captured_at_utc": timestamp.isoformat(), "validation_state": "pending",
            "arm": plan.arm, "body_names": list(plan.body_names), "num_envs": self.num_envs,
            "seed": self.seed, "randomization_code_sha256": digest(__file__),
            "inertia_frame": "at_COM_expressed_in_link", "inertia_storage_order": "column_major",
            "com_quaternion_order": "xyzw", "plan_identity": plan.identity,
            "shared_randomization_identity": self.identity}
        arrays = {"actual_masses": masses.numpy(), "actual_coms": coms.numpy(),
            "actual_inertias": inertias.numpy(), "actual_materials": materials.numpy(),
            "planned_masses": plan.masses.numpy(), "planned_coms": plan.coms.numpy(),
            "planned_inertias": plan.inertias.numpy(),
            "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False))}
        # 独占创建保留每次真实回读，所有数值校验均在原始证据保存之后执行。
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        print(f"INERTIA_READBACK_EVIDENCE {path}", flush=True)
        return str(path)

    def validate(self, view, plan, *, capture_evidence=False):
        self._validate_plan(plan)
        masses = view.get_masses().detach().cpu()
        coms = view.get_coms().detach().cpu()
        inertias = view.get_inertias().detach().cpu()
        materials = view.get_material_properties().detach().cpu()
        evidence_path = None
        if self._initial_readback_evidence is None or capture_evidence:
            evidence_path = self._save_readback_evidence(plan, masses, coms, inertias, materials)
            if self._initial_readback_evidence is None:
                self._initial_readback_evidence = evidence_path
        try:
            result = self._validate_readback(plan, masses, coms, inertias, materials)
        except Exception:
            # 失败证据保存完成后保留原异常，物理服务立即终止。
            if evidence_path is None:
                self._save_readback_evidence(plan, masses, coms, inertias, materials)
            raise
        result["readback_evidence_path"] = evidence_path
        result["initial_readback_evidence_path"] = self._initial_readback_evidence
        return result

    def _validate_readback(self, plan, masses, coms, inertias, materials):
        import torch

        if masses.shape != plan.masses.shape or coms.shape != plan.coms.shape or inertias.shape != plan.inertias.shape:
            raise ValueError("PhysX质量、COM或惯量回读形状不同")
        torch.testing.assert_close(masses, plan.masses, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(coms[..., :3], plan.coms[..., :3], atol=1e-7, rtol=0.)
        expected_friction = self.friction.detach().cpu()[:, None, None].expand_as(materials[..., :2])
        torch.testing.assert_close(materials[..., :2], expected_friction, atol=1e-6, rtol=0.)
        if (masses <= 0.).any() or not torch.isfinite(coms).all() or (coms[..., 3:].norm(dim=-1) - 1.).abs().amax() > 5e-5:
            raise ValueError("PhysX回读质量或COM pose无效")
        symmetric, precision = _readback_inertia_metrics(
            inertias.numpy(), coms.numpy(), plan.inertias.numpy(), plan.body_names)
        if not precision["normwise_plan_passed"]:
            raise ValueError("PhysX完整惯量与安装计划的无穷范数误差超出相对精度合同")
        if not precision["roundoff_symmetry_passed"]:
            raise ValueError("PhysX惯量反对称分量超出float32矩阵重构舍入界")
        self._check_inertia(symmetric)
        if not precision["principal_axes_passed"]:
            raise ValueError("PhysX主轴四元数未能对角化实际link坐标惯量")
        return {"passed": True, "plan_sha256": plan.identity["sha256"],
            "shared_parameters_sha256": self.shared_parameters_sha256,
            "body_count": len(plan.body_names), "num_envs": self.num_envs,
            "mass_max_abs_error_kg": float((masses - plan.masses).abs().amax()),
            "com_xyz_max_abs_error_m": float((coms[..., :3] - plan.coms[..., :3]).abs().amax()),
            "inertia_max_abs_error_kg_m2": float((inertias - plan.inertias).abs().amax()),
            "total_mass_kg_min": float(masses.sum(-1).amin()),
            "total_mass_kg_max": float(masses.sum(-1).amax()),
            "principal_frame_off_diagonal_max_kg_m2": precision["maximum_principal_off_diagonal_kg_m2"],
            "readback_precision": precision,
            "principal_axes_check": "complete_link_frame_inertia_tensor"}


def inspect_readback(path):
    source = Path(path).resolve()
    with np.load(source, allow_pickle=False) as evidence:
        metadata = json.loads(str(evidence["metadata_json"]))
        symmetric, precision = _readback_inertia_metrics(evidence["actual_inertias"],
            evidence["actual_coms"], evidence["planned_inertias"], metadata["body_names"])
        SharedRandomization._check_inertia(symmetric)
    report = {"schema": "actual-physx-inertial-precision-analysis-v1", "source": str(source),
        "source_sha256": digest(source), "num_envs": metadata["num_envs"], "arm": metadata["arm"],
        "positive_definite_and_triangle_passed": True, "precision": precision}
    output = source.with_name(f"{source.stem}_analysis_{uuid4().hex}.json")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return {"analysis_path": str(output), **report}


def verify_static():
    import torch

    half_extent = [.24870000034570694, .2991499900817871, .09599550068378449]
    randomization = SharedRandomization(64, 20261124, half_extent, "cpu")
    serial_names = tuple(Path(path).name for path in randomization.reference["mass_merge_groups"])
    closed_names = tuple(Path(path).name for path in randomization.reference["source_body_mass_properties"])
    serial, closed = randomization.plan("fudan", serial_names), randomization.plan("scut", closed_names)
    torch.testing.assert_close(serial.masses.sum(-1), closed.masses.sum(-1), atol=3e-6, rtol=0.)
    if serial.identity["shared_parameters_sha256"] != closed.identity["shared_parameters_sha256"]:
        raise ValueError("两机构的源随机因子身份不同")
    factors = randomization.source_mass_scales
    if (factors < .8).any() or (factors > 1.2).any():
        raise ValueError("源构件质量随机化越界")
    # 每组原始构件换至所属保留刚体坐标，独立核对质量一阶矩和惯量二阶矩。
    reference = load_reference()
    full_mass = closed.masses.double().numpy()
    full_center = closed.coms[..., :3].double().numpy()
    full_inertia = closed.inertias.double().numpy().reshape(64, 27, 3, 3).swapaxes(-1, -2)
    serial_mass = serial.masses.double().numpy()
    serial_center = serial.coms[..., :3].double().numpy()
    serial_inertia = serial.inertias.double().numpy().reshape(64, 7, 3, 3).swapaxes(-1, -2)
    errors = []
    for column, retained in enumerate(serial_names):
        path = f"/wheel_leg_urdf4/{retained}"
        members = reference["mass_merge_groups"][path]["members"]
        total = np.zeros(64)
        first = np.zeros((64, 3))
        origin_inertia = np.zeros((64, 3, 3))
        for member in members:
            source_column = closed_names.index(Path(member).name)
            conversion = reference["transforms"][member]
            rotation = np.asarray(conversion["rotation_source_to_retained"])
            translation = np.asarray(conversion["translation_source_to_retained_m"])
            center = full_center[:, source_column] @ rotation.T + translation
            tensor = rotation @ full_inertia[:, source_column] @ rotation.T
            mass = full_mass[:, source_column]
            total += mass
            first += mass[:, None] * center
            offset_tensor = (center * center).sum(-1)[:, None, None] * np.eye(3) - center[:, :, None] * center[:, None, :]
            origin_inertia += tensor + mass[:, None, None] * offset_tensor
        center = serial_center[:, column]
        mass = serial_mass[:, column]
        equivalent_origin = serial_inertia[:, column] + mass[:, None, None] * (
            (center * center).sum(-1)[:, None, None] * np.eye(3) - center[:, :, None] * center[:, None, :])
        errors.append({"body": retained, "mass_error_kg": float(np.abs(mass - total).max()),
            "first_moment_error_kg_m": float(np.abs(mass[:, None] * center - first).max()),
            "second_moment_error_kg_m2": float(np.abs(equivalent_origin - origin_inertia).max())})
    maximum = {key: max(row[key] for row in errors) for key in (
        "mass_error_kg", "first_moment_error_kg_m", "second_moment_error_kg_m2")}
    if any(value > 3e-6 for value in maximum.values()):
        raise ValueError(f"随机化串联质量合并矩检查失败：{maximum}")
    return {"static_real_asset_plan_passed": True, "num_envs": 64,
            "source_body_count": 27, "serial_body_count": 7,
            "factor_min": float(factors.amin()), "factor_max": float(factors.amax()),
            "critic_context_shape": list(randomization.critic_context.shape),
            "maximum_moment_errors": maximum,
            "shared_parameters_sha256": randomization.shared_parameters_sha256,
            "physical_readback_performed": False, "real_training_started": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-reference", action="store_true")
    mode.add_argument("--inspect-readback", type=Path)
    args = parser.parse_args()
    result = (prepare_reference() if args.prepare_reference else inspect_readback(args.inspect_readback)
              if args.inspect_readback else verify_static())
    print(json.dumps(result,
                     ensure_ascii=False, indent=2, allow_nan=False))
