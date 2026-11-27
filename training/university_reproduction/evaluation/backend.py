from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import traceback

import torch

from policy_switching.contracts import digest, write_json
from university_reproduction.common.backend import SharedPhysicsBackend
from university_reproduction.common.physics_contract import (
    contract_for_diagnostic, contract_for_recovery, default_physics_contract,
)
from university_reproduction.recovery.backend import RecoveryPhysicsBackend


PEAKS = ("maximum_knee_limit_excess_rad", "maximum_body_linear_speed_m_s",
         "maximum_body_angular_speed_rad_s", "maximum_joint_speed_rad_s")


class EvaluationEvidence:
    def initialize_evidence(self):
        self.evaluation_live = torch.ones(self.count, dtype=torch.bool, device=self.device)
        self.evaluation_terminal = {}
        self.evaluation_fault_seen = torch.zeros_like(self.evaluation_live)
        self._clear_control_evidence()

    def _clear_control_evidence(self):
        self.evaluation_loop = torch.zeros(self.count, device=self.device)
        self.evaluation_minimum = torch.full((self.count,), torch.inf, device=self.device)
        self.evaluation_peaks = {name: torch.zeros(self.count, device=self.device) for name in PEAKS}
        self.evaluation_saturation = torch.zeros(self.count, device=self.device)

    def _guard(self, before, inputs):
        failures, loop, minimum, peaks = super()._guard(before, inputs)
        self.evaluation_loop = torch.maximum(self.evaluation_loop, loop)
        self.evaluation_minimum = torch.minimum(self.evaluation_minimum, minimum)
        for name, value in peaks.items():
            self.evaluation_peaks[name] = torch.maximum(self.evaluation_peaks[name], value)
        self.evaluation_saturation += (inputs["limited_effort_nm"].abs()
            >= inputs["effort_limits_nm"] - 1e-5).float().mean(-1) / 4.
        failed = torch.stack(tuple(failures.values())).any(0)
        fresh = failed & self.evaluation_live & ~self.evaluation_fault_seen
        ids = fresh.nonzero().flatten()
        if len(ids):
            # 这里仍是触发保护的真实子步；父类step随后可能隔离闭链环境。
            event = {"schema": "FourPolicyEvaluationFirstFailureV1",
                     "control_step": self.control_steps + 1, "physics_step": self.physics_steps,
                     "substep": (self.physics_steps - 1) % 4 + 1,
                     "environment_ids": ids.cpu(), "saved_before_isolation": True,
                     "environment_origins_w": self.origins[ids].detach().cpu(),
                     "task_com_local": self._task_com_local[ids].detach().cpu(),
                     "joint_names": self.joint_names, "body_names": self.body_names,
                     "physics": self._event_state(self._physics_values(), ids),
                     "failures": {key: value[ids].cpu() for key, value in failures.items()},
                     "inputs": {key: value[ids].detach().cpu() for key, value in inputs.items()},
                     "loop_error_m": loop[ids].cpu(), "minimum_height_m": minimum[ids].cpu(),
                     "peaks": {key: value[ids].cpu() for key, value in peaks.items()}}
            path = self.run_dir / f"evaluation_fault_{self.physics_steps:08d}.pt"
            with path.open("xb") as stream:
                torch.save(event, stream)
            seal = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path),
                    "control_step": self.control_steps + 1, "physics_step": self.physics_steps,
                    "saved_before_isolation": True}
            for row, environment in enumerate(ids.tolist()):
                self.evaluation_terminal[environment] = {
                    **seal, "row": row,
                    "reasons": [key for key, value in event["failures"].items() if bool(value[row])]}
            self.evaluation_fault_seen |= fresh
            # 终点画面只需根姿态和真实任务COM，不在断链现场调用f/J。
            from wheelleg_dreamwaq.schemas.frames import (
                quat_rotate_wxyz, projected_gravity_from_quaternion, transform_usd_vector_to_control,
            )

            q = self.robot.data.root_link_quat_w[ids]
            offset = quat_rotate_wxyz(q, self._task_com_local[ids])
            height = (self.robot.data.root_link_pos_w[ids] + offset)[:, 2] - self.origins[ids, 2]
            gravity = transform_usd_vector_to_control(projected_gravity_from_quaternion(q))
            tilt = torch.acos((-gravity[:, 2]).clamp(-1., 1.))
            if not torch.isfinite(height).all() or not torch.isfinite(tilt).all():
                raise FloatingPointError("已封存物理故障现场的根状态派生量非有限")
            for row, environment in enumerate(ids.tolist()):
                self.evaluation_terminal[environment].update(
                    height_m=float(height[row]), tilt_rad=float(tilt[row]))
        return failures, loop, minimum, peaks

    def step(self, action):
        self._clear_control_evidence()
        return super().step(action)

    def measurements(self):
        state = self.state()
        forces = self.contact_forces[..., 2].clamp_min(0.)
        wheel = forces[:, self.wheel_body_ids] >= 1.
        nonwheel = forces[:, self.nonwheel_body_ids].sum(-1) / self.weight
        tilt = torch.acos((-state["projected_gravity"][:, 2]).clamp(-1., 1.))
        ready = ((state["height"] - .20).abs() <= .02) & (tilt <= torch.pi / 18.)
        ready &= (state["task_com_velocity_w"][:, :2].norm(dim=-1) <= .1)
        ready &= (state["angular_velocity"].norm(dim=-1) <= .5)
        ready &= wheel.all(-1) & (nonwheel <= .05)
        q = self.robot.data.root_link_quat_w
        heading = torch.atan2(-(1. - 2. * (q[:, 1].square() + q[:, 3].square())),
                              -2. * (q[:, 2] * q[:, 1] - q[:, 0] * q[:, 3]))
        return state, {"height_m": state["height"], "tilt_rad": tilt,
                       "linear_velocity": state["linear_velocity"],
                       "world_linear_velocity": state["task_com_velocity_w"],
                       "angular_velocity": state["angular_velocity"],
                       "root_position_w": state["task_com_position_w"], "heading_rad": heading,
                       "wheel_support": wheel, "nonwheel_weight_fraction": nonwheel,
                       "ready": ready}


class WalkingEvaluationBackend(EvaluationEvidence, SharedPhysicsBackend):
    pass


class RecoveryEvaluationBackend(EvaluationEvidence, RecoveryPhysicsBackend):
    pass


def _canonical(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _equal(actual, expected, label):
    if _canonical(actual) != _canonical(expected):
        raise ValueError(f"评测运行态与训练来源不一致：{label}")


def _static_inertial(value):
    return {key: item for key, item in value.items()
            if key not in ("shared_parameters_sha256", "arrays_sha256", "sha256")}


def _static_action(value):
    result = deepcopy(value)
    for key in ("action_reference_rad", "observation_reference_rad", "task", "nominal_reference_source",
                "nominal_inverse_initialization_only"):
        result.pop(key, None)
    for key in ("reference_rad", "version"):
        result["action_schema"].pop(key)
    return result


def _geometry_binding(actual, expected):
    current, historical = deepcopy(actual), deepcopy(expected)
    current.pop("sha256")
    historical.pop("sha256")
    _equal(len(current["colliders"]), len(historical["colliders"]), "碰撞体数量")
    hash_equal = []
    for index, (row, original) in enumerate(zip(current["colliders"], historical["colliders"])):
        hash_equal.append(row.pop("vertices_link_sha256") == original.pop("vertices_link_sha256"))
        for key in ("minimum_link_m", "maximum_link_m"):
            # cooked顶点经世界坐标消去后的末位舍入会改变字节摘要。
            torch.testing.assert_close(torch.tensor(row.pop(key), dtype=torch.float64),
                torch.tensor(original.pop(key), dtype=torch.float64), atol=1e-9, rtol=0.,
                msg=f"训练与运行碰撞体{index}.{key}不同")
    _equal(current, historical, "刚体、闭链锚点与碰撞体结构")
    return {"training_geometry_sha256": expected["sha256"], "runtime_geometry_sha256": actual["sha256"],
            "collider_vertex_hashes_exact": hash_equal, "bounds_absolute_tolerance_m": 1e-9,
            "same_asset_sha256_required": True, "structure_and_bounds_match": True}


def _observation_binding(source):
    from policy_switching.training.sources import WORKSPACE_PROFILE, use_training_sources

    use_training_sources({"source_profile": WORKSPACE_PROFILE})
    if source["task"] == "walking":
        actual = {"input_dim": 125, "frame_dim": 25, "history_length": 5,
                  "layout": "frame_major", "cenet_velocity_source": "same_checkpoint"}
        _equal(actual, source["observation_contract"], "行走观测布局")
        return actual
    from recovery.contracts import RecoveryContractV2

    runtime = RecoveryContractV2()
    keys = ("actor_frame_dim", "actor_input_dim", "history_length", "history_layout",
            "angular_velocity_scale", "angular_velocity_clip", "projected_gravity_clip",
            "leg_position_scale", "leg_position_clip", "joint_velocity_scale", "joint_velocity_clip",
            "preserve_raw_previous_action")
    actual = {key: getattr(runtime, key) for key in keys}
    _equal(actual, {key: source["observation_contract"][key] for key in keys}, "起身观测布局与归一化")
    return actual


def bind_runtime_sources(runtime, case):
    _equal(runtime["arm"], case["arm"], "评测机构")
    _equal(runtime["num_envs"], case["num_envs"], "评测环境数")
    _equal(runtime["physics_seed"], case["seed"], "评测随机源")
    _equal(runtime["solver"]["solver"], case["solver"], "评测真实求解器")
    expected_tasks = {"walking", "recovery"} if case["task"] == "switch" else {case["task"]}
    if set(case["sources"]) != expected_tasks:
        raise ValueError("评测任务所需来源集合不一致")
    primary_task = "walking" if case["task"] == "walking" else "recovery"
    bindings = {}
    for task, source in case["sources"].items():
        expected = source["training_backend_identity"]
        for key in ("arm", "physics_dt", "dt", "decimation", "asset_manifest_sha256",
                    "pace_contract", "height_reference", "velocity_frame", "transmission_geometry", "standing_bank"):
            _equal(runtime[key], expected[key], f"{task}.{key}")
        _equal(runtime["asset"]["sha256"], expected["asset"]["sha256"], f"{task}.asset_sha256")
        geometry = _geometry_binding(runtime["geometry"], expected["geometry"])
        _equal(_static_inertial(runtime["inertial_plan"]), _static_inertial(expected["inertial_plan"]),
               f"{task}.inertial_static_contract")
        _equal(_static_action(runtime["action_contract"]), _static_action(source["action_contract"]),
               f"{task}.action_coordinate_contract")
        torch.testing.assert_close(torch.tensor(runtime["action_contract"]["observation_reference_rad"]),
            torch.tensor(source["action_contract"]["observation_reference_rad"]),
            atol=1e-6, rtol=0.)
        if task == primary_task:
            _equal(runtime["action_contract"]["action_schema"]["version"],
                   source["action_contract"]["action_schema"]["version"], f"{task}.action_schema")
            torch.testing.assert_close(torch.tensor(runtime["action_contract"]["action_reference_rad"]),
                torch.tensor(source["action_reference_rad"]), atol=1e-6, rtol=0.)
        training_solver = source["training_solver_readback"]
        for key in ("position_iterations", "velocity_iterations"):
            _equal(runtime["solver"][key], training_solver[key], f"{task}.solver_{key}")
        if source["training_solver"] != case["solver"] and not (
                case["arm"] == "scut" and task == "walking" and case["solver"] == "TGS"
                and case["task"] in ("walking", "switch")):
            raise ValueError("未经预定的求解器迁移")
        bindings[task] = {"training_identity_sha256": source["training_identity_sha256"],
            "training_solver": source["training_solver"], "runtime_solver": runtime["solver"],
            "solver_transfer": source["training_solver"] != case["solver"],
            "action_reference_rad": source["action_reference_rad"],
            "observation": _observation_binding(source), "geometry": geometry, "static_contracts_match": True}
    return {"sources": bindings, "backend_reference_task": primary_task,
            "backend_action_reference_rad": runtime["action_contract"]["action_reference_rad"],
            "new_random_instance": {"num_envs": runtime["num_envs"], "seed": runtime["physics_seed"],
                "inertial_plan": runtime["inertial_plan"]}, "runtime_physics_contract": runtime["physics_contract"]}


def create_backend(case, device, output):
    arm, task = case["arm"], case["task"]
    if arm == "scut":
        physics = contract_for_recovery("scut") if case["solver"] == "TGS" else contract_for_diagnostic()
    else:
        physics = default_physics_contract()
    if physics["solver"] != case["solver"]:
        raise ValueError("评测求解器与机构不一致")
    args = (arm, case["num_envs"], device, case["seed"], Path(output) / "physics")
    if task == "walking":
        backend = WalkingEvaluationBackend(*args, physics_contract=physics)
        initial = backend.initial_pose_validation
    else:
        config = case["sources"]["recovery"]["config"]
        pose_bank = config["legacy"]["multi_pose"]["bank_path"]
        backend = RecoveryEvaluationBackend(*args, pose_bank=pose_bank, physics_contract=physics)
        initial = backend.initial_recovery_pose_validation
    try:
        backend.initialize_evidence()
        if initial.get("strict_passed") is not True:
            raise ValueError("评测初始物理状态未通过严格核验")
        source_task = "walking" if task == "walking" else "recovery"
        source = case["sources"][source_task]
        metadata = backend.metadata()
        torch.testing.assert_close(backend.action_reference_rad,
            torch.tensor(metadata["action_contract"]["action_reference_rad"], device=backend.device),
            atol=1e-6, rtol=0.)
        torch.testing.assert_close(backend.observation_reference_rad,
            torch.tensor(metadata["action_contract"]["observation_reference_rad"], device=backend.device),
            atol=1e-6, rtol=0.)
        binding = bind_runtime_sources(metadata, case)
        audit = backend.audit()
        write_json(Path(output) / "backend.json", {"metadata": backend.metadata(),
                   "initial_validation": initial, "initial_audit": audit,
                   "training_solver": source["training_solver"], "evaluation_solver": case["solver"],
                   "solver_transfer": source["training_solver"] != case["solver"],
                   "source_runtime_binding": binding,
                   "post_failure_isolation_only": arm == "scut", "gate_observations": "truth"})
    except BaseException as error:
        traceback.clear_frames(error.__traceback__)
        try:
            backend.close()
        except BaseException as cleanup_error:
            error.add_note(f"评测后端来源核验失败后的清理失败：{type(cleanup_error).__name__}: {cleanup_error}")
        raise
    return backend
