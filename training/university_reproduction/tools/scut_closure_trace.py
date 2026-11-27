from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import MethodType
import traceback

import torch

from university_reproduction.tools.acceleration_trace import cpu, rng_digest, seal, write_json


FOCUS = 6610
LAST_PHYSICS_STEP = 223


class DiagnosticBoundaryReached(RuntimeError):
    pass


def compare_tree(actual, expected, name="root"):
    if torch.is_tensor(expected):
        if (not torch.is_tensor(actual) or actual.dtype != expected.dtype or actual.shape != expected.shape
                or not torch.equal(actual, expected)):
            raise ValueError("复现Tensor与来源不同：" + name)
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError("复现字段与来源不同：" + name)
        for key, value in expected.items():
            compare_tree(actual[key], value, name + "/" + str(key))
    elif isinstance(expected, (tuple, list)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise ValueError("复现序列与来源不同：" + name)
        for index, value in enumerate(expected):
            compare_tree(actual[index], value, name + "/" + str(index))
    elif actual != expected:
        raise ValueError("复现数值与来源不同：" + name)


class SCUTClosureTrace:
    def __init__(self, output, source_manifest, source_metadata):
        self.output = Path(output)
        self.output.mkdir()
        self.source_manifest, self.source_metadata = source_manifest, source_metadata
        self.direct = self.runner = None
        self.pending = None
        self.rows, self.resets, self.updates, self.rng_checks = [], [], [], []
        self.restore_methods = []
        self.counts = {key: 0 for key in ("compute", "guard", "reset", "update")}
        self.observer_errors = []

    def observed(self, label, operation):
        before = rng_digest()
        try:
            result = operation()
            after = rng_digest()
            if before != after:
                raise RuntimeError("闭链观察器改变随机源：" + label)
            self.rng_checks.append({"label": label, "before": before, "after": after})
            return result
        except BaseException as error:
            self.observer_errors.append({"label": label, "error": type(error).__name__,
                                         "message": str(error), "traceback": traceback.format_exc()})
            raise

    def physics_state(self):
        backend = self.direct.backend
        return cpu(backend._event_state(backend._physics_values(), self.focus_ids))

    def pace_state(self):
        response = self.direct.backend.response
        names = ("primed", "steps", "wheel_state", "last_delayed_targets", "last_quantized_targets",
                 "last_mit_effort", "computed_effort", "target_clipped")
        return {"pointer": response.pointer, "history": cpu(response.history[:, FOCUS]),
                **{name: cpu(getattr(response, name)[FOCUS]) for name in names}}

    def before_compute(self, targets, position, velocity):
        backend = self.direct.backend
        if self.pending is not None:
            raise RuntimeError("前一真实子步缺少guard记录")
        if backend.physics_steps >= LAST_PHYSICS_STEP:
            raise DiagnosticBoundaryReached("闭链诊断达到223物理子步边界")
        data = backend.robot.data
        if (not torch.equal(position, data.joint_pos[:, backend.active_ids])
                or not torch.equal(velocity, data.joint_vel[:, backend.active_ids])):
            raise ValueError("PACE实际反馈与PhysX主动轴不同")
        self.pending = {"physics_step": backend.physics_steps + 1,
            "current_control_step": backend.control_steps + 1,
            "substep_in_control": backend.physics_steps % 4 + 1,
            "simulation_time_before_s": float(backend.sim.current_time),
            "before": self.physics_state(), "pace_before": self.pace_state(),
            "compute_input": cpu({"targets": targets[FOCUS], "position": position[FOCUS],
                                  "velocity": velocity[FOCUS]}),
            "episode_steps_before": cpu(self.direct.episode_length_buf[FOCUS]),
            "pose_id_before": cpu(self.direct.pose_ids[FOCUS])}

    def after_compute(self, result):
        self.pending.update(pace_after=self.pace_state(), compute_output=cpu(result[FOCUS]))

    def before_guard(self, inputs):
        backend = self.direct.backend
        if self.pending is None or self.pending["physics_step"] != backend.physics_steps:
            raise ValueError("PACE与真实guard物理时钟不同")
        data = backend.robot.data
        loops = backend.geometry.loop_errors(data.body_link_pos_w, data.body_link_quat_w)
        self.pending.update(after=self.physics_state(),
            interval_input=cpu({name: value[FOCUS] for name, value in inputs.items()}),
            simulation_time_after_s=float(backend.sim.current_time),
            global_maximum_loop_error_m=float(loops.amax()),
            global_environments_above_5mm=int((loops.amax(-1) > .005).sum()))
        self.rows.append(self.pending)
        self.pending = None

    def attach_environment(self, direct):
        self.direct = direct
        backend = direct.backend
        if (direct.num_envs != 8192 or direct.comparison_config["arm"] != "scut"
                or backend.record_guard_events or len(backend.body_names) != 27
                or len(backend.joint_names) != 26):
            raise ValueError("闭链观察要求原8192环境、SCUT27刚体26关节train合同")
        metadata = direct.metadata()
        if metadata["parameters_sha256"] != self.source_metadata["parameters_sha256"]:
            raise ValueError("真实随机物理参数摘要与正式来源不同")
        self.focus_ids = torch.tensor([FOCUS], device=backend.device, dtype=torch.long)
        from pxr import Usd, UsdPhysics

        root = "/World/envs/env_" + str(FOCUS) + "/Robot"
        joints = []
        for prim in Usd.PrimRange(backend.sim.stage.GetPrimAtPath(root)):
            if prim.IsA(UsdPhysics.SphericalJoint):
                joint = UsdPhysics.Joint(prim)
                joints.append({"path": str(prim.GetPath()), "enabled": joint.GetJointEnabledAttr().Get(),
                    "exclude_from_articulation": joint.GetExcludeFromArticulationAttr().Get(),
                    "body0": [str(v) for v in joint.GetBody0Rel().GetTargets()],
                    "body1": [str(v) for v in joint.GetBody1Rel().GetTargets()],
                    "local_position0_m": list(joint.GetLocalPos0Attr().Get()),
                    "local_position1_m": list(joint.GetLocalPos1Attr().Get()),
                    "break_force_n": str(joint.GetBreakForceAttr().Get()),
                    "break_torque_nm": str(joint.GetBreakTorqueAttr().Get())})
        if len(joints) != 4 or any(not row["enabled"] for row in joints):
            raise ValueError("观察环境球闭合关节数量或启用状态不同")
        write_json(self.output / "layout.json", {"schema": "SCUTClosureTraceLayoutV1",
            "focus_environment": FOCUS, "num_envs": direct.num_envs, "maximum_physics_steps": LAST_PHYSICS_STEP,
            "joint_names": backend.joint_names, "body_names": backend.body_names,
            "actual_axis_names": backend.active_names, "active_indices": list(backend.active_ids),
            "geometry": backend.geometry.identity, "focus_spherical_joints_authored_usd": joints,
            "parameters_sha256": metadata["parameters_sha256"], "physics_dt_s": backend.physics_dt,
            "production_solver_readback": backend._solver_readback,
            "pace_coefficients": cpu({key: getattr(backend.response, key) for key in
                ("wheel_a", "wheel_b", "wheel_c", "delay_s", "delay_steps", "alpha")}),
            "body_velocity_semantics": "world_COM_linear_XYZ_and_angular_XYZ",
            "contacts_semantics": "world_net_contact_force_XYZ_per_body",
            "runtime_constraint_impulses": "unavailable",
            "solver_intervention": "unavailable_in_baseline_entry; no_runtime_property_mutation",
            "production_record_guard_events": backend.record_guard_events})
        original_compute, original_guard, original_reset = backend.response.compute, backend._guard, direct.reset_to_pose_ids
        self.restore_methods.extend(((backend.response, "compute", original_compute),
                                     (backend, "_guard", original_guard), (direct, "reset_to_pose_ids", original_reset)))

        def compute(owner, targets, position, velocity):
            self.observed("compute_before", lambda: self.before_compute(targets, position, velocity))
            self.counts["compute"] += 1
            result = original_compute(targets, position, velocity)
            self.observed("compute_after", lambda: self.after_compute(result))
            return result

        def guard(owner, before, inputs):
            observation_error = None
            try:
                self.observed("guard_before", lambda: self.before_guard(inputs))
            except BaseException as error:
                observation_error = error
            self.counts["guard"] += 1
            try:
                result = original_guard(before, inputs)
            except BaseException as error:
                if observation_error is not None:
                    error.add_note("闭链观察记录失败：" + repr(observation_error))
                raise
            if observation_error is not None:
                raise observation_error
            if backend.physics_steps >= LAST_PHYSICS_STEP:
                raise DiagnosticBoundaryReached("闭链诊断完成223真实物理子步，原保护未触发")
            return result

        def reset(owner, ids, pose_ids):
            generation = cpu(backend._reset_generation[ids])
            self.counts["reset"] += 1
            result = original_reset(ids, pose_ids)

            def capture():
                selected = ids == FOCUS
                self.resets.append({"physics_step": backend.physics_steps, "control_step": backend.control_steps,
                    "environment_ids": cpu(ids), "pose_ids": cpu(pose_ids),
                    "generation_before": generation, "generation_after": cpu(backend._reset_generation[ids]),
                    "focus_reset": bool(selected.any()),
                    "focus_state_after": self.physics_state() if bool(selected.any()) else None})

            self.observed("reset_after", capture)
            return result

        backend.response.compute = MethodType(compute, backend.response)
        backend._guard = MethodType(guard, backend)
        direct.reset_to_pose_ids = MethodType(reset, direct)

    def attach_runner(self, runner):
        from university_reproduction.recovery.worker import model_digest

        self.runner = runner
        initial = model_digest(runner.policy)
        if initial != self.source_manifest["initial_model_sha256"]:
            raise ValueError("原Actor/Critic/标准差初始化摘要不同")
        write_json(self.output / "initial_model.json", {"initial_model_sha256": initial})
        original = runner.algorithm.update
        self.restore_methods.append((runner.algorithm, "update", original))

        def update(owner):
            result = original()

            def capture():
                self.counts["update"] += 1
                self.updates.append({"completed_updates": runner.completed_updates + 1,
                    "losses": cpu(result), "model_sha256": model_digest(runner.policy),
                    "physics_step": self.direct.backend.physics_steps,
                    "control_step": self.direct.backend.control_steps})

            self.observed("ppo_update_after", capture)
            return result

        runner.algorithm.update = MethodType(update, runner.algorithm)

    def detach(self):
        for owner, name, method in reversed(self.restore_methods):
            setattr(owner, name, method)

    def save(self):
        path = self.output / "physics_steps.pt"
        with path.open("xb") as stream:
            torch.save({"schema": "SCUTClosureTraceV1", "rows": self.rows, "reset_events": self.resets,
                        "pending_incomplete_interval": self.pending}, stream)
        write_json(self.output / "ppo_updates.json", self.updates)
        outputs = [path, self.output / "ppo_updates.json", self.output / "layout.json"]
        write_json(self.output / "observer.json", {"call_counts": self.counts, "rng_checks": self.rng_checks,
            "observer_errors": self.observer_errors, "recorded_physics_steps": len(self.rows),
            "files": [seal(path) for path in outputs if path.exists()]})


@contextmanager
def observe_worker(trace):
    from policy_switching.training.sources import WORKSPACE_PROFILE, use_training_sources

    use_training_sources({"source_profile": WORKSPACE_PROFILE})
    from recovery.ppo_runner import RecoveryPPORunner
    from university_reproduction.recovery.environment import ComparisonRecoveryEnvironment

    environment_init, runner_init = ComparisonRecoveryEnvironment.__init__, RecoveryPPORunner.__init__

    def environment(direct, *args, **kwargs):
        environment_init(direct, *args, **kwargs)
        trace.observed("environment_attach", lambda: trace.attach_environment(direct))

    def runner(current, *args, **kwargs):
        runner_init(current, *args, **kwargs)
        trace.observed("runner_attach", lambda: trace.attach_runner(current))

    ComparisonRecoveryEnvironment.__init__, RecoveryPPORunner.__init__ = environment, runner
    try:
        yield trace
    finally:
        ComparisonRecoveryEnvironment.__init__, RecoveryPPORunner.__init__ = environment_init, runner_init
        trace.detach()
