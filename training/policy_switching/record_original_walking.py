import argparse
import copy
import json
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .contracts import DT, JOINTS, NOMINAL_EFFORT, ROOT, SCHEDULE, WALKING_RUN, check_limits, digest, write_json


ACTOR_SHA256 = "c061c3ddb0a0b83d72b1325a64f7f2fa2ddaea10671646d6c7af0b62b6f5bbc1"
NUM_ENVS = 8
SEED = 2026112207
STAND_SECONDS = 4.
STEPS = round((STAND_SECONDS + SCHEDULE[-1][0]) / DT)


def scheduled_command(step):
    result = np.tile([0., 0., .2], (NUM_ENVS, 1)).astype(np.float32)
    age = step - round(STAND_SECONDS / DT)
    if age >= 0:
        target = next((value for end, value in SCHEDULE if age * DT < end), SCHEDULE[-1][1])
        result += min((age + 1) / 50., 1.) * (np.asarray(target, dtype=np.float32) - result)
    return result


def validate_metadata(saved, actual, config):
    allowed = []
    random_fields = {"environment_leg_reference", "wheel_friction", "kp_scale", "kd_scale",
                     "effort_limit_scale", "realized_effort_limit", "realized_stiffness",
                     "realized_damping", "reference_sampling"}
    variable_ranges = {"effort_limit_range_nm", "software_stiffness_range", "software_damping_range"}

    def permitted(path):
        return (path in ("num_envs", "task_signature", "runtime", "physics.material_properties",
                         "physics.serial_geometry_check.max_wheel_axis_error_m")
                or path.endswith(".checked_environments")
                or path.startswith("physics.asset_readback.native_unbounded_encoding.") and path.endswith("_pair_count")
                or path.startswith("physics.randomization.") and path.split(".")[2] in random_fields
                or path.startswith("physics.control_readback.") and path.split(".")[-1] in variable_ranges
                or path.startswith(("physics.actuators.legs.", "physics.actuators.wheels."))
                and path.split(".")[-1] in ("stiffness", "damping", "effort_limit"))

    def compare(a, b, path=""):
        if a == b:
            return
        if permitted(path):
            allowed.append(path)
            return
        if isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b):
            for key in a:
                compare(a[key], b[key], f"{path}.{key}" if path else key)
            return
        raise ValueError(f"原训练物理诊断存在未允许的训练差异：{path}")

    compare(copy.deepcopy(saved), actual)
    physics = actual["physics"]
    if actual["num_envs"] != NUM_ENVS or physics["solver"]["solver"] != "PGS":
        raise ValueError("原训练诊断环境数量或求解器不同")
    for name in ("geometry", "control_readback", "asset_readback", "serial_geometry_check", "solver"):
        if physics[name]["checked_environments"] != NUM_ENVS:
            raise ValueError(f"原训练物理审计数量异常：{name}")
    serial = physics["serial_geometry_check"]
    if serial["max_wheel_axis_error_m"] > serial["tolerance_m"]:
        raise ValueError("串联运动学检查未通过")
    counts = physics["asset_readback"]["native_unbounded_encoding"]
    old_counts = saved["physics"]["asset_readback"]["native_unbounded_encoding"]
    for key in counts:
        if key.endswith("_pair_count") and counts[key] * saved["num_envs"] != old_counts[key] * NUM_ENVS:
            raise ValueError(f"无界关节计数不符：{key}")
    randomization = physics["randomization"]
    for key, profile_key in (("wheel_friction", "friction_range"), ("kp_scale", "kp_scale_range"),
                             ("kd_scale", "kd_scale_range"), ("effort_limit_scale", "effort_limit_scale_range")):
        low, high = randomization["profile"][profile_key]
        values = np.asarray(randomization[key])
        if (values.shape[0] != NUM_ENVS or not np.isfinite(values).all()
                or (values < low - 1e-6).any() or (values > high + 1e-6).any()):
            raise ValueError(f"训练分布随机化参数越界：{key}")
    references = np.asarray(randomization["environment_leg_reference"])
    offsets = references - np.asarray(config["leg_reference"])
    low, high = randomization["profile"]["leg_reference_offset_range_rad"]
    if (references.shape != (NUM_ENVS, 4) or not np.isfinite(references).all()
            or (offsets < low - 1e-6).any() or (offsets > high + 1e-6).any()):
        raise ValueError("实际随机参考角越界")
    if (randomization["reference_sampling"]["accepted_count"] != NUM_ENVS
            or not physics["control_readback"]["native_pd_zero_verified"]):
        raise ValueError("随机参考角或PACE原生PD审计异常")
    return allowed


def main():
    parser = argparse.ArgumentParser(description="原行走训练物理下的24秒连续诊断录像")
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.enable_cameras:
        raise ValueError("录像需要--enable_cameras")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("请使用独立空目录保留本次连续诊断产物")
    from .resources import isaac_resources

    write_json(output / "resource_preflight.json", isaac_resources())
    project = ROOT / "dreamwaq_supermimic_official"
    config_path = project / "configs/serial_position_pace_real_ppo_8192.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    resolved_path = WALKING_RUN / "resolved_config.json"
    if config != json.loads(resolved_path.read_text(encoding="utf-8")):
        raise ValueError("原行走配置与训练resolved配置不同")
    actor_path = WALKING_RUN / "export_final/actor.ts"
    if digest(actor_path) != ACTOR_SHA256:
        raise ValueError("原行走Actor摘要不同")
    saved_path = WALKING_RUN / "task.json"
    saved_metadata = json.loads(saved_path.read_text(encoding="utf-8"))
    source_checks = []
    for relative, expected in saved_metadata["source_sha256"].items():
        source = ROOT / relative
        actual = digest(source)
        if actual != expected:
            raise ValueError(f"原训练来源文件摘要不同：{relative}")
        source_checks.append({"path": str(source), "sha256": actual})
    config.update(num_envs=NUM_ENVS, seed=SEED, device=args.device)
    write_json(output / "render_config.json", config)
    report = {"complete": False, "protocol": "original_walking_continuous.v1",
        "actor_path": str(actor_path), "actor_sha256": ACTOR_SHA256, "num_envs": NUM_ENVS,
        "seed": SEED, "selected_environment": 0, "requested_control_steps": STEPS,
        "control_dt_s": DT, "physics_dt_s": .005, "stand_seconds": STAND_SECONDS,
        "schedule": SCHEDULE, "automatic_reset": False,
        "training_timeout_recorded_without_reset": True, "observation_noise": False,
        "observation_reference": "actual_environment_leg_reference",
        "same_randomization_distribution": True, "exact_training_parallel_replay": False,
        "common_recovery_physics": False,
        "physics_scope": "original_walking_wheel_only_nominal_mass_com_passive_damping_training_distribution",
        "nominal_effort_nm": NOMINAL_EFFORT.tolist(),
        "source_checks": source_checks,
        "entry_sha256": digest(Path(__file__)), "schedule_source_sha256": digest(ROOT / "policy_switching/contracts.py"),
        "training_task_sha256": digest(saved_path), "training_config_sha256": digest(resolved_path)}
    write_json(output / "report.json", report)
    sys.path[:0] = [str(project / "src"), str(ROOT / "wheelleg_dreamwaq/training"),
                    str(ROOT / "serial_leg_rl/source/serial_leg_rl")]
    launcher = AppLauncher(args)
    simulator = None
    try:
        import imageio.v2 as imageio
        import omni.replicator.core as rep
        import omni.usd
        import torch
        from PIL import Image, ImageDraw
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        import supermimic_isaac.isaac_env as environment_module
        from supermimic_isaac.physics_audit import audit_limited_physics
        from supermimic_isaac.task import (actor_observation, append_history, body_linear_velocity,
            initialize_history, joint_limit_termination, projected_gravity, quat_apply_inverse, termination)
        from wheelleg_dreamwaq.schemas.frames import transform_usd_vector_to_control

        actual_module = Path(environment_module.__file__).resolve()
        if actual_module != (project / "src/supermimic_isaac/isaac_env.py").resolve():
            raise ValueError("原训练环境模块来源路径不同")
        report["actual_environment_module"] = str(actual_module)
        torch.manual_seed(SEED)
        simulator = environment_module.IsaacStandingEnv(config)
        env, task = simulator.env, simulator.env._task
        env.contact_logging = True
        metadata = json.loads(json.dumps(asdict(simulator.metadata()), allow_nan=False))
        report["allowed_metadata_differences"] = validate_metadata(saved_metadata, metadata, config)
        write_json(output / "metadata_actual.json", metadata)
        report["training_task_signature"] = saved_metadata["task_signature"]
        report["actual_task_signature"] = metadata["task_signature"]
        policy = torch.jit.load(str(actor_path), map_location=args.device).eval()

        def cpu(value):
            result = value.detach().cpu().numpy().copy()
            if not np.isfinite(result).all():
                raise FloatingPointError("真实连续诊断包含非有限数值")
            return result

        def physical_state():
            return {"physics_step_index": int(env.sim.current_time_step_index),
                "time_s": float(env.sim.current_time),
                "root_link_state_w": cpu(env.robot.data.root_link_state_w),
                "root_com_state_w": cpu(env.robot.data.root_com_state_w),
                "joint_position_rad": cpu(env.robot.data.joint_pos),
                "joint_velocity_rad_s": cpu(env.robot.data.joint_vel),
                "closed_chain_anchor_error_m": cpu(env.closed_chain_reset.errors())}

        def serializable(value):
            return {key: item.tolist() if isinstance(item, np.ndarray) else item for key, item in value.items()}

        def termination_reasons(current):
            active = env.episode_length_buf >= task.grace_steps
            low = active & (current[:, 2] < task.min_base_height)
            high = active & (current[:, 2] > task.max_base_height)
            tilt = active & (-projected_gravity(current)[:, 2] < np.cos(task.tilt_threshold))
            limits_exceeded = joint_limit_termination(current, task)
            masks = {"com_below_minimum": cpu(low), "com_above_maximum": cpu(high),
                "tilt_above_threshold": cpu(tilt), "joint_limit": cpu(limits_exceeded)}
            return [[name for name, mask in masks.items() if mask[index]] for index in range(NUM_ENVS)]

        snapshot = simulator.reset(SEED)
        initial_episode_ids = snapshot.episode_id.copy()
        state = torch.as_tensor(snapshot.state, device=args.device)
        if state.shape != (NUM_ENVS, 65):
            raise ValueError("原训练连续诊断要求完整65维物理状态")
        reference = env._environment_reference[:, env._control_state_indices[:4]].detach().clone()
        np.testing.assert_allclose(cpu(reference), metadata["physics"]["randomization"]["environment_leg_reference"], atol=1e-7, rtol=0)
        view = env.robot.root_physx_view
        joint_names = tuple(env.robot.joint_names)
        control_ids = [joint_names.index(name) for name in JOINTS]
        limits = view.get_dof_limits().detach().clone()
        check_limits(joint_names, limits.cpu().numpy())
        source_effort = view.get_dof_max_forces().detach().clone()
        actual_control_effort = cpu(source_effort[:, control_ids])
        if (np.any(actual_control_effort < .95 * NOMINAL_EFFORT - 1e-5)
                or np.any(actual_control_effort > 1.05 * NOMINAL_EFFORT + 1e-5)):
            raise ValueError("实际力矩超出原训练95%至105%分布")
        np.testing.assert_allclose(actual_control_effort,
            metadata["physics"]["randomization"]["realized_effort_limit"], atol=1e-5, rtol=0)
        fixed_parameters = {"mass_kg": view.get_masses().detach().clone(),
            "com": view.get_coms().detach().clone(), "stiffness": view.get_dof_stiffnesses().detach().clone(),
            "damping": view.get_dof_dampings().detach().clone(), "armature": view.get_dof_armatures().detach().clone()}
        read_parameters = {"mass_kg": view.get_masses, "com": view.get_coms,
            "stiffness": view.get_dof_stiffnesses, "damping": view.get_dof_dampings, "armature": view.get_dof_armatures}

        def assert_parameters():
            if not torch.equal(view.get_dof_limits(), limits) or not torch.equal(view.get_dof_max_forces(), source_effort):
                raise RuntimeError("连续诊断中的限位或力矩上限发生变化")
            for key, getter in read_parameters.items():
                if not torch.equal(getter(), fixed_parameters[key]):
                    raise RuntimeError(f"连续诊断中的固定物理参数发生变化：{key}")

        report["initial_parameters"] = {key: cpu(value).tolist() for key, value in fixed_parameters.items()}
        report["actual_control_effort_nm"] = actual_control_effort.tolist()
        report["joint_names"] = joint_names
        report["state_joint_names"] = list(metadata["joint_names"])
        report["body_names"] = list(env.robot.body_names)
        report["initial_physics"] = serializable(physical_state())
        report["initial_state_65"] = cpu(state).tolist()
        report["environment_origins_w"] = cpu(env.scene.env_origins).tolist()
        report["actual_environment_leg_reference"] = cpu(reference).tolist()
        stage = omni.usd.get_context().get_stage()
        collision_bodies = set()
        collision_paths = []
        for body_name in env.robot.body_names:
            body = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/{body_name}")
            for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                    collision_bodies.add(body_name)
                    collision_paths.append(str(prim.GetPath()))
        if collision_bodies != {"jwheel_left", "jwheel_right"}:
            raise ValueError("启用碰撞刚体与原行走训练轮部碰撞分布不同")
        report["active_collision_paths_env0"] = collision_paths
        cameras, annotators, products = [], [], []
        offsets = ((0., -1.2, .35), (.9, -.9, .6))
        for index in range(2):
            path = f"/World/OriginalWalkingCamera{index}"
            camera = UsdGeom.Camera.Define(stage, path)
            camera.CreateFocalLengthAttr(22.)
            camera.CreateHorizontalApertureAttr(20.955)
            camera.CreateClippingRangeAttr(Gf.Vec2f(.005, 1000.))
            cameras.append(camera.AddTransformOp())
            product = rep.create.render_product(path, (640, 480))
            annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
            annotator.attach(product)
            products.append(product)
            annotators.append(annotator)

        def capture(current, command, time_s, require_image=True):
            before = physical_state()
            com = cpu(env.robot.data.root_com_pos_w[0]).astype(float)
            for operation, offset in zip(cameras, offsets):
                operation.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(com + offset)), Gf.Vec3d(*com), Gf.Vec3d(0., 0., 1.)).GetInverse())
            env.sim.render()
            after = physical_state()
            if any(not np.array_equal(before[key], after[key]) for key in before):
                raise RuntimeError("相机渲染推进或修改了真实物理状态")
            images = [np.asarray(annotator.get_data()) for annotator in annotators]
            if not require_image and any(image.size == 0 for image in images):
                return None
            if not all(image.shape[:2] == (480, 640) and image.ndim == 3 and image.shape[2] >= 3 and image.dtype == np.uint8 for image in images):
                raise ValueError("原训练双视角RGB数据尺寸错误")
            image = Image.fromarray(np.concatenate([value[..., :3] for value in images], axis=1))
            tilt = float(torch.acos((-projected_gravity(current)[0, 2]).clamp(-1., 1.)) * (180. / torch.pi))
            velocity = cpu(body_linear_velocity(current, task))[0]
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 1279, 57), fill=(245, 245, 245))
            phase = "STAND" if time_s <= STAND_SECONDS else "WALK SCHEDULE"
            draw.text((8, 5), f"Original training physics | {phase} | env0 | t={time_s:5.2f}s | COM={float(current[0, 2])*100:.2f}cm tilt={tilt:.2f}deg", fill=(0, 0, 0))
            draw.text((8, 27), f"command vx={command[0, 0]:+.3f} yaw={command[0, 1]:+.3f} height={command[0, 2]*100:.1f}cm | actual vx={velocity[0]:+.3f}m/s | continuous, no reset", fill=(0, 0, 0))
            return np.asarray(image)

        for _ in range(16):
            capture(state, scheduled_command(0), 0., require_image=False)
        initial_frame = capture(state, scheduled_command(0), 0.)
        imageio.imwrite(output / "initial.png", initial_frame)
        start_time = float(env.sim.current_time)
        start_native_step = int(env.sim.current_time_step_index)
        start_env_step = env._sim_step_counter
        first_command = torch.as_tensor(scheduled_command(0), device=args.device)
        env._command.copy_(first_command)
        history = initialize_history(actor_observation(state, first_command, env.actions, task, reference=reference))
        arrays = {key: [] for key in ("state_65", "root_link_state_w", "root_com_state_w", "command", "action", "actor_input_history",
            "episode_id", "terminated", "training_timeout", "support_force_w", "loop_error_m",
            "body_link_pose_w", "body_com_velocity_w", "applied_torque_nm", "leg_targets_rad", "wheel_targets_rad_s",
            "substep_state_65", "substep_computed_torque_nm", "substep_applied_torque_nm", "substep_count",
            "body_linear_velocity_control", "body_angular_velocity_control", "time_s", "tilt_deg")}
        reports = []
        physics_steps = 0
        write_json(output / "report.json", report)
        with torch.inference_mode(), (output / "diagnostics.jsonl").open("w", encoding="utf-8") as diagnostics, imageio.get_writer(
                str(output / "video.mp4"), fps=25, codec="libx264", quality=8, macro_block_size=16) as writer:
            writer.append_data(initial_frame)
            for step in range(STEPS):
                command = torch.as_tensor(scheduled_command(step), device=args.device)
                env._command.copy_(command)
                actor_input_history = cpu(history.flatten(1))
                action = policy(history.flatten(1))
                if action.shape != (NUM_ENVS, 6) or not torch.isfinite(action).all():
                    raise ValueError("原行走Actor输出必须为有限[N,6]")
                env._pending_raw_action = action.detach().clone()
                env._pre_physics_step(action)
                env.episode_length_buf += 1
                env.common_step_counter += 1
                states, computed, applied, audits = [], [], [], []
                for _ in range(4):
                    assert_parameters()
                    env._apply_action()
                    before_pace = {name: env.robot.actuators[name].response.steps.clone() for name in ("legs", "wheels")}
                    env.scene.write_data_to_sim()
                    computed_motor = action.new_zeros((NUM_ENVS, 6))
                    applied_motor = action.new_zeros((NUM_ENVS, 6))
                    for name in ("legs", "wheels"):
                        actuator = env.robot.actuators[name]
                        columns = [JOINTS.index(joint) for joint in actuator.joint_names]
                        if not torch.equal(actuator.response.steps, before_pace[name] + 1):
                            raise RuntimeError("每个物理子步必须恰好推进一次PACE历史")
                        computed_motor[:, columns] = actuator.computed_effort
                        applied_motor[:, columns] = actuator.applied_effort
                    if np.any(np.abs(cpu(applied_motor)) > actual_control_effort + 1e-5):
                        raise RuntimeError("PACE实际输出力矩超过本环境原训练上限")
                    env.sim.step(render=False)
                    env.scene.update(dt=.005)
                    env._sim_step_counter += 1
                    physics_steps += 1
                    audit = audit_limited_physics(env, allow_limit_termination=task.episode_safety is not None)
                    current = env._state()
                    states.append(cpu(current))
                    computed.append(cpu(computed_motor))
                    applied.append(cpu(applied_motor))
                    audits.append(audit)
                    if termination(current, env.episode_length_buf, task, soft=False).any():
                        break
                terminated, training_timeout = env._get_dones()
                state = env._state()
                following = actor_observation(state, torch.as_tensor(scheduled_command(step + 1), device=args.device),
                    env.actions, task, reference=reference)
                history = append_history(history, following)
                elapsed = float(env.sim.current_time) - start_time
                if (int(env.sim.current_time_step_index) != start_native_step + physics_steps
                        or env._sim_step_counter != start_env_step + physics_steps
                        or abs(elapsed - physics_steps * .005) > max(1e-6, 1e-6 * elapsed)):
                    raise RuntimeError("连续诊断中的物理子步或时间计数错误")
                if not np.array_equal(cpu(env._episode_id), initial_episode_ids):
                    raise RuntimeError("连续诊断发生额外回合重置")
                force = cpu(env.terminal_support_forces)
                tilt = cpu(torch.acos((-projected_gravity(state)[:, 2]).clamp(-1., 1.)) * (180. / torch.pi))
                values = {"state_65": cpu(state), "root_link_state_w": cpu(env.robot.data.root_link_state_w),
                    "root_com_state_w": cpu(env.robot.data.root_com_state_w), "command": cpu(command), "action": cpu(action),
                    "actor_input_history": actor_input_history,
                    "episode_id": cpu(env._episode_id), "terminated": cpu(terminated), "training_timeout": cpu(training_timeout),
                    "support_force_w": force, "loop_error_m": cpu(env.closed_chain_reset.errors()),
                    "body_link_pose_w": cpu(env.robot.data.body_link_state_w[..., :7]),
                    "body_com_velocity_w": cpu(env.robot.data.body_com_state_w[..., 7:]),
                    "applied_torque_nm": cpu(env.robot.data.applied_torque),
                    "leg_targets_rad": cpu(env._leg_position_targets), "wheel_targets_rad_s": cpu(env._wheel_velocity_targets),
                    "substep_count": np.asarray(len(states)), "time_s": np.asarray(elapsed), "tilt_deg": tilt,
                    "body_linear_velocity_control": cpu(body_linear_velocity(state, task)),
                    "body_angular_velocity_control": cpu(transform_usd_vector_to_control(
                        quat_apply_inverse(state[:, 3:7], state[:, 36:39])))}
                # 终止子步保留实际前缀，其余槽位以零填充，并由substep_count明确标识。
                for key, rows in (("substep_state_65", states), ("substep_computed_torque_nm", computed),
                                  ("substep_applied_torque_nm", applied)):
                    values[key] = np.zeros((4, *rows[0].shape), dtype=rows[0].dtype)
                    values[key][:len(rows)] = rows
                for key, value in values.items():
                    arrays[key].append(value.copy())
                row = {"control_step": step + 1, "physics_steps": physics_steps, "time_s": elapsed,
                    "physical_substep_audits": audits, "terminated": values["terminated"].tolist(),
                    "termination_reasons": termination_reasons(state),
                    "original_training_timeout": values["training_timeout"].tolist(),
                    "episode_id": values["episode_id"].tolist(), "state_65": values["state_65"].tolist(),
                    "command": values["command"].tolist(), "loop_error_m": values["loop_error_m"].tolist()}
                diagnostics.write(json.dumps(row, allow_nan=False) + "\n")
                diagnostics.flush()
                reports.append(row)
                if (step + 1) % 2 == 0 or terminated.any():
                    frame = capture(state, values["command"], elapsed)
                    writer.append_data(frame)
                    if terminated.any() or step + 1 in (200, 400, 600, 900, 1200):
                        imageio.imwrite(output / f"step_{step+1:04d}.png", frame)
                if (step + 1) % 100 == 0 or terminated.any():
                    print(json.dumps({"step": step + 1, "time_s": elapsed, "height_cm": cpu(state[:, 2] * 100).tolist(),
                        "terminated": cpu(terminated).tolist()}, allow_nan=False), flush=True)
                if terminated.any():
                    break
        assert_parameters()
        trajectory = {key: np.asarray(value) for key, value in arrays.items()}
        np.savez_compressed(output / "trajectory.npz", **trajectory)
        report["executed_control_steps"] = len(reports)
        report["executed_physics_substeps"] = physics_steps
        report["elapsed_physics_seconds"] = physics_steps * .005
        report["all_environments_completed_continuous_schedule"] = len(reports) == STEPS and not trajectory["terminated"].any()
        report["physical_termination_environments"] = np.flatnonzero(trajectory["terminated"].any(axis=0)).tolist()
        report["final_termination_reasons"] = termination_reasons(state)
        report["training_timeout_first_control_step"] = next((i + 1 for i, value in enumerate(trajectory["training_timeout"]) if value.any()), None)
        report["maximum_loop_error_m"] = float(trajectory["loop_error_m"].max())
        report["final_physics"] = serializable(physical_state())
        report["segments"] = []
        segment_start = 0.
        for segment_end, label in [(STAND_SECONDS, "stand"), *[(STAND_SECONDS + end, f"command_{index}") for index, (end, _) in enumerate(SCHEDULE)]]:
            mask = (trajectory["time_s"] > segment_start) & (trajectory["time_s"] <= segment_end + 1e-5)
            if mask.any():
                commands = trajectory["command"][mask]
                heights = trajectory["state_65"][mask, :, 2]
                velocity = trajectory["body_linear_velocity_control"][mask, :, 0]
                yaw_velocity = trajectory["body_angular_velocity_control"][mask, :, 2]
                contacts = np.linalg.norm(trajectory["support_force_w"][mask, :, 1:], axis=-1)
                report["segments"].append({"label": label, "start_seconds": segment_start, "end_seconds": segment_end,
                    "samples": int(mask.sum()), "height_error_mean_cm_by_env": (100 * np.abs(heights - commands[..., 2]).mean(axis=0)).tolist(),
                    "forward_speed_error_mean_m_s_by_env": np.abs(velocity - commands[..., 0]).mean(axis=0).tolist(),
                    "yaw_rate_error_mean_rad_s_by_env": np.abs(yaw_velocity - commands[..., 1]).mean(axis=0).tolist(),
                    "tilt_max_deg_by_env": trajectory["tilt_deg"][mask].max(axis=0).tolist(),
                    "dual_wheel_support_fraction_by_env": (contacts > 1.).all(axis=-1).mean(axis=0).tolist()})
            segment_start = segment_end
        report["trajectory_sha256"] = digest(output / "trajectory.npz")
        report["video_sha256"] = digest(output / "video.mp4")
        report["complete"] = True
        write_json(output / "report.json", report)
        print(json.dumps({"output": str(output), "complete": True,
            "all_environments_completed_continuous_schedule": report["all_environments_completed_continuous_schedule"],
            "physical_termination_environments": report["physical_termination_environments"]}, allow_nan=False), flush=True)
        for annotator, product in zip(annotators, products):
            annotator.detach(product)
            product.destroy()
        simulator.close()
        simulator = None
    except BaseException as error:
        import omni.kit.app

        traceback.print_exc()
        report["failure"] = {"type": type(error).__name__, "message": str(error)}
        if simulator is not None:
            env = simulator.env
            report["last_physics_audit"] = getattr(env, "last_physics_audit", None)
            import torch

            torch.save({"state": env._state().detach().cpu(), "physics_audit": report["last_physics_audit"]}, output / "fault_state.pt")
        if "arrays" in locals() and arrays["state_65"]:
            np.savez_compressed(output / "trajectory_partial.npz", **{key: np.asarray(value) for key, value in arrays.items()})
        write_json(output / "report.json", report)
        write_json(output / "execution_failure.json", report["failure"])
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
