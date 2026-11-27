import argparse
from copy import deepcopy
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from policy_switching.contracts import DT, SCHEDULE, digest, write_json
from .environment import CommonWalkingEnvironment, _numpy, _sha


STAND_SECONDS = 4.
STEPS = round((STAND_SECONDS + SCHEDULE[-1][0]) / DT)


def scheduled_command(step):
    command = np.asarray([[0., 0., .2]], dtype=np.float32)
    age = step - round(STAND_SECONDS / DT)
    if age >= 0:
        target = next((value for end, value in SCHEDULE if age * DT < end), SCHEDULE[-1][1])
        command += min((age + 1) / 50., 1.) * (np.asarray(target, dtype=np.float32) - command)
    return command


class RecordingEnvironment(CommonWalkingEnvironment):
    @torch.inference_mode()
    def _reset(self, ids, *, initial=False):
        if self._started:
            # 保留终止现场，连续片段结束前禁止写入新的初态。
            self.suppressed_reset_ids = ids.detach().cpu().tolist()
            return {"environments": 0, "suppressed_terminal_reset_ids": self.suppressed_reset_ids}
        self.last_pose_validation = super()._reset(ids, initial=initial)
        return self.last_pose_validation


def restore_parameters(environment, parameters):
    direct = environment.direct
    if (parameters["joint_names"] != list(environment.joint_names)
            or parameters["body_names"] != list(environment.body_names)):
        raise ValueError("录像与训练的关节或刚体顺序不同")
    for key, attr in (("masses_kg", "_target_masses"), ("local_com_xyzw", "_target_coms"),
                      ("inertias_kg_m2", "_target_inertias")):
        target = getattr(direct, attr)
        target.copy_(torch.as_tensor(np.asarray(parameters[key])[0:1], dtype=target.dtype, device=target.device))
    direct._mass_scales.copy_(direct._target_masses / direct._nominal_masses)
    direct._base_com_offsets.copy_(direct._target_coms[:, direct._base_id, :3].double()
                                  - direct._nominal_coms[:, direct._base_id, :3].double())
    direct._inertial_plan_sha256 = direct._plan_sha256()
    direct._apply_inertial_parameters()
    for key, attr in (("software_stiffness", "_stiffness"), ("software_damping", "_damping"),
                      ("software_effort_limits", "_effort_limits")):
        target = getattr(direct, attr)
        target.copy_(torch.as_tensor(np.asarray(parameters[key])[0:1], dtype=target.dtype, device=target.device))
    materials = np.asarray(parameters["material_properties"])[0:1]
    np.testing.assert_allclose(materials[..., 0], materials[0, 0, 0], atol=1e-6, rtol=0)
    direct._friction.fill_(float(materials[0, 0, 0]))
    direct._apply_parameters()
    environment._constant_critic_context = environment._critic_context()
    environment._parameter_sha = None
    return direct.validate_inertial_parameters()


def compare_source(parameters, actual):
    errors = {}
    arrays = ("masses_kg", "inertias_kg_m2", "native_stiffness", "native_damping", "armature",
              "native_effort_limits", "software_stiffness", "software_damping", "software_effort_limits",
              "material_properties", "limits", "reference")
    if set(parameters) != set(actual):
        raise ValueError("录像实际物理读回字段与训练不同")
    for key in arrays:
        expected = np.asarray(parameters[key][0:1], dtype=np.float64)
        measured = np.asarray(actual[key], dtype=np.float64)
        tolerance = 1e-9 if key == "inertias_kg_m2" else 1e-6
        relative_tolerance = 1e-5 if key == "inertias_kg_m2" else 0.
        np.testing.assert_allclose(measured, expected, atol=tolerance, rtol=relative_tolerance, equal_nan=True)
        finite = np.isfinite(expected)
        errors[key] = float(np.abs(measured[finite] - expected[finite]).max()) if finite.any() else 0.
    expected = np.asarray(parameters["local_com_xyzw"][0:1], dtype=np.float64)
    measured = np.asarray(actual["local_com_xyzw"], dtype=np.float64)
    np.testing.assert_allclose(measured[..., :3], expected[..., :3], atol=1e-7, rtol=0)
    a = measured[..., 3:] / np.linalg.norm(measured[..., 3:], axis=-1, keepdims=True)
    b = expected[..., 3:] / np.linalg.norm(expected[..., 3:], axis=-1, keepdims=True)
    quaternion_error = np.minimum(np.abs(a - b).max(axis=-1), np.abs(a + b).max(axis=-1))
    errors["com_position_m"] = float(np.abs(measured[..., :3] - expected[..., :3]).max())
    errors["com_principal_quaternion_difference"] = float(quaternion_error.max())
    for key in ("joint_names", "body_names"):
        if parameters[key] != actual[key]:
            raise ValueError(f"录像实际物理顺序不同：{key}")
    solver = deepcopy(parameters["solver"])
    solver["checked_environments"] = 1
    if solver != actual["solver"]:
        raise ValueError("录像实际求解器与训练不同")
    source_geometry, geometry = parameters["geometry"], actual["geometry"]
    for key, value in source_geometry.items():
        if key not in ("sha256", "colliders") and geometry[key] != value:
            raise ValueError(f"录像碰撞几何字段不同：{key}")
    if len(source_geometry["colliders"]) != len(geometry["colliders"]):
        raise ValueError("录像碰撞体数量与训练不同")
    for source, measured_collider in zip(source_geometry["colliders"], geometry["colliders"], strict=True):
        for key, value in source.items():
            if key in ("minimum_link_m", "maximum_link_m"):
                np.testing.assert_allclose(measured_collider[key], value, atol=1e-10, rtol=0)
            elif key != "vertices_link_sha256" and measured_collider[key] != value:
                raise ValueError(f"录像实际凸包结构不同：{key}")
    return {"selected_source_environment": 0, "maximum_absolute_errors": errors,
            "source_parallel_count": len(parameters["masses_kg"]), "actual_parallel_count": 1,
            "geometry_bounds_tolerance_m": 1e-10, "all_parameters_match_source_row": True,
            "inertia_atol_kg_m2": 1e-9, "inertia_rtol": 1e-5,
            "principal_axes_equivalence_basis": "complete_link_frame_inertia_tensor"}


def physical_state(environment):
    direct, data = environment.direct, environment.direct.robot.data
    state = direct._read_state()
    positions, quaternions = data.body_link_pos_w, data.body_link_quat_w
    result = {"root_link_state_w": _numpy(data.root_link_state_w),
        "root_com_state_w": _numpy(data.root_com_state_w),
        "joint_position_rad": _numpy(data.joint_pos), "joint_velocity_rad_s": _numpy(data.joint_vel),
        "body_link_pose_w": _numpy(torch.cat((positions, quaternions), dim=-1)),
        "body_com_velocity_w": _numpy(data.body_com_vel_w),
        "contact_force_w": _numpy(direct.contacts.data.net_forces_w[:, environment.contact_order]),
        "applied_torque_nm": _numpy(data.applied_torque),
        "loop_error_m": _numpy(direct._geometry.loop_errors(positions, quaternions)),
        "collision_minimum_height_m": _numpy(direct._geometry.minimum_height(positions, quaternions, direct.scene.env_origins)),
        "height_m": _numpy(state["height"]), "linear_velocity_control_m_s": _numpy(state["linear_velocity"]),
        "angular_velocity_control_rad_s": _numpy(state["angular_velocity"]),
        "tilt_deg": _numpy(torch.acos((-state["projected_gravity"][:, 2]).clamp(-1., 1.)) * (180. / torch.pi)),
        "leg_targets_rad": _numpy(direct._leg_targets), "wheel_targets_rad_s": _numpy(direct._wheel_targets),
        "native_physics_step": np.asarray(direct.sim.current_time_step_index, dtype=np.int64),
        "native_time_s": np.asarray(direct.sim.current_time, dtype=np.float64)}
    if any(not np.isfinite(value).all() for value in result.values()):
        raise FloatingPointError("录像真实物理状态存在非有限数值")
    return result


@torch.inference_mode()
def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="录制共同物理行走指定检查点的真实连续双视角视频")
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--update", type=int, default=400)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.enable_cameras:
        raise ValueError("录像需要--enable_cameras")
    source_run, actor_path, deployment_path, output = (path.resolve() for path in
        (args.source_run, args.actor, args.deployment, args.output))
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("录像必须使用独立空目录")
    deployment = json.loads(deployment_path.read_text(encoding="utf-8"))
    checkpoint = Path(deployment["checkpoint"]).resolve()
    readback_path = Path(deployment["physical_readback"]).resolve()
    if (checkpoint.parents[1] != source_run or readback_path.parent != source_run
            or Path(deployment["actor_path"]).resolve() != actor_path
            or args.update <= 0 or deployment["completed_updates"] != args.update or deployment["world_model"]
            or digest(checkpoint) != deployment["checkpoint_sha256"]
            or digest(actor_path) != deployment["actor_sha256"]
            or digest(readback_path) != deployment["physical_readback_file_sha256"]):
        raise ValueError("指定更新、导出Actor或实际物理来源身份不同")
    readback = json.loads(readback_path.read_text(encoding="utf-8"))
    parameters = readback["parameters"]
    if (_sha(parameters) != readback["parameters_sha256"]
            or readback["parameters_sha256"] != deployment["physics_identity_sha256"]):
        raise ValueError("训练实际物理读回自身摘要不同")
    source_config = json.loads((source_run / "config.json").read_text(encoding="utf-8"))
    if source_config != deployment["training_config"] or source_config["episode_steps"] != 500:
        raise ValueError("录像来源配置与检查点不同")
    source_metadata = deployment["training_metadata"]
    source_checks = [*source_metadata["source"]["implementation"].values(),
                     *source_metadata["source"]["walking_dependencies"]["files"]]
    for record in source_checks:
        if digest(record["path"]) != record["sha256"]:
            raise ValueError(f"录像训练来源文件已改变：{record['path']}")
    config = deepcopy(source_config)
    config.update(num_envs=1, device=args.device, episode_steps=STEPS + 1)
    write_json(output / "recording_config.json", config)
    report = {"complete": False, "final_acceptance": False, "protocol": "CommonWalkingCheckpointRecordingV1",
        "completed_updates": args.update, "checkpoint": str(checkpoint), "checkpoint_sha256": deployment["checkpoint_sha256"],
        "actor_path": str(actor_path), "actor_sha256": deployment["actor_sha256"],
        "deployment_path": str(deployment_path), "deployment_sha256": digest(deployment_path),
        "physical_readback_source": str(readback_path), "source_parameters_sha256": readback["parameters_sha256"],
        "source_selected_row": 0, "standing_source_pose": 0, "num_envs": 1, "automatic_reset": False,
        "action_processing": "unclipped_deterministic_mean", "history_shape": [1, 5, 25],
        "requested_control_steps": STEPS, "control_dt_s": DT, "physics_dt_s": .005,
        "stand_seconds": STAND_SECONDS, "schedule": SCHEDULE, "training_episode_steps": 500,
        "diagnostic_episode_steps": STEPS + 1, "critic_time_feature_original_divisor": 500,
        "critic_inference": False, "world_model": False, "training_timeout_disabled_for_continuous_recording": True,
        "camera_resolution_each": [640, 480], "video_resolution": [1280, 480], "video_fps": 25,
        "source_checks": source_checks,
        "time_validation": "exact_native_step_count_and_max_1e-6_or_float32_relative_time_tolerance",
        "entry_sha256": digest(Path(__file__)), "schedule_source_sha256": digest(Path(__file__).parents[1] / "contracts.py")}
    write_json(output / "report.json", report)
    launcher = AppLauncher(args)
    environment = None
    trajectory, frame_times, metrics = [], [], []
    try:
        import imageio.v2 as imageio
        import omni.replicator.core as rep
        import omni.usd
        from PIL import Image, ImageDraw
        from pxr import Gf, UsdGeom
        from policy_switching.backends.isaac import _export_cooked_geometry

        torch.manual_seed(int(config["seed"]))
        environment = RecordingEnvironment(config, output / "physics")
        if (environment.walking_dependencies != source_metadata["source"]["walking_dependencies"]
                or environment.reward_contract != source_metadata["reward_contract"]
                or environment.bank_identity != source_metadata["source"]["standing_bank"]):
            raise ValueError("录像真实奖励、观测依赖或初态库与训练检查点不同")
        report["inertial_restore_validation"] = restore_parameters(environment, parameters)
        initial = environment.audit()
        environment._parameter_sha = initial["parameters_sha256"]
        environment._metadata["parameters_sha256"] = environment._parameter_sha
        environment._metadata["recording_source_parameters_sha256"] = readback["parameters_sha256"]
        report["initial_parameter_audit"] = initial
        actual = json.loads(Path(initial["readback_path"]).read_text(encoding="utf-8"))["parameters"]
        report["initial_source_comparison"] = compare_source(parameters, actual)
        report["cooked_geometry"] = _export_cooked_geometry(environment.direct, output)
        environment.reset()
        report["standing_pose_validation"] = environment.last_pose_validation
        write_json(output / "actual_metadata.json", environment.metadata())
        direct = environment.direct
        policy = torch.jit.load(str(actor_path), map_location=args.device).eval()
        cameras, annotators, products = [], [], []
        offsets = ((0., -1.2, .35), (.9, -.9, .6))
        stage = omni.usd.get_context().get_stage()
        for index in range(2):
            path = f"/World/CommonWalkingCheckpointCamera{index}"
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

        def capture(command, elapsed, require_image=True):
            before = physical_state(environment)
            com = _numpy(direct.robot.data.root_com_pos_w[0]).astype(float)
            for operation, offset in zip(cameras, offsets, strict=True):
                operation.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(com + offset)), Gf.Vec3d(*com),
                                                     Gf.Vec3d(0., 0., 1.)).GetInverse())
            direct.sim.render()
            after = physical_state(environment)
            if any(not np.array_equal(before[key], after[key]) for key in before):
                raise RuntimeError("相机渲染修改或推进了真实物理状态")
            images = [np.asarray(annotator.get_data()) for annotator in annotators]
            if not require_image and any(image.size == 0 for image in images):
                return None
            if not all(image.ndim == 3 and image.shape[:2] == (480, 640)
                       and image.shape[2] >= 3 and image.dtype == np.uint8 for image in images):
                raise ValueError("实际双相机RGB尺寸或类型错误")
            image = Image.fromarray(np.concatenate([value[..., :3] for value in images], axis=1))
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 1279, 57), fill=(245, 245, 245))
            draw.text((8, 5), f"Common training physics | PPO update {args.update} | env0 | t={elapsed:5.2f}s | COM={float(after['height_m'][0])*100:.2f}cm tilt={float(after['tilt_deg'][0]):.2f}deg", fill=(0, 0, 0))
            draw.text((8, 27), f"command vx={command[0, 0]:+.3f} yaw={command[0, 1]:+.3f} height={command[0, 2]*100:.1f}cm | actual vx={after['linear_velocity_control_m_s'][0, 0]:+.3f}m/s | continuous, no reset", fill=(0, 0, 0))
            return np.asarray(image)

        start_time = float(direct.sim.current_time)
        start_native_step = int(direct.sim.current_time_step_index)
        command = scheduled_command(0)
        environment.command.copy_(torch.as_tensor(command, device=args.device))
        first = environment._observation(direct._read_state())["frame"]
        history = torch.as_tensor(first, device=args.device)[:, None].repeat(1, 5, 1)
        for _ in range(16):
            capture(command, 0., require_image=False)
        first_image = capture(command, 0.)
        imageio.imwrite(output / "initial.png", first_image)
        initial_state = physical_state(environment)
        trajectory.append({**initial_state, "time_s": np.asarray(0.), "command": command.copy(),
            "action": np.zeros((1, 6), dtype=np.float32), "actor_input_history": _numpy(history.flatten(1)),
            "terminated": np.asarray([False]), "truncated": np.asarray([False]), "reward": np.asarray([0.], dtype=np.float32)})
        terminated = truncated = False
        with torch.inference_mode(), (output / "diagnostics.jsonl").open("w", encoding="utf-8") as diagnostics, imageio.get_writer(
                str(output / "video.mp4"), fps=25, codec="libx264", quality=8, macro_block_size=16) as writer:
            writer.append_data(first_image)
            frame_times.append(0.)
            for step in range(STEPS):
                actor_input = _numpy(history.flatten(1))
                action = _numpy(policy(history.flatten(1)))
                if action.shape != (1, 6) or action.dtype != np.float32 or not np.isfinite(action).all():
                    raise ValueError("检查点Actor输出必须为有限float32[1,6]")
                packet = environment.step(action)
                elapsed = float(direct.sim.current_time) - start_time
                time_tolerance = max(1e-6, np.finfo(np.float32).eps * max(1., elapsed))
                if (int(direct.sim.current_time_step_index) != start_native_step + (step + 1) * 4
                        or abs(elapsed - (step + 1) * DT) > time_tolerance):
                    raise RuntimeError("录像真实物理计数与控制时间不同")
                current = physical_state(environment)
                terminated, truncated = bool(packet["terminated"][0]), bool(packet["truncated"][0])
                trajectory.append({**current, "time_s": np.asarray(elapsed), "command": command.copy(),
                    "action": action, "actor_input_history": actor_input, "terminated": packet["terminated"].copy(),
                    "truncated": packet["truncated"].copy(), "reward": packet["reward"].copy()})
                detail = {"time_s": elapsed, "command": command.tolist(), "terminated": terminated,
                          "truncated": truncated, "metrics": packet["metrics"],
                          "reward_terms": {key: value.tolist() for key, value in packet["reward_terms"].items()}}
                metrics.append(detail)
                diagnostics.write(json.dumps(detail, ensure_ascii=False, allow_nan=False) + "\n")
                diagnostics.flush()
                if (step + 1) % 2 == 0 or terminated or truncated:
                    writer.append_data(capture(command, elapsed))
                    frame_times.append(elapsed)
                if terminated or truncated:
                    break
                # 原step返回前推进随机指令；这里重新生成下一真实帧，历史只追加一次。
                command = scheduled_command(step + 1)
                environment.command.copy_(torch.as_tensor(command, device=args.device))
                frame = environment._observation(direct._read_state())["frame"]
                history = torch.cat((history[:, 1:], torch.as_tensor(frame, device=args.device)[:, None]), dim=1)
        final_audit = environment.audit()
        final_parameters = json.loads(Path(final_audit["readback_path"]).read_text(encoding="utf-8"))["parameters"]
        report["final_source_comparison"] = compare_source(parameters, final_parameters)
        report.update(complete=True, actual_control_steps=environment.control_steps,
            actual_physics_steps=environment.physics_steps, actual_duration_s=float(trajectory[-1]["time_s"]),
            completed_requested_schedule=environment.control_steps == STEPS and not terminated and not truncated,
            terminated=terminated, truncated=truncated, terminal_metrics=metrics[-1]["metrics"],
            terminal_reset_suppressed=terminated or truncated, final_parameter_audit=final_audit)
        reasons = [name for name in environment._failure_kinds if metrics[-1]["metrics"][f"{name}_terminations"]]
        if terminated and metrics[-1]["metrics"]["posture_terminations"]:
            if float(trajectory[-1]["height_m"][0]) < .1:
                reasons.append("com_below_0.1m")
            if float(trajectory[-1]["height_m"][0]) > .4:
                reasons.append("com_above_0.4m")
            if float(trajectory[-1]["tilt_deg"][0]) > np.degrees(.8):
                reasons.append("tilt_above_0.8rad")
        if truncated:
            reasons.append("diagnostic_timeout")
        report["termination_reasons"] = reasons
    except Exception as error:
        report["execution_failure"] = {"type": type(error).__name__, "message": str(error),
                                       "traceback": traceback.format_exc()}
        write_json(output / "execution_failure.json", report["execution_failure"])
        raise
    finally:
        if trajectory:
            destination = output / "trajectory.npz"
            np.savez_compressed(destination, **{key: np.stack([row[key] for row in trajectory]) for key in trajectory[0]},
                                video_frame_time_s=np.asarray(frame_times))
            report["trajectory_path"] = str(destination)
            report["trajectory_sha256"] = digest(destination)
            report["trajectory_samples"] = len(trajectory)
        video = output / "video.mp4"
        if video.is_file():
            report.update(video_path=str(video), video_sha256=digest(video), video_bytes=video.stat().st_size,
                          video_frame_count=len(frame_times), video_encoded_duration_s=len(frame_times) / 25.)
        write_json(output / "report.json", report)
        if environment is not None:
            environment.close()
        launcher.app.close()
    print(json.dumps({key: report[key] for key in ("complete", "actual_control_steps", "actual_duration_s",
        "completed_requested_schedule", "termination_reasons", "video_path")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
