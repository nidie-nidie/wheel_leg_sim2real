from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

STARTUP_STARTED = time.perf_counter()

import h5py  # noqa: F401
import torch

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

from isaaclab.app import AppLauncher

from policy_switching.contracts import digest, write_json
from policy_switching.training.environment import CommonWalkingEnvironment
from policy_switching.training.keyboard_control import (
    HeadingController, HeldVelocityCommandController, WindowsForegroundKeyPoller, control_heading_wxyz,
)
from policy_switching.training.record_checkpoint import compare_source, restore_parameters


def main() -> None:
    startup_timings = {}
    stage_started = STARTUP_STARTED

    def mark_startup(name: str) -> None:
        nonlocal stage_started
        now = time.perf_counter()
        startup_timings[name] = now - stage_started
        stage_started = now
        print(f"[STARTUP] {name}: {startup_timings[name]:.3f}s", flush=True)

    mark_startup("python_imports")
    parser = argparse.ArgumentParser(description="共同物理行走最终Actor的Isaac Sim键盘回放")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step-seconds", type=float, default=0.02)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.headless:
        raise ValueError("键盘回放需要原生Isaac Sim窗口，不能使用--headless")
    if not 0.01 <= args.step_seconds <= 0.2:
        raise ValueError("--step-seconds必须在0.01到0.2之间")

    config = json.loads(args.config.resolve().read_text(encoding="utf-8"))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    actor_path = args.actor.resolve()
    if not actor_path.is_file():
        raise FileNotFoundError(actor_path)
    deployment_path = actor_path.with_name("deployment.json")
    deployment = json.loads(deployment_path.read_text(encoding="utf-8"))
    readback_path = Path(deployment["physical_readback"])
    if (deployment["training_config"] != config or deployment["world_model"]
            or Path(deployment["actor_path"]).resolve() != actor_path
            or digest(actor_path) != deployment["actor_sha256"]
            or digest(readback_path) != deployment["physical_readback_file_sha256"]):
        raise ValueError("键盘回放的Actor、配置或训练物理来源身份不同")
    readback = json.loads(readback_path.read_text(encoding="utf-8"))
    if readback["parameters_sha256"] != deployment["physics_identity_sha256"]:
        raise ValueError("键盘回放的训练物理摘要不同")
    config.update(num_envs=1, device=args.device, episode_steps=1_000_000)
    mark_startup("config_and_physics_file")

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    mark_startup("kit_startup")
    from policy_switching.training.playback_scene import install_reference_floor

    environment = None
    try:
        torch.manual_seed(int(config["seed"]))
        environment = CommonWalkingEnvironment(config, output / "physics")
        mark_startup("environment_creation")
        restore_parameters(environment, readback["parameters"])
        audit = environment.audit()
        environment._parameter_sha = audit["parameters_sha256"]
        actual = json.loads(Path(audit["readback_path"]).read_text(encoding="utf-8"))["parameters"]
        comparison = compare_source(readback["parameters"], actual)
        mark_startup("physical_restore_and_audit")
        floor_report = install_reference_floor(environment, output / "scene")
        mark_startup("reference_floor")
        write_json(output / "playback_identity.json", {
            "actor_path": str(actor_path), "actor_sha256": digest(actor_path),
            "completed_updates": deployment["completed_updates"],
            "source_physics_sha256": deployment["physics_identity_sha256"],
            "physical_source_comparison": comparison,
            "reference_floor": floor_report,
        })
        actor = torch.jit.load(str(actor_path), map_location=args.device).eval()
        reset = environment.reset()
        frame = torch.as_tensor(reset["observation"]["frame"], device=args.device)
        history = frame[:, None].repeat(1, 5, 1)
        command = torch.tensor([[0.0, 0.0, 0.2]], dtype=torch.float32, device=args.device)
        state = {"paused": False, "quit": False, "reset": False,
                 "stop_requested": False, "keys_processed": 0, "last_key": None}
        velocity_controller = HeldVelocityCommandController()
        heading_controller = HeadingController()
        key_poller = WindowsForegroundKeyPoller()
        held_keys = set()
        last_recorded_held = None

        def measured_heading() -> float:
            return control_heading_wxyz(environment.direct.robot.data.root_link_quat_w[0].tolist())

        heading_controller.reset(measured_heading())
        environment.command.copy_(command)
        current = environment._observation(environment.direct._read_state())
        history = torch.as_tensor(current["frame"], device=args.device)[:, None].repeat(1, 5, 1)

        mark_startup("actor_reset_and_keyboard")
        write_json(output / "startup_timings.json", {
            "stages_seconds": startup_timings,
            "total_seconds": time.perf_counter() - STARTUP_STARTED,
        })

        print(
            "[INFO] 按住控制：W/S固定+1.5/-1.5 m/s，松开或同时按下平移停止；A/D调整目标航向，松开保持目标航向；"
            "航向P=1 D=0。Q/E高度 +/-0.005 m，Space停止并重设航向，R复位，P暂停，Esc退出。",
            flush=True,
        )
        print(f"[INFO] Actor: {actor_path}", flush=True)

        def reset_pose() -> None:
            nonlocal history
            ids = torch.zeros(1, dtype=torch.long, device=environment.device)
            environment._reset(ids, initial=True)
            environment.direct._action.zero_()
            environment.direct._previous_action.zero_()
            environment.direct._previous_previous_action.zero_()
            environment.episode_step.zero_()
            velocity_controller.reset()
            heading_controller.reset(measured_heading())
            command[0, :2].zero_()
            environment.command.copy_(command)
            current = environment._observation(environment.direct._read_state())
            current_frame = torch.as_tensor(current["frame"], device=args.device)
            history = current_frame[:, None].repeat(1, 5, 1)

        def handle_keys(pressed) -> None:
            for key in pressed:
                state["keys_processed"] += 1
                state["last_key"] = key
                if key in ("ESCAPE", "ESC"):
                    state["quit"] = True
                elif key == "P":
                    state["paused"] = not state["paused"]
                elif key == "R":
                    state["reset"] = True
                elif key == "SPACE":
                    velocity_controller.reset()
                    heading_controller.reset(measured_heading())
                    command[0, :2].zero_()
                    state["stop_requested"] = True
                elif key == "Q":
                    command[0, 2] -= 0.005
                elif key == "E":
                    command[0, 2] += 0.005
                command[0, 2].clamp_(0.16, 0.24)
                print(f"[KEY] {key} paused={state['paused']} command={command[0].tolist()}", flush=True)

        def keyboard_state(render_count: int) -> dict:
            heading = measured_heading()
            return {
                **state, "command": command[0].tolist(), "render_count": render_count,
                "held_keys": sorted(held_keys), "requested_yaw_rate": velocity_controller.yaw_request,
                "heading_rad": heading, "target_heading_rad": heading_controller.target_heading,
                "heading_error_rad": math.remainder(heading_controller.target_heading - heading, math.tau),
                "heading_kp": heading_controller.kp, "heading_kd": heading_controller.kd,
                "control_steps": environment.control_steps,
                "native_physics_steps": environment.direct.sim.current_time_step_index,
            }

        def save_keyboard_state(render_count: int) -> None:
            write_json(output / "keyboard_state.json", keyboard_state(render_count))

        print("[INFO] Keyboard viewer ready", flush=True)
        last_print = 0.0
        render_count = 0
        while simulation_app.is_running() and not state["quit"]:
            cycle_start = time.monotonic()
            direct = environment.direct
            center = direct.robot.data.root_com_pos_w[0].detach().cpu().numpy()
            direct.sim.set_camera_view(eye=(center + (0.9, -1.2, 0.6)).tolist(), target=center.tolist())
            physics_step_before_render = direct.sim.current_time_step_index
            direct.sim.render()
            if direct.sim.current_time_step_index != physics_step_before_render:
                raise RuntimeError("窗口刷新推进了真实物理步")
            render_count += 1
            if not simulation_app.is_running():
                break
            held_keys, pressed = key_poller.poll()
            handle_keys(pressed)
            if state["quit"]:
                break
            if state["reset"]:
                reset_pose()
                state["reset"] = False
                continue
            if state["paused"] or not direct.sim.is_playing():
                save_keyboard_state(render_count)
                time.sleep(0.02)
                continue

            stop = state["stop_requested"] or "SPACE" in held_keys
            forward, requested_yaw = velocity_controller.update(held_keys | {"SPACE"} if stop else held_keys)
            command[0, 0] = forward
            command[0, 1] = heading_controller.update(
                measured_heading(), requested_yaw, direct.step_dt, stop=stop,
            )
            state["stop_requested"] = False
            if held_keys != last_recorded_held:
                entry = keyboard_state(render_count)
                with (output / "keyboard_events.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
                print(f"[HELD] {sorted(held_keys)} command={command[0].tolist()}", flush=True)
                last_recorded_held = held_keys.copy()
            environment.command.copy_(command)
            current = environment._observation(direct._read_state())
            history[:, -1] = torch.as_tensor(current["frame"], device=args.device)
            with torch.inference_mode():
                action = actor(history.reshape(1, -1)).detach().cpu().numpy().astype("float32", copy=False)
            packet = environment.step(action)
            done = bool(packet["terminated"][0] or packet["truncated"][0])
            if done:
                velocity_controller.reset()
                heading_controller.reset(measured_heading())
                command[0, :2].zero_()
            environment.command.copy_(command)
            current = environment._observation(environment.direct._read_state())
            current_frame = torch.as_tensor(current["frame"], device=args.device)
            if done:
                history = current_frame[:, None].repeat(1, 5, 1)
            else:
                history = torch.cat((history[:, 1:], current_frame[:, None]), dim=1)

            now = time.monotonic()
            if now - last_print >= 0.5:
                metrics = packet["metrics"]
                print(
                    f"[STATE] cmd_vx={float(command[0, 0]):+.2f} cmd_yaw={float(command[0, 1]):+.2f} "
                    f"height={metrics['mean_com_height']:.3f}m tilt={metrics['tilt_mean_rad'] * 57.2958:.2f}deg "
                    f"speed={metrics['xy_speed_mean_m_s']:.3f}m/s nonwheel={metrics['nonwheel_support_mean_n']:.2f}N",
                    flush=True,
                )
                save_keyboard_state(render_count)
                last_print = now
            time.sleep(max(0.0, args.step_seconds - (time.monotonic() - cycle_start)))
    finally:
        if environment is not None:
            environment.close()
        simulation_app.close(skip_cleanup=True)


if __name__ == "__main__":
    main()
