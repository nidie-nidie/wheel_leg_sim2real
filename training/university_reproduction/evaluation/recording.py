from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class EvaluationRecording:
    def __init__(self, backend, output, name):
        import imageio.v2 as imageio
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom, UsdLux

        if backend.count != 8:
            raise ValueError("固定姿态录像必须为八个环境")
        self.backend, self.output, self.name = backend, Path(output), name
        self.imageio, self.gf = imageio, Gf
        self.operations, self.products, self.annotators = [], [], []
        self.frames, self.times, self.last_tiles = 0, [], [None] * 8
        self.terminal_tiles = {}
        light = UsdLux.DomeLight.Define(backend.sim.stage, "/World/EvaluationVisualLight")
        light.CreateIntensityAttr(1600.)
        for index in range(8):
            path = f"/World/EvaluationCamera{index}"
            camera = UsdGeom.Camera.Define(backend.sim.stage, path)
            camera.CreateFocalLengthAttr(22.)
            camera.CreateHorizontalApertureAttr(20.955)
            camera.CreateClippingRangeAttr(Gf.Vec2f(.005, 1000.))
            self.operations.append(camera.AddTransformOp())
            product = rep.create.render_product(path, (480, 360))
            annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
            annotator.attach(product)
            self.products.append(product)
            self.annotators.append(annotator)
        self.writer = imageio.get_writer(str(self.output / "video.mp4"), fps=25,
                                         codec="libx264", quality=8, macro_block_size=16)

    def _render(self, optional=False):
        backend, gf = self.backend, self.gf
        before = (backend.robot.data.joint_pos.clone(), backend.robot.data.joint_vel.clone(),
                  backend.robot.data.root_link_state_w.clone(), backend.response.steps.clone(),
                  backend.response.history.clone(), backend.response.wheel_state.clone())
        clock = (int(backend.sim.current_time_step_index), float(backend.sim.current_time))
        centers = backend.state()["task_com_position_w"].cpu().numpy()
        for operation, center in zip(self.operations, centers, strict=True):
            eye = center + np.asarray((1.05, -1.1, .58))
            operation.Set(gf.Matrix4d().SetLookAt(gf.Vec3d(*eye.astype(float)),
                gf.Vec3d(*center.astype(float)), gf.Vec3d(0., 0., 1.)).GetInverse())
        backend.sim.render()
        after = (backend.robot.data.joint_pos, backend.robot.data.joint_vel,
                 backend.robot.data.root_link_state_w, backend.response.steps,
                 backend.response.history, backend.response.wheel_state)
        if clock != (int(backend.sim.current_time_step_index), float(backend.sim.current_time)):
            raise RuntimeError("相机渲染推进了真实物理时钟")
        if any(not torch.equal(first, second) for first, second in zip(before, after, strict=True)):
            raise RuntimeError("相机渲染改变了机构状态或PACE状态")
        images = [np.asarray(annotator.get_data()) for annotator in self.annotators]
        if optional and any(value.size == 0 for value in images):
            return None
        if not all(value.dtype == np.uint8 and value.shape[:2] == (360, 480)
                   and value.ndim == 3 and value.shape[2] >= 3 for value in images):
            raise ValueError("真实相机没有返回480×360 RGB图像")
        return [value[..., :3].copy() for value in images]

    def warmup(self):
        for _ in range(16):
            self._render(optional=True)

    def capture(self, time_s, phase, measurements, reasons, *, initial=False, write_video=True):
        from PIL import Image, ImageDraw

        images = self._render()
        for index, tile in enumerate(images):
            if int(phase[index]) in (4, 5) and index not in self.terminal_tiles:
                fault = self.backend.evaluation_terminal.get(index)
                if fault is not None and self.last_tiles[index] is not None:
                    tile = self.last_tiles[index].copy()
                self.terminal_tiles[index] = {"image": tile.copy(), "time_s": time_s,
                    "height_m": fault["height_m"] if fault else float(measurements["height_m"][index]),
                    "tilt_rad": fault["tilt_rad"] if fault else float(measurements["tilt_rad"][index]),
                    "phase": int(phase[index]), "physical_failure_image_is_last_valid": fault is not None}
            terminal = self.terminal_tiles.get(index)
            if terminal is not None:
                tile = terminal["image"].copy()
                row_time, height, tilt = terminal["time_s"], terminal["height_m"], terminal["tilt_rad"]
            else:
                row_time, height, tilt = time_s, measurements["height_m"][index], measurements["tilt_rad"][index]
                self.last_tiles[index] = tile.copy()
            image = Image.fromarray(tile)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 479, 60), fill=(245, 245, 245))
            draw.text((6, 5), f"pose {index} | {self.name} | t={row_time:.2f}s", fill=(0, 0, 0))
            draw.text((6, 23), f"phase={phase[index]} height={height:.3f}m "
                      f"tilt={np.degrees(tilt):.1f}deg", fill=(0, 0, 0))
            if reasons[index]:
                suffix = " | last valid image" if terminal["physical_failure_image_is_last_valid"] else ""
                draw.text((6, 41), f"FAILED: {reasons[index]}{suffix}", fill=(180, 0, 0))
            elif terminal:
                draw.text((6, 41), "DONE | terminal state frozen", fill=(0, 100, 0))
            images[index] = np.asarray(image)
        mosaic = np.concatenate((np.concatenate(images[:4], axis=1),
                                 np.concatenate(images[4:], axis=1)), axis=0)
        if write_video:
            self.writer.append_data(mosaic)
            self.times.append(float(time_s))
            self.frames += 1
        if initial:
            self.imageio.imwrite(self.output / "initial.png", mosaic)
        self.final_image = mosaic

    def close(self):
        self.writer.close()
        self.imageio.imwrite(self.output / "final.png", self.final_image)
        (self.output / "video_frames.json").write_text(json.dumps({
            "schema": "FourPolicyEvaluationRecordingV1", "fps": 25, "frames": self.frames,
            "simulation_times_s": self.times, "pose_ids": list(range(8)),
            "failed_tiles": "freeze_last_valid_render_with_failure_label",
            "terminal_tiles": {str(index): {key: value for key, value in row.items() if key != "image"}
                               for index, row in self.terminal_tiles.items()},
            "final_png_includes_terminal_between_video_sample_times": True,
            "separate_randomized_session": True, "render_does_not_advance_physics": True,
            "resolution": [1920, 720]}, indent=2), encoding="utf-8")
        for annotator, product in zip(self.annotators, self.products, strict=True):
            annotator.detach(product)
        for product in self.products:
            product.destroy()
