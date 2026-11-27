from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from policy_switching.contracts import digest, write_json


class Recording:
    def __init__(self, backend, output, name):
        if backend.count != 8:
            raise ValueError("MuJoCo组合录像要求八个配对子集试次")
        self.backend, self.output, self.name = backend, Path(output), name
        self.path = self.output / "video.mp4"
        self.writer = imageio.get_writer(str(self.path), fps=25, codec="libx264", quality=8,
                                         macro_block_size=16)
        self.records, self.last, self.terminal = [], {}, {}
        self.closed = False

    def capture(self, time_s, phase, measurements, reasons, *, initial=False, write_video=True):
        if self.closed:
            raise ValueError("录像已经关闭")
        labels = ("RECOVERY", "TRANSFER", "WALK_STAND", "WALK", "DONE", "FAILED")
        tiles = []
        for index in range(8):
            before = (self.backend.data[index].qpos.copy(), self.backend.data[index].qvel.copy(),
                      float(self.backend.data[index].time))
            tile = self.backend.render(index, width=480, height=360)
            after = (self.backend.data[index].qpos, self.backend.data[index].qvel,
                     float(self.backend.data[index].time))
            if not all(np.array_equal(a, b) for a, b in zip(before, after, strict=True)):
                raise RuntimeError("MuJoCo渲染改变了物理状态或时钟")
            if tile.shape != (360, 480, 3) or tile.dtype != np.uint8:
                raise ValueError("MuJoCo相机返回图像维度错误")
            p = int(phase[index])
            if p in (4, 5) and index not in self.terminal:
                self.terminal[index] = (tile.copy(), float(time_s))
            if index in self.terminal:
                tile, terminal_time = self.terminal[index]
                tile = tile.copy()
            else:
                terminal_time = None
            self.last[index] = tile.copy()
            image = Image.fromarray(tile)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 480, 57), fill=(20, 25, 31))
            draw.text((8, 5), f"{self.name} | pose {index} | {labels[p]} | {time_s:.2f}s", fill="white")
            height = float(measurements["height_m"][index])
            tilt = np.rad2deg(float(measurements["tilt_rad"][index]))
            fault = getattr(self.backend, "evaluation_terminal", {}).get(index)
            if fault is not None:
                height = float(fault["height_m"])
                tilt = np.rad2deg(float(fault["tilt_rad"]))
            draw.text((8, 21), f"Task COM {height:.3f}m | tilt {tilt:.1f}deg", fill="white")
            if reasons[index]:
                draw.text((8, 37), reasons[index], fill=(255, 160, 110))
            elif terminal_time is not None:
                draw.text((8, 37), f"Terminal state held at {terminal_time:.2f}s", fill=(150, 255, 160))
            tiles.append(np.asarray(image))
        frame = np.concatenate((np.concatenate(tiles[:4], axis=1),
                                np.concatenate(tiles[4:], axis=1)), axis=0)
        if initial:
            imageio.imwrite(self.output / "initial.png", frame)
        if write_video:
            self.writer.append_data(frame)
            self.records.append({"frame": len(self.records), "time_s": float(time_s),
                                 "phase": np.asarray(phase).astype(int).tolist(),
                                 "reasons": list(reasons)})
        imageio.imwrite(self.output / "final.png", frame)

    def close(self):
        if self.closed:
            raise ValueError("录像不可重复关闭")
        self.writer.close()
        self.closed = True
        count, first_shape = 0, None
        reader = imageio.get_reader(self.path)
        try:
            for frame in reader:
                if frame.dtype != np.uint8 or frame.shape != (720, 1920, 3):
                    raise ValueError("交付视频解码维度错误")
                count += 1
                first_shape = frame.shape
        finally:
            reader.close()
        if count != len(self.records) or count == 0:
            raise ValueError("交付视频帧数与真实记录不符")
        result = {"completed": True, "path": str(self.path), "bytes": self.path.stat().st_size,
                  "sha256": digest(self.path), "decoded_frames": count, "frame_shape": first_shape,
                  "fps": 25, "duration_s": count / 25., "env_indices": list(range(8)),
                  "source": "same_MuJoCo_quantitative_case_first_eight_replay",
                  "cpu_full_decode_passed": True, "frames": self.records}
        write_json(self.output / "video.json", result)
        return result
