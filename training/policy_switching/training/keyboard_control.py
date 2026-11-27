from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import os


def control_heading_wxyz(quaternion) -> float:
    w, x, y, z = (float(value) for value in quaternion)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("车头四元数必须有限且具有非零长度")
    w, x, y, z = (value / norm for value in (w, x, y, z))
    # ControlFrameV1前向为USD局部−Y，使用其真实世界水平投影。
    forward_x = 2 * (w * z - x * y)
    forward_y = -(1 - 2 * (x * x + z * z))
    if math.hypot(forward_x, forward_y) < 1e-6:
        raise ValueError("车头接近垂直，无法定义水平航向")
    return math.atan2(forward_y, forward_x)


class HeldVelocityCommandController:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.forward = 0.0
        self.yaw_request = 0.0

    @staticmethod
    def _axis(current, held, positive, negative, step, maximum):
        increasing = bool(held & positive)
        decreasing = bool(held & negative)
        if increasing == decreasing:
            return 0.0
        return max(-maximum, min(maximum, current + (step if increasing else -step)))

    def update(self, held: set[str]) -> tuple[float, float]:
        if "SPACE" in held:
            self.reset()
        else:
            forward = bool(held & {"W", "UP"})
            backward = bool(held & {"S", "DOWN"})
            self.forward = 1.5 * (forward - backward)
            self.yaw_request = self._axis(self.yaw_request, held, {"A", "LEFT"}, {"D", "RIGHT"}, .10, 1.0)
        return self.forward, self.yaw_request


class HeadingController:
    kp = 1.0
    kd = 0.0
    max_yaw = 1.0

    def __init__(self):
        self.target_heading: float | None = None

    def reset(self, heading: float) -> None:
        if not math.isfinite(heading):
            raise ValueError("航向必须有限")
        self.target_heading = math.remainder(heading, math.tau)

    def update(self, heading: float, requested_yaw_rate: float, dt: float, *, stop: bool = False) -> float:
        if not all(math.isfinite(value) for value in (heading, requested_yaw_rate, dt)) or dt <= 0:
            raise ValueError("航向、转向请求和正控制周期必须有限")
        if self.target_heading is None or stop:
            self.reset(heading)
        if stop:
            return 0.0
        requested = max(-self.max_yaw, min(self.max_yaw, requested_yaw_rate))
        self.target_heading = math.remainder(self.target_heading + requested * dt, math.tau)
        error = math.remainder(self.target_heading - math.remainder(heading, math.tau), math.tau)
        return max(-self.max_yaw, min(self.max_yaw, self.kp * error))


class WindowsForegroundKeyPoller:
    keys = {"W": 0x57, "S": 0x53, "A": 0x41, "D": 0x44,
            "UP": 0x26, "DOWN": 0x28, "LEFT": 0x25, "RIGHT": 0x27, "SPACE": 0x20,
            "Q": 0x51, "E": 0x45, "R": 0x52, "P": 0x50, "ESCAPE": 0x1B}

    def __init__(self):
        if os.name != "nt":
            raise OSError("键盘回放的前台按住读取需要Windows")
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.GetForegroundWindow.argtypes = ()
        self._user32.GetForegroundWindow.restype = wintypes.HWND
        self._user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
        self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self._user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
        self._user32.GetAsyncKeyState.restype = ctypes.c_short
        self._process_id = os.getpid()
        self._was_down = {name: False for name in self.keys}

    def poll(self) -> tuple[set[str], tuple[str, ...]]:
        process_id = wintypes.DWORD()
        self._user32.GetWindowThreadProcessId(self._user32.GetForegroundWindow(), ctypes.byref(process_id))
        focused = process_id.value == self._process_id
        held, pressed = set(), []
        for name, code in self.keys.items():
            key_state = self._user32.GetAsyncKeyState(code)
            down = bool(key_state & 0x8000)
            if focused:
                if down:
                    held.add(name)
                if key_state & 1 or (down and not self._was_down[name]):
                    pressed.append(name)
            self._was_down[name] = down
        return held, tuple(pressed)
