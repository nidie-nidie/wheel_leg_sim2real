from __future__ import annotations

from dataclasses import asdict

import msgpack
import numpy as np
import zmq

from .contracts import (SCHEMA_VERSION, WIRE_VERSION, Snapshot, StepPacket, TaskMetadata,
                        check_array, snapshot_arrays, snapshot_from_arrays)


MAX_MESSAGE_BYTES = 64 * 1024 * 1024
HEADER_KEYS = {"version", "kind", "sequence", "task_signature", "arrays", "data"}
SNAPSHOT_KEYS = set(Snapshot.__dataclass_fields__)
LOCAL_ENDPOINTS = frozenset(("tcp://127.0.0.1:5570", "tcp://127.0.0.1:5572"))


def encode_message(kind: str, sequence: int, signature: str, arrays: dict | None = None,
                   data: dict | None = None) -> list:
    descriptors, buffers = [], []
    for name, source in (arrays or {}).items():
        value = np.ascontiguousarray(source.astype(np.uint8) if source.dtype == np.bool_ else source)
        if value.dtype.str not in ("<f4", "<i8", "|u1"):
            raise TypeError(f"wire数组{name}类型非法：{value.dtype}")
        if not np.isfinite(value).all():
            raise FloatingPointError(f"wire数组{name}包含非有限值")
        descriptors.append({"name": name, "dtype": value.dtype.str,
                            "shape": list(value.shape), "nbytes": value.nbytes})
        buffers.append(memoryview(value))
    header = {"version": WIRE_VERSION, "kind": kind, "sequence": sequence,
              "task_signature": signature, "arrays": descriptors, "data": data or {}}
    frames = [msgpack.packb(header, use_bin_type=True), *buffers]
    if sum(len(frame) if isinstance(frame, bytes) else frame.nbytes for frame in frames) > MAX_MESSAGE_BYTES:
        raise ValueError("消息超过64MiB上限")
    return frames


def decode_message(frames: list[bytes]) -> tuple[dict, dict[str, np.ndarray]]:
    if not frames or sum(len(frame) for frame in frames) > MAX_MESSAGE_BYTES:
        raise ValueError("wire消息为空或超过大小上限")
    header = msgpack.unpackb(frames[0], raw=False, strict_map_key=True)
    if not isinstance(header, dict) or set(header) != HEADER_KEYS:
        raise ValueError("消息头字段不合法")
    if header["version"] != WIRE_VERSION or type(header["sequence"]) is not int:
        raise ValueError("消息版本或序号类型不合法")
    if not isinstance(header["kind"], str) or not isinstance(header["task_signature"], str) or not isinstance(header["data"], dict):
        raise TypeError("消息头类型不合法")
    descriptors = header["arrays"]
    if not isinstance(descriptors, list) or len(descriptors) != len(frames) - 1:
        raise ValueError("消息缓冲数量不匹配")
    arrays = {}
    for spec, frame in zip(descriptors, frames[1:], strict=True):
        if not isinstance(spec, dict) or set(spec) != {"name", "dtype", "shape", "nbytes"}:
            raise ValueError("数组描述字段不合法")
        name, dtype, shape = spec["name"], spec["dtype"], spec["shape"]
        if not isinstance(name, str) or name in arrays or dtype not in ("<f4", "<i8", "|u1"):
            raise ValueError("数组名称或类型不合法")
        if not isinstance(shape, list) or len(shape) > 3 or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError("数组形状不合法")
        nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        if type(spec["nbytes"]) is not int or nbytes != spec["nbytes"] or len(frame) != nbytes:
            raise ValueError("数组字节长度不匹配")
        value = np.frombuffer(frame, dtype=dtype).reshape(shape).copy()
        if not np.isfinite(value).all() or (dtype == "|u1" and (value > 1).any()):
            raise ValueError("数组包含非有限值或非0/1掩码")
        arrays[name] = value
    return header, arrays


def _packet_arrays(packet: StepPacket) -> dict:
    result = {"action": packet.action, "terminated": packet.terminated, "truncated": packet.truncated,
              "raw_action": packet.raw_action, "reward": packet.reward, "reward_terms": packet.reward_terms}
    for name in ("before", "terminal", "current"):
        result.update(snapshot_arrays(getattr(packet, name), name + "."))
    return result


def _check_keys(arrays: dict, expected: set) -> None:
    if set(arrays) != expected:
        raise ValueError("消息数组字段与契约不符")


def _validate_snapshot(snapshot: Snapshot, metadata: TaskMetadata) -> None:
    snapshot.validate(metadata.num_envs)
    check_array("task.state", snapshot.state, (metadata.num_envs, metadata.full_state_dim), "<f4")


class SimulationClient:
    def _check_friction(self, snapshot):
        _validate_snapshot(snapshot, self.metadata)
        randomized = self.metadata.physics.get("randomization")
        expected = (np.asarray(randomized["wheel_friction"], dtype="<f4").reshape(-1, 1)
                    if randomized is not None else np.ones((self.metadata.num_envs, 1), dtype="<f4"))
        if not np.array_equal(snapshot.friction, expected):
            raise ValueError("实际摩擦与HELLO元数据不一致")

    def __init__(self) -> None:
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REQ)
        self._socket.setsockopt(zmq.LINGER, 0)
        self.metadata: TaskMetadata | None = None
        self._sequence = 0
        self._reset = False
        self._closed = False
        self._healthy = True

    def _request(self, kind: str, sequence: int, arrays: dict | None = None,
                 data: dict | None = None, timeout: int = 120_000) -> tuple[dict, dict]:
        if not self._healthy:
            raise RuntimeError("客户端已有协议或传输故障")
        self._healthy = False
        self._socket.setsockopt(zmq.RCVTIMEO, timeout)
        self._socket.setsockopt(zmq.SNDTIMEO, timeout)
        signature = "" if self.metadata is None else self.metadata.task_signature
        self._socket.send_multipart(encode_message(kind, sequence, signature, arrays, data), copy=True)
        header, reply = decode_message(self._socket.recv_multipart())
        if header["kind"] == "ERROR":
            raise RuntimeError(f"仿真服务失败：{header['data']}")
        if header["kind"] != kind + "_REPLY" or header["sequence"] != sequence:
            raise ValueError("消息响应种类或序号不匹配")
        if self.metadata is not None and header["task_signature"] != self.metadata.task_signature:
            raise ValueError("仿真服务任务摘要发生变化")
        self._healthy = True
        return header, reply

    def connect(self, endpoint: str, expected_schema: str = SCHEMA_VERSION) -> TaskMetadata:
        if endpoint not in LOCAL_ENDPOINTS or self.metadata is not None:
            raise ValueError("连接地址或客户端状态不合法")
        if expected_schema != SCHEMA_VERSION:
            raise ValueError("客户端要求的schema不兼容")
        self._socket.connect(endpoint)
        header, arrays = self._request("HELLO", -1, timeout=600_000)
        self._healthy = False
        _check_keys(arrays, set())
        self.metadata = TaskMetadata.from_dict(header["data"])
        if header["task_signature"] != self.metadata.task_signature:
            raise ValueError("HELLO任务摘要不一致")
        self._healthy = True
        return self.metadata

    def reset(self, seed: int) -> Snapshot:
        if self.metadata is None or type(seed) is not int:
            raise ValueError("必须先连接并提供整数随机种子")
        _, arrays = self._request("RESET", -1, data={"seed": seed}, timeout=600_000)
        self._healthy = False
        _check_keys(arrays, SNAPSHOT_KEYS)
        result = snapshot_from_arrays(arrays)
        self._check_friction(result)
        self._sequence, self._reset = 0, True
        self._healthy = True
        return result

    def step(self, action: np.ndarray, sequence: int, *, raw_action: np.ndarray | None = None) -> StepPacket:
        if not self._reset or sequence != self._sequence:
            raise ValueError("STEP前必须RESET且序号连续")
        check_array("action", action, (self.metadata.num_envs, 6), "<f4")
        raw_action = action if raw_action is None else raw_action
        check_array("raw_action", raw_action, (self.metadata.num_envs, 6), "<f4")
        if not np.array_equal(raw_action, action):
            raise ValueError("原始动作必须与仿真输入逐项相同")
        _, arrays = self._request("STEP", sequence, {"action": action, "raw_action": raw_action})
        self._healthy = False
        expected = {"action", "terminated", "truncated", "raw_action", "reward", "reward_terms"} | {
            prefix + "." + key for prefix in ("before", "terminal", "current") for key in SNAPSHOT_KEYS}
        _check_keys(arrays, expected)
        result = StepPacket(sequence, *(snapshot_from_arrays(arrays, name + ".") for name in ("before", "terminal", "current")),
                            arrays["action"], arrays["terminated"].astype(bool), arrays["truncated"].astype(bool),
                            arrays["raw_action"], arrays["reward"], arrays["reward_terms"])
        result.validate(self.metadata.num_envs)
        for snapshot in (result.before, result.terminal, result.current):
            self._check_friction(snapshot)
        if not np.array_equal(result.action, action) or not np.array_equal(result.raw_action, raw_action):
            raise ValueError("服务返回的实际动作与请求不一致")
        self._sequence += 1
        self._healthy = True
        return result

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self.metadata is not None and self._healthy:
                self._request("CLOSE", self._sequence)
        finally:
            self._socket.close()
            self._context.term()
            self._closed = True


class SimulationService:
    @staticmethod
    def serve(env, endpoint: str) -> None:
        if endpoint not in LOCAL_ENDPOINTS:
            raise ValueError("服务仅允许绑定指定localhost端口")
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind(endpoint)
        metadata = env.metadata()
        metadata.validate()
        signature = metadata.task_signature
        sequence, ready, hello = 0, False, False
        print(f"SIMULATION_READY {signature}", flush=True)
        try:
            while True:
                kind, request_sequence = "UNKNOWN", -1
                try:
                    header, arrays = decode_message(socket.recv_multipart())
                    kind, request_sequence = header["kind"], header["sequence"]
                    data = header["data"]
                    reply, reply_data = {}, {}
                    if kind != "HELLO" and (not hello or header["task_signature"] != signature):
                        raise ValueError("HELLO尚未完成或任务摘要不符")
                    if kind == "HELLO":
                        if hello or request_sequence != -1 or header["task_signature"] != "" or arrays or data:
                            raise ValueError("HELLO状态非法")
                        reply_data, hello = asdict(metadata), True
                    elif kind == "RESET":
                        if arrays or set(data) != {"seed"} or type(data["seed"]) is not int or request_sequence != -1:
                            raise ValueError("RESET字段不合法")
                        snapshot = env.reset(data["seed"])
                        _validate_snapshot(snapshot, metadata)
                        reply, sequence, ready = snapshot_arrays(snapshot), 0, True
                    elif kind == "STEP":
                        if not ready or request_sequence != sequence or data or set(arrays) != {"action", "raw_action"}:
                            raise ValueError("STEP时序或字段不合法")
                        check_array("action", arrays["action"], (metadata.num_envs, 6), "<f4")
                        check_array("raw_action", arrays["raw_action"], (metadata.num_envs, 6), "<f4")
                        if not np.array_equal(arrays["raw_action"], arrays["action"]):
                            raise ValueError("原始动作必须与仿真输入逐项相同")
                        packet = env.step(arrays["action"], raw_action=arrays["raw_action"])
                        packet.validate(metadata.num_envs)
                        for snapshot in (packet.before, packet.terminal, packet.current):
                            _validate_snapshot(snapshot, metadata)
                        if not np.array_equal(packet.raw_action, arrays["raw_action"]):
                            raise ValueError("真实原始动作与请求不一致")
                        reply = _packet_arrays(packet)
                        sequence += 1
                    elif kind == "CLOSE":
                        if arrays or data or request_sequence != sequence:
                            raise ValueError("CLOSE时序或字段不合法")
                    else:
                        raise ValueError(f"未知请求：{kind}")
                    socket.send_multipart(encode_message(kind + "_REPLY", request_sequence, signature, reply, reply_data), copy=True)
                    if kind == "CLOSE":
                        break
                except Exception as error:
                    socket.send_multipart(encode_message("ERROR", request_sequence, signature,
                                                         data={"type": type(error).__name__, "message": str(error)}))
                    raise
        finally:
            socket.close()
            context.term()
            env.close()
