from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import traceback

import numpy as np
import zmq


PROTOCOL = "common_walking_v1"
MAX_BYTES = 128 * 1024 * 1024


def send_message(socket, message):
    arrays, descriptors = [], []

    def split(value):
        if isinstance(value, np.ndarray):
            if value.dtype not in (np.dtype("float32"), np.dtype("int64"), np.dtype("bool")):
                raise TypeError(f"训练通信数组类型无效：{value.dtype}")
            if not np.isfinite(value).all():
                raise FloatingPointError("训练通信数组包含非有限值")
            array = np.ascontiguousarray(value)
            index = len(arrays)
            arrays.append(array)
            descriptors.append({"dtype": array.dtype.str, "shape": list(array.shape), "nbytes": array.nbytes})
            return {"__array__": index}
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise TypeError("训练通信字典键必须为字符串")
            return {key: split(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [split(item) for item in value]
        if value is None or type(value) in (str, int, float, bool):
            return value
        raise TypeError(f"训练通信字段类型无效：{type(value)}")

    header = json.dumps({"message": split(message), "arrays": descriptors}, ensure_ascii=False,
                        allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(header) + sum(value.nbytes for value in arrays) > MAX_BYTES:
        raise ValueError("训练通信消息超出128MiB")
    socket.send_multipart([header, *(memoryview(value) for value in arrays)])


def receive_message(socket):
    frames = socket.recv_multipart()
    if not frames or sum(len(frame) for frame in frames) > MAX_BYTES:
        raise ValueError("训练通信消息为空或超出128MiB")
    header = json.loads(frames[0].decode("utf-8"))
    if not isinstance(header, dict) or set(header) != {"message", "arrays"}:
        raise ValueError("训练通信头字段无效")
    if len(header["arrays"]) != len(frames) - 1:
        raise ValueError("训练通信缓冲数量与描述不同")
    arrays = []
    for spec, raw in zip(header["arrays"], frames[1:], strict=True):
        if not isinstance(spec, dict) or set(spec) != {"dtype", "shape", "nbytes"}:
            raise ValueError("训练通信数组描述字段无效")
        shape = spec["shape"]
        if spec["dtype"] not in ("<f4", "<i8", "|b1") or not isinstance(shape, list) or len(shape) > 3 or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError("训练通信数组形状或类型无效")
        expected = math_product(shape) * np.dtype(spec["dtype"]).itemsize
        if type(spec["nbytes"]) is not int or expected != spec["nbytes"] or len(raw) != expected:
            raise ValueError("训练通信数组字节长度不同")
        array = np.frombuffer(raw, dtype=spec["dtype"]).reshape(shape).copy()
        if not np.isfinite(array).all():
            raise FloatingPointError("训练通信数组包含非有限值")
        arrays.append(array)
    used = []

    def join(value):
        if isinstance(value, dict) and set(value) == {"__array__"}:
            index = value["__array__"]
            if type(index) is not int or not 0 <= index < len(arrays):
                raise ValueError("训练通信数组引用无效")
            used.append(index)
            return arrays[index]
        if isinstance(value, dict):
            return {key: join(item) for key, item in value.items()}
        if isinstance(value, list):
            return [join(item) for item in value]
        return value

    message = join(header["message"])
    if sorted(used) != list(range(len(arrays))):
        raise ValueError("训练通信存在重复或未使用的数组缓冲")
    return message


def math_product(shape):
    result = 1
    for item in shape:
        result *= item
    return result


def serve(environment, config, run_dir):
    from policy_switching.contracts import write_json

    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, int(config["timeout_ms"]))
    socket.setsockopt(zmq.SNDTIMEO, int(config["timeout_ms"]))
    socket.bind(config["endpoint"])
    sequence = 0
    write_json(run_dir / "ready.json", {"protocol": PROTOCOL, "endpoint": config["endpoint"],
                                       "pid": os.getpid(), "metadata": environment.metadata()})
    try:
        while True:
            operation = "invalid"
            try:
                request = receive_message(socket)
                if (not isinstance(request, dict) or set(request) != {"protocol", "seq", "op", "ok", "payload"}
                        or request["protocol"] != PROTOCOL or type(request["seq"]) is not int
                        or request["seq"] != sequence or request["ok"] is not True
                        or not isinstance(request["op"], str) or not isinstance(request["payload"], dict)):
                    raise ValueError("训练服务请求版本、字段或严格序号无效")
                operation, payload = request["op"], request["payload"]
                if operation == "step":
                    if set(payload) != {"action"}:
                        raise ValueError("step必须仅提供未裁剪原始action")
                    response = environment.step(payload["action"])
                elif payload:
                    raise ValueError("非step请求不得带附加字段")
                elif operation == "metadata":
                    response = environment.metadata()
                elif operation == "reset":
                    response = environment.reset()
                elif operation == "audit":
                    response = environment.audit()
                elif operation == "close":
                    response = {"closed": True}
                else:
                    raise ValueError(f"未知训练服务操作：{operation}")
            except BaseException as error:
                if socket.getsockopt(zmq.EVENTS) & zmq.POLLOUT:
                    send_message(socket, {"protocol": PROTOCOL, "seq": sequence, "op": operation, "ok": False,
                        "payload": {"error": type(error).__name__, "message": str(error)}})
                raise
            send_message(socket, {"protocol": PROTOCOL, "seq": sequence, "op": operation, "ok": True, "payload": response})
            sequence += 1
            if operation == "close":
                break
    finally:
        socket.close()
        context.term()


def main():
    parser = argparse.ArgumentParser(description="共同起身物理下的真实行走PPO服务")
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    from .config import load_config
    from policy_switching.contracts import write_json

    config = load_config(args.config)
    if args.device != config["device"]:
        args.device = config["device"]
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    launcher = AppLauncher(args)
    environment = None
    try:
        from .environment import CommonWalkingEnvironment

        environment = CommonWalkingEnvironment(config, run_dir)
        serve(environment, config, run_dir)
    except BaseException as error:
        import omni.kit.app

        traceback.print_exc()
        write_json(run_dir / "service_failure.json", {"error": type(error).__name__, "message": str(error),
                                                    "traceback": traceback.format_exc()})
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        if environment is not None:
            environment.close()
        launcher.app.close()


if __name__ == "__main__":
    main()
