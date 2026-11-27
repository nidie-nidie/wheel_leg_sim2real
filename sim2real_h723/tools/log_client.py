import argparse
import hashlib
import json
from pathlib import Path
import struct
import time
import uuid
import zlib


MAGIC = 0x31554C48
MAX_PAYLOAD = 512
HEADER = struct.Struct("<IHHII16sIIII12sI")
INFO, LIST, READ, CONFIG, ERASE = range(1, 6)


def encode_frame(op, request_id, session_id=bytes(16), offset=0, length=0, payload=b"", status=0, flags=0):
    if len(session_id) != 16 or len(payload) > MAX_PAYLOAD:
        raise ValueError("frame bounds")
    header = HEADER.pack(MAGIC, 1, op, request_id, status, session_id, offset, length, len(payload), flags, bytes(12), 0)
    crc = zlib.crc32(payload, zlib.crc32(header[:60]))
    return header[:60] + struct.pack("<I", crc) + payload


def decode_frame(raw):
    if len(raw) < 64:
        raise ValueError("short frame")
    v = HEADER.unpack(raw[:64])
    if v[0] != MAGIC or v[1] != 1 or v[8] > MAX_PAYLOAD or len(raw) != 64 + v[8] or v[10] != bytes(12) or v[11] != zlib.crc32(raw[64:], zlib.crc32(raw[:60])):
        raise ValueError("frame header/CRC")
    return dict(op=v[2], request_id=v[3], status=v[4], session_id=v[5], offset=v[6], length=v[7], flags=v[9], payload=raw[64:])


class LogClient:
    def __init__(self, stream, timeout=3.0):
        self.stream = stream
        self.timeout = timeout
        self.request_id = 0
        self.buffer = bytearray()

    def request(self, op, session_id=bytes(16), offset=0, length=0, payload=b"", flags=0, timeout=None):
        self.request_id = (self.request_id + 1) & 0xFFFFFFFF
        frame = encode_frame(op, self.request_id, session_id, offset, length, payload, flags=flags)
        if self.stream.write(frame) != len(frame):
            raise IOError("incomplete USB log command write")
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        while time.monotonic() < deadline:
            self.buffer.extend(self.stream.read(576))
            while len(self.buffer) >= 64:
                if self.buffer[:4] != struct.pack("<I", MAGIC):
                    del self.buffer[0]
                    continue
                size = struct.unpack_from("<I", self.buffer, 40)[0]
                if size > MAX_PAYLOAD:
                    del self.buffer[0]
                    continue
                if len(self.buffer) < 64 + size:
                    break
                raw = bytes(self.buffer[:64 + size])
                del self.buffer[:64 + size]
                response = decode_frame(raw)
                if response["request_id"] != self.request_id:
                    continue
                if response["op"] != op or response["session_id"] != session_id or response["offset"] != offset:
                    raise ValueError("response identity mismatch")
                if response["status"]:
                    raise RuntimeError(f"device status {response['status']}")
                return response
        raise TimeoutError("USB log response timeout; reconnect/read is safe, erase is never implicit")

    def info(self):
        r = self.request(INFO)
        if len(r["payload"]) != 32:
            raise ValueError("INFO schema")
        values = struct.unpack("<8I", r["payload"])
        return dict(zip(("flash_bytes", "data_pages", "state", "session_count", "next_page", "orphan_pages", "error", "hardware_verified"), values))

    def list_sessions(self):
        count = self.info()["session_count"]
        entries = []
        for index in range(0, count, 8):
            payload = self.request(LIST, offset=index, length=min(8, count - index))["payload"]
            if len(payload) % 64:
                raise ValueError("LIST entry size")
            for row in struct.iter_unpack("<16sIIB7s32s", payload):
                entries.append(dict(session_id=row[0].hex(), start_page=row[1], page_count=row[2], state=row[3], manifest_sha256=row[5].hex()))
        if len(entries) != count:
            raise ValueError("LIST count")
        return entries

    def read_chunk(self, session_id, offset, length):
        if not 0 < length <= MAX_PAYLOAD:
            raise ValueError("READ chunk size")
        return self.request(READ, bytes.fromhex(session_id), offset, length)

    def format_logs(self, manifest, output, timeout=1200.0):
        manifest, output = Path(manifest), Path(output)
        identity = manifest.read_bytes()
        if not 0 < len(identity) <= 4096 or timeout <= 0:
            raise ValueError("compiled manifest size or format timeout")
        epoch = uuid.uuid4().bytes
        config_sha = hashlib.sha256(identity).digest()
        report = dict(operation="ERASE_LOG_PARTITION", submitted=False, complete=False,
                      partition_epoch=epoch.hex(), manifest_path=str(manifest.resolve()),
                      manifest_sha256=config_sha.hex(), hardware_verified=False,
                      board_identity_verified=False, states=[])

        def save():
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")

        save()
        try:
            before = self.info()
            report["states"].append(before)
            if before["flash_bytes"] != 8388608 or before["data_pages"] != 32736:
                raise ValueError("unexpected log partition capacity")
            if before["state"] not in (0, 2, 4, 8):
                raise RuntimeError("logger is not available for explicit disabled format")
            reply = self.request(ERASE, payload=epoch + config_sha + b"ERASELOG")
            report["submitted"] = True
            report["ack_request_id"] = reply["request_id"]
            save()
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                status = self.info()
                report["states"].append(status)
                save()
                if status["state"] == 8 or status["error"]:
                    raise RuntimeError(f"device format fault: {status}")
                if status["state"] in (2, 4):
                    report["complete"] = True
                    save()
                    return report
                time.sleep(.1)
            raise TimeoutError("format completion deadline; preserve report and inspect INFO")
        except Exception as error:
            report["failure"] = dict(type=type(error).__name__, message=str(error))
            save()
            raise

    def download(self, session_id, output, resume=True, digest_timeout=180.0):
        output = Path(output)
        entry = next((e for e in self.list_sessions() if e["session_id"] == session_id), None)
        if entry is None:
            raise ValueError("unknown session")
        total = entry["page_count"] * 256
        metadata_path = output.with_suffix(output.suffix + ".download.json")
        offset = 0
        if output.exists() and resume:
            if not metadata_path.exists():
                raise ValueError("resume requires stored identity")
            prior = json.loads(metadata_path.read_text(encoding="utf-8"))
            if prior["entry"] != entry or prior["expected_bytes"] != total:
                raise ValueError("resume session identity changed")
            offset = output.stat().st_size
            if offset > total:
                raise ValueError("resume file too long")
        metadata = dict(entry=entry, expected_bytes=total, complete=False, hardware_verified=False)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        with output.open("ab" if offset else "wb") as stream:
            while offset < total:
                response = self.read_chunk(session_id, offset, min(512, total - offset))
                payload = response["payload"]
                if response["length"] != total or not payload or len(payload) > total - offset:
                    raise ValueError("READ total/length")
                stream.write(payload)
                stream.flush()
                offset += len(payload)
        local_sha = hashlib.sha256(output.read_bytes()).hexdigest()
        digest_response = self.request(READ, bytes.fromhex(session_id), flags=1, timeout=digest_timeout)
        if digest_response["flags"] != 1 or digest_response["length"] != total or len(digest_response["payload"]) != 32 or digest_response["payload"].hex() != local_sha:
            raise ValueError("whole-session SHA mismatch; preserve partial download for diagnosis")
        metadata.update(complete=True, bytes=offset, sha256=local_sha, device_sha256=local_sha)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata


def main():
    parser = argparse.ArgumentParser(description="H723 USB CDC logger client; formatting requires explicit confirmation while motors are disabled")
    parser.add_argument("--port", required=True)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--list", action="store_true")
    operation.add_argument("--session")
    operation.add_argument("--format", action="store_true", help="erase the entire W25 log partition; motors must be confirmed disabled")
    parser.add_argument("--confirm", choices=["ERASELOG"], help="required explicit acknowledgement for --format")
    parser.add_argument("--manifest", type=Path, help="exact compiled manifest file whose SHA identifies this log partition")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--format-timeout", type=float, default=1200.0,
                        help="format completion deadline in seconds; actual flash timing remains unmeasured")
    parser.add_argument("--digest-timeout", type=float, default=180.0,
                        help="whole-extent background SHA deadline in seconds; throughput is not yet measured")
    args = parser.parse_args()
    if args.session and not args.output:
        parser.error("--session requires --output FILE")
    if args.format and (args.confirm != "ERASELOG" or not args.manifest or not args.output):
        parser.error("--format requires --confirm ERASELOG --manifest FILE --output REPORT.json")
    if not args.format and (args.confirm or args.manifest):
        parser.error("--confirm and --manifest apply only to --format")
    if args.digest_timeout <= 0 or args.format_timeout <= 0:
        parser.error("timeouts must be positive")
    import serial
    with serial.Serial(args.port, 921600, timeout=0.05, write_timeout=1) as stream:
        client = LogClient(stream)
        if args.format:
            result = client.format_logs(args.manifest, args.output, timeout=args.format_timeout)
        else:
            result = client.list_sessions() if args.list else client.download(args.session, args.output, digest_timeout=args.digest_timeout)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
