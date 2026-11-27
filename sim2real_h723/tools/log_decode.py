import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib


FLASH_BYTES = 8388608
DATA_ADDRESS = 8192
DATA_PAGES = 32736
PAGE_MAGIC = 0x31474C48
DIR_MAGIC = 0x31444C48
SNAPSHOT = struct.Struct("<IQIQ6h4B6f6f6H6HII")


def crc_skip(data, offset):
    return zlib.crc32(data[offset + 4:], zlib.crc32(data[:offset]))


def decode_snapshot(data):
    if len(data) != 120 or struct.unpack_from("<I", data, 112)[0] != crc_skip(data, 112):
        raise ValueError("snapshot size/CRC")
    v = SNAPSHOT.unpack(data)
    result = dict(seq=v[0], snapshot_us=v[1], rc_seq=v[2], rc_rx_us=v[3],
                  rc_channels=list(v[4:10]), enable=v[10], phase=v[11],
                  valid_mask=v[12], status=v[13], q=list(v[14:20]),
                  dq=list(v[20:26]), rx_age_us=list(v[26:32]), rx_seq=list(v[32:38]))
    if v[-1] or result["enable"] > 1 or result["valid_mask"] & 0xC0 or result["rc_rx_us"] > result["snapshot_us"]:
        raise ValueError("snapshot reserved/flags/time")
    for i in range(6):
        if result["valid_mask"] & (1 << i) and (not math.isfinite(result["q"][i]) or not math.isfinite(result["dq"][i]) or result["rx_age_us"][i] == 65535):
            raise ValueError("snapshot valid feedback")
    return result


def decode_page(data):
    if len(data) != 256:
        raise ValueError("page size")
    magic, page, count, fmt, crc = struct.unpack_from("<IIHHI", data)
    if magic != PAGE_MAGIC or page >= DATA_PAGES or fmt not in (1, 2, 3, 4) or crc != crc_skip(data, 12):
        raise ValueError("page header/CRC")
    payload = data[16:]
    result = dict(global_page=page, count=count, format=fmt)
    if fmt == 2:
        if count > 2 or payload[count * 120:] != b"\xff" * (240 - count * 120):
            raise ValueError("snapshot page count/padding")
        result["snapshots"] = [decode_snapshot(payload[i * 120:(i + 1) * 120]) for i in range(count)]
    elif count != 1:
        raise ValueError("non-snapshot page count")
    if fmt == 1:
        sid, total, offset, size, index, fragments, reserved, sha = struct.unpack_from("<16sIIHHHH32s", payload)
        if not 0 < total <= 4096 or reserved or fragments != (total + 175) // 176 or index >= fragments or offset != index * 176 or size != min(176, total - offset) or not 0 < size <= 176 or payload[64 + size:] != b"\xff" * (176 - size):
            raise ValueError("begin fragment")
        result["begin"] = dict(session_id=sid.hex(), total=total, offset=offset, size=size, index=index, fragments=fragments, manifest_sha256=sha.hex(), fragment=payload[64:64 + size])
    elif fmt == 3:
        sid, start, pages, samples, dropped, first_us, last_us, reason, flags, sha, reserved = struct.unpack_from("<16sIIIIQQII32s8s", payload)
        if reserved != bytes(8) or payload[96:] != b"\xff" * 144 or last_us < first_us:
            raise ValueError("end fields/padding")
        result["end"] = dict(session_id=sid.hex(), start_page=start, data_pages=pages, snapshot_count=samples, dropped_count=dropped, start_us=first_us, end_us=last_us, reason=reason, flags=flags, stream_sha256=sha.hex())
    return result


def decode_directory(data):
    if len(data) != 4096:
        raise ValueError("directory size")
    magic, version, header_bytes, generation, count, capacity, next_page, epoch, config, crc, flags = struct.unpack_from("<IHHQHHI16s32sII", data)
    if (magic, version, header_bytes, capacity, flags) != (DIR_MAGIC, 1, 80, 48, 0) or not generation or count > 48 or next_page > DATA_PAGES or crc != crc_skip(data, 72):
        raise ValueError("directory header/CRC")
    entries, previous_end, ids, opens = [], 0, set(), 0
    for i in range(count):
        sid, start, pages, state, reserved, sha = struct.unpack_from("<16sIIB7s32s", data, 80 + i * 64)
        if sid == bytes(16) or sid in ids or reserved != bytes(7) or state not in (1, 2, 3, 4) or start < previous_end or start >= DATA_PAGES or pages > DATA_PAGES - start or (state not in (1, 3) and not pages):
            raise ValueError("directory entry")
        if state == 1:
            opens += 1
            if i != count - 1:
                raise ValueError("OPEN must be last")
        ids.add(sid)
        previous_end = start + pages
        entries.append(dict(session_id=sid.hex(), start_page=start, page_count=pages, state=state, manifest_sha256=sha.hex()))
    if opens > 1 or previous_end > next_page or data[80 + count * 64:] != b"\xff" * (4096 - 80 - count * 64):
        raise ValueError("directory extent/padding")
    return dict(generation=generation, next_page=next_page, partition_epoch=epoch.hex(), config_sha256=config.hex(), entries=entries)


def select_directory(a, b):
    valid = []
    failures = []
    for slot, data in enumerate((a, b)):
        try:
            valid.append((decode_directory(data), slot, data))
        except ValueError as error:
            failures.append(dict(slot=slot, error=str(error)))
    if not valid:
        raise ValueError("no valid directory; preserve partition for orphan analysis")
    if len(valid) == 2 and valid[0][0]["generation"] == valid[1][0]["generation"] and a != b:
        raise ValueError("equal-generation directory conflict")
    selected = max(valid, key=lambda v: v[0]["generation"])
    return selected[0], selected[1], failures


def validate_session(data, entry, start_page=None):
    if len(data) % 256:
        raise ValueError("session is not page aligned")
    start = entry["start_page"] if start_page is None else start_page
    result = dict(session_id=entry["session_id"], state="partial", valid_pages=0, snapshots=0, begin_verified=False, end_verified=False, failure=None)
    manifest = bytearray()
    stream = hashlib.sha256()
    rows = []
    fragments = 0
    last_seq = None
    last_us = None
    for i in range(len(data) // 256):
        raw = data[i * 256:(i + 1) * 256]
        if raw == b"\xff" * 256:
            break
        try:
            page = decode_page(raw)
            if page["global_page"] != start + i:
                raise ValueError("physical/global page mismatch")
            if not result["begin_verified"]:
                begin = page.get("begin")
                if begin is None or begin["session_id"] != entry["session_id"] or begin["manifest_sha256"] != entry["manifest_sha256"] or begin["index"] != fragments or begin["offset"] != len(manifest):
                    raise ValueError("begin identity/order")
                manifest.extend(begin["fragment"])
                fragments += 1
                if fragments == begin["fragments"]:
                    if len(manifest) != begin["total"] or hashlib.sha256(manifest).hexdigest() != entry["manifest_sha256"]:
                        raise ValueError("manifest SHA")
                    result["begin_verified"] = True
            elif page["format"] == 2:
                new_rows = []
                candidate_last = last_seq
                candidate_us = last_us
                for row in page["snapshots"]:
                    if (candidate_last is None and row["seq"] != 0) or (candidate_last is not None and (row["seq"] != candidate_last + 1 or row["snapshot_us"] <= candidate_us)):
                        raise ValueError("snapshot sequence/time")
                    candidate_last = row["seq"]
                    candidate_us = row["snapshot_us"]
                    new_rows.append(row)
                rows.extend(new_rows)
                last_seq = candidate_last
                last_us = candidate_us
                result["snapshots"] = len(rows)
            elif page["format"] == 3:
                end = page["end"]
                if end["session_id"] != entry["session_id"] or end["start_page"] != start or end["data_pages"] != i + 1 or end["snapshot_count"] != len(rows) or end["stream_sha256"] != stream.hexdigest():
                    raise ValueError("end identity/count/SHA")
                result.update(state="sealed", end_verified=True, end=end, valid_pages=i + 1)
                break
            elif page["format"] != 4:
                raise ValueError("unexpected page format")
            stream.update(raw)
            result["valid_pages"] += 1
        except ValueError as error:
            result["failure"] = dict(page=start + i, error=str(error))
            break
    if not result["end_verified"] and result["begin_verified"] and not rows and not result["failure"]:
        result["state"] = "prepared"
    if entry.get("state") == 2 and result["valid_pages"] != entry["page_count"]:
        if result["failure"] is None:
            result["failure"] = dict(error="sealed directory extent mismatch")
        result["state"] = "partial"
    if entry.get("state") == 3 or (entry.get("state") == 2 and not result["end_verified"]):
        result["state"] = "partial"
    result["manifest_hex"] = manifest.hex()
    result["rows"] = rows
    return result


def scan_partition(path):
    data = Path(path).read_bytes()
    if len(data) != FLASH_BYTES:
        raise ValueError("expected complete 8MiB partition")
    directory, slot, failures = select_directory(data[:4096], data[4096:8192])
    report = dict(source=str(Path(path).resolve()), source_sha256=hashlib.sha256(data).hexdigest(), selected_slot=slot, directory=directory, rejected_directories=failures, sessions=[], orphan_ranges=[])
    claimed = set()
    highwater = 0
    for i, entry in enumerate(directory["entries"]):
        limit = directory["entries"][i + 1]["start_page"] if i + 1 < len(directory["entries"]) else DATA_PAGES
        if entry["state"] != 1:
            limit = entry["start_page"] + entry["page_count"]
        session = validate_session(data[DATA_ADDRESS + entry["start_page"] * 256:DATA_ADDRESS + limit * 256], entry)
        claimed.update(range(entry["start_page"], entry["start_page"] + session["valid_pages"]))
        report["sessions"].append(session)
    for page in range(DATA_PAGES):
        if data[DATA_ADDRESS + page * 256:DATA_ADDRESS + (page + 1) * 256] == b"\xff" * 256:
            continue
        highwater = page + 1
        if page not in claimed:
            if report["orphan_ranges"] and report["orphan_ranges"][-1][1] == page:
                report["orphan_ranges"][-1][1] = page + 1
            else:
                report["orphan_ranges"].append([page, page + 1])
    report["occupied_highwater"] = highwater
    report["hardware_verified"] = False
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("partition", type=Path)
    parser.add_argument("--session-metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.partition.stat().st_size == FLASH_BYTES and args.session_metadata is None:
        report = scan_partition(args.partition)
    else:
        sidecar = args.session_metadata or args.partition.with_suffix(args.partition.suffix + ".download.json")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        data = args.partition.read_bytes()
        entry = metadata["entry"]
        if len(data) > entry["page_count"] * 256:
            raise ValueError("session file exceeds directory extent")
        report = validate_session(data, entry)
        digest = hashlib.sha256(data).hexdigest()
        if metadata.get("complete") and (len(data) != metadata["expected_bytes"] or metadata.get("sha256") != digest or metadata.get("device_sha256") != digest):
            raise ValueError("completed download identity/size/SHA mismatch")
        report.update(source=str(args.partition.resolve()), source_sha256=digest, entry=entry,
                      download_complete=bool(metadata.get("complete")), hardware_verified=False)
    def serializable(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: serializable(v) for k, v in value.items()}
        if isinstance(value, list):
            return [serializable(v) for v in value]
        return value
    report["invalid_nonfinite_json_encoding"] = "null; raw preserved, valid_mask retained"
    args.output.write_text(json.dumps(serializable(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
