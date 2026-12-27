#!/usr/bin/env python3
"""Read-only integrity check for a finalized PowerRay Monitor dive."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct
import subprocess
import sys


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(path):
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path.name} line {line_number}: {error}") from error
            require(isinstance(row, dict), f"{path.name} line {line_number} needs an object")
            yield row


def chunks(path, index, size, end):
    offset = last = 0
    for row in index:
        require(row["offset"] == offset and row["length"] > 0, f"{path.name} byte gap/overlap at {offset}")
        require(last <= row["host_us"] <= end, f"{path.name} invalid host time at {offset}")
        last = row["host_us"]
        offset += row["length"]
    require(0 < offset == size == path.stat().st_size, f"{path.name} index or file length mismatch")


def gaps(times, limit, minimum=0):
    return sum(not (minimum <= later - earlier <= limit)
               for earlier, later in zip(times, times[1:]))


def decode(path, index, indexed_pts, problems):
    # Compare each decoded frame to its byte position. Dropped frames and frame
    # reordering must not shift all subsequent comparisons by one row.
    result = subprocess.run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mpegts",
        "-select_streams", "v:0", "-show_entries", "frame=pts,key_frame,pkt_pos",
        "-of", "json", str(path),
    ], capture_output=True, text=True)
    if result.returncode or result.stderr.strip():
        detail = result.stderr.strip().splitlines() or [f"ffprobe exited {result.returncode}"]
        problems.append(f"{path.name} decode errors ({detail[0]})")
    decoded = json.loads(result.stdout or "{}")
    require(isinstance(decoded, dict), "invalid ffprobe output")
    frames = decoded.get("frames", [])
    # The monitor prepends two 188-byte MPEG-TS tables before each PES.
    expected = {row["offset"] + 376: row for row in index}
    mismatch = 0
    pts = []
    for frame in frames:
        row = expected.pop(int(frame.get("pkt_pos", -1)), None)
        if "pts" not in frame or row is None:
            mismatch += 1
            continue
        pts.append(frame["pts"])
        if indexed_pts and (row["pts_90khz"] != frame["pts"] % (1 << 33)
                            or row["keyframe"] != bool(frame["key_frame"])):
            mismatch += 1
    if expected or mismatch or not frames or frames[0]["key_frame"] != 1:
        problems.append(f"{path.name} frame/index mismatch or missing initial keyframe")
    arrivals = [row["host_us"] for row in index]
    print(f"{path.name}: {len(frames)}/{len(index)} decoded, {len(expected)} missing, "
          f"{mismatch} mismatched, {gaps(pts, 9000, 900)} PTS breaks, "
          f"{gaps(arrivals, 250_000)} host gaps")


def check(directory, allow_demo=False):
    root = Path(directory).resolve()
    m = json.loads((root / "capture.json").read_text(encoding="utf-8"))
    require(m["schema"] == "xiaobots.powerray.monitor.v1", "unsupported capture schema")
    print(f"{root.name}: {m['mode']} / {m['status']}, camera–IMU alignment {m['camera_imu_alignment']}")
    require(m["mode"] in ("live", "simulation"), "unknown capture mode")
    demo = m["mode"] == "simulation"
    require(demo == (m["video_transport"] == "generated") == (m["camera"] == "test pattern"),
            "inconsistent simulation metadata")
    problems = []
    if demo and not allow_demo:
        problems.append("simulated input, use --allow-demo for diagnostics only")
    require(m["status"] in ("complete", "partial"), f"unfinished capture ({m['status']})")
    if m["status"] == "partial":
        problems.append("partial capture")
    if any(m[field] for field in ("errors", "video_interruptions", "telemetry_reconnects",
                                   "telemetry_disconnects", "control_events_dropped")):
        problems.append("capture reported errors, interruptions or lost events")
    start, end = m["start_host_us"], m["end_host_us"]
    require(0 <= start < end, "invalid capture times")
    require(m["video_segments"], "no video segments")
    current = "collection" in m
    if not current:
        require(m["app_version"].startswith("0.6.") and not (root / "candidate-windows.jsonl").exists(),
                "missing collection metadata")
    video_rows = rows(root / "video-chunks.jsonl")
    total = units = 0
    last = start
    for number, segment in enumerate(m["video_segments"], 1):
        name = "forward.ts" if number == 1 else f"forward-{number:03}.ts"
        require(segment["file"] == name, f"unexpected segment, expected {name}")
        index = []
        while not index or index[-1]["offset"] + index[-1]["length"] < segment["bytes"]:
            row = next(video_rows, None)
            require(row and row["file"] == name, f"missing or misplaced video index for {name}")
            index.append(row)
        chunks(root / name, index, segment["bytes"], end)
        require(last <= index[0]["host_us"] == segment["start_host_us"]
                and index[-1]["host_us"] == segment["end_host_us"], f"{name} segment clock mismatch")
        last = segment["end_host_us"]
        total += segment["bytes"]
        units += len(index)
        decode(root / name, index, current, problems)
    require(next(video_rows, None) is None and total == m["video_bytes"], "video size/index mismatch")

    wire = list(rows(root / "telemetry-chunks.jsonl"))
    chunks(root / "telemetry.bin", wire, m["wire_bytes"], end)
    clocks = {(r["connection"], r["host_us"]) for r in wire}
    counts = Counter()
    last = start
    imu = []
    source = []
    for sample in rows(root / "telemetry-samples.jsonl"):
        at = sample["host_receive_us"]
        require(last <= at <= end and (sample["connection"], at) in clocks, "unmatched telemetry time")
        last = at
        counts[sample["type"]] += 1
        if (sample["type"] == "HIGHRES_IMU" and sample["six_axes_fresh_finite"] is True
                and (sample["sysid"], sample["compid"]) == (2, 1)):
            vectors = (sample["acceleration_m_s2"], sample["angular_velocity_rad_s"])
            require(sample["fields_updated"] & 63 == 63
                    and all(len(v) == 3 and all(map(math.isfinite, v)) for v in vectors),
                    "invalid IMU sample marked fresh")
            imu.append(at)
            source.append(sample["source_time_us"])
    require(dict(counts) == m["message_counts"], "telemetry message counts differ")
    print(f"IMU: {len(imu)}/{counts['HIGHRES_IMU']} fresh, {gaps(imu, 350_000)} host gaps, "
          f"{gaps(source, 250_000, 1)} source breaks")
    writes = []
    directed = warnings = 0
    enabled = 0
    n = 0
    for n, event in enumerate(rows(root / "control-events.jsonl"), 1):
        require(demo or not event.get("simulated"), "simulated event in live capture")
        require(event["event"] != "control_log_overflow", "control log overflow")
        at = event["host_us"]
        warnings += event["event"] == "video_warning" and at >= start
        if event["event"] != "stick_written" or at < start:
            continue  # Capture prehistory and pilot requests are not command coverage.
        require(at <= end and (not writes or at >= writes[-1]), "invalid stick time")
        axes = tuple(event["wire_axes"][k] for k in "xyzr")
        frame = event["frame"]
        require(len(frame) == 19 and frame[5] == 69 and struct.unpack_from("<hhhh", bytes(frame), 6) == axes,
                "stick axes do not match outgoing frame")
        writes.append(at)
        directed += any(axes)
        if current and event["motion_enabled"] is True:
            enabled += 1
    require(n == m["control_event_rows"], "control event count mismatch")
    print(f"Commands: {len(writes)} writes, {directed} nonzero, {gaps(writes, 150_000)} gaps")
    if warnings:
        print(f"Live camera warnings: {warnings}")
    if not imu:
        problems.append("no fresh IMU")
    if not demo and not writes:
        problems.append("no in-capture laptop stick writes")
    if current:
        c = m["collection"]
        segments = {s["file"]: s for s in m["video_segments"]}
        count = active = 0
        for window in rows(root / "candidate-windows.jsonl"):
            require(window["simulated"] is demo, "candidate mode mismatch")
            seg = segments[window["video"]]
            a, b, z = (window[key + "_host_us"] for key in ("start", "decision", "end"))
            require(seg["start_host_us"] <= a < b < z <= seg["end_host_us"]
                    and b - a == c["history_us"] and z - b == c["future_us"],
                    "candidate interval mismatch")
            count += 1
            active += window["active"] is True
        require((count, active) == (c["candidate_windows"], c["active_windows"]), "candidate count mismatch")
        print(f"Motion enabled: {enabled} writes, {count} candidate windows ({active} active)")
        if count and not enabled:
            problems.append("candidate windows without motion-enabled writes")
        if (units, len(writes), enabled) != (c["video_units"], c["stick_writes"], c["motion_enabled_writes"]):
            problems.append("collection counts differ from recording")
        if not count and not demo:
            problems.append("no candidate windows")
    else:
        print("Legacy capture without candidate index or per-chunk PTS")
    require(not problems, " / ".join(problems))
    print("Storage checks passed. Exposure timing and scene quality still require review.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--allow-demo", action="store_true", help="also check simulated captures")
    args = parser.parse_args()
    try:
        check(args.directory, args.allow_demo)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        detail = f"missing field {error}" if isinstance(error, KeyError) else str(error)
        print(f"Check failed: {detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
