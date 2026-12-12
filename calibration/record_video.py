"""SDK video recording with matching frame indices for software-triggered cameras."""

from contextlib import contextmanager, ExitStack
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import signal
import struct
import sys
import time
import uuid

from .capture import camera_requests, now, select, StreamRecovery, write_json


def validate_recording(path, video_format, expected_frames):
    """Check SDK container frame/timing tables without an FFmpeg dependency.

    This is a structural check, not a video decoder. In particular, SDK 4.7
    can return success for a one-frame MP4 with an empty stts timing table.
    """
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as stream:
        def read_at(offset, length):
            stream.seek(offset)
            data = stream.read(length)
            if len(data) != length:
                raise RuntimeError(f"录像文件截断: {path.name}")
            return data

        def boxes(start, end):
            result = []
            while start < end:
                if end - start < 8:
                    raise RuntimeError(f"MP4 box 头不完整: {path.name}")
                length, kind = struct.unpack(">I4s", read_at(start, 8))
                header = 8
                if length == 1:
                    length = struct.unpack(">Q", read_at(start + 8, 8))[0]
                    header = 16
                elif length == 0:
                    length = end - start
                if length < header or start + length > end:
                    raise RuntimeError(f"MP4 box 长度异常: {path.name}")
                result.append((kind, start + header, start + length))
                start += length
            return result

        def one(items, name):
            matches = [(start, end) for kind, start, end in items if kind == name]
            if len(matches) != 1:
                raise RuntimeError(f"录像缺少唯一 {name.decode()} 结构: {path.name}")
            return matches[0]

        if video_format == "mp4":
            top = boxes(0, size)
            one(top, b"ftyp")
            media = one(top, b"mdat")
            if media[0] == media[1]:
                raise RuntimeError(f"MP4 没有视频数据: {path.name}")
            level = boxes(*one(top, b"moov"))
            for name in (b"trak", b"mdia"):
                level = boxes(*one(level, name))
            handler, handler_end = one(level, b"hdlr")
            if handler_end - handler < 12 or read_at(handler + 8, 4) != b"vide":
                raise RuntimeError(f"MP4 没有视频轨道: {path.name}")
            for name in (b"minf", b"stbl"):
                level = boxes(*one(level, name))
            samples, samples_end = one(level, b"stsz")
            if samples_end - samples < 12:
                raise RuntimeError(f"MP4 帧数表不完整: {path.name}")
            _, sample_size, count = struct.unpack(">III", read_at(samples, 12))
            if not sample_size and samples_end - samples < 12 + 4 * count:
                raise RuntimeError(f"MP4 帧大小表不完整: {path.name}")
            timing, timing_end = one(level, b"stts")
            if timing_end - timing < 8:
                raise RuntimeError(f"MP4 时间表不完整: {path.name}")
            entries = struct.unpack(">I", read_at(timing + 4, 4))[0]
            if timing_end - timing < 8 + 8 * entries:
                raise RuntimeError(f"MP4 时间表截断: {path.name}")
            timed_count = 0
            for i in range(entries):
                n, delta = struct.unpack(">II", read_at(timing + 8 + 8 * i, 8))
                if not n or not delta:
                    raise RuntimeError(f"MP4 帧时长无效: {path.name}")
                timed_count += n
            if not entries or timed_count != count:
                raise RuntimeError(f"MP4 帧数与时间表不一致: {path.name}")
        elif video_format == "avi":
            header = read_at(0, 12)
            if header[:4] != b"RIFF" or header[8:] != b"AVI ":
                raise RuntimeError(f"AVI 文件头无效: {path.name}")
            end = 8 + struct.unpack("<I", header[4:8])[0]
            if end > size:
                raise RuntimeError(f"AVI 文件截断: {path.name}")

            def chunks(start, limit):
                found = []
                while start + 8 <= limit:
                    kind, length = struct.unpack("<4sI", read_at(start, 8))
                    finish = start + 8 + length
                    if finish > limit:
                        raise RuntimeError(f"AVI chunk 长度异常: {path.name}")
                    found.append((kind, start + 8, finish))
                    if kind == b"LIST" and length >= 4 and read_at(start + 8, 4) == b"hdrl":
                        found.extend(chunks(start + 12, finish))
                    start = finish + (length & 1)
                return found

            chunks_found = chunks(12, end)
            start, finish = one(chunks_found, b"avih")
            if finish - start < 20:
                raise RuntimeError(f"AVI 帧数表不完整: {path.name}")
            count = struct.unpack("<I", read_at(start + 16, 4))[0]
        else:
            raise ValueError("录像格式须为 mp4 或 avi")
        if not count or count != expected_frames:
            raise RuntimeError(f"{path.name} 视频帧数 {count} 与完成帧组数 {expected_frames} 不一致")
    return {"container_frames": count, "structural_check": "passed"}


@contextmanager
def stop_on_interrupt():
    # Finish both sides of the current pair before closing either video.
    state = {"requested": False}

    def request_stop(signum, frame):
        state["requested"] = True

    previous = signal.signal(signal.SIGINT, request_stop)
    try:
        yield state
    finally:
        signal.signal(signal.SIGINT, previous)


def requests_for(args, devices):
    if not 1 / 16 <= args.fps <= 1000:
        raise ValueError("--fps 须在 SDK 支持的 0.0625–1000 范围内")
    if not 128 <= args.bitrate_kbps <= 16384:
        raise ValueError("--bitrate-kbps 须为 128–16384")
    mode = args.mode or ("single" if args.serial else "stereo" if
                         args.left_serial or args.right_serial or len(devices) >= 2 else "single")
    return camera_requests(args, devices, mode)


def run_record(args, sdk, devices):
    selection = select(devices, requests_for(args, devices))
    recovery = StreamRecovery(args.usb_retries)
    requested = args.duration * args.fps
    if not math.isfinite(requested) or requested > 0xFFFFFFFF:
        raise ValueError("目标帧数过大，请减少 --duration 或 --fps")
    # The installed encoder needs at least two inputs for a valid MP4.
    target_frames = max(2, math.ceil(requested)) if args.duration else None
    with ExitStack() as resources:
        cameras = [resources.enter_context(sdk.camera(device, role))
                   for role, device, _ in selection]
        for camera, (_, _, exposure) in zip(cameras, selection):
            settings = camera.configure(exposure, args.gain)
            if settings["exposure_us"] * args.fps > 1_000_000:
                raise ValueError(f"{camera.role} 曝光时长超过一个目标帧周期，请降低 --fps 或缩短曝光")
            print(f"{camera.role}: SN={camera.device.serial}，曝光={settings['exposure_us']:g} us，"
                  f"{settings['geometry']['Width']}×{settings['geometry']['Height']}，目标 {args.fps:g} fps")
        timeout_ms = args.timeout_ms or math.ceil(
            max(c.settings["exposure_us"] for c in cameras) / 1000 + 5000)
        if timeout_ms <= max(c.settings["exposure_us"] for c in cameras) / 1000:
            raise ValueError("--timeout-ms 必须大于最长曝光时长（换算为毫秒）")
        name = (datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
                + "_" + uuid.uuid4().hex[:6])
        session = args.output.expanduser().resolve() / args.label / name
        pending = session / "incomplete"
        pending.mkdir(parents=True, exist_ok=False)
        files = {c.role: f"{c.role}.{args.format}" for c in cameras}
        manifest = {
            "started_at": now(), "status": "recording", "mode": "record",
            "sdk_version": sdk.version, "settings": [c.settings for c in cameras],
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "target_fps": args.fps, "target_video_seconds": args.duration,
            "target_frames": target_frames, "completed_frames": 0, "minimum_video_frames": 2,
            "warmup_completed": 0, "timeout_ms": timeout_ms,
            "videos": files, "partial_pair": None, "usb_recoveries": recovery.events,
            "timing_note": "两侧视频相同的零起始 frame_index 对应同一次软件触发组。"
                           "视频按 target_fps 固定帧率播放；性能不足时采集耗时会增加，播放会加速。"
                           "真实采集时间见 frames.jsonl；两次主机调用间隔不是曝光时间差。",
            "image_note": "SDK 有损录像，保持采集分辨率；用于精密标定请使用无损 PNG。",
        }
        write_json(session / "session.json", manifest)
        print(f"输出目录: {session}\n录像期间按 Ctrl+C 结束并保存；至少保存 2 帧。", flush=True)
        first_start = last_start = None
        warned = False
        try:
            with stop_on_interrupt() as stop, (pending / "frames.jsonl").open("w", encoding="utf-8") as log:
                for c in cameras:
                    c.start_record(pending / files[c.role], args.fps, args.bitrate_kbps, args.format)
                    c.start()
                for _ in range(args.warmup):
                    if stop["requested"]:
                        break
                    recovery.receive_pair(cameras, timeout_ms, {})
                    manifest["warmup_completed"] += 1
                due = time.perf_counter()
                while ((not stop["requested"] or manifest["completed_frames"] == 1)
                       and (target_frames is None or manifest["completed_frames"] < target_frames)):
                    # Short sleeps allow a Ctrl+C request to finish promptly between frames.
                    while ((not stop["requested"] or manifest["completed_frames"] == 1)
                           and time.perf_counter() < due):
                        time.sleep(min(0.05, max(0, due - time.perf_counter())))
                    if stop["requested"] and manifest["completed_frames"] != 1:
                        break
                    index = manifest["completed_frames"]
                    record = {"frame_index": index, "started_at": now(), "status": "pending", "written_roles": []}
                    manifest["partial_pair"] = record
                    # Publish pending state before any side can enter its video file.
                    write_json(session / "session.json", manifest)
                    images = recovery.receive_pair(cameras, timeout_ms, record)
                    this_start = min(t["call_start_monotonic_ns"] for t in record["triggers"].values())
                    if first_start is None:
                        first_start = this_start
                    last_start = this_start
                    for c in cameras:
                        c.write_record(images[c.role])
                        record["written_roles"].append(c.role)
                    record.update(status="complete", completed_at=now())
                    log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    log.flush()
                    manifest["completed_frames"] += 1
                    manifest["partial_pair"] = None
                    write_json(session / "session.json", manifest)
                    elapsed = time.perf_counter() - this_start / 1e9
                    if elapsed > 1.1 / args.fps and not warned:
                        print("提示: 一组取图和编码已超过目标帧周期；采集可能慢于视频播放。"
                              "建议降低 --fps。真实时间保存在 frames.jsonl。", file=sys.stderr)
                        warned = True
                    if index == 0 or (index + 1) % max(1, math.ceil(args.fps)) == 0:
                        limit = f"/{target_frames}" if target_frames else ""
                        print(f"已录制 {index + 1}{limit} 帧/路", flush=True)
                    # No burst of catch-up triggers if capture/encoding is slower than requested.
                    due = max(due + 1 / args.fps, time.perf_counter())
                manifest["status"] = "stopped" if stop["requested"] else "complete"
                for c in cameras:
                    c.stop_record()
                count = manifest["completed_frames"]
                if count:
                    manifest["video_checks"] = {}
                    for role, filename in files.items():
                        manifest["video_checks"][role] = validate_recording(pending / filename, args.format, count)
                    pending.rename(session / "videos")
                    manifest["video_directory"] = "videos"
                else:
                    manifest["video_directory"] = "incomplete"
                manifest["video_playback_seconds"] = count / args.fps
                manifest["capture_span_seconds"] = ((last_start - first_start) / 1e9
                                                     if count > 1 else 0.0)
                manifest["measured_capture_fps"] = ((count - 1) / manifest["capture_span_seconds"]
                                                     if count > 1 else None)
                manifest["capture_slower_than_target"] = bool(
                    count > 1 and manifest["measured_capture_fps"] < 0.9 * args.fps)
        except BaseException as exc:
            manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                            video_directory="incomplete")
            # Camera.__exit__ closes any encoder that was started, including partial pairs.
            raise
        finally:
            manifest["finished_at"] = now()
            write_json(session / "session.json", manifest)
        rate = manifest["measured_capture_fps"]
        measured = f"，实测采集 {rate:.2f} fps" if rate is not None else ""
        print(f"已保存 {manifest['completed_frames']} 帧/路{measured}。目录: {session}")
        if manifest["capture_slower_than_target"]:
            print("注意: 实际采集慢于目标帧率，视频按设定帧率播放会加速。下次请降低 --fps。", file=sys.stderr)
        return 0
