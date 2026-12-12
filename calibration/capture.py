#!/usr/bin/env python3
"""海康 MV-CH250-90UM 单机 / 双机软件触发拍照与录像（macOS，SDK 4.7）。"""

import argparse
from copy import deepcopy
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import sys
import time
import uuid

from hikrobot.mvs_abi import SDK, SDK_PATH, SDKError, default_sdk_library

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CAPTURE_OUTPUT = _PROJECT_ROOT / "data" / "calibration_capture"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def positive_float(text):
    number = float(text)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("必须为大于 0 的有限数值")
    return number


def nonnegative_float(text):
    number = float(text)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("必须为大于等于 0 的有限数值")
    return number


def positive_int(text):
    number = int(text)
    if not 1 <= number <= 0xFFFFFFFF:
        raise argparse.ArgumentTypeError("必须为 1 到 4294967295 的整数")
    return number


def nonnegative_int(text):
    number = int(text)
    if number < 0:
        raise argparse.ArgumentTypeError("必须为非负整数")
    return number


def label_value(text):
    if not re.fullmatch(r"[\w-]{1,64}", text, flags=re.UNICODE):
        raise argparse.ArgumentTypeError("标签限 1–64 个中文、字母、数字、下划线或短横线")
    return text


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument(
        "--sdk-library",
        default=default_sdk_library(),
        help="MVS 动态库路径（默认自动使用本机 MVS 安装或主软件 SDK 设置）",
    )
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="列出 USB3 相机序列号，不打开相机")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, default=_DEFAULT_CAPTURE_OUTPUT,
                        help="输出根目录，默认 data/calibration_capture")
    common.add_argument("--label", type=label_value, default="calibration", help="分类标签，默认 calibration")
    common.add_argument("--exposure-us", type=positive_float, default=10000,
                        help="曝光时间，微秒，默认 10000（10 ms）")
    common.add_argument("--gain", type=nonnegative_float, help="可选增益；不指定则关闭自动增益并保留当前值")
    common.add_argument("--count", type=positive_int, default=20, help="拍摄张数/组数，默认 20")
    common.add_argument("--interval", type=nonnegative_float, default=1.0,
                        help="上一组保存完成到下一组触发的最小等待秒数，默认 1；不是固定帧率")
    common.add_argument("--interactive", action="store_true", help="每组按回车拍摄，输入 q 结束")
    common.add_argument("--timeout-ms", type=positive_int,
                        help="每台取图超时，毫秒；默认最长实际曝光 + 5000 ms")
    common.add_argument("--warmup", type=nonnegative_int, default=1,
                        help="开始时丢弃的预采集组数，默认 1，不计入 count")
    common.add_argument("--save-raw", action="store_true", help="在 PNG 之外保存 Mono8 原始像素 .raw")
    common.add_argument("--usb-retries", type=nonnegative_int, default=3,
                        help="USB 读写异常的取流恢复次数，默认 3；0 为关闭")
    single = commands.add_parser("single", parents=[common], help="单相机软件触发")
    single.add_argument("--serial", help="可选：指定相机 SN；默认自动识别")
    single.add_argument("--camera-index", type=positive_int, default=1,
                        help="单机选择排序后的第几台相机（从 1 开始），默认 1")
    stereo = commands.add_parser("stereo", parents=[common], help="双相机连续软件触发并配对保存")
    stereo.add_argument("--left-serial", help="可选：指定左相机，默认 SN 较小的一台")
    stereo.add_argument("--right-serial", help="可选：指定右相机，默认 SN 较大的一台")
    stereo.add_argument("--left-exposure-us", type=positive_float, help="覆盖左相机曝光时间")
    stereo.add_argument("--right-exposure-us", type=positive_float, help="覆盖右相机曝光时间")
    record = commands.add_parser("record", help="单机/双机软件触发录像，Ctrl+C 结束")
    source = record.add_mutually_exclusive_group()
    source.add_argument("--serial", help="单机序列号")
    source.add_argument("--left-serial", help="可选：指定双机左相机")
    record.add_argument("--right-serial", help="双机右相机序列号")
    record.add_argument("--mode", choices=("single", "stereo"),
                        help="录像使用单机或双机，默认按已连接数量自动选择")
    record.add_argument("--camera-index", type=positive_int, default=1,
                        help="单机选择排序后的第几台相机，默认 1")
    record.add_argument("--output", type=Path, default=_DEFAULT_CAPTURE_OUTPUT,
                        help="录像输出根目录，默认 data/calibration_capture")
    record.add_argument("--label", type=label_value, default="video", help="分类标签，默认 video")
    record.add_argument("--exposure-us", type=positive_float, default=10000, help="曝光微秒，默认 10000")
    record.add_argument("--left-exposure-us", type=positive_float, help="覆盖左相机曝光")
    record.add_argument("--right-exposure-us", type=positive_float, help="覆盖右相机曝光")
    record.add_argument("--gain", type=nonnegative_float, help="可选增益，默认保留当前值")
    record.add_argument("--fps", type=positive_float, default=2,
                        help="目标采集及视频播放帧率，默认 2；全分辨率建议先低帧率验证")
    record.add_argument("--duration", type=nonnegative_float, default=30,
                        help="目标视频秒数，默认 30；0 为持续录到 Ctrl+C。性能不足时采集耗时会增加")
    record.add_argument("--format", choices=("mp4", "avi"), default="mp4", help="容器，默认 mp4")
    record.add_argument("--bitrate-kbps", type=positive_int, default=16384,
                        help="每路录像码率 128–16384 kbps，默认 16384；视频为有损压缩")
    record.add_argument("--timeout-ms", type=positive_int, help="取图超时毫秒，默认最长曝光 + 5000")
    record.add_argument("--warmup", type=nonnegative_int, default=1, help="录像前丢弃组数，默认 1")
    record.add_argument("--usb-retries", type=nonnegative_int, default=3,
                        help="USB 读写异常的取流恢复次数，默认 3；0 为关闭")
    from .calibration import add_commands
    add_commands(commands, positive_int, positive_float)
    apply_cmd = commands.add_parser(
        "apply",
        help="将已有的 calibration.json 自动导出到 params/ 并设为软件默认标定参数",
    )
    apply_cmd.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help="calibration.json 文件、单次标定目录或标定结果根目录（自动选最新）",
    )
    apply_cmd.add_argument(
        "--params-dir",
        type=Path,
        default=_PROJECT_ROOT / "params",
        help="软件参数输出目录，默认 params/",
    )
    return root


def camera_requests(args, devices, mode):
    ordered = sorted(devices, key=lambda d: d.serial)
    if mode == "single":
        if (getattr(args, "left_serial", None) or getattr(args, "right_serial", None)
                or getattr(args, "left_exposure_us", None) is not None
                or getattr(args, "right_exposure_us", None) is not None):
            raise ValueError("单机模式不能混用双机的序列号或曝光参数")
        serial = args.serial
        if serial is None:
            index = args.camera_index
            if index > len(ordered):
                raise ValueError(f"当前发现 {len(ordered)} 台相机，无法选择第 {index} 台")
            serial = ordered[index - 1].serial
        return [("camera", serial, args.exposure_us)]
    if getattr(args, "serial", None) or getattr(args, "camera_index", 1) != 1:
        raise ValueError("双机模式不能使用 --serial 或 --camera-index")
    if len(ordered) < 2:
        raise ValueError(f"双机模式需要两台相机，当前只发现 {len(ordered)} 台")
    left, right = args.left_serial, args.right_serial
    if len(ordered) > 2 and not (left and right):
        raise ValueError("发现多于两台相机，请用可选的左右 SN 参数指定需要的两台")
    if left is None:
        left = next(d.serial for d in ordered if d.serial != right)
    if right is None:
        right = next(d.serial for d in ordered if d.serial != left)
    return [("left", left, args.left_exposure_us or args.exposure_us),
            ("right", right, args.right_exposure_us or args.exposure_us)]


class StreamRecovery:
    """Discard uncertain groups before restarting both acquisition streams.

    Never retry a TriggerSoftware command directly: a USB write error can
    still mean it reached the camera. Encoding/saving happens only after
    this helper has returned a complete group.
    """
    def __init__(self, limit=3):
        self.limit = limit
        self.events = []

    def receive_pair(self, cameras, timeout_ms, record):
        restart = False
        local_events = []
        while True:
            attempt = {}
            try:
                if restart:
                    for camera in cameras:
                        camera.stop()
                    for camera in cameras:
                        camera.start()  # Also clears SDK buffers and resets frame tracking.
                    # Flush the first post-restart group before accepting a paired frame.
                    trigger_and_receive(cameras, timeout_ms, attempt)
                    local_events[-1]["warmup_discarded"] = deepcopy(attempt)
                    local_events[-1]["stream_restart_completed_at"] = now()
                attempt = {}
                images = trigger_and_receive(cameras, timeout_ms, attempt)
                record.update(attempt)
                if local_events:
                    record["usb_recovery_events"] = local_events
                return images
            except SDKError as exc:
                # Device disconnection, bandwidth errors, plain no-data timeouts,
                # node errors and encoding failures are not blindly retried.
                if exc.code not in (0x80000300, 0x80000301) or len(self.events) >= self.limit:
                    record.update(attempt)
                    if local_events:
                        record["usb_recovery_events"] = local_events
                    raise
                event = {"recovery_number": len(self.events) + 1, "at": now(),
                         "error": str(exc), "discarded_attempt": deepcopy(attempt)}
                self.events.append(event)
                local_events.append(event)
                print(f"USB 传输异常，恢复取流 {len(self.events)}/{self.limit}："
                      "丢弃当前组，重启两侧取流后重新采集。", file=sys.stderr, flush=True)
                restart = True
                time.sleep(0.2)


def select(devices, requests):
    selected = []
    if len({serial for _, serial, _ in requests}) != len(requests):
        raise ValueError("左右相机不能使用相同序列号")
    for role, serial, exposure in requests:
        matches = [device for device in devices if device.serial == serial]
        if len(matches) != 1:
            available = ", ".join(device.serial for device in devices) or "无"
            raise ValueError(f"{role} 序列号 {serial!r} 未唯一匹配，当前可见序列号: {available}")
        selected.append((role, matches[0], exposure))
    return selected


def trigger_and_receive(cameras, timeout_ms, record):
    # Keep the two SDK trigger calls adjacent: no image receive/save/logging
    # is performed until every selected camera has been triggered.
    record["triggers"] = {}
    for camera in cameras:
        record["triggers"][camera.role] = camera.trigger()
    if len(cameras) == 2:
        left, right = [record["triggers"][camera.role] for camera in cameras]
        record["host_trigger_call_gap_us"] = (
            right["call_start_monotonic_ns"] - left["call_start_monotonic_ns"]
        ) / 1000.0
    images = {}
    record["frames"] = {}
    for camera in cameras:
        image = camera.receive(timeout_ms)
        images[camera.role] = image
        record["frames"][camera.role] = {**image.metadata,
                                         "serial": camera.device.serial,
                                         "configured_exposure_us": camera.settings["exposure_us"]}
    return images


def save_group(session, group_id, cameras, timeout_ms, save_raw, recovery=None):
    name = f"{group_id:06d}"
    pending = session / "incomplete" / name
    pending.mkdir()
    record = {"group_id": name, "status": "pending", "started_at": now(),
              "trigger_order": [camera.role for camera in cameras],
              "timing_note": "host_trigger_call_gap_us 是主机命令调用间隔，不是曝光时间差；"
                             "设备时间戳保留原值，不能假定两机时钟已同步。"}
    write_json(pending / "metadata.json", record)
    try:
        images = (recovery.receive_pair(cameras, timeout_ms, record) if recovery
                  else trigger_and_receive(cameras, timeout_ms, record))
        for camera in cameras:
            image = images[camera.role]
            filename = f"{name}_{camera.role}.png"
            camera.save(image, pending / filename)
            record["frames"][camera.role]["file"] = filename
            if save_raw:
                raw_name = f"{name}_{camera.role}.raw"
                (pending / raw_name).write_bytes(image.data)
                record["frames"][camera.role]["raw_file"] = raw_name
        record.update(status="complete", completed_at=now())
        write_json(pending / "metadata.json", record)
        pending.rename(session / "images" / name)
        return record
    except BaseException as exc:
        record.update(status="incomplete", failed_at=now(),
                      error=f"{type(exc).__name__}: {exc}")
        try:
            write_json(pending / "metadata.json", record)
        except OSError as metadata_error:
            print(f"未完成组的记录写入失败: {metadata_error}", file=sys.stderr)
        raise  # Stop the entire run: never pair a later frame with this group.


def run_capture(args, sdk, devices):
    requests = camera_requests(args, devices, args.command)
    selection = select(devices, requests)
    recovery = StreamRecovery(args.usb_retries)
    with ExitStack() as resources:
        cameras = [resources.enter_context(sdk.camera(device, role))
                   for role, device, _ in selection]
        for camera, (_, _, exposure) in zip(cameras, selection):
            settings = camera.configure(exposure, args.gain)
            print(f"{camera.role}: {camera.device.model} SN={camera.device.serial}, "
                  f"曝光请求={exposure:g} us，读回={settings['exposure_us']:g} us，"
                  f"{settings['geometry']['Width']}×{settings['geometry']['Height']} Mono8")
        timeout_ms = args.timeout_ms or math.ceil(
            max(camera.settings["exposure_us"] for camera in cameras) / 1000 + 5000)
        if timeout_ms <= max(camera.settings["exposure_us"] for camera in cameras) / 1000:
            raise ValueError("--timeout-ms 必须大于最长曝光时长（换算为毫秒）")
        session_name = (datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
                        + "_" + uuid.uuid4().hex[:6])
        session = args.output.expanduser().resolve() / args.label / session_name
        session.mkdir(parents=True, exist_ok=False)
        (session / "images").mkdir()
        (session / "incomplete").mkdir()
        manifest = {"started_at": now(), "status": "running", "mode": args.command,
                    "sdk_version": sdk.version, "label": args.label,
                    "requested_count": args.count, "completed_count": 0,
                    "settings": [camera.settings for camera in cameras],
                    "arguments": {key: str(value) if isinstance(value, Path) else value
                                  for key, value in vars(args).items()},
                    "timeout_ms": timeout_ms, "warmup_completed": 0,
                    "trigger_method": "sequential software commands", "usb_recoveries": recovery.events}
        write_json(session / "session.json", manifest)
        print(f"输出目录: {session}", flush=True)
        try:
            for camera in cameras:
                camera.start()
            for _ in range(args.warmup):
                recovery.receive_pair(cameras, timeout_ms, {})
                manifest["warmup_completed"] += 1
                if args.interval:
                    time.sleep(args.interval)
            write_json(session / "session.json", manifest)
            for group_id in range(1, args.count + 1):
                if group_id > 1 and args.interval:
                    time.sleep(args.interval)
                if args.interactive:
                    answer = input(f"[{group_id}/{args.count}] 调整好视角后按回车拍摄，q 结束: ")
                    if answer.strip().lower() in ("q", "quit", "exit"):
                        manifest["status"] = "stopped"
                        break
                record = save_group(session, group_id, cameras, timeout_ms, args.save_raw, recovery)
                manifest["completed_count"] += 1
                write_json(session / "session.json", manifest)
                gap = record.get("host_trigger_call_gap_us")
                timing = f"，主机触发调用间隔 {gap:.1f} us" if gap is not None else ""
                print(f"已保存 {group_id:06d} ({manifest['completed_count']}/{args.count}){timing}", flush=True)
            else:
                manifest["status"] = "complete"
        except (KeyboardInterrupt, EOFError):
            manifest["status"] = "interrupted"
            print("采集已中止，已完成组保留。", file=sys.stderr)
        except BaseException as exc:
            manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            manifest["finished_at"] = now()
            write_json(session / "session.json", manifest)
        print(f"完成 {manifest['completed_count']} 组，状态 {manifest['status']}。目录: {session}")
        return 130 if manifest["status"] == "interrupted" else 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "apply":
            from .export_app_params import apply_calibration_to_app

            profile = apply_calibration_to_app(args.calibration, params_dir=args.params_dir)
            print(f"已自动应用标定参数到软件（模式: {profile['mode']}）", flush=True)
            print(f"单目/左相机参数: {profile['parameter_path']}", flush=True)
            if profile.get("stereo_parameter_path"):
                print(f"双目标定参数: {profile['stereo_parameter_path']}", flush=True)
            print("下次启动软件将自动加载上述标定配置，无需手动选择。", flush=True)
            return 0
        if args.command in ("calibrate", "pose"):
            from .calibration import run
            return run(args)
        with SDK(args.sdk_library) as sdk:
            devices = sorted(sdk.devices(), key=lambda device: device.serial)
            if args.command == "list":
                print(f"SDK {sdk.version}，发现 {len(devices)} 台 USB3 相机")
                for index, device in enumerate(devices, 1):
                    print(f"[{index}] SN={device.serial}  model={device.model}  {device.transport}")
                return 0
            if args.command == "record":
                from .record_video import run_record
                return run_record(args, sdk, devices)
            return run_capture(args, sdk, devices)
    except KeyboardInterrupt:
        print("已中止。", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, AttributeError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
