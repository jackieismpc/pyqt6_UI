"""Minimal ctypes bindings for the installed macOS MVS SDK 4.7 (64-bit).

Layouts/signatures are from MvCameraControl.framework/Headers, not a PyPI SDK.
Only USB3 Vision Mono8 capture is supported by this application.
"""

import ctypes as C
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import time

SDK_PATH = "/Library/Frameworks/MvCameraControl.framework/MvCameraControl"
MONO8 = 0x01080001


def default_sdk_library() -> str:
    """优先复用共享 sdk_config 的自动探测/本地配置路径，找不到时回退到默认 macOS Framework 路径。"""
    try:
        from .sdk_config import setup_mvs_runtime

        status = setup_mvs_runtime(verify_import=False)
        if status.library_path:
            return status.library_path
    except Exception:
        pass
    return SDK_PATH
PBYTE = C.POINTER(C.c_ubyte)
# This macOS header has both -1 and positive values above INT32_MAX in the
# pixel enum. clang therefore gives it a signed 64-bit representation.
PIXEL_TYPE = C.c_int64


class GigEInfo(C.Structure):
    _fields_ = [(name, C.c_uint) for name in
                ("ip_options", "ip_current", "ip", "subnet", "gateway")] + [
        ("manufacturer", C.c_char * 32), ("model", C.c_char * 32),
        ("version", C.c_char * 32), ("manufacturer_info", C.c_char * 48),
        ("serial", C.c_char * 16), ("user_name", C.c_char * 16),
        ("network_ip", C.c_uint), ("reserved", C.c_uint * 4),
    ]

    @property
    def chModelName(self):
        return self.model

    @property
    def chSerialNumber(self):
        return self.serial

    @property
    def chUserDefinedName(self):
        return self.user_name


class USBInfo(C.Structure):
    _fields_ = [
        ("control_in", C.c_ubyte), ("control_out", C.c_ubyte),
        ("stream", C.c_ubyte), ("event", C.c_ubyte),
        ("vendor_id", C.c_ushort), ("product_id", C.c_ushort),
        ("device_number", C.c_uint),
    ] + [(name, C.c_char * 64) for name in (
        "guid", "vendor", "model", "family", "version", "manufacturer", "serial", "user_name",
    )] + [("usb_protocol", C.c_uint), ("address", C.c_uint), ("reserved", C.c_uint * 2)]

    @property
    def chModelName(self):
        return self.model

    @property
    def chSerialNumber(self):
        return self.serial

    @property
    def chUserDefinedName(self):
        return self.user_name


class SpecialInfo(C.Union):
    # The largest union member in this installed SDK is MV_GENTL_VIR_DEVICE_INFO.
    _fields_ = [("gige", GigEInfo), ("usb", USBInfo), ("opaque", C.c_ubyte * 604)]

    @property
    def stGigEInfo(self):
        return self.gige

    @property
    def stUsb3VInfo(self):
        return self.usb


class DeviceInfo(C.Structure):
    _fields_ = [
        ("major", C.c_ushort), ("minor", C.c_ushort),
        ("mac_high", C.c_uint), ("mac_low", C.c_uint),
        ("transport", C.c_uint), ("device_type", C.c_uint),
        ("reserved", C.c_uint * 3), ("special", SpecialInfo),
    ]

    @property
    def nTLayerType(self):
        return self.transport

    @property
    def SpecialInfo(self):
        return self.special


class DeviceList(C.Structure):
    _fields_ = [("count", C.c_uint), ("devices", C.POINTER(DeviceInfo) * 256)]

    @property
    def nDeviceNum(self):
        return self.count

    @property
    def pDeviceInfo(self):
        return self.devices


class EnumValue(C.Structure):
    _fields_ = [("current", C.c_uint), ("count", C.c_uint),
                ("values", C.c_uint * 256), ("reserved", C.c_uint * 4)]


class EnumEntry(C.Structure):
    _fields_ = [("value", C.c_uint), ("symbol", C.c_char * 64),
                ("reserved", C.c_uint * 4)]


class FloatValue(C.Structure):
    _fields_ = [("current", C.c_float), ("maximum", C.c_float),
                ("minimum", C.c_float), ("reserved", C.c_uint * 4)]

    @property
    def fCurValue(self):
        return self.current

    @property
    def fMax(self):
        return self.maximum

    @property
    def fMin(self):
        return self.minimum


class IntValue(C.Structure):
    _fields_ = [("current", C.c_int64), ("maximum", C.c_int64),
                ("minimum", C.c_int64), ("increment", C.c_int64),
                ("reserved", C.c_uint * 16)]

    @property
    def nCurValue(self):
        return self.current

    @property
    def nMax(self):
        return self.maximum

    @property
    def nMin(self):
        return self.minimum


class AlignedPointer(C.Union):
    _fields_ = [("pointer", C.c_void_p), ("alignment", C.c_int64)]


class FrameInfo(C.Structure):
    _fields_ = [
        ("width", C.c_ushort), ("height", C.c_ushort),
        ("pixel_type", PIXEL_TYPE), ("frame_number", C.c_uint),
        ("device_timestamp_high", C.c_uint), ("device_timestamp_low", C.c_uint),
        ("reserved0", C.c_uint), ("host_timestamp", C.c_int64),
        ("frame_length", C.c_uint), ("second_count", C.c_uint),
        ("cycle_count", C.c_uint), ("cycle_offset", C.c_uint),
        ("gain", C.c_float), ("exposure", C.c_float),
        ("average_brightness", C.c_uint), ("red", C.c_uint),
        ("green", C.c_uint), ("blue", C.c_uint),
        ("frame_counter", C.c_uint), ("trigger_index", C.c_uint),
        ("input", C.c_uint), ("output", C.c_uint),
        ("offset_x", C.c_ushort), ("offset_y", C.c_ushort),
        ("chunk_width", C.c_ushort), ("chunk_height", C.c_ushort),
        ("lost_packets", C.c_uint), ("unparsed_count", C.c_uint),
        ("unparsed_chunks", AlignedPointer),
        ("extended_width", C.c_uint), ("extended_height", C.c_uint),
        ("extended_length", C.c_uint64), ("extra_type", C.c_uint),
        ("subimage_count", C.c_uint), ("subimages", AlignedPointer),
        ("user", AlignedPointer), ("first_encoder", C.c_uint),
        ("last_encoder", C.c_uint), ("reserved", C.c_uint * 24),
    ]

    @property
    def nWidth(self):
        return self.width

    @property
    def nHeight(self):
        return self.height

    @property
    def enPixelType(self):
        return self.pixel_type

    @property
    def nFrameNum(self):
        return self.frame_number

    @property
    def nHostTimeStamp(self):
        return self.host_timestamp

    @property
    def nFrameLen(self):
        return self.frame_length

    @property
    def nDevTimeStampHigh(self):
        return self.device_timestamp_high

    @property
    def nDevTimeStampLow(self):
        return self.device_timestamp_low


class FrameOut(C.Structure):
    _fields_ = [("buffer", PBYTE), ("info", FrameInfo),
                ("reserved", C.c_uint * 16)]


class SaveImage(C.Structure):
    _fields_ = [
        ("width", C.c_uint), ("height", C.c_uint), ("pixel_type", PIXEL_TYPE),
        ("data", PBYTE), ("length", C.c_uint), ("image_type", C.c_int),
        ("path", C.c_char_p), ("quality", C.c_uint), ("method", C.c_int),
        ("reserved", C.c_uint * 8),
    ]


class RecordParam(C.Structure):
    _fields_ = [
        ("pixel_type", PIXEL_TYPE), ("width", C.c_ushort), ("height", C.c_ushort),
        ("fps", C.c_float), ("bitrate", C.c_uint), ("format", C.c_int),
        ("path", C.c_char_p), ("reserved", C.c_uint * 8),
    ]


class InputFrame(C.Structure):
    _fields_ = [("data", PBYTE), ("length", C.c_uint), ("reserved", C.c_uint * 8)]


class SDKError(RuntimeError):
    def __init__(self, operation, code):
        self.code = code & 0xFFFFFFFF
        hint = {
            0x80000007: "取图超时或没有数据",
            0x80000100: "GenICam 通用错误，节点可能不存在或无法查询",
            0x80000102: "参数超出设备允许范围",
            0x80000106: "节点当前不可访问或不可写",
            0x80000203: "设备访问被拒绝，请检查是否被其他程序占用",
            0x80000300: "USB 读取失败",
            0x80000301: "USB 写入失败（软件触发命令的传输结果可能不确定）",
            0x80000302: "USB 设备异常，请检查连接及供电",
            0x80000304: "USB 带宽不足",
        }.get(self.code, "请检查连接及相机节点配置")
        super().__init__(f"{operation}: 0x{self.code:08x} ({hint})")


def check(code, operation):
    if code:
        raise SDKError(operation, code)


@dataclass
class Device:
    info: DeviceInfo
    serial: str
    model: str
    transport: str

    def describe(self):
        return {"serial": self.serial, "model": self.model,
                "transport": self.transport}


@dataclass
class Image:
    data: bytes
    metadata: dict


class SDK:
    def __init__(self, library=SDK_PATH):
        self.lib = C.CDLL(str(library))
        signatures = {
            "GetSDKVersion": ([], C.c_uint),
            "Initialize": ([], C.c_int), "Finalize": ([], C.c_int),
            "EnumDevices": ([C.c_uint, C.POINTER(DeviceList)], C.c_int),
            "CreateHandle": ([C.POINTER(C.c_void_p), C.POINTER(DeviceInfo)], C.c_int),
            "OpenDevice": ([C.c_void_p, C.c_uint, C.c_ushort], C.c_int),
            "CloseDevice": ([C.c_void_p], C.c_int),
            "DestroyHandle": ([C.c_void_p], C.c_int),
            "StartGrabbing": ([C.c_void_p], C.c_int),
            "StopGrabbing": ([C.c_void_p], C.c_int),
            "ClearImageBuffer": ([C.c_void_p], C.c_int),
            "SetImageNodeNum": ([C.c_void_p, C.c_uint], C.c_int),
            "GetEnumValueEx": ([C.c_void_p, C.c_char_p, C.POINTER(EnumValue)], C.c_int),
            "GetEnumEntrySymbolic": ([C.c_void_p, C.c_char_p, C.POINTER(EnumEntry)], C.c_int),
            "SetEnumValueByString": ([C.c_void_p, C.c_char_p, C.c_char_p], C.c_int),
            "GetFloatValue": ([C.c_void_p, C.c_char_p, C.POINTER(FloatValue)], C.c_int),
            "SetFloatValue": ([C.c_void_p, C.c_char_p, C.c_float], C.c_int),
            "GetIntValueEx": ([C.c_void_p, C.c_char_p, C.POINTER(IntValue)], C.c_int),
            "SetIntValueEx": ([C.c_void_p, C.c_char_p, C.c_int64], C.c_int),
            "GetBoolValue": ([C.c_void_p, C.c_char_p, C.POINTER(C.c_bool)], C.c_int),
            "SetBoolValue": ([C.c_void_p, C.c_char_p, C.c_bool], C.c_int),
            "SetCommandValue": ([C.c_void_p, C.c_char_p], C.c_int),
            "GetImageBuffer": ([C.c_void_p, C.POINTER(FrameOut), C.c_uint], C.c_int),
            "FreeImageBuffer": ([C.c_void_p, C.POINTER(FrameOut)], C.c_int),
            "SaveImageToFileEx": ([C.c_void_p, C.POINTER(SaveImage)], C.c_int),
            "StartRecord": ([C.c_void_p, C.POINTER(RecordParam)], C.c_int),
            "InputOneFrame": ([C.c_void_p, C.POINTER(InputFrame)], C.c_int),
            "StopRecord": ([C.c_void_p], C.c_int),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.lib, "MV_CC_" + name)
            function.argtypes, function.restype = arguments, result
            setattr(self, name, function)
        self.access = self.lib.MV_XML_GetNodeAccessMode
        self.access.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_int)]
        self.access.restype = C.c_int
        self.interface_type = self.lib.MV_XML_GetNodeInterfaceType
        self.interface_type.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_int)]
        self.interface_type.restype = C.c_int
        value = self.GetSDKVersion()
        parts = [(value >> shift) & 255 for shift in (24, 16, 8, 0)]
        self.version = ".".join(map(str, parts))
        if C.sizeof(C.c_void_p) != 8 or parts[0] < 4:
            raise RuntimeError(f"此绑定需要 64 位 MVS SDK 4.x，当前为 {self.version}")
        if parts[:2] != [4, 7]:
            import logging as _logging

            _logging.getLogger(__name__).warning(
                "当前 MVS SDK 版本为 %s（已校验基准为 4.7.x），将继续以 4.x 兼容模式运行。",
                self.version,
            )

    def __enter__(self):
        check(self.Initialize(), "初始化 SDK")
        return self

    def __exit__(self, exc_type, exc, traceback):
        code = self.Finalize()
        if code and exc_type is None:
            check(code, "释放 SDK")

    def devices(self):
        listing = DeviceList()
        check(self.EnumDevices(0x4, C.byref(listing)), "枚举 USB3 相机")
        if listing.count > 256:
            raise RuntimeError("设备数量异常，请核对 SDK ABI")
        result = []
        for index in range(listing.count):
            pointer = listing.devices[index]
            if not pointer:
                raise RuntimeError("SDK 返回了空设备指针")
            # Own a copy before any future enumeration invalidates SDK memory.
            info = DeviceInfo.from_buffer_copy(C.string_at(pointer, C.sizeof(DeviceInfo)))
            if info.transport != 4:
                continue
            usb = info.special.usb
            result.append(Device(info, usb.serial.decode("utf-8", "replace"),
                                 usb.model.decode("utf-8", "replace"), "USB3 Vision"))
        return result

    def camera(self, device, role):
        return Camera(self, device, role)


class Camera:
    def __init__(self, sdk, device, role):
        self.sdk, self.device, self.role = sdk, device, role
        self.handle = C.c_void_p()
        self.opened = self.grabbing = False
        self.recording = False
        self.record_shape = None
        self.last_frame = None
        self.settings = {}
        self.skipped_optional_nodes = {}

    def __enter__(self):
        check(self.sdk.CreateHandle(C.byref(self.handle), C.byref(self.device.info)),
              f"{self.role} 创建句柄")
        try:
            check(self.sdk.OpenDevice(self.handle, 1, 0), f"{self.role} 打开相机")
            self.opened = True
        except BaseException:
            self.sdk.DestroyHandle(self.handle)
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        errors = []
        operations = []
        if self.recording:
            operations.append((self.sdk.StopRecord, "结束录像"))
        if self.grabbing:
            operations.append((self.sdk.StopGrabbing, "停止采集"))
        if self.opened:
            operations.append((self.sdk.CloseDevice, "关闭设备"))
        operations.append((self.sdk.DestroyHandle, "销毁句柄"))
        for function, name in operations:
            code = function(self.handle)
            if code:
                errors.append(str(SDKError(f"{self.role} {name}", code)))
        if errors:
            if exc_type is None:
                raise RuntimeError("; ".join(errors))
            print("资源释放提示: " + "; ".join(errors), file=sys.stderr)

    def mode(self, key, optional=False):
        value = C.c_int()
        code = self.sdk.access(self.handle, key.encode(), C.byref(value))
        # Some USB3 firmware returns GC_GENERIC instead of AM_NI when a
        # feature is absent. Only an explicitly optional access query can
        # be skipped; writes, required nodes, transport errors and timeouts
        # remain fatal. Do not interpret a generic error as proven absence.
        if optional and (code & 0xFFFFFFFF) in (0x80000001, 0x80000100):
            self.skipped_optional_nodes[key] = {
                "reason": "access_query_failed", "code": f"0x{code & 0xFFFFFFFF:08x}"}
            print(f"{self.role}: 跳过可选节点 {key} 的访问查询 "
                  f"(0x{code & 0xFFFFFFFF:08x})", file=sys.stderr)
            return 0
        check(code, f"{self.role} 查询 {key} 访问权限")
        if optional and value.value in (0, 1):
            self.skipped_optional_nodes[key] = {
                "reason": "not_implemented" if value.value == 0 else "not_available"}
        return value.value  # NI=0, NA=1, WO=2, RO=3, RW=4

    def enums(self, key):
        value = EnumValue()
        check(self.sdk.GetEnumValueEx(self.handle, key.encode(), C.byref(value)),
              f"{self.role} 读取 {key}")
        if value.count > 256:
            raise RuntimeError(f"{key} 枚举数量异常")
        names = {}
        for number in set(list(value.values[:value.count]) + [value.current]):
            entry = EnumEntry(value=number)
            check(self.sdk.GetEnumEntrySymbolic(self.handle, key.encode(), C.byref(entry)),
                  f"{self.role} 读取 {key} 枚举名称")
            names[number] = entry.symbol.decode("ascii")
        return names[value.current], list(names.values())

    def set_enum(self, key, target, optional=False):
        mode = self.mode(key, optional=optional)
        if optional and mode in (0, 1):
            return False
        current, choices = self.enums(key)
        if target not in choices:
            raise RuntimeError(f"{self.role} {key} 不支持 {target}，可选: {choices}")
        if current != target:
            check(self.sdk.SetEnumValueByString(self.handle, key.encode(), target.encode()),
                  f"{self.role} 设置 {key}={target}")
        if self.enums(key)[0] != target:
            raise RuntimeError(f"{self.role} {key} 读回值与请求不符")
        return True

    def float_value(self, key):
        value = FloatValue()
        check(self.sdk.GetFloatValue(self.handle, key.encode(), C.byref(value)),
              f"{self.role} 读取 {key}")
        return value

    def set_float(self, key, target):
        value = self.float_value(key)
        if not math.isfinite(target) or not value.minimum <= target <= value.maximum:
            raise ValueError(f"{self.role} {key}={target} 超出范围 "
                             f"[{value.minimum}, {value.maximum}]")
        check(self.sdk.SetFloatValue(self.handle, key.encode(), target),
              f"{self.role} 设置 {key}")
        return float(self.float_value(key).current)

    def int_value(self, key):
        value = IntValue()
        check(self.sdk.GetIntValueEx(self.handle, key.encode(), C.byref(value)),
              f"{self.role} 读取 {key}")
        return value.current

    def geometry_value(self, key):
        kind = C.c_int()
        check(self.sdk.interface_type(self.handle, key.encode(), C.byref(kind)),
              f"{self.role} 查询 {key} 节点类型")
        # On this model, binning/decimation nodes are enumerations, whereas
        # other GenICam cameras may expose integer nodes with the same names.
        if kind.value == 2:  # IFT_IInteger
            return self.int_value(key)
        if kind.value == 9:  # IFT_IEnumeration
            return self.enums(key)[0]
        raise RuntimeError(f"{self.role} {key} 的几何节点类型不支持: {kind.value}")

    def optional_single_frame_count(self):
        key = "AcquisitionBurstFrameCount"
        if self.mode(key, optional=True) in (0, 1):
            return
        if self.int_value(key) != 1:
            check(self.sdk.SetIntValueEx(self.handle, key.encode(), 1),
                  f"{self.role} 设置每次触发一帧")
        if self.int_value(key) != 1:
            raise RuntimeError(f"{self.role} 每次触发帧数不是 1")

    def optional_bool_off(self, key):
        if self.mode(key, optional=True) in (0, 1):
            return
        value = C.c_bool()
        check(self.sdk.GetBoolValue(self.handle, key.encode(), C.byref(value)), key)
        if value.value:
            check(self.sdk.SetBoolValue(self.handle, key.encode(), False), key)
            check(self.sdk.GetBoolValue(self.handle, key.encode(), C.byref(value)), key)
        if value.value:
            raise RuntimeError(f"{self.role} {key} 未关闭")

    def configure(self, exposure_us, gain=None):
        # Disable all trigger banks inherited from another application/userset.
        selector = None
        if self.mode("TriggerSelector", optional=True) not in (0, 1):
            _, choices = self.enums("TriggerSelector")
            selector = next((v for v in ("FrameStart", "FrameBurstStart") if v in choices), None)
            if selector is None:
                raise RuntimeError(f"不支持单帧/帧组触发，TriggerSelector={choices}")
            for choice in choices:
                self.set_enum("TriggerSelector", choice)
                self.set_enum("TriggerMode", "Off")
            self.set_enum("TriggerSelector", selector)
        else:
            self.set_enum("TriggerMode", "Off")
        self.set_enum("AcquisitionMode", "Continuous")
        self.set_enum("PixelFormat", "Mono8")
        self.set_enum("ExposureMode", "Timed", optional=True)
        self.set_enum("ExposureAuto", "Off")
        actual_exposure = self.set_float("ExposureTime", exposure_us)
        self.set_enum("GainAuto", "Off", optional=True)
        actual_gain = self.set_float("Gain", gain) if gain is not None else None
        if actual_gain is None and self.mode("Gain", optional=True) in (3, 4):
            actual_gain = float(self.float_value("Gain").current)
        self.optional_single_frame_count()
        for key in ("TriggerCacheEnable", "ChunkModeActive",
                    "AcquisitionFrameRateEnable", "AcquisitionFrameRateControlEnable"):
            self.optional_bool_off(key)
        if self.mode("TriggerDelay", optional=True) in (3, 4):
            self.set_float("TriggerDelay", 0.0)
        self.set_enum("TriggerSource", "Software")
        self.set_enum("TriggerMode", "On")
        check(self.sdk.SetImageNodeNum(self.handle, 3), "设置图像缓冲节点")
        geometry = {key: self.int_value(key) for key in ("Width", "Height")}
        for key in ("OffsetX", "OffsetY", "BinningHorizontal", "BinningVertical",
                    "DecimationHorizontal", "DecimationVertical"):
            if self.mode(key, optional=True) in (3, 4):
                geometry[key] = self.geometry_value(key)
        for key in ("ReverseX", "ReverseY"):
            if self.mode(key, optional=True) in (3, 4):
                value = C.c_bool()
                check(self.sdk.GetBoolValue(self.handle, key.encode(), C.byref(value)), key)
                geometry[key] = value.value
        self.settings = {**self.device.describe(), "role": self.role,
                         "requested_exposure_us": exposure_us,
                         "exposure_us": actual_exposure, "gain": actual_gain,
                         "pixel_format": "Mono8", "trigger_selector": selector,
                         "trigger_source": "Software", "geometry": geometry,
                         "skipped_optional_nodes": dict(self.skipped_optional_nodes)}
        return self.settings

    def start(self):
        self.last_frame = None
        check(self.sdk.StartGrabbing(self.handle), f"{self.role} 开始取流")
        self.grabbing = True
        check(self.sdk.ClearImageBuffer(self.handle), f"{self.role} 清除初始 SDK 缓冲")

    def stop(self):
        if self.grabbing:
            check(self.sdk.StopGrabbing(self.handle), f"{self.role} 停止取流")
            self.grabbing = False
        self.last_frame = None

    def trigger(self):
        start = time.perf_counter_ns()
        code = self.sdk.SetCommandValue(self.handle, b"TriggerSoftware")
        end = time.perf_counter_ns()
        check(code, f"{self.role} 软件触发")
        return {"call_start_monotonic_ns": start, "call_end_monotonic_ns": end}

    def receive(self, timeout_ms):
        frame = FrameOut()
        check(self.sdk.GetImageBuffer(self.handle, C.byref(frame), timeout_ms),
              f"{self.role} 取图（超时 {timeout_ms} ms）")
        received = time.perf_counter_ns()
        try:
            info = frame.info
            width = info.extended_width or info.width
            height = info.extended_height or info.height
            length = info.extended_length or info.frame_length
            if (not frame.buffer or not width or not height or info.pixel_type != MONO8
                    or length != width * height or info.lost_packets or info.extra_type):
                raise RuntimeError(f"{self.role} 收到不完整或非标准 Mono8 图像："
                                   f"{width}x{height}, {length} bytes, "
                                   f"pixel=0x{info.pixel_type:08x}, lost={info.lost_packets}")
            if self.last_frame is not None and ((info.frame_number - self.last_frame) & 0xFFFFFFFF) != 1:
                raise RuntimeError(f"{self.role} 帧号不连续 "
                                   f"{self.last_frame} -> {info.frame_number}，中止以避免错配")
            data = C.string_at(frame.buffer, length)
            metadata = {"frame_number": int(info.frame_number), "width": width,
                        "height": height, "pixel_format": "Mono8", "bytes": length,
                        "device_timestamp_raw": (int(info.device_timestamp_high) << 32)
                                                | int(info.device_timestamp_low),
                        "sdk_host_timestamp_raw": int(info.host_timestamp),
                        "received_monotonic_ns": received,
                        "trigger_index_raw": int(info.trigger_index),
                        "frame_exposure_us_raw": float(info.exposure),
                        "frame_gain_raw": float(info.gain)}
            self.last_frame = int(info.frame_number)
            return Image(data, metadata)
        finally:
            check(self.sdk.FreeImageBuffer(self.handle, C.byref(frame)),
                  f"{self.role} 归还图像缓存")

    def save(self, image, path):
        path = Path(path)
        pixel_data = (C.c_ubyte * len(image.data)).from_buffer_copy(image.data)
        parameter = SaveImage(width=image.metadata["width"], height=image.metadata["height"],
                              pixel_type=MONO8, data=C.cast(pixel_data, PBYTE),
                              length=len(image.data), image_type=3,
                              path=os.fsencode(path), method=1)
        check(self.sdk.SaveImageToFileEx(self.handle, C.byref(parameter)),
              f"{self.role} 保存 {path.name}")
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"SDK 返回成功但图片文件为空: {path}")

    def start_record(self, path, fps, bitrate_kbps, video_format):
        if self.recording:
            raise RuntimeError(f"{self.role} 已在录像")
        width, height = (self.settings["geometry"][key] for key in ("Width", "Height"))
        if any(not 96 <= size <= 8192 or size % 2 for size in (width, height)):
            raise ValueError("SDK 录像宽高须为 96–8192 范围内的偶数")
        if video_format not in ("mp4", "avi"):
            raise ValueError("录像格式须为 mp4 或 avi")
        if not math.isfinite(fps) or not 1 / 16 <= fps <= 1000:
            raise ValueError("SDK 录像帧率须为 0.0625–1000 fps")
        if not 128 <= bitrate_kbps <= 16384:
            raise ValueError("SDK 录像码率须为 128–16384 kbps")
        parameter = RecordParam(pixel_type=MONO8, width=width, height=height,
                                fps=fps, bitrate=bitrate_kbps,
                                format=2 if video_format == "mp4" else 1,
                                path=os.fsencode(path))
        check(self.sdk.StartRecord(self.handle, C.byref(parameter)),
              f"{self.role} 开始录像")
        self.recording = True
        self.record_shape = (width, height)

    def write_record(self, image):
        shape = (image.metadata["width"], image.metadata["height"])
        if not self.recording or shape != self.record_shape or len(image.data) != shape[0] * shape[1]:
            raise RuntimeError(f"{self.role} 录像状态或帧尺寸不符")
        pixels = (C.c_ubyte * len(image.data)).from_buffer_copy(image.data)
        frame = InputFrame(data=C.cast(pixels, PBYTE), length=len(image.data))
        check(self.sdk.InputOneFrame(self.handle, C.byref(frame)),
              f"{self.role} 写入录像帧")

    def stop_record(self):
        if self.recording:
            check(self.sdk.StopRecord(self.handle), f"{self.role} 结束录像")
            self.recording = False


def build_compat_mvs_api(library_path: str) -> dict:
    """复用本模块经过 ABI 校验的 ctypes 结构，提供与官方 MvImport 等价的兼容接口。

    供主软件实时取流（hikrobot.camera）在 macOS Framework 或仅安装 Runtime 的环境复用，
    避免与标定采集模块重复维护两套 ctypes 结构定义。
    """
    lib = C.CDLL(str(library_path))

    class _CompatMvCamera:
        def __init__(self) -> None:
            self.handle = C.c_void_p()

        @staticmethod
        def MV_CC_EnumDevices(nTLayerType: int, stDevList: DeviceList) -> int:
            lib.MV_CC_EnumDevices.argtypes = (C.c_uint, C.POINTER(DeviceList))
            lib.MV_CC_EnumDevices.restype = C.c_int
            return int(lib.MV_CC_EnumDevices(C.c_uint(nTLayerType), C.byref(stDevList)))

        def MV_CC_CreateHandle(self, stDevInfo: DeviceInfo) -> int:
            lib.MV_CC_CreateHandle.argtypes = (C.POINTER(C.c_void_p), C.POINTER(DeviceInfo))
            lib.MV_CC_CreateHandle.restype = C.c_int
            return int(lib.MV_CC_CreateHandle(C.byref(self.handle), C.byref(stDevInfo)))

        def MV_CC_DestroyHandle(self) -> int:
            lib.MV_CC_DestroyHandle.argtypes = (C.c_void_p,)
            lib.MV_CC_DestroyHandle.restype = C.c_int
            return int(lib.MV_CC_DestroyHandle(self.handle))

        def MV_CC_OpenDevice(self, nAccessMode: int = 1, nSwitchoverKey: int = 0) -> int:
            lib.MV_CC_OpenDevice.argtypes = (C.c_void_p, C.c_uint, C.c_ushort)
            lib.MV_CC_OpenDevice.restype = C.c_int
            return int(lib.MV_CC_OpenDevice(self.handle, C.c_uint(nAccessMode), C.c_ushort(nSwitchoverKey)))

        def MV_CC_CloseDevice(self) -> int:
            lib.MV_CC_CloseDevice.argtypes = (C.c_void_p,)
            lib.MV_CC_CloseDevice.restype = C.c_int
            return int(lib.MV_CC_CloseDevice(self.handle))

        def MV_CC_StartGrabbing(self) -> int:
            lib.MV_CC_StartGrabbing.argtypes = (C.c_void_p,)
            lib.MV_CC_StartGrabbing.restype = C.c_int
            return int(lib.MV_CC_StartGrabbing(self.handle))

        def MV_CC_StopGrabbing(self) -> int:
            lib.MV_CC_StopGrabbing.argtypes = (C.c_void_p,)
            lib.MV_CC_StopGrabbing.restype = C.c_int
            return int(lib.MV_CC_StopGrabbing(self.handle))

        def MV_CC_GetOneFrameTimeout(self, pData, nDataSize: int, stFrameInfo: FrameInfo, nMsec: int) -> int:
            lib.MV_CC_GetOneFrameTimeout.argtypes = (
                C.c_void_p, C.c_void_p, C.c_uint, C.POINTER(FrameInfo), C.c_uint
            )
            lib.MV_CC_GetOneFrameTimeout.restype = C.c_int
            return int(
                lib.MV_CC_GetOneFrameTimeout(
                    self.handle, pData, C.c_uint(nDataSize), C.byref(stFrameInfo), C.c_uint(nMsec)
                )
            )

        def MV_CC_SetEnumValueByString(self, key: str, value: str) -> int:
            lib.MV_CC_SetEnumValueByString.argtypes = (C.c_void_p, C.c_char_p, C.c_char_p)
            lib.MV_CC_SetEnumValueByString.restype = C.c_int
            return int(lib.MV_CC_SetEnumValueByString(self.handle, key.encode("ascii"), value.encode("ascii")))

        def MV_CC_GetIntValue(self, key: str, info: IntValue) -> int:
            lib.MV_CC_GetIntValueEx.argtypes = (C.c_void_p, C.c_char_p, C.POINTER(IntValue))
            lib.MV_CC_GetIntValueEx.restype = C.c_int
            return int(lib.MV_CC_GetIntValueEx(self.handle, key.encode("ascii"), C.byref(info)))

        def MV_CC_SetIntValue(self, key: str, value: int) -> int:
            lib.MV_CC_SetIntValueEx.argtypes = (C.c_void_p, C.c_char_p, C.c_int64)
            lib.MV_CC_SetIntValueEx.restype = C.c_int
            return int(lib.MV_CC_SetIntValueEx(self.handle, key.encode("ascii"), C.c_int64(value)))

        def MV_CC_GetFloatValue(self, key: str, info: FloatValue) -> int:
            lib.MV_CC_GetFloatValue.argtypes = (C.c_void_p, C.c_char_p, C.POINTER(FloatValue))
            lib.MV_CC_GetFloatValue.restype = C.c_int
            return int(lib.MV_CC_GetFloatValue(self.handle, key.encode("ascii"), C.byref(info)))

        def MV_CC_SetFloatValue(self, key: str, value: float) -> int:
            lib.MV_CC_SetFloatValue.argtypes = (C.c_void_p, C.c_char_p, C.c_float)
            lib.MV_CC_SetFloatValue.restype = C.c_int
            return int(lib.MV_CC_SetFloatValue(self.handle, key.encode("ascii"), C.c_float(value)))

        def MV_CC_GetBoolValue(self, key: str, value_ref) -> int:
            lib.MV_CC_GetBoolValue.argtypes = (C.c_void_p, C.c_char_p, C.POINTER(C.c_bool))
            lib.MV_CC_GetBoolValue.restype = C.c_int
            return int(lib.MV_CC_GetBoolValue(self.handle, key.encode("ascii"), value_ref))

        def MV_CC_SetBoolValue(self, key: str, value: bool) -> int:
            lib.MV_CC_SetBoolValue.argtypes = (C.c_void_p, C.c_char_p, C.c_bool)
            lib.MV_CC_SetBoolValue.restype = C.c_int
            return int(lib.MV_CC_SetBoolValue(self.handle, key.encode("ascii"), C.c_bool(value)))

        def MV_CC_SetCommandValue(self, key: str) -> int:
            lib.MV_CC_SetCommandValue.argtypes = (C.c_void_p, C.c_char_p)
            lib.MV_CC_SetCommandValue.restype = C.c_int
            return int(lib.MV_CC_SetCommandValue(self.handle, key.encode("ascii")))

    return {
        "MvCamera": _CompatMvCamera,
        "MV_ACCESS_Exclusive": 1,
        "MV_CC_DEVICE_INFO": DeviceInfo,
        "MV_CC_DEVICE_INFO_LIST": DeviceList,
        "MV_FRAME_OUT_INFO_EX": FrameInfo,
        "MV_GIGE_DEVICE": 0x00000001,
        "MV_USB_DEVICE": 0x00000004,
        "MVCC_FLOATVALUE": FloatValue,
        "MVCC_INTVALUE": IntValue,
        "POINTER": C.POINTER,
        "byref": C.byref,
        "cast": C.cast,
        "c_bool": C.c_bool,
        "c_ubyte": C.c_ubyte,
    }
