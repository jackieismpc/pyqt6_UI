"""海康机器人 MVS 相机访问封装。

该模块只在实际使用海康相机时导入 MVS Python 绑定，因而不会影响没有安装
MVS SDK 的图片/视频模式。封装了设备枚举、稳定设备标识、触发配置、取帧和
资源释放，避免 UI worker 中重复维护 SDK 细节。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .platform_utils import ensure_mvs_importable, mvs_sdk_status

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MVSDeviceInfo:
    """一个 MVS 设备的稳定描述。"""

    device_id: str
    serial_number: str
    model_name: str
    user_defined_name: str
    transport: str
    index: int
    raw_info: Any


@dataclass
class MVSFrame:
    """从相机取出的 BGR 帧和硬件/主机帧信息。"""

    image_bgr: np.ndarray
    frame_number: int = 0
    host_timestamp: int = 0
    device_timestamp: int = 0


def _build_ctypes_mvs_api(library_path: str) -> dict[str, Any]:
    """内置原生 ctypes 适配层（用于 macOS MvCameraControl.framework 或仅安装 Runtime 的机器）。"""
    import ctypes
    from ctypes import (
        POINTER,
        Structure,
        Union,
        byref,
        c_bool,
        c_char_p,
        c_float,
        c_int,
        c_int64,
        c_ubyte,
        c_uint,
        c_uint64,
        c_ushort,
        c_void_p,
        cast,
    )

    lib = ctypes.CDLL(library_path)

    class _MV_GIGE_DEVICE_INFO(Structure):
        _fields_ = [
            ("nIpCfgOption", c_uint),
            ("nIpCfgCurrent", c_uint),
            ("nCurrentIp", c_uint),
            ("nCurrentSubNetMask", c_uint),
            ("nDefultGateWay", c_uint),
            ("chManufacturerName", c_ubyte * 32),
            ("chModelName", c_ubyte * 32),
            ("chDeviceVersion", c_ubyte * 32),
            ("chManufacturerSpecificInfo", c_ubyte * 48),
            ("chSerialNumber", c_ubyte * 16),
            ("chUserDefinedName", c_ubyte * 16),
            ("nNetExport", c_uint),
            ("nReserved", c_uint * 4),
        ]

    class _MV_USB3_DEVICE_INFO(Structure):
        _fields_ = [
            ("CrtlInEndPoint", c_ubyte),
            ("CrtlOutEndPoint", c_ubyte),
            ("StreamEndPoint", c_ubyte),
            ("EventEndPoint", c_ubyte),
            ("idVendor", c_ushort),
            ("idProduct", c_ushort),
            ("nDeviceNumber", c_uint),
            ("chDeviceGUID", c_ubyte * 64),
            ("chVendorName", c_ubyte * 64),
            ("chModelName", c_ubyte * 64),
            ("chFamilyName", c_ubyte * 64),
            ("chDeviceVersion", c_ubyte * 64),
            ("chManufacturerName", c_ubyte * 64),
            ("chSerialNumber", c_ubyte * 64),
            ("chUserDefinedName", c_ubyte * 64),
            ("nbcdUSB", c_uint),
            ("nDeviceAddress", c_uint),
            ("nReserved", c_uint * 2),
        ]

    class _SpecialInfo(Union):
        _fields_ = [
            ("stGigEInfo", _MV_GIGE_DEVICE_INFO),
            ("stUsb3VInfo", _MV_USB3_DEVICE_INFO),
            ("_pad", c_ubyte * 1024),
        ]

    class _MV_CC_DEVICE_INFO(Structure):
        _fields_ = [
            ("nMajorVer", c_ushort),
            ("nMinorVer", c_ushort),
            ("nMacAddrHigh", c_uint),
            ("nMacAddrLow", c_uint),
            ("nTLayerType", c_uint),
            ("nDevTypeInfo", c_uint),
            ("nReserved", c_uint * 3),
            ("SpecialInfo", _SpecialInfo),
        ]

    class _MV_CC_DEVICE_INFO_LIST(Structure):
        _fields_ = [
            ("nDeviceNum", c_uint),
            ("pDeviceInfo", POINTER(_MV_CC_DEVICE_INFO) * 256),
        ]

    class _MVCC_INTVALUE(Structure):
        _fields_ = [
            ("nCurValue", c_uint),
            ("nMax", c_uint),
            ("nMin", c_uint),
            ("nInc", c_uint),
            ("nReserved", c_uint * 4),
        ]

    class _MVCC_FLOATVALUE(Structure):
        _fields_ = [
            ("fCurValue", c_float),
            ("fMax", c_float),
            ("fMin", c_float),
            ("nReserved", c_uint * 4),
        ]

    class _MV_FRAME_OUT_INFO_EX(Structure):
        _fields_ = [
            ("nWidth", c_ushort),
            ("nHeight", c_ushort),
            ("enPixelType", c_int),
            ("nFrameNum", c_uint),
            ("nDevTimeStampHigh", c_uint),
            ("nDevTimeStampLow", c_uint),
            ("nReserved0", c_uint),
            ("nHostTimeStamp", c_int64),
            ("nFrameLen", c_uint),
            ("nSecondCount", c_uint),
            ("nCycleCount", c_uint),
            ("nCycleOffset", c_uint),
            ("fGain", c_float),
            ("fExposureTime", c_float),
            ("nAverageBrightness", c_uint),
            ("nRed", c_uint),
            ("nGreen", c_uint),
            ("nBlue", c_uint),
            ("nFrameCounter", c_uint),
            ("nTriggerIndex", c_uint),
            ("nInput", c_uint),
            ("nOutput", c_uint),
            ("nOffsetX", c_ushort),
            ("nOffsetY", c_ushort),
            ("nChunkWidth", c_ushort),
            ("nChunkHeight", c_ushort),
            ("nLostPacket", c_uint),
            ("nUnparsedChunkNum", c_uint),
            ("_unparsed_align", c_int64),
            ("nExtendWidth", c_uint),
            ("nExtendHeight", c_uint),
            ("nFrameLenEx", c_uint64),
            ("nExtraType", c_uint),
            ("nSubImageNum", c_uint),
            ("_subimage_align", c_int64),
            ("_user_align", c_int64),
            ("nFirstLineEncoderCount", c_uint),
            ("nLastLineEncoderCount", c_uint),
            ("nReserved", c_uint * 24),
        ]

    class _CtypesMvCamera:
        def __init__(self) -> None:
            self.handle = c_void_p()

        @staticmethod
        def MV_CC_EnumDevices(nTLayerType: int, stDevList: _MV_CC_DEVICE_INFO_LIST) -> int:
            lib.MV_CC_EnumDevices.argtypes = (c_uint, POINTER(_MV_CC_DEVICE_INFO_LIST))
            lib.MV_CC_EnumDevices.restype = c_int
            return int(lib.MV_CC_EnumDevices(c_uint(nTLayerType), byref(stDevList)))

        def MV_CC_CreateHandle(self, stDevInfo: _MV_CC_DEVICE_INFO) -> int:
            lib.MV_CC_CreateHandle.argtypes = (POINTER(c_void_p), POINTER(_MV_CC_DEVICE_INFO))
            lib.MV_CC_CreateHandle.restype = c_int
            return int(lib.MV_CC_CreateHandle(byref(self.handle), byref(stDevInfo)))

        def MV_CC_DestroyHandle(self) -> int:
            lib.MV_CC_DestroyHandle.argtypes = (c_void_p,)
            lib.MV_CC_DestroyHandle.restype = c_int
            return int(lib.MV_CC_DestroyHandle(self.handle))

        def MV_CC_OpenDevice(self, nAccessMode: int = 1, nSwitchoverKey: int = 0) -> int:
            lib.MV_CC_OpenDevice.argtypes = (c_void_p, c_uint, c_ushort)
            lib.MV_CC_OpenDevice.restype = c_int
            return int(lib.MV_CC_OpenDevice(self.handle, c_uint(nAccessMode), c_ushort(nSwitchoverKey)))

        def MV_CC_CloseDevice(self) -> int:
            lib.MV_CC_CloseDevice.argtypes = (c_void_p,)
            lib.MV_CC_CloseDevice.restype = c_int
            return int(lib.MV_CC_CloseDevice(self.handle))

        def MV_CC_StartGrabbing(self) -> int:
            lib.MV_CC_StartGrabbing.argtypes = (c_void_p,)
            lib.MV_CC_StartGrabbing.restype = c_int
            return int(lib.MV_CC_StartGrabbing(self.handle))

        def MV_CC_StopGrabbing(self) -> int:
            lib.MV_CC_StopGrabbing.argtypes = (c_void_p,)
            lib.MV_CC_StopGrabbing.restype = c_int
            return int(lib.MV_CC_StopGrabbing(self.handle))

        def MV_CC_GetOneFrameTimeout(self, pData, nDataSize: int, stFrameInfo: _MV_FRAME_OUT_INFO_EX, nMsec: int) -> int:
            lib.MV_CC_GetOneFrameTimeout.argtypes = (c_void_p, c_void_p, c_uint, POINTER(_MV_FRAME_OUT_INFO_EX), c_uint)
            lib.MV_CC_GetOneFrameTimeout.restype = c_int
            return int(lib.MV_CC_GetOneFrameTimeout(self.handle, pData, c_uint(nDataSize), byref(stFrameInfo), c_uint(nMsec)))

        def MV_CC_SetEnumValueByString(self, key: str, value: str) -> int:
            lib.MV_CC_SetEnumValueByString.argtypes = (c_void_p, c_char_p, c_char_p)
            lib.MV_CC_SetEnumValueByString.restype = c_int
            return int(lib.MV_CC_SetEnumValueByString(self.handle, key.encode("ascii"), value.encode("ascii")))

        def MV_CC_GetIntValue(self, key: str, info: _MVCC_INTVALUE) -> int:
            lib.MV_CC_GetIntValue.argtypes = (c_void_p, c_char_p, POINTER(_MVCC_INTVALUE))
            lib.MV_CC_GetIntValue.restype = c_int
            return int(lib.MV_CC_GetIntValue(self.handle, key.encode("ascii"), byref(info)))

        def MV_CC_SetIntValue(self, key: str, value: int) -> int:
            lib.MV_CC_SetIntValue.argtypes = (c_void_p, c_char_p, c_uint)
            lib.MV_CC_SetIntValue.restype = c_int
            return int(lib.MV_CC_SetIntValue(self.handle, key.encode("ascii"), c_uint(value)))

        def MV_CC_GetFloatValue(self, key: str, info: _MVCC_FLOATVALUE) -> int:
            lib.MV_CC_GetFloatValue.argtypes = (c_void_p, c_char_p, POINTER(_MVCC_FLOATVALUE))
            lib.MV_CC_GetFloatValue.restype = c_int
            return int(lib.MV_CC_GetFloatValue(self.handle, key.encode("ascii"), byref(info)))

        def MV_CC_SetFloatValue(self, key: str, value: float) -> int:
            lib.MV_CC_SetFloatValue.argtypes = (c_void_p, c_char_p, c_float)
            lib.MV_CC_SetFloatValue.restype = c_int
            return int(lib.MV_CC_SetFloatValue(self.handle, key.encode("ascii"), c_float(value)))

        def MV_CC_GetBoolValue(self, key: str, value_ref) -> int:
            lib.MV_CC_GetBoolValue.argtypes = (c_void_p, c_char_p, POINTER(c_bool))
            lib.MV_CC_GetBoolValue.restype = c_int
            return int(lib.MV_CC_GetBoolValue(self.handle, key.encode("ascii"), value_ref))

        def MV_CC_SetBoolValue(self, key: str, value: bool) -> int:
            lib.MV_CC_SetBoolValue.argtypes = (c_void_p, c_char_p, c_bool)
            lib.MV_CC_SetBoolValue.restype = c_int
            return int(lib.MV_CC_SetBoolValue(self.handle, key.encode("ascii"), c_bool(value)))

        def MV_CC_SetCommandValue(self, key: str) -> int:
            lib.MV_CC_SetCommandValue.argtypes = (c_void_p, c_char_p)
            lib.MV_CC_SetCommandValue.restype = c_int
            return int(lib.MV_CC_SetCommandValue(self.handle, key.encode("ascii")))

    return {
        "MvCamera": _CtypesMvCamera,
        "MV_ACCESS_Exclusive": 1,
        "MV_CC_DEVICE_INFO": _MV_CC_DEVICE_INFO,
        "MV_CC_DEVICE_INFO_LIST": _MV_CC_DEVICE_INFO_LIST,
        "MV_FRAME_OUT_INFO_EX": _MV_FRAME_OUT_INFO_EX,
        "MV_GIGE_DEVICE": 0x00000001,
        "MV_USB_DEVICE": 0x00000004,
        "MVCC_FLOATVALUE": _MVCC_FLOATVALUE,
        "MVCC_INTVALUE": _MVCC_INTVALUE,
        "POINTER": POINTER,
        "byref": byref,
        "cast": cast,
        "c_bool": c_bool,
        "c_ubyte": c_ubyte,
    }


def _mvs_imports() -> dict[str, Any]:
    if not ensure_mvs_importable():
        status = mvs_sdk_status()
        detail = f"（{status.error}）" if status.error else ""
        raise RuntimeError(
            f"未找到可用的海康 MVS SDK{detail}。请在「SDK 设置」中指定本地 MVS SDK 目录，"
            "或设置环境变量 CRYSTAL_MVS_SDK_PATH。"
        )
    try:
        from MvCameraControl_class import (  # type: ignore[import-untyped]
            MV_ACCESS_Exclusive,
            MV_CC_DEVICE_INFO,
            MV_CC_DEVICE_INFO_LIST,
            MV_FRAME_OUT_INFO_EX,
            MV_GIGE_DEVICE,
            MV_USB_DEVICE,
            MVCC_FLOATVALUE,
            MVCC_INTVALUE,
            MvCamera,
        )
        from ctypes import POINTER, byref, cast, c_bool, c_ubyte

        return {
            "MvCamera": MvCamera,
            "MV_ACCESS_Exclusive": MV_ACCESS_Exclusive,
            "MV_CC_DEVICE_INFO": MV_CC_DEVICE_INFO,
            "MV_CC_DEVICE_INFO_LIST": MV_CC_DEVICE_INFO_LIST,
            "MV_FRAME_OUT_INFO_EX": MV_FRAME_OUT_INFO_EX,
            "MV_GIGE_DEVICE": MV_GIGE_DEVICE,
            "MV_USB_DEVICE": MV_USB_DEVICE,
            "MVCC_FLOATVALUE": MVCC_FLOATVALUE,
            "MVCC_INTVALUE": MVCC_INTVALUE,
            "POINTER": POINTER,
            "byref": byref,
            "cast": cast,
            "c_bool": c_bool,
            "c_ubyte": c_ubyte,
        }
    except (ImportError, OSError):
        status = mvs_sdk_status()
        if status.library_path:
            return _build_ctypes_mvs_api(status.library_path)
        raise


def _decode_chars(value: Any) -> str:
    """解码 MVS 的 c_ubyte/c_char 数组，兼容不同 SDK 版本。"""
    try:
        raw = bytes(value)
    except (TypeError, ValueError):
        raw = bytes(int(item) for item in value)
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()


def _special_info(device: Any, gige_value: int) -> tuple[Any, str]:
    """返回设备类型对应的 SpecialInfo 分支和传输层名称。"""
    layer = int(device.nTLayerType)
    if layer == int(gige_value):
        return device.SpecialInfo.stGigEInfo, "GigE"
    return device.SpecialInfo.stUsb3VInfo, "USB3"


def enumerate_mvs_devices() -> list[MVSDeviceInfo]:
    """枚举 USB3/GigE 海康设备，优先使用序列号作为 device_id。"""
    api = _mvs_imports()
    device_list = api["MV_CC_DEVICE_INFO_LIST"]()
    mask = api["MV_GIGE_DEVICE"] | api["MV_USB_DEVICE"]
    ret = api["MvCamera"].MV_CC_EnumDevices(mask, device_list)
    if ret != 0:
        raise RuntimeError(f"MVS 枚举设备失败: 0x{int(ret):x}")

    result: list[MVSDeviceInfo] = []
    for index in range(int(device_list.nDeviceNum)):
        raw = api["cast"](
            device_list.pDeviceInfo[index],
            api["POINTER"](api["MV_CC_DEVICE_INFO"]),
        ).contents
        special, transport = _special_info(raw, api["MV_GIGE_DEVICE"])
        serial = _decode_chars(getattr(special, "chSerialNumber", b""))
        model = _decode_chars(getattr(special, "chModelName", b""))
        user_name = _decode_chars(getattr(special, "chUserDefinedName", b""))
        # 极老固件可能不返回序列号，保留索引作为最后的兼容回退。
        stable = serial or f"index-{index}"
        result.append(
            MVSDeviceInfo(
                device_id=f"hikrobot:{stable}",
                serial_number=serial,
                model_name=model,
                user_defined_name=user_name,
                transport=transport,
                index=index,
                raw_info=raw,
            )
        )
    return result


def _resize_to_max_side(image: np.ndarray, max_side: int | None, cv2_module=cv2) -> np.ndarray:
    if max_side is None or max_side <= 0:
        return image
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image
    scale = float(max_side) / float(longest)
    return cv2_module.resize(
        image,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2_module.INTER_AREA,
    )


def _pixel_to_bgr(
    raw: Any,
    info: Any,
    cv2_module=cv2,
    frame_len: int | None = None,
    max_side: int | None = None,
) -> np.ndarray:
    """把常见 MVS 8-bit 像素格式转换为 OpenCV BGR（支持复用 ctypes 缓冲与预览前直接降采样）。

    传入 ``max_side`` 时，单通道 Mono8 先降采样再转 3 通道 BGR，避免为实时预览分配几十 MB 的
    全分辨率 BGR 原图。
    """
    width, height = int(info.nWidth), int(info.nHeight)
    pixel_type = int(info.enPixelType)
    count = int(frame_len) if frame_len is not None else -1
    array = np.frombuffer(raw, dtype=np.uint8, count=count)

    if pixel_type == 0x01080001:  # Mono8：先在单通道降采样，极大降低预览内存与 CPU 开销
        mono = array[: width * height].reshape(height, width)
        mono = _resize_to_max_side(mono, max_side, cv2_module=cv2_module)
        return cv2_module.cvtColor(mono, cv2_module.COLOR_GRAY2BGR)
    if pixel_type == 0x01080008:  # BayerGR8
        bgr = cv2_module.cvtColor(array[: width * height].reshape(height, width), cv2_module.COLOR_BayerGR2BGR)
        return _resize_to_max_side(bgr, max_side, cv2_module=cv2_module)
    if pixel_type == 0x01080009:  # BayerRG8
        bgr = cv2_module.cvtColor(array[: width * height].reshape(height, width), cv2_module.COLOR_BayerRG2BGR)
        return _resize_to_max_side(bgr, max_side, cv2_module=cv2_module)
    if pixel_type == 0x0108000A:  # BayerGB8
        bgr = cv2_module.cvtColor(array[: width * height].reshape(height, width), cv2_module.COLOR_BayerGB2BGR)
        return _resize_to_max_side(bgr, max_side, cv2_module=cv2_module)
    if pixel_type == 0x0108000B:  # BayerBG8
        bgr = cv2_module.cvtColor(array[: width * height].reshape(height, width), cv2_module.COLOR_BayerBG2BGR)
        return _resize_to_max_side(bgr, max_side, cv2_module=cv2_module)
    if pixel_type == 0x02180014:  # RGB8 packed
        rgb = array[: width * height * 3].reshape(height, width, 3)
        rgb = _resize_to_max_side(rgb, max_side, cv2_module=cv2_module)
        return cv2_module.cvtColor(rgb, cv2_module.COLOR_RGB2BGR)
    if pixel_type == 0x02180015:  # BGR8 packed
        bgr = array[: width * height * 3].reshape(height, width, 3)
        resized = _resize_to_max_side(bgr, max_side, cv2_module=cv2_module)
        return resized if resized is not bgr else bgr.copy()

    raise RuntimeError(
        f"暂不支持的像素格式 0x{pixel_type:x}（{width}x{height}）。"
        "请在 MVS 中将 Pixel Format 设置为 Mono8/Bayer8/RGB8。"
    )


class HikRobotCamera:
    """一个打开后的海康相机句柄。"""

    def __init__(self, device_id: str):
        self.device_id = device_id
        self._api: dict[str, Any] | None = None
        self._device: MVSDeviceInfo | None = None
        self._camera: Any = None
        self._payload_size = 0
        self._frame_buffer: Any = None
        self._grabbing = False

    @property
    def serial_number(self) -> str:
        return self._device.serial_number if self._device else self.device_id

    @property
    def model_name(self) -> str:
        return self._device.model_name if self._device else ""

    def open(self) -> None:
        self._api = _mvs_imports()
        devices = enumerate_mvs_devices()
        target = next((item for item in devices if item.device_id == self.device_id), None)
        if target is None and self.device_id.startswith("hikrobot:index-"):
            try:
                index = int(self.device_id.rsplit("-", 1)[1])
                target = next((item for item in devices if item.index == index), None)
            except ValueError:
                target = None
        if target is None:
            raise RuntimeError(f"未找到海康相机：{self.device_id}")

        self._device = target
        camera = self._api["MvCamera"]()
        ret = camera.MV_CC_CreateHandle(target.raw_info)
        if ret != 0:
            raise RuntimeError(f"创建相机句柄失败 {self.device_id}: 0x{int(ret):x}")
        self._camera = camera
        try:
            ret = camera.MV_CC_OpenDevice(self._api["MV_ACCESS_Exclusive"], 0)
            if ret != 0:
                detail = ""
                if int(ret) == 0x80000203:
                    detail = "；设备无访问权限，请关闭 MVS Viewer 或其他占用该相机的程序"
                raise RuntimeError(f"打开相机失败 {self.device_id}: 0x{int(ret):x}{detail}")
        except Exception:
            self.close()
            raise

    def _require_open(self) -> Any:
        if self._camera is None:
            raise RuntimeError(f"相机尚未打开：{self.device_id}")
        return self._camera

    def _set_enum(self, key: str, value: str) -> None:
        ret = self._require_open().MV_CC_SetEnumValueByString(key, value)
        if ret != 0:
            raise RuntimeError(f"设置 {key}={value} 失败: 0x{int(ret):x}")

    def _set_optional_enum(self, key: str, value: str) -> None:
        try:
            self._set_enum(key, value)
        except RuntimeError as exc:
            logger.debug("相机 %s 不支持或拒绝 %s=%s: %s", self.device_id, key, value, exc)

    def _set_optional_float(self, key: str, value: float) -> None:
        try:
            ret = self._require_open().MV_CC_SetFloatValue(key, float(value))
            if ret != 0:
                raise RuntimeError(f"0x{int(ret):x}")
        except Exception as exc:
            logger.debug("相机 %s 不支持或拒绝 %s=%s: %s", self.device_id, key, value, exc)

    def _set_optional_int(self, key: str, value: int) -> None:
        try:
            method = getattr(self._require_open(), "MV_CC_SetIntValueEx", None)
            if method is None:
                method = self._require_open().MV_CC_SetIntValue
            ret = method(key, int(value))
            if ret != 0:
                raise RuntimeError(f"0x{int(ret):x}")
        except Exception as exc:
            logger.debug("相机 %s 不支持或拒绝 %s=%s: %s", self.device_id, key, value, exc)

    def configure(self, trigger_mode: str = "continuous", debounce_us: int = 0) -> None:
        """配置连续、软件触发或 Line0 硬件触发模式。"""
        mode = str(trigger_mode).strip().lower()
        if mode not in {"continuous", "software", "hardware"}:
            raise ValueError("trigger_mode 只支持 continuous、software、hardware")

        # 连续采集模式只表示 SDK 持续提供取流队列，真正是否曝光由下面的
        # TriggerMode/TriggerSource 决定；这样软件/硬件触发可以重复执行。
        self._set_optional_enum("AcquisitionMode", "Continuous")

        if mode == "continuous":
            self._set_enum("TriggerMode", "Off")
        else:
            self._set_enum("TriggerMode", "On")
            self._set_enum("TriggerSource", "Software" if mode == "software" else "Line0")
            if mode == "hardware":
                self._set_optional_enum("TriggerActivation", "RisingEdge")
                self._set_optional_enum("LineSelector", "Line0")
                if debounce_us > 0:
                    self._set_optional_int("LineDebouncerTime", debounce_us)

        self._set_optional_float("TriggerDelay", 0.0)
        # 一个触发对应一张图；高速场景可由调用方改为 True。
        try:
            ret = self._require_open().MV_CC_SetIntValue("AcquisitionBurstFrameCount", 1)
            if ret != 0:
                logger.debug("设置 AcquisitionBurstFrameCount 失败: 0x%x", int(ret))
        except Exception:
            logger.debug("相机不支持 AcquisitionBurstFrameCount", exc_info=True)
        try:
            ret = self._require_open().MV_CC_SetBoolValue("TriggerCacheEnable", False)
            if ret != 0:
                logger.debug("设置 TriggerCacheEnable 失败: 0x%x", int(ret))
        except Exception:
            logger.debug("相机不支持 TriggerCacheEnable", exc_info=True)

    def configure_fixed_imaging(self, exposure_us: float | None = None, gain: float | None = None) -> None:
        """可选地关闭自动曝光/增益，保证左右相机图像亮度稳定。"""
        if exposure_us is not None:
            self._set_optional_enum("ExposureAuto", "Off")
            self._set_optional_float("ExposureTime", exposure_us)
        if gain is not None:
            self._set_optional_enum("GainAuto", "Off")
            self._set_optional_float("Gain", gain)

    # ---- 面向二次开发的通用 GenICam 节点读写接口 ----

    def get_float(self, key: str) -> float:
        """读取相机浮点型 GenICam 节点（如 ExposureTime、Gain、AcquisitionFrameRate）。"""
        camera = self._require_open()
        info = self._api["MVCC_FLOATVALUE"]()
        ret = camera.MV_CC_GetFloatValue(key, info)
        if ret != 0:
            raise RuntimeError(f"读取 {key} 失败: 0x{int(ret):x}")
        return float(info.fCurValue)

    def set_float(self, key: str, value: float) -> None:
        """设置相机浮点型 GenICam 节点。"""
        ret = self._require_open().MV_CC_SetFloatValue(key, float(value))
        if ret != 0:
            raise RuntimeError(f"设置 {key}={value} 失败: 0x{int(ret):x}")

    def get_int(self, key: str) -> int:
        """读取相机整型 GenICam 节点（如 Width、Height、OffsetX、OffsetY、PayloadSize）。"""
        camera = self._require_open()
        info = self._api["MVCC_INTVALUE"]()
        ret = camera.MV_CC_GetIntValue(key, info)
        if ret != 0:
            raise RuntimeError(f"读取 {key} 失败: 0x{int(ret):x}")
        return int(info.nCurValue)

    def set_int(self, key: str, value: int) -> None:
        """设置相机整型 GenICam 节点。"""
        camera = self._require_open()
        method = getattr(camera, "MV_CC_SetIntValueEx", None) or camera.MV_CC_SetIntValue
        ret = method(key, int(value))
        if ret != 0:
            raise RuntimeError(f"设置 {key}={value} 失败: 0x{int(ret):x}")

    def set_enum(self, key: str, value: str) -> None:
        """设置相机枚举型 GenICam 节点（如 PixelFormat、BalanceWhiteAuto、TriggerSource）。"""
        self._set_enum(key, value)

    def get_bool(self, key: str) -> bool:
        """读取相机布尔型 GenICam 节点（如 AcquisitionFrameRateEnable、GammaEnable）。"""
        camera = self._require_open()
        val = self._api["c_bool"](False)
        ret = camera.MV_CC_GetBoolValue(key, self._api["byref"](val))
        if ret != 0:
            raise RuntimeError(f"读取 {key} 失败: 0x{int(ret):x}")
        return bool(val.value)

    def set_bool(self, key: str, value: bool) -> None:
        """设置相机布尔型 GenICam 节点。"""
        ret = self._require_open().MV_CC_SetBoolValue(key, bool(value))
        if ret != 0:
            raise RuntimeError(f"设置 {key}={value} 失败: 0x{int(ret):x}")

    def apply_imaging_params(self, params: dict[str, Any]) -> tuple[list[str], list[str]]:
        """批量应用实时成像参数（曝光、增益、白平衡、帧率、Gamma）。

        对部分型号不支持的节点优雅降级并记录告警，绝不中断取流。
        返回 ``(applied_keys, warnings)``。
        """
        applied: list[str] = []
        warnings: list[str] = []

        def _try_call(label: str, fn) -> None:
            try:
                fn()
                applied.append(label)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"{label}: {exc}")

        exp_mode = params.get("exposure_auto")
        if isinstance(exp_mode, bool):
            exp_mode = "Continuous" if exp_mode else "Off"
        if exp_mode in {"Off", "Once", "Continuous"}:
            _try_call("ExposureAuto", lambda: self.set_enum("ExposureAuto", str(exp_mode)))
        if exp_mode in (None, "Off") and params.get("exposure_us") is not None:
            val = float(params["exposure_us"])
            _try_call("ExposureTime", lambda: self.set_float("ExposureTime", val))

        gain_mode = params.get("gain_auto")
        if isinstance(gain_mode, bool):
            gain_mode = "Continuous" if gain_mode else "Off"
        if gain_mode in {"Off", "Once", "Continuous"}:
            _try_call("GainAuto", lambda: self.set_enum("GainAuto", str(gain_mode)))
        if gain_mode in (None, "Off") and params.get("gain") is not None:
            val = float(params["gain"])
            _try_call("Gain", lambda: self.set_float("Gain", val))

        wb_mode = params.get("balance_white_auto")
        if wb_mode in {"Off", "Once", "Continuous"}:
            _try_call("BalanceWhiteAuto", lambda: self.set_enum("BalanceWhiteAuto", str(wb_mode)))

        if "frame_rate_enable" in params and params["frame_rate_enable"] is not None:
            en = bool(params["frame_rate_enable"])
            _try_call("AcquisitionFrameRateEnable", lambda: self.set_bool("AcquisitionFrameRateEnable", en))
            if en and params.get("frame_rate") is not None:
                fps = float(params["frame_rate"])
                _try_call("AcquisitionFrameRate", lambda: self.set_float("AcquisitionFrameRate", fps))

        if "gamma_enable" in params and params["gamma_enable"] is not None:
            en = bool(params["gamma_enable"])
            _try_call("GammaEnable", lambda: self.set_bool("GammaEnable", en))
            if en and params.get("gamma") is not None:
                g = float(params["gamma"])
                _try_call("Gamma", lambda: self.set_float("Gamma", g))

        return applied, warnings

    def get_camera_summary(self) -> dict[str, Any]:
        """读取当前已打开相机的关键成像参数摘要，便于实时调参与标定核验。"""
        summary: dict[str, Any] = {
            "device_id": self.device_id,
            "serial_number": self.serial_number,
            "model_name": self.model_name,
        }
        for key in ("Width", "Height", "OffsetX", "OffsetY"):
            try:
                summary[key.lower()] = self.get_int(key)
            except Exception:
                pass
        for key in ("ExposureTime", "Gain", "AcquisitionFrameRate", "Gamma"):
            try:
                summary[key.lower()] = self.get_float(key)
            except Exception:
                pass
        for key in ("AcquisitionFrameRateEnable", "GammaEnable"):
            try:
                summary[key.lower()] = self.get_bool(key)
            except Exception:
                pass
        return summary

    def start_grabbing(self) -> None:
        camera = self._require_open()
        info = self._api["MVCC_INTVALUE"]()
        ret = camera.MV_CC_GetIntValue("PayloadSize", info)
        if ret != 0:
            raise RuntimeError(f"获取 PayloadSize 失败: 0x{int(ret):x}")
        self._payload_size = int(info.nCurValue)
        # 预分配并复用取流缓冲，避免高帧率长期运行时每帧重复分配十几 MB 内存
        self._frame_buffer = (self._api["c_ubyte"] * self._payload_size)()
        ret = camera.MV_CC_StartGrabbing()
        if ret != 0:
            self._frame_buffer = None
            raise RuntimeError(f"开始采集失败: 0x{int(ret):x}")
        self._grabbing = True

    def software_trigger(self) -> None:
        ret = self._require_open().MV_CC_SetCommandValue("TriggerSoftware")
        if ret != 0:
            raise RuntimeError(f"软件触发失败 {self.device_id}: 0x{int(ret):x}")

    def read(self, timeout_ms: int = 1000, max_side: int | None = None) -> MVSFrame | None:
        if not self._grabbing:
            raise RuntimeError(f"相机尚未开始采集：{self.device_id}")
        api = self._api
        info = api["MV_FRAME_OUT_INFO_EX"]()
        if self._frame_buffer is None or len(self._frame_buffer) < self._payload_size:
            self._frame_buffer = (api["c_ubyte"] * self._payload_size)()
        ret = self._require_open().MV_CC_GetOneFrameTimeout(
            api["byref"](self._frame_buffer), self._payload_size, info, int(timeout_ms)
        )
        if ret != 0 or int(info.nFrameLen) <= 0:
            return None
        image = _pixel_to_bgr(
            self._frame_buffer, info, frame_len=int(info.nFrameLen), max_side=max_side
        )
        device_ts = (int(info.nDevTimeStampHigh) << 32) | int(info.nDevTimeStampLow)
        return MVSFrame(
            image_bgr=image,
            frame_number=int(info.nFrameNum),
            host_timestamp=int(info.nHostTimeStamp),
            device_timestamp=device_ts,
        )

    def close(self) -> None:
        camera = self._camera
        was_grabbing = self._grabbing
        self._camera = None
        self._grabbing = False
        self._frame_buffer = None
        self._payload_size = 0
        if camera is None:
            return
        try:
            if was_grabbing:
                camera.MV_CC_StopGrabbing()
        except Exception:
            pass
        if not was_grabbing:
            try:
                camera.MV_CC_StopGrabbing()
            except Exception:
                pass
        try:
            camera.MV_CC_CloseDevice()
        except Exception:
            pass
        try:
            camera.MV_CC_DestroyHandle()
        except Exception:
            pass


__all__ = ["HikRobotCamera", "MVSDeviceInfo", "MVSFrame", "enumerate_mvs_devices"]
