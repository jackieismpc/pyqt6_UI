"""共享海康机器人 MVS SDK 二次开发层（供主软件 app/ 与标定子系统 calibration/ 共同复用）。

模块划分：
- ``hikrobot.sdk_config``：跨平台 MVS SDK 路径自动发现、Windows 注册表扫描、运行时注入与本地持久化；
- ``hikrobot.mvs_abi``：经过 ABI 大小/偏移校验的 64 位 MVS ctypes 绑定、错误码与底层 SDK/Camera；
- ``hikrobot.camera``：面向实时预览与双目同步采集的高层 ``HikRobotCamera`` 封装（复用 ``mvs_abi``）。
"""

from .camera import (
    HikRobotCamera,
    MVSDeviceInfo,
    MVSFrame,
    enumerate_mvs_devices,
)
from .mvs_abi import (
    SDK,
    SDK_PATH,
    SDKError,
    build_compat_mvs_api,
    default_sdk_library,
)
from .sdk_config import (
    MVSSdkStatus,
    apply_and_save_mvs_sdk_path,
    default_mvs_root_candidates,
    inspect_mvs_sdk_path,
    load_saved_mvs_sdk_path,
    resolve_mvs_sdk_status,
    save_mvs_sdk_path,
    setup_mvs_runtime,
)

__all__ = [
    "HikRobotCamera",
    "MVSDeviceInfo",
    "MVSFrame",
    "MVSSdkStatus",
    "SDK",
    "SDKError",
    "SDK_PATH",
    "apply_and_save_mvs_sdk_path",
    "build_compat_mvs_api",
    "default_mvs_root_candidates",
    "default_sdk_library",
    "enumerate_mvs_devices",
    "inspect_mvs_sdk_path",
    "load_saved_mvs_sdk_path",
    "resolve_mvs_sdk_status",
    "save_mvs_sdk_path",
    "setup_mvs_runtime",
]
