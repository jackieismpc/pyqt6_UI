"""
跨平台工具模块。

提供 OS 检测、MVS SDK 路径、Native 库加载前准备等功能。
"""

from __future__ import annotations

import logging
import os
import platform
import sys
from pathlib import Path
from typing import Optional

from .sdk_config import (
    MVSSdkStatus,
    default_mvs_root_candidates,
    mvs_library_filename,
    resolve_mvs_sdk_status,
    setup_mvs_runtime,
)

logger = logging.getLogger(__name__)

# ---- 平台检测 ----

_SYSTEM = platform.system().lower()  # "darwin" | "windows" | "linux"


def is_macos() -> bool:
    return _SYSTEM == "darwin"


def is_windows() -> bool:
    return _SYSTEM == "windows"


def is_linux() -> bool:
    return _SYSTEM == "linux"


def os_label() -> str:
    """用户可读的 OS 标识。"""
    labels = {"darwin": "macOS", "windows": "Windows", "linux": "Linux"}
    return labels.get(_SYSTEM, _SYSTEM)


# ---- MVS SDK 路径（海康机器人工业相机）----

_MVS_ROOT_CANDIDATES = default_mvs_root_candidates()
_MVS_DYLIB_NAME = mvs_library_filename()


def mvs_sdk_status(explicit_path: Optional[str | Path] = None) -> MVSSdkStatus:
    """返回当前 MVS SDK 路径探测状态（按运行时 > 环境变量 > 本地配置 > 默认目录）。"""
    return resolve_mvs_sdk_status(explicit_path)


def mvs_sdk_root() -> Optional[Path]:
    """MVS SDK 根目录（跨平台，支持自定义路径配置）。"""
    status = resolve_mvs_sdk_status()
    return Path(status.resolved_root) if status.resolved_root else None


def mvs_python_path() -> Optional[Path]:
    """MVS SDK 的 Python 绑定目录（MvImport/）。"""
    status = resolve_mvs_sdk_status()
    return Path(status.python_path) if status.python_path else None


def mvs_library_dir() -> Optional[Path]:
    """MVS SDK 的 Native 库目录（含 dylib/dll/so）。"""
    status = resolve_mvs_sdk_status()
    return Path(status.library_dir) if status.library_dir else None


def mvs_library_path() -> Optional[Path]:
    """MVS SDK Native 库的完整路径。"""
    status = resolve_mvs_sdk_status()
    return Path(status.library_path) if status.library_path else None


def setup_mvs_import(explicit_path: Optional[str | Path] = None) -> bool:
    """在 import MvCameraControl_class 前调用，设置 Python 路径和 Native 库路径。

    返回 True 表示 SDK 路径就绪。
    """
    status = setup_mvs_runtime(explicit_path, verify_import=False)
    if not status.available:
        logger.debug("未找到 MVS SDK: %s", status.error)
        return False
    return True


def ensure_mvs_importable(explicit_path: Optional[str | Path] = None) -> bool:
    """确保 MVS SDK Python 模块可导入。返回 True 表示可用。

    供 camera_scanner、hikrobot_camera 和 workers 共用。
    """
    status = setup_mvs_runtime(explicit_path, verify_import=True)
    if not status.importable:
        logger.debug("MVS SDK 不可导入: %s", status.error)
        return False
    return True
