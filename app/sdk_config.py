"""跨平台海康 MVS SDK 路径解析、持久化配置与热重载模块。

解析优先级（高 → 低）：
1. 运行时显式指定（UI 设置或 CLI `--mvs-sdk-path`）；
2. 环境变量 ``CRYSTAL_MVS_SDK_PATH``（其次兼容 ``MVCAM_COMMON_RUNENV``）；
3. 项目本地配置文件 ``params/local_settings.json``（按操作系统分别存储，
   避免 macOS 与 Windows 之间拷贝项目时路径冲突）；
4. 当前操作系统的常用默认安装目录自动探测。
"""

from __future__ import annotations

import ctypes
import importlib
import json
import logging
import os
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_SETTINGS_PATH = PROJECT_ROOT / "params" / "local_settings.json"
MVS_SDK_ENV = "CRYSTAL_MVS_SDK_PATH"

_RUNTIME_OVERRIDE_PATH: Optional[str] = None
_ACTIVE_PYTHON_PATH: Optional[str] = None
_DLL_DIR_HANDLES: list[object] = []


def current_os_key(system: Optional[str] = None) -> str:
    """规范化操作系统标识：darwin | windows | linux。"""
    raw = (system or platform.system()).strip().lower()
    if raw.startswith("win"):
        return "windows"
    if raw.startswith("darwin") or raw.startswith("mac"):
        return "darwin"
    return "linux"


def mvs_library_filename(system: Optional[str] = None) -> str:
    os_key = current_os_key(system)
    if os_key == "darwin":
        return "libMvCameraControl.dylib"
    if os_key == "windows":
        return "MvCameraControl.dll"
    return "libMvCameraControl.so"


def _discover_windows_registry_mvs_paths() -> list[str]:
    """在 Windows 上查询注册表 Uninstall 项，自动发现 MVS 自定义安装目录。"""
    if current_os_key() != "windows":
        return []
    found: list[str] = []
    try:
        import winreg  # type: ignore[import-not-found]

        roots = [
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        ]
        for hive, subkey_path in roots:
            try:
                with winreg.OpenKey(hive, subkey_path) as parent:
                    count = winreg.QueryInfoKey(parent)[0]
                    for idx in range(count):
                        try:
                            name = winreg.EnumKey(parent, idx)
                            with winreg.OpenKey(parent, name) as item:
                                display_name = ""
                                install_loc = ""
                                try:
                                    display_name = str(winreg.QueryValueEx(item, "DisplayName")[0])
                                except OSError:
                                    pass
                                try:
                                    install_loc = str(winreg.QueryValueEx(item, "InstallLocation")[0]).strip()
                                except OSError:
                                    pass
                                tag = f"{name} {display_name}".lower()
                                if install_loc and ("mvs" in tag or "hikrobot" in tag or "mvtoolkit" in tag):
                                    found.append(install_loc)
                        except OSError:
                            continue
            except OSError:
                continue
    except Exception:
        logger.debug("Windows 注册表扫描 MVS 安装路径失败", exc_info=True)
    return found


def default_mvs_root_candidates(system: Optional[str] = None) -> list[str]:
    """返回当前操作系统常见的 MVS SDK 默认安装目录（含项目内便携目录与 Windows 注册表发现）。"""
    os_key = current_os_key(system)
    home = str(Path.home())
    portable = [
        str(PROJECT_ROOT / "MVS"),
        str(PROJECT_ROOT / "MVS_SDK"),
        str(PROJECT_ROOT / "third_party" / "MVS"),
    ]
    if os_key == "darwin":
        raw = [
            "/Library/Frameworks/MvCameraControl.framework",
            "/Library/MVS_SDK",
            "/Library/MVS",
            "/Library/Application Support/MVS",
            "/Applications/MVS.app/Contents/Resources/MVS_SDK",
            "/Applications/MVS.app/Contents/Frameworks",
            "/opt/MVS",
            "/usr/local/MVS_SDK",
            "/usr/local/MVS",
            f"{home}/MVS_SDK",
            f"{home}/MVS",
            *portable,
        ]
    elif os_key == "windows":
        raw = [
            *_discover_windows_registry_mvs_paths(),
            r"C:\Program Files (x86)\MVS",
            r"C:\Program Files\MVS",
            r"D:\MVS",
            r"E:\MVS",
            r"F:\MVS",
            r"C:\MVS",
            r"D:\MVS_SDK",
            r"E:\MVS_SDK",
            r"C:\MVS_SDK",
            r"D:\Program Files (x86)\MVS",
            r"D:\Program Files\MVS",
            r"E:\Program Files (x86)\MVS",
            r"E:\Program Files\MVS",
            r"C:\Program Files (x86)\Common Files\MVS",
            r"C:\Program Files\Common Files\MVS",
            r"C:\Program Files (x86)\MvToolKit",
            r"C:\Program Files\MvToolKit",
            r"D:\MvToolKit",
            *portable,
        ]
    else:
        raw = [
            "/opt/MVS",
            "/opt/Client",
            "/usr/local/MVS",
            f"{home}/MVS",
            *portable,
        ]
    return list(dict.fromkeys(raw))


@dataclass(frozen=True)
class MVSSdkStatus:
    """MVS SDK 路径探测与可用性诊断状态。"""

    available: bool
    importable: bool
    source: str  # runtime | env | local_settings | auto_detect | none
    os_key: str
    configured_path: Optional[str] = None
    resolved_root: Optional[str] = None
    python_path: Optional[str] = None
    library_dir: Optional[str] = None
    library_path: Optional[str] = None
    error: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _find_python_dir(base: Path, os_key: str, machine: str) -> Optional[Path]:
    """在用户给定的目录（可能是根目录、Development 或 MvImport）中定位 MvImport。"""
    target_file = "MvCameraControl_class.py"
    if base.is_file() and base.name == target_file:
        return base.parent
    if (base / target_file).is_file():
        return base

    candidates: list[str] = []
    if os_key == "linux":
        candidates.extend([
            f"Samples/{machine}/Python/MvImport",
            "Samples/64/Python/MvImport",
        ])
    candidates.extend([
        "MvImport",
        "Python/MvImport",
        "Samples/Python/MvImport",
        "Development/Samples/Python/MvImport",
        "Samples/64/Python/MvImport",
        "Development/Samples/64/Python/MvImport",
    ])
    for sub in candidates:
        p = base / sub
        if (p / target_file).is_file():
            return p
    return None


def _find_library_path(
    base: Path,
    python_dir: Optional[Path],
    os_key: str,
    machine: str,
) -> Optional[Path]:
    """定位 MVS Native 动态库文件（dll / so / dylib / macOS Framework）。"""
    lib_names = [mvs_library_filename(os_key)]
    if os_key == "darwin":
        # 新版 macOS MVS SDK（4.7+）以 Framework 形式安装，主二进制名为 MvCameraControl
        lib_names.extend(["MvCameraControl", "Versions/Current/MvCameraControl"])

    if base.is_file() and base.name in {"MvCameraControl", mvs_library_filename(os_key)}:
        return base

    search_roots: list[Path] = []
    if base.is_dir():
        search_roots.append(base)
        # 若用户直接选择了 MvImport 或 Samples/Python/MvImport，向上回溯找 SDK 根目录
        for ancestor in list(base.parents)[:4]:
            search_roots.append(ancestor)
    if python_dir is not None:
        search_roots.append(python_dir)
        for ancestor in list(python_dir.parents)[:4]:
            if ancestor not in search_roots:
                search_roots.append(ancestor)

    if os_key == "darwin":
        rel_dirs = ["", "lib", "Libraries", "Runtime", "MvCameraControl.framework"]
    elif os_key == "windows":
        rel_dirs = [
            "",
            "Runtime/Win64_x64",
            "Runtime/Win32_i86",
            "Development/Libraries/win64",
            "Development/Libraries/x64",
            "Development/Libraries/win32",
            "Libraries/win64",
            "Libraries/x64",
            "bin",
            "lib",
        ]
    else:
        rel_dirs = [
            "",
            f"lib/{machine}",
            "lib/64",
            "lib",
            "lib64",
        ]

    seen: set[Path] = set()
    for root in search_roots:
        for rel in rel_dirs:
            candidate_dir = (root / rel) if rel else root
            if candidate_dir in seen:
                continue
            seen.add(candidate_dir)
            for lib_name in lib_names:
                lib_file = candidate_dir / lib_name
                if lib_file.is_file():
                    return lib_file

    # macOS 系统标准 Framework 兜底
    if os_key == "darwin":
        fw_bin = Path("/Library/Frameworks/MvCameraControl.framework/MvCameraControl")
        if fw_bin.is_file():
            return fw_bin

    # Windows 上 MVS 安装器常把 Runtime DLL 放到 Common Files\MVS\Runtime\Win64_x64
    if os_key == "windows":
        for common_dir in (
            Path(r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64"),
            Path(r"C:\Program Files\Common Files\MVS\Runtime\Win64_x64"),
        ):
            lib_file = common_dir / mvs_library_filename(os_key)
            if lib_file.is_file():
                return lib_file
    return None


def inspect_mvs_sdk_path(
    raw_path: str | Path,
    *,
    source: str = "manual",
    system: Optional[str] = None,
    machine: Optional[str] = None,
) -> MVSSdkStatus:
    """校验给定路径是否为有效的海康 MVS SDK 路径（不做 import）。"""
    os_key = current_os_key(system)
    arch = (machine or platform.machine()).strip()
    text = str(raw_path or "").strip()
    if not text:
        return MVSSdkStatus(
            available=False,
            importable=False,
            source=source,
            os_key=os_key,
            error="SDK 路径为空。",
        )

    path = Path(text).expanduser()
    if not path.exists():
        return MVSSdkStatus(
            available=False,
            importable=False,
            source=source,
            os_key=os_key,
            configured_path=text,
            error=f"指定路径不存在: {path}",
        )

    resolved = path.resolve()
    python_dir = _find_python_dir(resolved, os_key, arch)
    lib_path = _find_library_path(resolved, python_dir, os_key, arch)
    root_dir = resolved if resolved.is_dir() else resolved.parent

    if python_dir is None and lib_path is None:
        return MVSSdkStatus(
            available=False,
            importable=False,
            source=source,
            os_key=os_key,
            configured_path=str(resolved),
            resolved_root=str(root_dir),
            error="未在指定目录下找到 MvImport/MvCameraControl_class.py 或 MvCameraControl 动态库，请选择 MVS SDK 根目录或 Framework 目录。",
        )

    return MVSSdkStatus(
        available=True,
        importable=False,
        source=source,
        os_key=os_key,
        configured_path=str(resolved),
        resolved_root=str(root_dir),
        python_path=str(python_dir) if python_dir is not None else None,
        library_dir=str(lib_path.parent) if lib_path is not None else None,
        library_path=str(lib_path) if lib_path is not None else None,
        error="",
    )


def _read_local_settings(settings_path: Path = LOCAL_SETTINGS_PATH) -> dict:
    if not settings_path.is_file():
        return {}
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("读取本地配置文件失败 (%s): %s", settings_path, exc)
        return {}


def load_saved_mvs_sdk_path(
    *,
    settings_path: Path = LOCAL_SETTINGS_PATH,
    system: Optional[str] = None,
) -> Optional[str]:
    """从本地配置读取当前操作系统对应的 MVS SDK 路径。"""
    os_key = current_os_key(system)
    data = _read_local_settings(settings_path)
    by_os = data.get("mvs_sdk_paths")
    if isinstance(by_os, dict):
        value = by_os.get(os_key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    flat = data.get("mvs_sdk_path")
    if isinstance(flat, str) and flat.strip():
        return flat.strip()
    return None


def save_mvs_sdk_path(
    path: Optional[str | Path],
    *,
    settings_path: Path = LOCAL_SETTINGS_PATH,
    system: Optional[str] = None,
) -> Path:
    """将当前操作系统的 MVS SDK 路径持久化到 params/local_settings.json。

    传 None 或空字符串表示清除当前操作系统的手动配置（恢复自动搜索）。
    """
    os_key = current_os_key(system)
    data = _read_local_settings(settings_path)
    data["schema_version"] = 1
    by_os = data.get("mvs_sdk_paths")
    if not isinstance(by_os, dict):
        by_os = {}
    cleaned = str(path).strip() if path is not None else ""
    if cleaned:
        by_os[os_key] = cleaned
    else:
        by_os.pop(os_key, None)
    data["mvs_sdk_paths"] = by_os

    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return settings_path


def set_runtime_mvs_sdk_path(path: Optional[str | Path]) -> None:
    """设置运行时显式 MVS SDK 路径覆盖（最高优先级）。"""
    global _RUNTIME_OVERRIDE_PATH
    cleaned = str(path).strip() if path is not None else ""
    _RUNTIME_OVERRIDE_PATH = cleaned or None


def get_runtime_mvs_sdk_path() -> Optional[str]:
    return _RUNTIME_OVERRIDE_PATH


def resolve_mvs_sdk_status(
    explicit_path: Optional[str | Path] = None,
    *,
    settings_path: Path = LOCAL_SETTINGS_PATH,
    system: Optional[str] = None,
    machine: Optional[str] = None,
    candidates: Optional[list[str]] = None,
) -> MVSSdkStatus:
    """按统一优先级探测 MVS SDK 路径并返回诊断状态。"""
    os_key = current_os_key(system)
    arch = (machine or platform.machine()).strip()

    # 1. 显式传入或运行时覆盖
    runtime_candidate = (
        str(explicit_path).strip() if explicit_path is not None and str(explicit_path).strip()
        else _RUNTIME_OVERRIDE_PATH
    )
    if runtime_candidate:
        return inspect_mvs_sdk_path(
            runtime_candidate, source="runtime", system=os_key, machine=arch
        )

    # 2. 环境变量
    for env_name in (MVS_SDK_ENV, "MVCAM_COMMON_RUNENV"):
        env_val = os.environ.get(env_name, "").strip()
        if not env_val:
            continue
        status = inspect_mvs_sdk_path(env_val, source="env", system=os_key, machine=arch)
        if status.available or env_name == MVS_SDK_ENV:
            return status

    # 3. 项目本地配置文件（仅在当前 OS 路径有效时采纳；若失效则记录并回退自动探测）
    saved = load_saved_mvs_sdk_path(settings_path=settings_path, system=os_key)
    saved_error = ""
    if saved:
        saved_status = inspect_mvs_sdk_path(
            saved, source="local_settings", system=os_key, machine=arch
        )
        if saved_status.available:
            return saved_status
        saved_error = f"已保存路径不可用（{saved_status.error}）；"

    # 4. 常用默认目录自动搜索
    search_list = candidates if candidates is not None else default_mvs_root_candidates(os_key)
    for candidate in search_list:
        p = Path(candidate)
        if not p.exists():
            continue
        status = inspect_mvs_sdk_path(p, source="auto_detect", system=os_key, machine=arch)
        if status.available:
            return status

    return MVSSdkStatus(
        available=False,
        importable=False,
        source="none",
        os_key=os_key,
        configured_path=saved,
        error=(
            saved_error
            + "未在默认路径找到海康 MVS SDK。请在「相机配置 / SDK 设置」中手动指定本地 MVS SDK 目录，"
            f"或设置环境变量 {MVS_SDK_ENV}。"
        ),
    )


def _reset_mvs_module_cache(new_python_path: str) -> None:
    """路径变更或曾导入失败时，清理 sys.path 与 sys.modules 中的旧 MVS 绑定。"""
    global _ACTIVE_PYTHON_PATH
    if _ACTIVE_PYTHON_PATH and _ACTIVE_PYTHON_PATH != new_python_path:
        while _ACTIVE_PYTHON_PATH in sys.path:
            sys.path.remove(_ACTIVE_PYTHON_PATH)
        for mod_name in list(sys.modules):
            if mod_name.startswith("MvCameraControl") or mod_name.startswith("CameraParams") or mod_name.startswith("PixelType") or mod_name.startswith("MvErrorDefine"):
                sys.modules.pop(mod_name, None)
    if new_python_path not in sys.path:
        sys.path.insert(0, new_python_path)
    _ACTIVE_PYTHON_PATH = new_python_path


def _prepare_native_library(status: MVSSdkStatus, preload_library: bool = True) -> None:
    """为当前平台配置 Native 动态库搜索路径并可选预加载。"""
    if not status.library_dir or not status.library_path:
        return
    lib_dir_str = status.library_dir
    lib_path_str = status.library_path

    if status.os_key == "windows":
        if hasattr(os, "add_dll_directory"):
            try:
                handle = os.add_dll_directory(lib_dir_str)
                _DLL_DIR_HANDLES.append(handle)
            except OSError:
                logger.debug("add_dll_directory 失败: %s", lib_dir_str, exc_info=True)
        path_env = os.environ.get("PATH", "")
        if lib_dir_str not in path_env.split(os.pathsep):
            os.environ["PATH"] = lib_dir_str + os.pathsep + path_env
        if status.resolved_root:
            os.environ.setdefault("MVCAM_COMMON_RUNENV", status.resolved_root)
    elif status.os_key == "linux":
        ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        if lib_dir_str not in ld_path.split(":"):
            os.environ["LD_LIBRARY_PATH"] = (
                lib_dir_str + (":" + ld_path if ld_path else "")
            )
        if status.resolved_root:
            os.environ["MVCAM_COMMON_RUNENV"] = status.resolved_root
        if preload_library:
            try:
                ctypes.CDLL(lib_path_str, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                logger.debug("Linux 预加载 MVS 动态库失败: %s", lib_path_str, exc_info=True)
    elif status.os_key == "darwin":
        if status.resolved_root:
            os.environ["MVCAM_COMMON_RUNENV"] = status.resolved_root
        if preload_library:
            try:
                ctypes.CDLL(lib_path_str)
            except OSError:
                logger.debug("macOS 预加载 MVS 动态库失败: %s", lib_path_str, exc_info=True)


def setup_mvs_runtime(
    explicit_path: Optional[str | Path] = None,
    *,
    settings_path: Path = LOCAL_SETTINGS_PATH,
    verify_import: bool = True,
    preload_library: bool = True,
) -> MVSSdkStatus:
    """配置并（可选）验证 MVS SDK 可用（支持官方 MvImport 绑定与原生 Framework/DLL ctypes 直载）。"""
    status = resolve_mvs_sdk_status(explicit_path, settings_path=settings_path)
    if not status.available:
        return status

    if status.python_path:
        _reset_mvs_module_cache(status.python_path)
    _prepare_native_library(status, preload_library=preload_library)

    if not verify_import:
        return status

    # 优先尝试官方 MvImport Python 绑定
    if status.python_path:
        try:
            importlib.invalidate_caches()
            import MvCameraControl_class  # type: ignore[import-untyped] # noqa: F401

            return MVSSdkStatus(
                available=True,
                importable=True,
                source=status.source,
                os_key=status.os_key,
                configured_path=status.configured_path,
                resolved_root=status.resolved_root,
                python_path=status.python_path,
                library_dir=status.library_dir,
                library_path=status.library_path,
                error="",
            )
        except (ImportError, OSError) as exc:
            logger.debug("MvCameraControl_class 导入失败，尝试原生 ctypes 直载: %s", exc)

    # 回退原生动态库 / macOS Framework ctypes 直载（如 macOS MVS 4.7+）
    if status.library_path:
        try:
            lib = ctypes.CDLL(status.library_path)
            if hasattr(lib, "MV_CC_EnumDevices"):
                return MVSSdkStatus(
                    available=True,
                    importable=True,
                    source=status.source,
                    os_key=status.os_key,
                    configured_path=status.configured_path,
                    resolved_root=status.resolved_root,
                    python_path=status.python_path,
                    library_dir=status.library_dir,
                    library_path=status.library_path,
                    error="",
                )
        except OSError as exc:
            return MVSSdkStatus(
                available=True,
                importable=False,
                source=status.source,
                os_key=status.os_key,
                configured_path=status.configured_path,
                resolved_root=status.resolved_root,
                python_path=status.python_path,
                library_dir=status.library_dir,
                library_path=status.library_path,
                error=f"MVS 原生动态库加载失败：{type(exc).__name__}: {exc}",
            )

    return MVSSdkStatus(
        available=True,
        importable=False,
        source=status.source,
        os_key=status.os_key,
        configured_path=status.configured_path,
        resolved_root=status.resolved_root,
        python_path=status.python_path,
        library_dir=status.library_dir,
        library_path=status.library_path,
        error="未找到可加载的 MVS Python 绑定或原生动态库。",
    )


def apply_and_save_mvs_sdk_path(
    path: Optional[str | Path],
    *,
    persist: bool = True,
    settings_path: Path = LOCAL_SETTINGS_PATH,
) -> MVSSdkStatus:
    """设置新的 MVS SDK 路径、可选持久化并热重载验证。"""
    cleaned = str(path).strip() if path is not None else ""
    set_runtime_mvs_sdk_path(cleaned or None)
    if persist:
        save_mvs_sdk_path(cleaned or None, settings_path=settings_path)
    return setup_mvs_runtime(
        cleaned or None,
        settings_path=settings_path,
        verify_import=True,
    )


__all__ = [
    "LOCAL_SETTINGS_PATH",
    "MVS_SDK_ENV",
    "MVSSdkStatus",
    "apply_and_save_mvs_sdk_path",
    "current_os_key",
    "default_mvs_root_candidates",
    "get_runtime_mvs_sdk_path",
    "inspect_mvs_sdk_path",
    "load_saved_mvs_sdk_path",
    "mvs_library_filename",
    "resolve_mvs_sdk_status",
    "save_mvs_sdk_path",
    "set_runtime_mvs_sdk_path",
    "setup_mvs_runtime",
]
