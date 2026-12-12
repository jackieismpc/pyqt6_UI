"""全局滚动日志与未捕获异常防闪退兜底。

长期无人值守运行时，所有未捕获的主线程/后台线程异常都会写入滚动日志文件
（默认 ``data/logs/crystal_vol.log``，单文件 5 MB × 3 份封顶，不占满磁盘），
并在 GUI 模式下弹出友好提示，避免程序静默闪退。
"""

from __future__ import annotations

import logging
import sys
import threading
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_PATH = PROJECT_ROOT / "data" / "logs" / "crystal_vol.log"

_CONFIGURED = False


def setup_logging(
    log_path: Path = DEFAULT_LOG_PATH,
    *,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
) -> Path:
    """初始化带大小上限的滚动文件日志（幂等，多次调用安全）。"""
    global _CONFIGURED
    target = Path(log_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    if not _CONFIGURED:
        root_logger.setLevel(logging.INFO)
        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = RotatingFileHandler(
            str(target),
            maxBytes=max(int(max_bytes), 1024),
            backupCount=max(int(backup_count), 1),
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        root_logger.addHandler(file_handler)
        _CONFIGURED = True
    return target


def install_exception_hooks(
    on_gui_error: Optional[Callable[[str, str], None]] = None,
    log_path: Path = DEFAULT_LOG_PATH,
) -> None:
    """安装 sys.excepthook 与 threading.excepthook，防止未捕获异常直接闪退。"""
    logger = logging.getLogger("crystal_vol.crash_guard")

    def _handle_exception(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.error("未捕获异常:\n%s", tb_text)
        summary = f"{exc_type.__name__}: {exc_value}"
        detail = f"错误摘要：{summary}\n\n详细日志已保存至：\n{log_path}"
        if on_gui_error is not None:
            try:
                on_gui_error("发生未预期错误（已安全拦截）", detail)
                return
            except Exception:
                pass
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    def _handle_thread_exception(args: threading.ExceptHookArgs) -> None:
        if issubclass(args.exc_type, SystemExit):
            return
        tb_text = "".join(
            traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
        )
        logger.error("后台线程 (%s) 未捕获异常:\n%s", getattr(args.thread, "name", "?"), tb_text)

    sys.excepthook = _handle_exception
    threading.excepthook = _handle_thread_exception


__all__ = ["DEFAULT_LOG_PATH", "install_exception_hooks", "setup_logging"]
