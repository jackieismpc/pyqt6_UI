"""后台线程封装（QThread）。

支持单相机连续预览、海康 MVS 软件触发、双相机软件触发配对，以及硬件
触发后的双帧配对。所有耗时的图像处理仍然在本线程执行。
"""

from __future__ import annotations

import gc
import threading
import time
from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

_MAX_PREVIEW_SIDE = 640
_MAX_DUAL_PREVIEW_SIDE = 480
_MAX_CAPTURE_SIDE = 2304
_GC_EVERY_N_SHOTS = 20


def _downscale_for_preview(image_bgr: np.ndarray, max_side: int = _MAX_PREVIEW_SIDE) -> np.ndarray:
    """在工作线程内先将高分辨率相机帧缩放到预览尺寸，避免向 Qt 信号队列传递十几 MB 大数组。"""
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image_bgr.copy()
    scale = float(max_side) / float(longest)
    return cv2.resize(
        image_bgr,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )

from .backend_interface import BackendInterface
from .camera_scanner import scan_cameras
from .hikrobot_camera import HikRobotCamera, MVSFrame
from .models import Stage1Result


class CameraScanWorker(QThread):
    """后台异步扫描可用摄像头（避免主线程探测 OpenCV/MVS 设备导致界面卡顿）。"""

    camerasReady = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(self, max_opencv: int = 4, include_hikrobot: bool = True, parent=None):
        super().__init__(parent)
        self._max_opencv = max_opencv
        self._include_hikrobot = include_hikrobot

    def run(self) -> None:
        try:
            devices = scan_cameras(
                max_opencv=self._max_opencv,
                include_hikrobot=self._include_hikrobot,
            )
            self.camerasReady.emit(devices)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class RunWorker(QThread):
    """一次性推理（单目视频/图片目录，或双目左右视频/左右图片目录）。"""

    resultReady = pyqtSignal(object)
    progress = pyqtSignal(int, int)  # (done_count, total_hint; 0 表示未知总数)
    cancelled = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(
        self,
        backend: BackendInterface,
        input_path: str,
        input_type: str,
        options: Optional[dict] = None,
        right_input_path: Optional[str] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._backend = backend
        self._input_path = input_path
        self._right_input_path = right_input_path
        self._input_type = input_type
        self._options = options or {}

    def run(self) -> None:
        total_hint = int(self._options.get("num_frames", 0)) if self._input_type == "video" else 0

        def _on_progress(done: int) -> None:
            if not self.isInterruptionRequested():
                self.progress.emit(int(done), total_hint)

        try:
            if self.isInterruptionRequested():
                self.cancelled.emit()
                return
            if self._right_input_path:
                result: Stage1Result = self._backend.run_stereo(
                    self._input_path,
                    self._right_input_path,
                    self._input_type,
                    self._options,
                    progress_callback=_on_progress,
                    should_cancel=self.isInterruptionRequested,
                )
            else:
                result = self._backend.run(
                    self._input_path,
                    self._input_type,
                    self._options,
                    progress_callback=_on_progress,
                    should_cancel=self.isInterruptionRequested,
                )
            if self.isInterruptionRequested():
                self.cancelled.emit()
            else:
                self.resultReady.emit(result)
        except Exception as exc:  # noqa: BLE001
            if self.isInterruptionRequested() or type(exc).__name__ == "Stage1Cancelled":
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))

    def cancel(self) -> None:
        self.requestInterruption()


class _OpenCVReader:
    """免驱摄像头回退读取器；软件触发表示抓取下一帧。"""

    def __init__(self, camera_id: str):
        self.camera_id = camera_id
        self._cap = None
        self._frame_number = 0

    def open(self) -> None:
        try:
            source = int(self.camera_id)
        except ValueError:
            source = self.camera_id
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            self.close()
            raise RuntimeError(f"无法打开 OpenCV 摄像头：{self.camera_id}")

    def configure(self, _trigger_mode: str) -> None:
        return

    def start_grabbing(self) -> None:
        if self._cap is None:
            raise RuntimeError("OpenCV 摄像头尚未打开")

    def software_trigger(self) -> None:
        return

    def read(self, _timeout_ms: int = 1000, max_side: int | None = None) -> MVSFrame | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        if max_side is not None and max_side > 0:
            frame = _downscale_for_preview(frame, max_side=max_side)
        self._frame_number += 1
        return MVSFrame(frame, frame_number=self._frame_number, host_timestamp=time.time_ns())

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class RealtimeWorker(QThread):
    """单相机或双相机实时采集线程。"""

    previewFrame = pyqtSignal(object, float)  # 单相机 ndarray，双相机 dict（已缩放至 <=640px）
    shotProcessed = pyqtSignal(object, int)  # 结果，照片/双视图组计数
    cameraOpened = pyqtSignal(bool)
    processingStarted = pyqtSignal()
    paramUpdated = pyqtSignal(str)
    error = pyqtSignal(str)
    stopped = pyqtSignal()

    def __init__(
        self,
        backend: BackendInterface,
        camera_id: str = "0",
        camera_ids: Optional[list[str]] = None,
        trigger_mode: str = "continuous",
        save: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._backend = backend
        self._camera_ids = list(camera_ids or [camera_id])
        if not self._camera_ids:
            self._camera_ids = [camera_id]
        if len(self._camera_ids) > 2:
            raise ValueError("当前实时模式最多支持两台相机")
        self._trigger_mode = str(trigger_mode).lower()
        if self._trigger_mode not in {"continuous", "software", "hardware"}:
            raise ValueError("trigger_mode 只支持 continuous、software、hardware")
        self._save = save
        self._running = True
        self._capture_requested = False
        self._state_lock = threading.Lock()
        self._latest_frames: list[MVSFrame | None] = [None] * len(self._camera_ids)
        self._readers: list[object] = []
        self._pending_param_updates: list[tuple[int, dict]] = []
        self._camera_summaries: list[dict] = []
        self._shots_since_gc = 0

    def get_camera_summaries(self) -> list[dict]:
        """线程安全地返回当前已打开相机的实时参数摘要列表。"""
        with self._state_lock:
            return [dict(item) for item in self._camera_summaries]

    def _refresh_camera_summaries(self) -> None:
        summaries: list[dict] = []
        for idx, reader in enumerate(self._readers):
            if isinstance(reader, HikRobotCamera):
                try:
                    summaries.append(reader.get_camera_summary())
                    continue
                except Exception:
                    pass
            summaries.append({"device_id": self._camera_ids[idx] if idx < len(self._camera_ids) else str(idx)})
        with self._state_lock:
            self._camera_summaries = summaries

    def request_param_update(self, target_index: int, params: dict) -> None:
        """线程安全地排队在线相机参数更新（曝光/增益/白平衡/帧率/Gamma），由工作线程应用。"""
        with self._state_lock:
            self._pending_param_updates.append((int(target_index), dict(params)))

    def _apply_pending_param_updates(self) -> None:
        with self._state_lock:
            if not self._pending_param_updates:
                return
            updates = list(self._pending_param_updates)
            self._pending_param_updates.clear()
        applied_total: list[str] = []
        warn_total: list[str] = []
        for target_index, params in updates:
            indices = range(len(self._readers)) if target_index < 0 else [target_index]
            for idx in indices:
                if not (0 <= idx < len(self._readers)):
                    continue
                reader = self._readers[idx]
                if not isinstance(reader, HikRobotCamera):
                    continue
                applied, warnings = reader.apply_imaging_params(params)
                applied_total.extend(applied)
                warn_total.extend(warnings)
        self._refresh_camera_summaries()
        if applied_total:
            msg = f"已生效参数：{', '.join(dict.fromkeys(applied_total))}"
            if warn_total:
                msg += f"（部分节点不支持已忽略：{len(warn_total)} 项）"
            self.paramUpdated.emit(msg)
        elif warn_total:
            self.error.emit("相机参数更新失败：" + "；".join(warn_total[:2]))

    def _is_running(self) -> bool:
        with self._state_lock:
            return self._running

    def request_capture(self) -> None:
        with self._state_lock:
            if self._running:
                self._capture_requested = True

    def _pop_capture_request(self) -> bool:
        with self._state_lock:
            requested = self._capture_requested
            self._capture_requested = False
            return requested

    def stop(self) -> None:
        with self._state_lock:
            self._running = False

    def _open_reader(self, camera_id: str):
        if self._trigger_mode == "hardware" and not camera_id.startswith("hikrobot:"):
            raise RuntimeError("硬件触发模式只支持海康 MVS 相机")
        reader = HikRobotCamera(camera_id) if camera_id.startswith("hikrobot:") else _OpenCVReader(camera_id)
        reader.open()
        reader.configure(self._trigger_mode)
        reader.start_grabbing()
        return reader

    def _emit_preview(self, frames: list[MVSFrame | None]) -> None:
        if any(frame is None for frame in frames):
            return
        now = time.monotonic()
        if len(frames) == 1:
            self.previewFrame.emit(_downscale_for_preview(frames[0].image_bgr), now)
            return
        self.previewFrame.emit(
            {
                "left": _downscale_for_preview(frames[0].image_bgr),
                "right": _downscale_for_preview(frames[1].image_bgr),
                "left_frame_number": frames[0].frame_number,
                "right_frame_number": frames[1].frame_number,
            },
            now,
        )

    def _read_pair(self, timeout_ms: int, max_side: int | None = None) -> list[MVSFrame | None]:
        return [reader.read(timeout_ms, max_side=max_side) for reader in self._readers]

    def _reconnect_readers(self, max_attempts: int = 2) -> bool:
        """工业相机偶发断线时尝试有限次自动重连，避免直接退出实时模式。"""
        for attempt in range(1, max_attempts + 1):
            if not self._is_running():
                return False
            for reader in self._readers:
                try:
                    reader.close()
                except Exception:
                    pass
            self._readers.clear()
            self.msleep(400 * attempt)
            try:
                for camera_id in self._camera_ids:
                    self._readers.append(self._open_reader(camera_id))
                self._refresh_camera_summaries()
                self.paramUpdated.emit(f"相机断线重连成功（第 {attempt} 次尝试）")
                return True
            except Exception:
                continue
        return False

    def _trigger_pair(self) -> None:
        # 先对所有句柄发送命令，再读取图像，避免第一台读取等待阻塞第二台触发。
        for reader in self._readers:
            reader.software_trigger()

    def _process_capture(self, frames: list[MVSFrame | None]) -> None:
        if any(frame is None for frame in frames):
            self.error.emit("本次触发未同时收到所有相机图像，已丢弃不完整视图组。")
            return
        self.processingStarted.emit()
        try:
            if len(frames) == 1:
                result = self._backend.add_realtime_photo(
                    frames[0].image_bgr,
                    camera_id=self._camera_ids[0],
                )
            else:
                result = self._backend.add_realtime_pair(
                    frames[0].image_bgr,
                    frames[1].image_bgr,
                    left_camera_id=self._camera_ids[0],
                    right_camera_id=self._camera_ids[1],
                )
            self.shotProcessed.emit(result, self._backend.realtime_count())
            self._shots_since_gc += 1
            if self._shots_since_gc >= _GC_EVERY_N_SHOTS:
                self._shots_since_gc = 0
                gc.collect()
        except Exception as exc:  # noqa: BLE001
            self.error.emit(f"图像处理失败：{exc}")

    def run(self) -> None:
        session_started = False
        try:
            self._backend.start_realtime_session(
                save=self._save,
                camera_ids=self._camera_ids,
            )
            session_started = True
            self._readers = []
            for camera_id in self._camera_ids:
                # 逐台加入列表，第二台打开失败时 finally 仍能释放第一台句柄。
                self._readers.append(self._open_reader(camera_id))
            self._refresh_camera_summaries()
            self.cameraOpened.emit(True)

            last_preview = 0.0
            preview_interval = 1.0 / 15.0
            consecutive_read_failures = 0
            max_continuous_failures = 30
            while self._is_running():
                self._apply_pending_param_updates()
                if self._trigger_mode == "software":
                    if self._pop_capture_request():
                        try:
                            self._trigger_pair()
                            frames = self._read_pair(2000)
                        except Exception as exc:  # noqa: BLE001
                            self.error.emit(f"软件触发读取异常，尝试重连相机：{exc}")
                            if not self._reconnect_readers():
                                self.error.emit("相机重连失败，请检查线缆或供电后重试。")
                                break
                            continue
                        self._latest_frames = frames
                        self._emit_preview(frames)
                        self._process_capture(frames)
                    self.msleep(10)
                    continue

                # 连续模式或硬件触发模式：
                # 1) 平时预览只读取压缩后的轻量图（单相机 <=640px，双相机 <=480px），绝不在内存中常驻原始大帧；
                # 2) 仅当用户点击「拍摄」时抓取一帧算法处理尺寸（<=2304px）送入后端，处理完立即释放。
                preview_limit = _MAX_DUAL_PREVIEW_SIDE if len(self._readers) >= 2 else _MAX_PREVIEW_SIDE
                want_capture = self._pop_capture_request()
                read_max_side = _MAX_CAPTURE_SIDE if want_capture else preview_limit
                try:
                    frames = self._read_pair(1000 if want_capture else 100, max_side=read_max_side)
                except Exception as exc:  # noqa: BLE001
                    self.error.emit(f"相机取流异常，正在尝试自动重连：{exc}")
                    if not self._reconnect_readers():
                        self.error.emit("相机连接已断开且重连失败，已安全退出实时模式。")
                        break
                    consecutive_read_failures = 0
                    continue

                if all(frame is not None for frame in frames):
                    consecutive_read_failures = 0
                    now = time.monotonic()
                    if want_capture:
                        self._emit_preview(frames)
                        self._process_capture(frames)
                        # 处理完立刻释放捕获帧引用，不在内存中滞留大数组
                        frames = []
                        self._latest_frames = [None] * len(self._camera_ids)
                    elif now - last_preview >= preview_interval:
                        last_preview = now
                        self._emit_preview(frames)
                elif want_capture:
                    self.error.emit("尚未收到完整图像，请稍候再拍。")
                elif self._trigger_mode == "continuous":
                    consecutive_read_failures += 1
                    if consecutive_read_failures >= max_continuous_failures:
                        consecutive_read_failures = 0
                        if not self._reconnect_readers():
                            self.error.emit("连续取流超时且重连失败，请检查相机连接后重试。")
                            break
                self.msleep(5)
        except Exception as exc:  # noqa: BLE001
            self.error.emit(f"实时相机任务异常：{exc}")
            self.cameraOpened.emit(False)
        finally:
            for reader in self._readers:
                try:
                    reader.close()
                except Exception:
                    pass
            self._readers.clear()
            if session_started:
                try:
                    self._backend.end_realtime_session()
                except Exception as exc:  # noqa: BLE001
                    self.error.emit(f"实时会话清理失败：{exc}")
            self._latest_frames = [None] * len(self._camera_ids)
            self.stopped.emit()
