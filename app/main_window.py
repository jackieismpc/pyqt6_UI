"""
主窗口 MainWindow。

组织顶部控制栏、三个并排图像面板（原始输入 / 预处理后的输入 / 晶体几何模型）
以及底部结果栏，串联各控件信号，驱动整体交互流程。

三种输入：
- 视频：选一个视频文件 + 帧数，均匀抽帧联合建模；
- 图片：选一个目录，目录内所有图片视为同一晶体，联合建模；
- 实时：打开摄像头，多角度拍摄同一晶体，每拍一张在已有模型上增量优化。

真实推理耗时，全部放到后台线程（app/workers.py），推理期间面板显示「推理中…」优雅等待。
"""

import csv
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .backend_interface import BackendInterface
from .camera_config import CameraConfig
from .camera_params_dialog import CameraParamsDialog
from .camera_scanner import CameraDevice
from .controls import ControlBar
from .growth_dialog import CrystalGrowthDialog
from .image_panel import ImagePanel
from .result_bar import ResultBar
from .roi_selection_dialog import RoiSelectionDialog
from .sdk_settings_dialog import SdkSettingsDialog, format_sdk_status_text
from .startup_dialog import StartupDialog
from .stereo_input_dialog import StereoInputDialog
from .widgets import StyledComboBox, apply_card_shadow
from .workers import CameraScanWorker, RealtimeWorker, RunWorker

# 文件对话框的视频扩展名过滤
_VIDEO_FILTER = "视频文件 (*.mp4 *.mov *.avi *.mkv *.m4v);;所有文件 (*)"


class MainWindow(QMainWindow):
    """应用主窗口。"""

    def __init__(self, camera_config: CameraConfig | None = None):
        super().__init__()
        self.setWindowTitle("透明晶体体积估计 · 可视化")
        self.resize(1280, 820)

        self._camera_config = camera_config or CameraConfig()
        self.backend = BackendInterface(camera_config=self._camera_config)
        self.result = None  # 当前 Stage1Result
        self.frame_index = 0  # 当前展示的帧索引

        self._run_worker = None      # 一次性推理线程（防 GC）
        self._rt_worker = None       # 实时线程（防 GC）
        self._scan_worker = None     # 异步摄像头扫描线程（防 GC）
        self._realtime = False       # 是否处于实时模式（实时时左面板为摄像头实时预览）
        self._restart_realtime_after_stop = False  # 实时模式下切换相机后自动重启标记
        self._selected_camera_id: str = "0"  # 当前选中的摄像头
        self._active_camera_ids: list[str] = ["0"]
        self._last_input_path = ""  # 最近一次的输入路径（用于视频回放）
        self._last_input_type = ""  # 最近一次的输入类型
        self._last_stereo_left = ""
        self._last_stereo_right = ""
        self._pending_input_path = ""  # 预选时已经选择、可直接运行的输入路径
        self._pending_input_type = ""
        self._preselection: dict | None = None

        # 摄像头延迟扫描（仅在用户切到实时模式时才枚举，避免启动时噪声警告）
        self._available_cameras: list[CameraDevice] = []
        self._cameras_scanned = False

        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(18, 16, 18, 16)
        main_layout.setSpacing(14)

        # 顶部控制栏（摄像头延迟扫描，初始不传列表）
        self.control_bar = ControlBar(cameras=None)
        apply_card_shadow(self.control_bar)
        main_layout.addWidget(self.control_bar)

        # 中部：预处理产物类型选择下拉框（放入中间面板标题栏右侧）
        self.preprocess_selector = StyledComboBox()
        self.preprocess_selector.addItem("低光增强", "enhanced")
        self.preprocess_selector.addItem("边缘证据", "edges")
        self.preprocess_selector.addItem("剪影掩膜", "mask")
        self.preprocess_selector.addItem("线框叠加", "overlay")
        self.preprocess_selector.setMinimumWidth(120)
        self.preprocess_selector.setCurrentIndex(0)

        # 三个并排图像面板
        self.panel_raw = ImagePanel("原始输入")
        self.panel_preprocess = ImagePanel("预处理后的输入", header_widget=self.preprocess_selector)
        self.panel_geometry = ImagePanel("晶体几何模型（估计）")

        for panel in (self.panel_raw, self.panel_preprocess, self.panel_geometry):
            apply_card_shadow(panel, blur=22, y_offset=5, alpha=26)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.panel_raw)
        splitter.addWidget(self.panel_preprocess)
        splitter.addWidget(self.panel_geometry)
        splitter.setSizes([1, 1, 1])
        splitter.setHandleWidth(16)
        splitter.setChildrenCollapsible(False)
        main_layout.addWidget(splitter, 1)

        # 底部结果栏
        self.result_bar = ResultBar()
        apply_card_shadow(self.result_bar)
        main_layout.addWidget(self.result_bar)

        # 信号连接
        self.control_bar.runRequested.connect(self.on_run)
        self.control_bar.cancelRunRequested.connect(self._on_cancel_run_requested)
        self.control_bar.inputTypeChanged.connect(self._on_input_type_changed)
        self.control_bar.preselectionRequested.connect(self._on_preselection_requested)
        self.control_bar.preselectionCleared.connect(self._clear_preselection)
        self.control_bar.captureRequested.connect(self._on_capture_requested)
        self.control_bar.cameraParamsRequested.connect(self._on_camera_params_requested)
        self.control_bar.stopRealtimeRequested.connect(self._stop_realtime)
        self.control_bar.growthRequested.connect(self._on_growth_requested)
        self.control_bar.cameraConfigRequested.connect(self._on_camera_config_requested)
        self.control_bar.sdkSettingsRequested.connect(self._on_sdk_settings_requested)
        self.control_bar.cameraChanged.connect(self._on_camera_changed)
        self.control_bar.camerasSelectionChanged.connect(self._on_cameras_selection_changed)
        # 同步初始摄像头 ID（控制栏可能在信号连接前就填充了设备列表）
        self._on_camera_changed(self.control_bar.current_camera_id())
        self.result_bar.frameChanged.connect(self.on_frame_changed)
        self.result_bar.openOutputDirRequested.connect(self._on_open_output_dir)
        self.result_bar.exportCsvRequested.connect(self._on_export_csv)
        self.preprocess_selector.currentIndexChanged.connect(self._on_preprocess_changed)

        # 按启动框选择的单目/双目模式同步主窗口状态
        self._apply_camera_mode()
        # 启动时显示空白占位，等待用户选择输入
        self._show_blank_panels()

    def _apply_camera_mode(self):
        """按当前 CameraConfig（单目 / 双目）刷新窗口标题、控制栏与预览选项。"""
        is_stereo = self._camera_config.mode == "stereo"
        mode_text = "双目 3D 模式" if is_stereo else "单目模式"
        self.setWindowTitle(f"透明晶体体积估计 · {mode_text}")
        self.control_bar.set_camera_mode(self._camera_config.mode)
        if is_stereo:
            self._clear_preselection()
        self._sync_stereo_selector_option(has_stereo=is_stereo)
        self.control_bar.set_status(f"就绪 · 当前为{mode_text}")

    def _sync_stereo_selector_option(self, has_stereo: bool):
        """按需在中间面板下拉框添加或移除「双目极线/3D重投影」视图。"""
        idx = self.preprocess_selector.findData("stereo")
        if has_stereo and idx < 0:
            self.preprocess_selector.addItem("双目极线/3D重投影", "stereo")
        elif not has_stereo and idx >= 0:
            if self.preprocess_selector.currentIndex() == idx:
                self.preprocess_selector.setCurrentIndex(0)
            self.preprocess_selector.removeItem(idx)

    # ==================================================================
    # 展示刷新
    # ==================================================================
    def load_and_show(self, res):
        """加载一个新的 Stage1Result 并刷新整个界面。"""
        self.result = res
        self.result_bar.set_result(res)

        has_stereo_img = any(bool(fr.images.get("stereo")) for fr in res.frames)
        self._sync_stereo_selector_option(has_stereo=has_stereo_img or self._camera_config.mode == "stereo")
        if has_stereo_img:
            stereo_idx = self.preprocess_selector.findData("stereo")
            if stereo_idx >= 0:
                self.preprocess_selector.setCurrentIndex(stereo_idx)

        # 有结果后启用生长预测按钮
        self.control_bar.set_growth_enabled(
            bool(res.aggregate_geometry and res.frames)
        )

        # 默认展示代表帧
        self.frame_index = 0
        for i, fr in enumerate(res.frames):
            if fr.name == res.representative_frame:
                self.frame_index = i
                break

        self.refresh_panels()

    def refresh_panels(self):
        """根据当前 self.result 和 self.frame_index 刷新图像面板与结果栏。

        实时模式下左面板保持摄像头实时预览，不被产物图覆盖。
        """
        if self.result is None or not self.result.frames:
            return

        frame_index = max(0, min(self.frame_index, len(self.result.frames) - 1))
        fr = self.result.frames[frame_index]

        # 左侧：原始输入（实时模式保留摄像头预览）
        if not self._realtime:
            self.panel_raw.set_image(fr.images.get("raw"))

        # 右侧：晶体几何模型（整段输入的汇总单图，所有帧共用）
        self.panel_geometry.set_image(self.result.geometry_preview)

        # 中间：预处理后的输入，取决于下拉框当前选中的产物类型
        preprocess_key = self.preprocess_selector.currentData()
        self.panel_preprocess.set_image(fr.images.get(preprocess_key))

        # 结果栏刷新
        self.result_bar.update_for_frame(self.result, frame_index)

    def _show_blank_panels(self):
        """清空三个面板与结果栏，显示占位文字。"""
        self.result = None
        self.frame_index = 0
        self.panel_raw.set_message("（无图像）")
        self.panel_preprocess.set_message("（无图像）")
        self.panel_geometry.set_message("（无图像）")
        self.result_bar.clear()
        self.control_bar.set_growth_enabled(False)

    def on_frame_changed(self, frame_index: int):
        self.frame_index = frame_index
        self.refresh_panels()

    def _on_preprocess_changed(self, _index: int):
        self.refresh_panels()

    def _on_growth_requested(self):
        """打开晶体生长预测对话框（优先使用实测公制尺寸）。"""
        geo = self.result.aggregate_geometry if self.result is not None else None
        metric = self.result.metric if self.result is not None else None
        dlg = CrystalGrowthDialog(aggregate_geometry_px=geo, metric=metric, parent=self)
        dlg.exec()

    def _on_camera_config_requested(self):
        """免重启重新打开相机配置窗口（切换单/双目、外参或尺度锚点）。"""
        if self._realtime or (self._run_worker is not None and self._run_worker.isRunning()):
            QMessageBox.information(self, "提示", "请先停止当前推理或实时会话后再切换相机配置。")
            return
        try:
            summary = self.backend.camera_parameter_summary()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "相机参数读取失败", f"无法读取相机参数摘要：\n{exc}")
            return
        dlg = StartupDialog(
            parameter_summary=summary,
            initial_config=self._camera_config,
            parent=self,
        )
        if dlg.exec() == StartupDialog.DialogCode.Accepted:
            self._camera_config = dlg.get_config()
            self.backend.update_camera_config(self._camera_config)
            self._apply_camera_mode()

    def _on_camera_params_requested(self):
        """打开实时相机参数（曝光/增益）在线调节对话框。"""
        if self._rt_worker is None or not self._rt_worker.isRunning():
            return
        if not any(cid.startswith("hikrobot:") for cid in self._active_camera_ids):
            QMessageBox.information(
                self,
                "提示",
                "当前使用的是免驱 OpenCV 摄像头，曝光/增益在线调参仅支持海康 MVS 工业相机。",
            )
            return
        dlg = CameraParamsDialog(
            camera_ids=self._active_camera_ids,
            apply_callback=self._rt_worker.request_param_update,
            summaries_callback=self._rt_worker.get_camera_summaries,
            parent=self,
        )
        self._rt_worker.paramUpdated.connect(dlg.set_feedback)
        try:
            dlg.exec()
        finally:
            try:
                self._rt_worker.paramUpdated.disconnect(dlg.set_feedback)
            except Exception:
                pass

    def _on_open_output_dir(self):
        """在系统文件管理器中打开当前结果输出目录。"""
        if self.result is None or not self.result.output_dir:
            return
        out_path = Path(self.result.output_dir)
        if not out_path.exists():
            QMessageBox.warning(self, "目录不存在", f"结果目录不存在或已被清理：\n{out_path}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_path.resolve())))

    def _on_export_csv(self):
        """将当前测量结果（体积、四维尺寸、模式、置信度、双目指标）导出为 CSV。"""
        if self.result is None:
            return
        default_name = f"crystal_volume_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        target, _ = QFileDialog.getSaveFileName(
            self,
            "导出测量结果 CSV",
            default_name,
            "CSV 表格 (*.csv);;所有文件 (*)",
        )
        if not target:
            return
        metric = self.result.metric if isinstance(self.result.metric, dict) else {}
        dims = metric.get("dimensions_cm", {}) if isinstance(metric, dict) else {}
        stereo = metric.get("stereo_metrics", {}) if isinstance(metric, dict) else {}
        geom = self.result.aggregate_geometry or {}
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "camera_mode": self._camera_config.mode,
            "input": self.result.input,
            "frame_count": self.result.frame_count,
            "fit_ready_count": self.result.fit_ready_count,
            "volume_cm3": metric.get("volume", ""),
            "length_cm": dims.get("length", ""),
            "width_cm": dims.get("width", ""),
            "body_height_cm": dims.get("body_height", ""),
            "pyramid_height_cm": dims.get("pyramid_height", ""),
            "total_height_cm": dims.get("total_height", ""),
            "volume_px3": self.result.aggregate_volume_px3,
            "depth_source": stereo.get("depth_source", geom.get("depth_source", "")),
            "volume_uncertainty_pct": stereo.get("volume_uncertainty_pct", geom.get("volume_uncertainty_pct", "")),
            "stereo_baseline_m": stereo.get("baseline_m", ""),
            "stereo_distance_m": stereo.get("triangulated_distance_m", ""),
            "stereo_epipolar_error_px": stereo.get("epipolar_error_px", ""),
            "output_dir": self.result.output_dir or "",
        }
        try:
            with open(target, "w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
                writer.writeheader()
                writer.writerow(row)
            self.control_bar.set_status(f"已导出 CSV：{Path(target).name}")
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", f"无法写入 CSV 文件：\n{exc}")

    def _on_sdk_settings_requested(self):
        """打开海康 MVS SDK 路径设置窗口；保存后热重载并重新扫描摄像头。"""
        if self._realtime or (self._run_worker is not None and self._run_worker.isRunning()):
            QMessageBox.information(self, "提示", "请先停止当前推理或实时会话后再修改 SDK 路径。")
            return
        dlg = SdkSettingsDialog(parent=self)
        if dlg.exec() == SdkSettingsDialog.DialogCode.Accepted:
            self._cameras_scanned = False
            self.control_bar.set_status(f"MVS SDK：{format_sdk_status_text(dlg.sdk_status)}")
            self._start_camera_scan_async(launch_realtime_after=False)

    def _on_camera_changed(self, device_id: str):
        """用户切换了主摄像头选择。"""
        self._selected_camera_id = device_id

    def _on_cameras_selection_changed(self, camera_ids: list[str]):
        """实时模式下切换相机 A / 相机 B 时，平滑停止当前取流并以新相机重连。"""
        if camera_ids:
            self._selected_camera_id = camera_ids[0]
        if (
            self._realtime
            and self._rt_worker is not None
            and self._rt_worker.isRunning()
            and camera_ids
            and camera_ids != self._active_camera_ids
        ):
            self._restart_realtime_after_stop = True
            self.control_bar.set_capture_enabled(False)
            self.control_bar.set_status("正在切换摄像头…")
            self.panel_raw.set_message("正在切换摄像头…")
            self._rt_worker.stop()

    # ==================================================================
    # 一次性推理：视频 / 图片目录
    # ==================================================================
    def _choose_input(self, input_type: str) -> str:
        """选择一次性推理输入。"""
        if input_type == "video":
            path, _ = QFileDialog.getOpenFileName(self, "选择一个视频文件", "", _VIDEO_FILTER)
            return path
        return QFileDialog.getExistingDirectory(
            self, "选择一个图片目录（目录内所有图片视为同一晶体）"
        )

    def _on_input_type_changed(self, input_type: str):
        """输入类型改变后清除绑定在旧输入上的首帧预选。"""
        if self._pending_input_type and self._pending_input_type != input_type:
            self._clear_preselection()

    def _on_preselection_requested(self):
        """读取视频首帧/图片首张并弹出人工框选窗口。"""
        if self._scan_worker is not None and self._scan_worker.isRunning():
            self._scan_worker.wait(2000)
        if self._run_worker is not None and self._run_worker.isRunning():
            return
        input_type = self.control_bar.current_input_type()
        if input_type == "realtime":
            QMessageBox.information(
                self,
                "实时模式",
                "实时摄像头预选将在摄像头预览就绪后支持，请先使用视频或图片模式。",
            )
            self.control_bar.set_preselection_state(False)
            return

        path = self._choose_input(input_type)
        if not path:
            self.control_bar.set_preselection_state(False)
            return
        try:
            first = self.backend.load_first_input_frame(path, input_type)
            roi = RoiSelectionDialog.get_roi(
                first["image_bgr"], frame_name=first["name"], parent=self
            )
        except Exception as exc:  # noqa: BLE001
            self.control_bar.set_preselection_state(False)
            QMessageBox.critical(self, "读取首帧失败", f"无法读取预选图像：\n{exc}")
            return
        if roi is None:
            self.control_bar.set_preselection_state(False)
            return

        self._pending_input_path = path
        self._pending_input_type = input_type
        self._preselection = {
            "enabled": True,
            "roi_norm": list(roi),
            "point_norm": None,
            "source_frame": first["name"],
            "image_size": list(first["image_size"]),
        }
        self.control_bar.set_preselection_state(True)
        self.control_bar.set_status(
            f"首帧预选已设置 · {first['name']} · 点击「选择并运行」开始分析"
        )

    def _clear_preselection(self):
        """清除预选和与其绑定的输入路径，恢复自动定位。"""
        self._preselection = None
        self._pending_input_path = ""
        self._pending_input_type = ""
        self.control_bar.set_preselection_state(False)

    def on_run(self, input_type: str):
        """响应运行请求：按输入类型选择输入并启动后台推理。"""
        if self._scan_worker is not None and self._scan_worker.isRunning():
            self._scan_worker.wait(2000)
        if self._run_worker is not None and self._run_worker.isRunning():
            return  # 已有任务在跑

        if input_type == "realtime":
            self._start_realtime()
            return

        save = self.control_bar.save_results()
        right_path = None

        if self._camera_config.mode == "stereo":
            pair = StereoInputDialog.get_stereo_paths(
                input_type=input_type,
                initial_left=self._last_stereo_left,
                initial_right=self._last_stereo_right,
                parent=self,
            )
            if pair is None:
                return
            path, right_path = pair
            self._last_stereo_left, self._last_stereo_right = path, right_path
            options = {"save": save}
            if input_type == "video":
                options["num_frames"] = self.control_bar.num_frames()
        else:
            if (
                self._preselection is not None
                and self._pending_input_path
                and self._pending_input_type == input_type
            ):
                path = self._pending_input_path
            else:
                path = self._choose_input(input_type)
                if not path:
                    return

            if input_type == "video":
                options = {"num_frames": self.control_bar.num_frames(), "save": save}
            else:
                options = {"save": save}

            if self._preselection is not None:
                if self._pending_input_path != path or self._pending_input_type != input_type:
                    self._clear_preselection()
                else:
                    options["preselection"] = dict(self._preselection)

        self._last_input_path = path
        self._last_input_type = input_type
        total_hint = self.control_bar.num_frames() if input_type == "video" else 0
        self._begin_busy_state(input_type, total_hint=total_hint, is_stereo=bool(right_path))
        self._run_worker = RunWorker(
            self.backend, path, input_type, options, right_input_path=right_path
        )
        self._run_worker.resultReady.connect(self._on_run_finished)
        self._run_worker.progress.connect(self._on_run_progress)
        self._run_worker.cancelled.connect(self._on_run_cancelled)
        self._run_worker.failed.connect(self._on_run_failed)
        self._run_worker.finished.connect(self._run_worker.deleteLater)
        self._run_worker.finished.connect(self._on_run_worker_finished)
        self._run_worker.start()

    def _begin_busy_state(self, input_type: str, *, total_hint: int = 0, is_stereo: bool = False):
        """进入等待态：禁用控件，显示进度条与取消按钮，三面板显示「推理中…」。"""
        self.control_bar.set_run_enabled(False)
        self.control_bar.set_busy_progress(True, done=0, total=total_hint)
        prefix = "双目 3D 推理中…" if is_stereo else "推理中…"
        self.control_bar.set_status(f"{prefix} · 输入类型：{input_type}")
        for panel in (self.panel_raw, self.panel_preprocess, self.panel_geometry):
            panel.set_message(f"{prefix}\n算法运行中，可点击顶部「取消」中断")

    def _on_run_progress(self, done: int, total: int):
        self.control_bar.set_busy_progress(True, done=done, total=total)
        unit = "组" if self._camera_config.mode == "stereo" else "帧"
        if total > 0:
            self.control_bar.set_status(f"推理中… 第 {done}/{total} {unit}")
        else:
            self.control_bar.set_status(f"推理中… 已处理 {done} {unit}")

    def _on_cancel_run_requested(self):
        if self._scan_worker is not None and self._scan_worker.isRunning():
            self._scan_worker.wait(2000)
        if self._run_worker is not None and self._run_worker.isRunning():
            self.control_bar.set_status("正在取消当前任务…")
            self._run_worker.cancel()

    def _on_run_cancelled(self):
        self.control_bar.set_busy_progress(False)
        self.control_bar.set_run_enabled(True)
        self.control_bar.set_status("任务已取消")
        if self.result is not None and self.result.frames:
            self.refresh_panels()
        else:
            self._show_blank_panels()

    def _on_run_finished(self, result):
        self.control_bar.set_busy_progress(False)
        self.control_bar.set_run_enabled(True)
        self.load_and_show(result)
        mode_tag = "双目 3D " if self._camera_config.mode == "stereo" else ""
        self.control_bar.set_status(
            f"{mode_tag}完成 · 帧数 {result.frame_count} · fit_ready {result.fit_ready_count}/{result.frame_count}")
        # 视频输入：在原始面板回放视频
        if self._last_input_type == "video" and self._last_input_path:
            self.panel_raw.set_video(self._last_input_path)

    def _on_run_failed(self, message: str):
        self.control_bar.set_busy_progress(False)
        self.control_bar.set_run_enabled(True)
        self.control_bar.set_status("推理失败")
        self._show_blank_panels()
        QMessageBox.critical(self, "推理失败", f"后端运行出错：\n{message}")

    def _on_run_worker_finished(self):
        """清除已结束线程引用，避免重复运行时累积 QThread 对象。"""
        if self._run_worker is not None and not self._run_worker.isRunning():
            self._run_worker = None

    # ==================================================================
    # 实时：摄像头多视角增量估计
    # ==================================================================
    def _start_camera_scan_async(self, *, launch_realtime_after: bool = False):
        """在后台线程异步扫描摄像头，绝不阻塞主界面事件循环。"""
        if self._scan_worker is not None and self._scan_worker.isRunning():
            return
        self.control_bar.set_run_enabled(False)
        self.control_bar.set_status("正在扫描可用摄像头（海康 MVS / 免驱相机）…")
        self._scan_worker = CameraScanWorker(max_opencv=4, include_hikrobot=True, parent=self)
        self._scan_worker.camerasReady.connect(
            lambda cams: self._on_camera_scan_done(cams, launch_realtime_after=launch_realtime_after)
        )
        self._scan_worker.failed.connect(self._on_camera_scan_failed)
        self._scan_worker.finished.connect(self._scan_worker.deleteLater)
        self._scan_worker.finished.connect(self._on_scan_worker_finished)
        self._scan_worker.start()

    def _on_camera_scan_done(self, cameras: list[CameraDevice], *, launch_realtime_after: bool):
        self._cameras_scanned = True
        self._available_cameras = list(cameras)
        self.control_bar.set_cameras(self._available_cameras)
        if self._camera_config.mode == "stereo":
            try:
                from calibration.export_app_params import load_active_calibration_profile

                profile = load_active_calibration_profile()
                if profile and profile.get("mode") == "stereo":
                    self.control_bar.select_preferred_stereo_serials(
                        profile.get("left_serial"),
                        profile.get("right_serial"),
                    )
            except Exception:
                pass
        self.control_bar.set_run_enabled(True)
        if cameras:
            self.control_bar.set_status(f"扫描完成 · 检测到 {len(cameras)} 台摄像头")
        else:
            self.control_bar.set_status("未检测到摄像头设备")
        if launch_realtime_after:
            self._launch_realtime_with_scanned_cameras()

    def _on_camera_scan_failed(self, message: str):
        self._cameras_scanned = True
        self._available_cameras = []
        self.control_bar.set_cameras([])
        self.control_bar.set_run_enabled(True)
        self.control_bar.set_status(f"摄像头扫描失败：{message}")
        self._show_no_camera_fallback_dialog(extra_detail=message)

    def _on_scan_worker_finished(self):
        if self._scan_worker is not None and not self._scan_worker.isRunning():
            self._scan_worker = None

    def _show_no_camera_fallback_dialog(self, extra_detail: str = ""):
        """未检测到摄像头时的友好引导框：提供「重新扫描」「SDK 设置」「切回图片模式」出口。"""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("未检测到可用摄像头")
        text = (
            "当前未检测到已连接的工业相机（海康 MVS）或免驱 USB 摄像头。\n"
            "请确认相机已通电连线，且未被 MVS Viewer 等其他程序占用。"
        )
        if extra_detail:
            text += f"\n\n扫描详情：{extra_detail}"
        box.setText(text)
        btn_rescan = box.addButton("重新扫描", QMessageBox.ButtonRole.AcceptRole)
        btn_sdk = box.addButton("SDK 设置", QMessageBox.ButtonRole.ActionRole)
        btn_fallback = box.addButton("切回图片模式", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_rescan)
        box.exec()
        clicked = box.clickedButton()
        if clicked == btn_rescan:
            self._cameras_scanned = False
            self._start_camera_scan_async(launch_realtime_after=True)
        elif clicked == btn_sdk:
            self._on_sdk_settings_requested()
        elif clicked == btn_fallback:
            self.control_bar.btn_image.setChecked(True)
            self.control_bar.set_status("已切回图片模式，可直接选择图片目录运行")

    def _start_realtime(self):
        """打开摄像头，进入实时增量拍摄模式（无相机或单相机时给出友好回退选项）。"""
        if self._rt_worker is not None and self._rt_worker.isRunning():
            return
        if not self._cameras_scanned:
            self._start_camera_scan_async(launch_realtime_after=True)
            return
        self._launch_realtime_with_scanned_cameras()

    def _launch_realtime_with_scanned_cameras(self):
        # 检查是否有可用摄像头（使用控制栏最新选中的 1 或 2 个 ID）
        camera_ids = self.control_bar.current_camera_ids()
        cam_id = camera_ids[0] if camera_ids else ""
        self._selected_camera_id = cam_id
        self._active_camera_ids = camera_ids
        if not cam_id or not self._available_cameras:
            self._show_no_camera_fallback_dialog()
            return

        # 双目模式下若只检测到 1 台相机，友好提示并给出三个明确选项，不直接报错也不卡住
        if self._camera_config.mode == "stereo" and len(camera_ids) < 2:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Information)
            box.setWindowTitle("双目模式仅检测到 1 台相机")
            box.setText(
                "当前处于「双目 3D 模式」，但仅检测到 1 台可用相机。\n"
                "你可以继续以单相机采集，或插好第二台相机后重新扫描。"
            )
            btn_single = box.addButton("以单相机继续", QMessageBox.ButtonRole.AcceptRole)
            btn_rescan = box.addButton("重新扫描", QMessageBox.ButtonRole.ActionRole)
            btn_back = box.addButton("切回图片模式", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            if clicked == btn_rescan:
                self._cameras_scanned = False
                self._start_camera_scan_async(launch_realtime_after=True)
                return
            if clicked != btn_single:
                if clicked == btn_back:
                    self.control_bar.btn_image.setChecked(True)
                return

        self._realtime = True
        self.control_bar.set_realtime_active(True)
        self.control_bar.set_shot_counter(0, self.control_bar.target_shots())
        self.control_bar.set_capture_enabled(False)  # 摄像头就绪前不可拍
        trigger_mode = self.control_bar.current_trigger_mode()
        camera_label = "双相机" if len(camera_ids) == 2 else "单相机"
        self.control_bar.set_status(f"正在打开{camera_label}…")
        self.panel_raw.set_message("正在打开摄像头…")
        self.panel_preprocess.set_message("等待拍摄…\n可使用单相机或双相机视图做增量联合估计")
        self.panel_geometry.set_message("等待拍摄…")

        self._rt_worker = RealtimeWorker(
            self.backend,
            camera_id=self._selected_camera_id,
            camera_ids=camera_ids,
            trigger_mode=trigger_mode,
            save=self.control_bar.save_results(),
        )
        self._rt_worker.previewFrame.connect(self._on_preview_frame)
        self._rt_worker.cameraOpened.connect(self._on_camera_opened)
        self._rt_worker.processingStarted.connect(self._on_rt_processing_started)
        self._rt_worker.shotProcessed.connect(self._on_shot_processed)
        self._rt_worker.paramUpdated.connect(self.control_bar.set_status)
        self._rt_worker.error.connect(self._on_rt_error)
        self._rt_worker.stopped.connect(self._on_rt_stopped)
        self._rt_worker.finished.connect(self._rt_worker.deleteLater)
        self._rt_worker.start()

    def _on_preview_frame(self, frame, _timestamp: float = 0.0):
        """摄像头预览帧 -> 左面板实时显示。

        携带时间戳，跳过过期帧避免主线程信号队列积压导致卡顿。
        """
        if not self._realtime:
            return
        # 帧丢弃：如果上一帧还在处理中，跳过中间帧
        if not hasattr(self, "_preview_busy"):
            self._preview_busy = False
        if self._preview_busy:
            return
        self._preview_busy = True
        try:
            if isinstance(frame, dict):
                left = frame.get("left")
                right = frame.get("right")
                if left is None or right is None:
                    return
                import cv2
                if left.shape[0] != right.shape[0]:
                    target_h = min(left.shape[0], right.shape[0])
                    left = cv2.resize(left, (round(left.shape[1] * target_h / left.shape[0]), target_h))
                    right = cv2.resize(right, (round(right.shape[1] * target_h / right.shape[0]), target_h))
                preview = cv2.hconcat([left, right])
                self.panel_raw.set_np_bgr(preview)
            else:
                self.panel_raw.set_np_bgr(frame)
        finally:
            self._preview_busy = False

    def _on_camera_opened(self, ok: bool):
        if ok:
            self.control_bar.set_capture_enabled(True)
            mode = "双视图" if len(self._active_camera_ids) == 2 else "单视图"
            self.control_bar.set_status(f"{mode}相机就绪 · 点击「拍摄」采集")
        else:
            # 摄像头打开失败 — worker 随后会 emit stopped
            self.control_bar.set_status("摄像头打开失败，即将退出实时模式")

    def _on_capture_requested(self):
        """用户点「拍摄」：转发给实时线程抓帧处理。"""
        if self._rt_worker is not None and self._rt_worker.isRunning():
            self.control_bar.set_capture_enabled(False)
            self._rt_worker.request_capture()

    def _on_rt_processing_started(self):
        """一张照片开始推理：中右面板进入等待态。"""
        self.control_bar.set_capture_enabled(False)
        self.control_bar.set_status("正在处理这张照片…")
        self.panel_preprocess.set_message("推理中…")
        self.panel_geometry.set_message("推理中…")

    def _on_shot_processed(self, result, count: int):
        """一张照片处理完：增量刷新中右面板与结果栏（左面板保持实时预览）。"""
        self.result = result
        self.result_bar.set_result(result)
        has_stereo_img = any(bool(fr.images.get("stereo")) for fr in result.frames)
        self._sync_stereo_selector_option(has_stereo=has_stereo_img or self._camera_config.mode == "stereo")
        self.control_bar.set_growth_enabled(bool(result.aggregate_geometry and result.frames))
        # 展示最新并入的这一帧
        self.frame_index = max(0, len(result.frames) - 1)
        self.refresh_panels()

        target = self.control_bar.target_shots()
        self.control_bar.set_shot_counter(count, target)
        self.control_bar.set_capture_enabled(True)
        if count >= target:
            self.control_bar.set_status(f"已达目标 {count}/{target} 张 · 可继续拍摄或点「结束实时」")
        else:
            unit = "组双视图" if len(self._active_camera_ids) == 2 else "张"
            self.control_bar.set_status(f"已并入第 {count} {unit} · 联合模型已更新")

    def _on_rt_error(self, message: str):
        self.control_bar.set_capture_enabled(True)
        self.control_bar.set_status("实时出错")
        QMessageBox.warning(self, "实时模式", message)

    def _stop_realtime(self):
        """请求结束实时会话。"""
        self._restart_realtime_after_stop = False
        if self._rt_worker is not None and self._rt_worker.isRunning():
            self.control_bar.set_status("正在结束实时…")
            self._rt_worker.stop()

    def _on_rt_stopped(self):
        """实时线程已停止：若是切换相机触发则自动重连，否则恢复常规布局。"""
        self._realtime = False
        self._preview_busy = False
        self._rt_worker = None
        if self._restart_realtime_after_stop:
            self._restart_realtime_after_stop = False
            self._launch_realtime_with_scanned_cameras()
            return
        self.control_bar.set_realtime_active(False)
        self.control_bar.set_run_enabled(True)
        count = self.control_bar.shot_counter.text()
        self.control_bar.set_status(f"实时已结束 · {count}")
        # 恢复面板：如果有之前的结果就展示，否则显示空白
        if self.result is not None and self.result.frames:
            self.refresh_panels()
        else:
            self._show_blank_panels()

    def closeEvent(self, event):
        """关闭窗口时确保摄像头线程退出。"""
        self._restart_realtime_after_stop = False
        self.panel_raw.stop()
        self.panel_preprocess.stop()
        self.panel_geometry.stop()
        if self._scan_worker is not None and self._scan_worker.isRunning():
            self._scan_worker.wait(2000)
        if self._run_worker is not None and self._run_worker.isRunning():
            self._run_worker.cancel()
            if not self._run_worker.wait(5000):
                QMessageBox.warning(
                    self,
                    "任务仍在运行",
                    "后端任务尚未安全结束，请等待当前任务完成后再关闭窗口。",
                )
                event.ignore()
                return
        if self._rt_worker is not None and self._rt_worker.isRunning():
            self._rt_worker.stop()
            if not self._rt_worker.wait(3000):
                QMessageBox.warning(
                    self,
                    "摄像头仍在使用",
                    "摄像头任务尚未安全结束，请稍候再关闭窗口。",
                )
                event.ignore()
                return
        self.backend.close()
        super().closeEvent(event)
