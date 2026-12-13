"""
顶部控制栏控件 ControlBar。

提供输入类型选择（视频/图片/实时）、运行按钮、状态标签，以及：
- 视频专用「帧数」选择器（从视频均匀抽多少帧参与联合建模）；
- 实时专用「拍摄」控件（目标张数 + 拍摄按钮 + 计数 + 结束），实时会话激活时才显示。

输入类型采用 macOS 风格的分段控件(segmented control)呈现。
"""

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QWidget,
)

from .camera_scanner import CameraDevice


class ControlBar(QWidget):
    """顶部横向控制栏。"""

    # 输入类型变化信号，值为 "video" / "image" / "realtime"
    inputTypeChanged = pyqtSignal(str)
    # 运行请求信号，发出当前输入类型
    runRequested = pyqtSignal(str)
    # 实时：请求拍摄一张
    captureRequested = pyqtSignal()
    # 实时：结束会话
    stopRealtimeRequested = pyqtSignal()
    # 生长预测
    growthRequested = pyqtSignal()
    # 摄像头选择（实时模式）
    cameraChanged = pyqtSignal(str)  # device_id（主相机）
    camerasSelectionChanged = pyqtSignal(list)  # list[str]，主/辅相机切换时发出
    # 首帧预选：打开/关闭人工锚定区域
    preselectionRequested = pyqtSignal()
    preselectionCleared = pyqtSignal()
    # 取消当前批处理推理
    cancelRunRequested = pyqtSignal()
    # 免重启重新打开相机配置（切换单/双目、外参、尺度锚点）
    cameraConfigRequested = pyqtSignal()
    # 实时模式在线调节相机曝光/增益
    cameraParamsRequested = pyqtSignal()
    # 工业相机 SDK 路径设置
    sdkSettingsRequested = pyqtSignal()

    def __init__(self, cameras: list[CameraDevice] | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName("controlBar")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        # 左侧：一句轻描述
        self.section_label = QLabel("输入")
        self.section_label.setObjectName("panelSecondary")
        layout.addWidget(self.section_label)

        # 输入类型分段控件（互斥 checkable 按钮，装在一个圆角底槽里）
        self.segmented = QWidget()
        self.segmented.setObjectName("segmented")
        seg_layout = QHBoxLayout(self.segmented)
        seg_layout.setContentsMargins(0, 0, 0, 0)
        seg_layout.setSpacing(0)

        self.btn_video = QPushButton("视频")
        self.btn_image = QPushButton("图片")
        self.btn_realtime = QPushButton("实时")

        for btn in (self.btn_video, self.btn_image, self.btn_realtime):
            btn.setCheckable(True)
            seg_layout.addWidget(btn)

        self.input_type_group = QButtonGroup(self)
        self.input_type_group.setExclusive(True)
        self.input_type_group.addButton(self.btn_video)
        self.input_type_group.addButton(self.btn_image)
        self.input_type_group.addButton(self.btn_realtime)

        # 默认选中"图片"
        self.btn_image.setChecked(True)
        self.btn_realtime.setToolTip("实时：打开摄像头，多角度拍摄同一晶体做增量联合估计")

        layout.addWidget(self.segmented)

        # 视频专用：抽帧数量
        self.frame_label = QLabel("帧数")
        self.frame_label.setObjectName("panelSecondary")
        self.frame_spin = QSpinBox()
        self.frame_spin.setRange(1, 60)
        self.frame_spin.setValue(7)
        self.frame_spin.setToolTip("视频均匀抽取多少帧参与联合建模（默认 7）")
        layout.addWidget(self.frame_label)
        layout.addWidget(self.frame_spin)

        # 可选首帧预选。按钮保持为 checkable：未选中时使用自动定位，选中时
        # 点击按钮进入首帧框选；再次点击可清除当前预选并恢复自动定位。
        self.btn_preselect = QPushButton("预选晶体区域")
        self.btn_preselect.setCheckable(True)
        self.btn_preselect.setToolTip(
            "可选：在视频第一帧或图片第一张上手动框选晶体，后续帧只在附近定位，减少漂移。"
        )
        layout.addWidget(self.btn_preselect)

        # 保存结果开关（默认不保存；勾选后本次产物写入 data/results/<日期-时间>/）
        self.save_check = QCheckBox("保存结果")
        self.save_check.setChecked(False)
        self.save_check.setToolTip("勾选后，本次推理产物保存到 data/results/<日期-时间>/ 留档；默认不保存")
        layout.addWidget(self.save_check)

        # 主运行按钮 + 批处理进度条与取消按钮
        self.btn_run = QPushButton("选择并运行")
        self.btn_run.setObjectName("primaryButton")
        layout.addWidget(self.btn_run)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(110)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setToolTip("中断当前正在执行的推理任务")
        self.btn_cancel.setVisible(False)
        layout.addWidget(self.btn_cancel)

        # 生长预测按钮（默认隐藏，有结果时显示）
        self.btn_growth = QPushButton("生长预测")
        self.btn_growth.setToolTip("基于当前晶体模型预测未来 1-6 个月的长势")
        self.btn_growth.setVisible(False)
        layout.addWidget(self.btn_growth)

        # 相机模式与参数配置按钮（免重启切换单目/双目、外参或尺度锚点）
        self.btn_camera_config = QPushButton("单目 · 配置")
        self.btn_camera_config.setToolTip("随时切换单目/双目模式、外参组或尺度锚点（无需重启）")
        layout.addWidget(self.btn_camera_config)

        # SDK 路径设置按钮（随时可配置/切换本机 MVS SDK 并重新扫描相机）
        self.btn_sdk_settings = QPushButton("SDK 设置")
        self.btn_sdk_settings.setToolTip("配置海康 MVS SDK 本地路径并刷新工业相机列表")
        layout.addWidget(self.btn_sdk_settings)

        # ---- 实时专用控件（默认隐藏，实时会话激活时显示）----
        self._populating_cameras = False
        self.cam_label = QLabel("相机A")
        self.cam_label.setObjectName("panelSecondary")
        self.cam_combo = QComboBox()
        self.cam_combo.setMinimumWidth(145)
        self.cam_combo.setMaximumWidth(210)
        self.cam_combo.setToolTip("选择单相机或双相机的左/主相机（实时模式下切换将自动重连）")
        self.cam_combo.currentIndexChanged.connect(self._on_camera_selection_changed)

        self.cam_b_label = QLabel("相机B")
        self.cam_b_label.setObjectName("panelSecondary")
        self.cam_b_combo = QComboBox()
        self.cam_b_combo.setMinimumWidth(145)
        self.cam_b_combo.setMaximumWidth(210)
        self.cam_b_combo.setToolTip("双相机模式选择右/辅相机；选择不启用则为单相机（实时模式下切换将自动重连）")
        self.cam_b_combo.currentIndexChanged.connect(self._on_camera_selection_changed)

        self.shots_label = QLabel("目标张数")
        self.shots_label.setObjectName("panelSecondary")
        self.shots_spin = QSpinBox()
        self.shots_spin.setRange(1, 30)
        self.shots_spin.setValue(5)
        self.shots_spin.setToolTip("计划拍摄多少张（可随时结束）")
        self.btn_capture = QPushButton("拍摄")
        self.btn_capture.setObjectName("primaryButton")
        self.btn_camera_params = QPushButton("相机参数")
        self.btn_camera_params.setToolTip("在线调节海康 MVS 相机曝光时间与增益（实时生效）")
        self.shot_counter = QLabel("已拍 0/5")
        self.shot_counter.setObjectName("panelSecondary")
        self.btn_stop_realtime = QPushButton("结束实时")
        for w in (self.cam_label, self.cam_combo, self.cam_b_label, self.cam_b_combo,
                  self.shots_label, self.shots_spin,
                  self.btn_capture, self.btn_camera_params, self.shot_counter, self.btn_stop_realtime):
            layout.addWidget(w)

        layout.addStretch(1)

        # 右侧：状态标签
        self.status_label = QLabel("当前使用示例数据")
        self.status_label.setObjectName("panelSecondary")
        layout.addWidget(self.status_label)

        # 信号连接
        self.btn_video.toggled.connect(self._on_type_toggled)
        self.btn_image.toggled.connect(self._on_type_toggled)
        self.btn_realtime.toggled.connect(self._on_type_toggled)
        self.btn_run.clicked.connect(self._on_run_clicked)
        self.btn_cancel.clicked.connect(self.cancelRunRequested.emit)
        self.btn_preselect.toggled.connect(self._on_preselection_toggled)
        self.btn_capture.clicked.connect(self.captureRequested.emit)
        self.btn_camera_params.clicked.connect(self.cameraParamsRequested.emit)
        self.btn_stop_realtime.clicked.connect(self.stopRealtimeRequested.emit)
        self.btn_growth.clicked.connect(self.growthRequested.emit)
        self.btn_camera_config.clicked.connect(self.cameraConfigRequested.emit)
        self.btn_sdk_settings.clicked.connect(self.sdkSettingsRequested.emit)

        self._camera_mode = "monocular"
        # 初始可见性
        self._populate_cameras(cameras)
        self.set_realtime_active(False)
        self._sync_frame_visibility()

    # ---- 交互回调 ----
    def _on_type_toggled(self, checked: bool):
        """任一互斥按钮状态变化时，仅在被选中时发出信号并同步控件可见性。"""
        if checked:
            self._sync_frame_visibility()
            self.inputTypeChanged.emit(self.current_input_type())

    def _on_run_clicked(self):
        self.runRequested.emit(self.current_input_type())

    def _on_preselection_toggled(self, checked: bool):
        if checked:
            self.preselectionRequested.emit()
        else:
            self.preselectionCleared.emit()

    def _sync_frame_visibility(self):
        """帧数选择器仅在「视频」输入时显示。"""
        is_video = self.btn_video.isChecked()
        self.frame_label.setVisible(is_video)
        self.frame_spin.setVisible(is_video)

    # ---- 对外查询 ----
    def current_input_type(self) -> str:
        """返回当前选中的输入类型：'video' / 'image' / 'realtime'。"""
        if self.btn_video.isChecked():
            return "video"
        if self.btn_realtime.isChecked():
            return "realtime"
        return "image"

    def num_frames(self) -> int:
        """视频抽帧数量。"""
        return int(self.frame_spin.value())

    def target_shots(self) -> int:
        """实时目标拍摄张数。"""
        return int(self.shots_spin.value())

    def save_results(self) -> bool:
        """是否保存本次推理结果到 data/results/<日期-时间>/。"""
        return self.save_check.isChecked()

    def current_trigger_mode(self) -> str:
        """实时桌面界面统一由 SDK 连续取流预览并按「拍摄」同步采集。"""
        return "continuous"

    # ---- 状态设置 ----
    def _on_camera_selection_changed(self):
        if self._populating_cameras:
            return
        self.cameraChanged.emit(self.current_camera_id())
        self.camerasSelectionChanged.emit(self.current_camera_ids())

    def _populate_cameras(self, cameras: list[CameraDevice] | None):
        """填充摄像头下拉列表。"""
        self._populating_cameras = True
        try:
            self.cam_combo.clear()
            self.cam_b_combo.clear()
            self.cam_b_combo.addItem("不启用第二相机", "")
            if not cameras:
                self.cam_combo.addItem("未检测到摄像头", "")
                self.cam_combo.setEnabled(False)
                self.cam_b_combo.setEnabled(False)
                return
            for cam in cameras:
                self.cam_combo.addItem(cam.label, cam.device_id)
                self.cam_b_combo.addItem(cam.label, cam.device_id)
            self.cam_combo.setEnabled(True)
            self.cam_b_combo.setEnabled(True)
            if self.cam_b_combo.count() > 2:
                self.cam_b_combo.setCurrentIndex(2)
        finally:
            self._populating_cameras = False

    def current_camera_id(self) -> str:
        """返回当前选中的摄像头 device_id。"""
        return self.cam_combo.currentData() or "0"

    def current_camera_ids(self) -> list[str]:
        """返回实时采集使用的 1 或 2 个设备 ID（单目模式只取相机 A）。"""
        first = self.current_camera_id()
        if self._camera_mode != "stereo":
            return [first]
        second = self.cam_b_combo.currentData() or ""
        return [first, second] if second and second != first else [first]

    def set_status(self, text: str):
        """更新右侧状态标签文本并同步悬停提示，避免窄屏截断看不清。"""
        self.status_label.setText(text)
        self.status_label.setToolTip(text)

    def set_camera_mode(self, mode: str):
        """按当前运行模式（monocular / stereo）同步顶部控件文字与可见性。"""
        self._camera_mode = "stereo" if str(mode).lower() == "stereo" else "monocular"
        is_stereo = self._camera_mode == "stereo"
        self.btn_camera_config.setText("双目 3D · 配置" if is_stereo else "单目 · 配置")
        self.btn_run.setText("选择双目并运行" if is_stereo else "选择并运行")
        if not self.btn_stop_realtime.isVisible():
            self.btn_preselect.setVisible(not is_stereo)

    def set_busy_progress(self, active: bool, done: int = 0, total: int = 0):
        """显示/更新或隐藏批处理进度条与取消按钮。"""
        self.progress_bar.setVisible(active)
        self.btn_cancel.setVisible(active)
        self.btn_camera_config.setEnabled(not active)
        self.btn_sdk_settings.setEnabled(not active)
        if not active:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
            return
        if total > 0:
            self.progress_bar.setRange(0, int(total))
            self.progress_bar.setValue(min(int(done), int(total)))
        else:
            self.progress_bar.setRange(0, 0)  # 不确定总数的动画进度条

    def set_realtime_active(self, active: bool):
        """切换到实时拍摄模式布局：隐藏类型/运行/帧数，显示拍摄控件（反之亦然）。"""
        # 常规控件
        self.section_label.setVisible(not active)
        self.segmented.setVisible(not active)
        self.btn_run.setVisible(not active)
        self.btn_preselect.setVisible((not active) and (self._camera_mode != "stereo"))
        self.save_check.setVisible(not active)
        self.btn_camera_config.setEnabled(not active)
        self.btn_sdk_settings.setEnabled(not active)
        if active:
            self.frame_label.setVisible(False)
            self.frame_spin.setVisible(False)
            self.progress_bar.setVisible(False)
            self.btn_cancel.setVisible(False)
        else:
            self._sync_frame_visibility()
        # 实时控件（单目模式不显示相机 B；不暴露硬件/软件触发下拉框）
        show_cam_b = active and (self._camera_mode == "stereo")
        self.cam_b_label.setVisible(show_cam_b)
        self.cam_b_combo.setVisible(show_cam_b)
        for w in (self.cam_label, self.cam_combo,
                  self.shots_label, self.shots_spin,
                  self.btn_capture, self.btn_camera_params, self.shot_counter, self.btn_stop_realtime):
            w.setVisible(active)

    def set_shot_counter(self, done: int, total: int):
        self.shot_counter.setText(f"已拍 {done}/{total}")

    def set_capture_enabled(self, enabled: bool):
        self.btn_capture.setEnabled(enabled)

    def set_run_enabled(self, enabled: bool):
        self.btn_run.setEnabled(enabled)
        self.btn_preselect.setEnabled(enabled)
        for btn in (self.btn_video, self.btn_image, self.btn_realtime):
            btn.setEnabled(enabled)

    def set_preselection_state(self, selected: bool):
        """同步首帧预选按钮状态，避免程序化设置再次触发信号。"""
        self.btn_preselect.blockSignals(True)
        self.btn_preselect.setChecked(bool(selected))
        self.btn_preselect.setText("取消预选" if selected else "预选晶体区域")
        self.btn_preselect.blockSignals(False)

    def set_growth_enabled(self, enabled: bool):
        """控制「生长预测」按钮的可见性（有推理结果时启用）。"""
        self.btn_growth.setVisible(enabled)

    def set_cameras(self, cameras: list[CameraDevice] | None):
        """更新摄像头下拉列表（用于延迟扫描后填充）。"""
        self._populate_cameras(cameras)

    def select_preferred_stereo_serials(
        self,
        left_serial: str | None,
        right_serial: str | None,
    ) -> bool:
        """按双目标定记录的左右相机 SN 自动对齐相机 A / 相机 B，避免物理顺序与标定颠倒。"""
        if not left_serial or not right_serial:
            return False
        left_id = f"hikrobot:{left_serial}"
        right_id = f"hikrobot:{right_serial}"
        idx_l = self.cam_combo.findData(left_id)
        idx_r = self.cam_b_combo.findData(right_id)
        if idx_l < 0 or idx_r < 0:
            return False
        self._populating_cameras = True
        try:
            self.cam_combo.setCurrentIndex(idx_l)
            self.cam_b_combo.setCurrentIndex(idx_r)
        finally:
            self._populating_cameras = False
        return True
