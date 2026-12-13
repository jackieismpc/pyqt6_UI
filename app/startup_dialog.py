"""
启动配置对话框。

在主窗口加载前弹出，让用户选择运行模式、后端提供的外参组和尺度锚点。
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .camera_config import CameraConfig, load_default_camera_config
from .sdk_config import setup_mvs_runtime
from .sdk_settings_dialog import SdkSettingsDialog, format_sdk_status_text


class StartupDialog(QDialog):
    """启动配置对话框（模态）。"""

    def __init__(
        self,
        parameter_summary: dict | None = None,
        initial_config: CameraConfig | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("相机配置")
        self.setMinimumWidth(480)
        self.setStyleSheet("background-color: #f5f5f7;")

        self._summary = parameter_summary or {"extrinsics": []}
        auto_cfg, auto_profile = load_default_camera_config()
        self._initial_config = initial_config if initial_config is not None else auto_cfg
        self._auto_profile = auto_profile
        self._parameter_path = self._initial_config.parameter_path if self._initial_config else None

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 22)
        root.setSpacing(18)

        # 标题
        title = QLabel("晶体体积估计 · 相机配置")
        title.setStyleSheet("font-size: 17px; font-weight: 700; color: #1d1d1f;")
        root.addWidget(title)

        # 描述
        desc = QLabel(
            "选择相机模式与外参组（标定板位姿）。\n"
            "双相机模式会使用双目标定参数（R/T）进行 3D 三角化与双视角联合拟合。"
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("font-size: 12px; color: #86868b;")
        root.addWidget(desc)

        # 标定归档状态栏 + 一键导入按钮（免命令行切换 calibration.json）
        cal_row = QHBoxLayout()
        cal_row.setContentsMargins(0, 0, 0, 0)
        cal_row.setSpacing(8)
        self._cal_banner = QLabel("")
        self._cal_banner.setWordWrap(True)
        cal_row.addWidget(self._cal_banner, 1)
        self._import_cal_btn = QPushButton("导入标定…")
        self._import_cal_btn.setToolTip(
            "选择棋盘格标定生成的 calibration.json，自动同步到 params/ 并切换对应单/双目模式"
        )
        self._import_cal_btn.clicked.connect(self._import_calibration_archive)
        cal_row.addWidget(self._import_cal_btn)
        root.addLayout(cal_row)

        form = QFormLayout()
        form.setSpacing(14)
        form.setContentsMargins(0, 4, 0, 0)

        # 相机模式
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("单目相机", "monocular")
        self._mode_combo.addItem("双相机（双目 3D）", "stereo")
        self._mode_combo.setCurrentIndex(0)
        self._mode_combo.setToolTip(
            "双相机模式默认读取 params/stereo_camera_parameters.json 或左右内参文件"
        )
        mode_widget = QWidget()
        mode_layout = QHBoxLayout(mode_widget)
        mode_layout.setContentsMargins(0, 0, 0, 0)
        mode_layout.addWidget(self._mode_combo)
        form.addRow("相机模式", mode_widget)

        # 双目标定参数（仅双相机模式显示）
        self._stereo_path_edit = QLineEdit()
        default_stereo = Path(__file__).resolve().parents[1] / "params" / "stereo_camera_parameters.json"
        if default_stereo.is_file():
            self._stereo_path_edit.setText(str(default_stereo))
        self._stereo_path_edit.setPlaceholderText("默认自动读取 params/stereo_camera_parameters.json")
        stereo_row = QHBoxLayout()
        stereo_row.setContentsMargins(0, 0, 0, 0)
        stereo_row.setSpacing(8)
        stereo_row.addWidget(self._stereo_path_edit, 1)
        self._stereo_browse_btn = QPushButton("选择…")
        self._stereo_browse_btn.clicked.connect(self._browse_stereo_params)
        stereo_row.addWidget(self._stereo_browse_btn)
        self._stereo_widget = QWidget()
        self._stereo_widget.setLayout(stereo_row)
        self._stereo_label = QLabel("双目标定文件")
        form.addRow(self._stereo_label, self._stereo_widget)

        # 外参组选择
        self._ext_combo = QComboBox()
        for i, ext in enumerate(self._summary.get("extrinsics", [])):
            d = float(ext.get("distance_m", 0.0)) * 1000.0
            self._ext_combo.addItem(
                f"外参组 {i + 1}　·　距离 ≈ {d:.0f} mm", i
            )
        if self._ext_combo.count() == 0:
            self._ext_combo.addItem("未配置外参（仅像素域）", -1)
            self._ext_combo.setEnabled(False)
        self._ext_combo.setCurrentIndex(0)
        form.addRow("外参（相机位姿）", self._ext_combo)

        # 工业相机 MVS SDK 路径（自动探测优先，未找到或换机时可在此直接指定）
        sdk_row = QHBoxLayout()
        sdk_row.setContentsMargins(0, 0, 0, 0)
        sdk_row.setSpacing(8)
        self._sdk_status_label = QLabel("")
        self._sdk_status_label.setWordWrap(True)
        sdk_row.addWidget(self._sdk_status_label, 1)
        self._sdk_config_btn = QPushButton("设置路径…")
        self._sdk_config_btn.setToolTip("查看或手动指定本机海康 MVS SDK 路径（支持跨机部署）")
        self._sdk_config_btn.clicked.connect(self._open_sdk_settings)
        sdk_row.addWidget(self._sdk_config_btn)
        sdk_widget = QWidget()
        sdk_widget.setLayout(sdk_row)
        form.addRow("海康 MVS SDK", sdk_widget)

        # 尺度锚点（可选）
        self._anchor_check = QCheckBox(
            "启用尺度锚点校正 — 输入一条已知真实边长，自动校正所有尺寸"
        )
        self._anchor_check.setStyleSheet("font-size: 12px; font-weight: 600; color: #1d1d1f;")
        form.addRow("", self._anchor_check)

        anchor_row = QHBoxLayout()
        anchor_row.setSpacing(8)

        self._anchor_edge = QComboBox()
        self._anchor_edge.addItem("长度 L", "length")
        self._anchor_edge.addItem("宽度 W", "width")
        self._anchor_edge.addItem("体高 Hb", "body_height")
        self._anchor_edge.addItem("锥高 Hp", "pyramid_height")
        self._anchor_edge.addItem("总高", "total_height")
        anchor_row.addWidget(self._anchor_edge)

        self._anchor_value = QDoubleSpinBox()
        self._anchor_value.setRange(0.01, 9999.0)
        self._anchor_value.setValue(1.0)
        self._anchor_value.setSuffix(" cm")
        self._anchor_value.setDecimals(2)
        anchor_row.addWidget(self._anchor_value)

        self._anchor_widgets = [self._anchor_edge, self._anchor_value]
        for w in self._anchor_widgets:
            w.setVisible(False)

        anchor_container = QWidget()
        anchor_container.setLayout(anchor_row)
        form.addRow("", anchor_container)

        self._anchor_check.toggled.connect(
            lambda checked: [w.setVisible(checked) for w in self._anchor_widgets]
        )
        self._mode_combo.currentIndexChanged.connect(self._sync_mode_visibility)
        if self._initial_config is not None:
            self._apply_initial_config(self._initial_config)
        self._sync_mode_visibility()
        self._refresh_cal_banner()
        self._refresh_sdk_status()

        root.addLayout(form)
        root.addStretch(1)

        # 按钮
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _apply_initial_config(self, cfg: CameraConfig) -> None:
        idx = self._mode_combo.findData(cfg.mode)
        if idx >= 0:
            self._mode_combo.setCurrentIndex(idx)
        if cfg.stereo_parameter_path:
            self._stereo_path_edit.setText(cfg.stereo_parameter_path)
        ext_idx = self._ext_combo.findData(cfg.extrinsic_index)
        if ext_idx >= 0:
            self._ext_combo.setCurrentIndex(ext_idx)
        if cfg.scale_anchor_value is not None:
            self._anchor_check.setChecked(True)
            edge_idx = self._anchor_edge.findData(cfg.scale_anchor_edge)
            if edge_idx >= 0:
                self._anchor_edge.setCurrentIndex(edge_idx)
            self._anchor_value.setValue(float(cfg.scale_anchor_value))

    def _sync_mode_visibility(self) -> None:
        is_stereo = self._mode_combo.currentData() == "stereo"
        self._stereo_label.setVisible(is_stereo)
        self._stereo_widget.setVisible(is_stereo)

    def _refresh_cal_banner(self) -> None:
        if self._auto_profile is not None:
            mode_label = "双目 3D" if self._auto_profile.get("mode") == "stereo" else "单目"
            parts = [f"已自动加载棋盘格标定：{mode_label}"]
            if self._auto_profile.get("baseline_mm"):
                parts.append(f"基线 {float(self._auto_profile['baseline_mm']):.1f} mm")
            if self._auto_profile.get("rms_px") is not None:
                parts.append(f"RMS {float(self._auto_profile['rms_px']):.2f} px")
            self._cal_banner.setText(" · ".join(parts))
            self._cal_banner.setStyleSheet(
                "font-size: 12px; color: #1b7f37; background-color: #eaf7ee; "
                "border: 1px solid #ccebd5; border-radius: 8px; padding: 6px 10px;"
            )
        else:
            self._cal_banner.setText("当前使用项目默认参数（可点击右侧导入最新棋盘格标定归档）")
            self._cal_banner.setStyleSheet(
                "font-size: 12px; color: #6e6e73; background-color: #ffffff; "
                "border: 1px solid #e3e3e8; border-radius: 8px; padding: 6px 10px;"
            )

    def _populate_extrinsics_combo(self, summary: dict) -> None:
        self._ext_combo.clear()
        for i, ext in enumerate(summary.get("extrinsics", [])):
            d = float(ext.get("distance_m", 0.0)) * 1000.0
            self._ext_combo.addItem(f"外参组 {i + 1}　·　距离 ≈ {d:.0f} mm", i)
        if self._ext_combo.count() == 0:
            self._ext_combo.addItem("未配置外参（仅像素域）", -1)
            self._ext_combo.setEnabled(False)
        else:
            self._ext_combo.setEnabled(True)
        self._ext_combo.setCurrentIndex(0)

    def _import_calibration_archive(self) -> None:
        start_dir = str(Path(__file__).resolve().parents[1] / "data" / "calibration_results")
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "导入棋盘格标定结果 (calibration.json)",
            start_dir if Path(start_dir).is_dir() else "",
            "标定 JSON (*.json);;所有文件 (*)",
        )
        if not chosen:
            return
        try:
            from calibration.export_app_params import apply_calibration_to_app

            profile = apply_calibration_to_app(chosen)
            self._auto_profile = profile
            self._parameter_path = profile.get("parameter_path")
            mode_idx = self._mode_combo.findData(profile["mode"])
            if mode_idx >= 0:
                self._mode_combo.setCurrentIndex(mode_idx)
            if profile.get("stereo_parameter_path"):
                self._stereo_path_edit.setText(str(profile["stereo_parameter_path"]))
            self._sync_mode_visibility()
            self._refresh_cal_banner()

            # 刷新外参下拉列表
            from .backend_interface import BackendInterface

            temp_cfg = self.get_config()
            summary = BackendInterface(camera_config=temp_cfg).camera_parameter_summary()
            self._summary = summary
            self._populate_extrinsics_combo(summary)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(
                self,
                "导入标定失败",
                f"无法解析或同步所选标定文件：\n{exc}",
            )

    def _browse_stereo_params(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择双目标定参数 JSON",
            self._stereo_path_edit.text().strip(),
            "JSON 文件 (*.json);;所有文件 (*)",
        )
        if chosen:
            self._stereo_path_edit.setText(chosen)

    def _refresh_sdk_status(self) -> None:
        status = setup_mvs_runtime(verify_import=True)
        self._sdk_status_label.setText(format_sdk_status_text(status))
        if status.importable:
            self._sdk_status_label.setStyleSheet("font-size: 11px; color: #1b7f37;")
        elif status.available:
            self._sdk_status_label.setStyleSheet("font-size: 11px; color: #b25000;")
        else:
            self._sdk_status_label.setStyleSheet("font-size: 11px; color: #86868b;")

    def _open_sdk_settings(self) -> None:
        dlg = SdkSettingsDialog(parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._refresh_sdk_status()

    def get_config(self) -> CameraConfig:
        """返回用户选择的 CameraConfig。"""
        anchor_val = (
            self._anchor_value.value()
            if self._anchor_check.isChecked()
            else None
        )
        stereo_path = self._stereo_path_edit.text().strip() or None
        return CameraConfig(
            mode=self._mode_combo.currentData(),
            extrinsic_index=self._ext_combo.currentData(),
            scale_anchor_value=anchor_val,
            scale_anchor_edge=(
                self._anchor_edge.currentData()
                if self._anchor_check.isChecked()
                else "length"
            ),
            parameter_path=self._parameter_path,
            stereo_parameter_path=stereo_path if self._mode_combo.currentData() == "stereo" else None,
        )
