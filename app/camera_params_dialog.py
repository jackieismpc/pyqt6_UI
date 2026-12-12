"""实时模式海康 MVS 工业相机参数（曝光/增益/白平衡/帧率/Gamma）在线控制面板。

仅在「实时」模式下通过控制栏「相机参数」按钮打开，支持单相机或双相机同步调节，
实时生效且无需切回 MVS Viewer。
"""

from __future__ import annotations

from typing import Callable, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class CameraParamsDialog(QDialog):
    """在实时预览期间在线控制海康 MVS 相机的手动/自动曝光、增益、白平衡、帧率与 Gamma。"""

    def __init__(
        self,
        camera_ids: list[str],
        apply_callback: Callable[[int, dict], None],
        summaries_callback: Optional[Callable[[], list[dict]]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("海康相机实时参数控制")
        self.setMinimumWidth(500)
        self.setStyleSheet("background-color: #f5f5f7;")

        self._camera_ids = list(camera_ids)
        self._apply_callback = apply_callback
        self._summaries_callback = summaries_callback
        self._syncing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(14)

        title = QLabel("海康 MVS 相机实时成像参数")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #1d1d1f;")
        root.addWidget(title)

        self._info_label = QLabel("")
        self._info_label.setWordWrap(True)
        self._info_label.setStyleSheet("font-size: 12px; color: #6e6e73;")
        root.addWidget(self._info_label)

        form = QFormLayout()
        form.setSpacing(11)

        # 目标相机选择（双相机支持同步应用或单独调节）
        self._target_combo = QComboBox()
        if len(self._camera_ids) >= 2:
            self._target_combo.addItem("同步应用到双相机（相机 A + 相机 B）", -1)
        for idx, cid in enumerate(self._camera_ids):
            tag = "相机 A（左/主）" if idx == 0 else "相机 B（右/辅）"
            self._target_combo.addItem(f"{tag} · {cid}", idx)
        self._target_combo.currentIndexChanged.connect(self._load_current_values)
        form.addRow("目标相机", self._target_combo)

        # 1) 曝光控制（手动 / 单次自动 / 连续自动 + 滑块 + 数值）
        self._exp_mode_combo = QComboBox()
        self._exp_mode_combo.addItem("手动曝光（Off）", "Off")
        self._exp_mode_combo.addItem("单次自动曝光（Once）", "Once")
        self._exp_mode_combo.addItem("连续自动曝光（Continuous）", "Continuous")
        form.addRow("曝光模式", self._exp_mode_combo)

        exp_row = QHBoxLayout()
        exp_row.setSpacing(8)
        self._exp_slider = QSlider(Qt.Orientation.Horizontal)
        self._exp_slider.setRange(50, 200_000)
        self._exp_slider.setSingleStep(500)
        self._exp_spin = QDoubleSpinBox()
        self._exp_spin.setRange(50.0, 1_000_000.0)
        self._exp_spin.setSingleStep(500.0)
        self._exp_spin.setDecimals(1)
        self._exp_spin.setSuffix(" μs")
        self._exp_spin.setValue(15000.0)
        self._exp_slider.setValue(15000)
        exp_row.addWidget(self._exp_slider, 1)
        exp_row.addWidget(self._exp_spin)
        exp_box = QWidget()
        exp_box.setLayout(exp_row)
        form.addRow("曝光时间", exp_box)

        # 2) 增益控制（手动 / 单次自动 / 连续自动 + 滑块 + 数值）
        self._gain_mode_combo = QComboBox()
        self._gain_mode_combo.addItem("手动增益（Off）", "Off")
        self._gain_mode_combo.addItem("单次自动增益（Once）", "Once")
        self._gain_mode_combo.addItem("连续自动增益（Continuous）", "Continuous")
        form.addRow("增益模式", self._gain_mode_combo)

        gain_row = QHBoxLayout()
        gain_row.setSpacing(8)
        self._gain_slider = QSlider(Qt.Orientation.Horizontal)
        self._gain_slider.setRange(0, 240)  # 0.0 ~ 24.0 dB (x10)
        self._gain_spin = QDoubleSpinBox()
        self._gain_spin.setRange(0.0, 24.0)
        self._gain_spin.setSingleStep(0.5)
        self._gain_spin.setDecimals(2)
        self._gain_spin.setSuffix(" dB")
        self._gain_spin.setValue(0.0)
        gain_row.addWidget(self._gain_slider, 1)
        gain_row.addWidget(self._gain_spin)
        gain_box = QWidget()
        gain_box.setLayout(gain_row)
        form.addRow("模拟增益", gain_box)

        # 3) 白平衡（彩色相机可用，黑白相机自动忽略）
        self._wb_mode_combo = QComboBox()
        self._wb_mode_combo.addItem("不修改", "")
        self._wb_mode_combo.addItem("关闭（Off）", "Off")
        self._wb_mode_combo.addItem("单次自动白平衡（Once）", "Once")
        self._wb_mode_combo.addItem("连续自动白平衡（Continuous）", "Continuous")
        form.addRow("白平衡", self._wb_mode_combo)

        # 4) 帧率限制
        fps_row = QHBoxLayout()
        fps_row.setSpacing(8)
        self._fps_enable_check = QCheckBox("启用帧率限制")
        self._fps_spin = QDoubleSpinBox()
        self._fps_spin.setRange(1.0, 200.0)
        self._fps_spin.setDecimals(1)
        self._fps_spin.setSuffix(" fps")
        self._fps_spin.setValue(15.0)
        self._fps_spin.setEnabled(False)
        fps_row.addWidget(self._fps_enable_check)
        fps_row.addWidget(self._fps_spin)
        fps_row.addStretch(1)
        fps_box = QWidget()
        fps_box.setLayout(fps_row)
        form.addRow("采集帧率", fps_box)

        # 5) Gamma 校正
        gamma_row = QHBoxLayout()
        gamma_row.setSpacing(8)
        self._gamma_enable_check = QCheckBox("启用 Gamma")
        self._gamma_spin = QDoubleSpinBox()
        self._gamma_spin.setRange(0.10, 4.00)
        self._gamma_spin.setSingleStep(0.05)
        self._gamma_spin.setDecimals(2)
        self._gamma_spin.setValue(0.70)
        self._gamma_spin.setEnabled(False)
        gamma_row.addWidget(self._gamma_enable_check)
        gamma_row.addWidget(self._gamma_spin)
        gamma_row.addStretch(1)
        gamma_box = QWidget()
        gamma_box.setLayout(gamma_row)
        form.addRow("Gamma", gamma_box)

        root.addLayout(form)

        # 信号联动
        self._exp_mode_combo.currentIndexChanged.connect(self._sync_control_enabled)
        self._gain_mode_combo.currentIndexChanged.connect(self._sync_control_enabled)
        self._fps_enable_check.toggled.connect(self._fps_spin.setEnabled)
        self._gamma_enable_check.toggled.connect(self._gamma_spin.setEnabled)
        self._exp_slider.valueChanged.connect(self._on_exp_slider_changed)
        self._exp_spin.valueChanged.connect(self._on_exp_spin_changed)
        self._gain_slider.valueChanged.connect(self._on_gain_slider_changed)
        self._gain_spin.valueChanged.connect(self._on_gain_spin_changed)

        self._status = QLabel("提示：点击「立即应用」将实时下发到海康相机，无需关闭窗口即可继续微调。")
        self._status.setWordWrap(True)
        self._status.setStyleSheet("font-size: 11px; color: #6e6e73;")
        root.addWidget(self._status)

        btn_row = QHBoxLayout()
        btn_refresh = QPushButton("读取当前值")
        btn_refresh.clicked.connect(self._load_current_values)
        btn_row.addWidget(btn_refresh)
        btn_row.addStretch(1)
        btn_apply = QPushButton("立即应用")
        btn_apply.setObjectName("primaryButton")
        btn_apply.clicked.connect(self._on_apply)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_apply)
        btn_row.addWidget(btn_close)
        root.addLayout(btn_row)

        self._sync_control_enabled()
        self._load_current_values()

    def _sync_control_enabled(self) -> None:
        exp_manual = self._exp_mode_combo.currentData() == "Off"
        self._exp_slider.setEnabled(exp_manual)
        self._exp_spin.setEnabled(exp_manual)
        gain_manual = self._gain_mode_combo.currentData() == "Off"
        self._gain_slider.setEnabled(gain_manual)
        self._gain_spin.setEnabled(gain_manual)

    def _on_exp_slider_changed(self, value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        self._exp_spin.setValue(float(value))
        self._syncing = False

    def _on_exp_spin_changed(self, value: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        self._exp_slider.setValue(int(min(max(value, self._exp_slider.minimum()), self._exp_slider.maximum())))
        self._syncing = False

    def _on_gain_slider_changed(self, value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        self._gain_spin.setValue(float(value) / 10.0)
        self._syncing = False

    def _on_gain_spin_changed(self, value: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        self._gain_slider.setValue(int(round(min(max(value * 10.0, 0.0), 240.0))))
        self._syncing = False

    def _load_current_values(self) -> None:
        if self._summaries_callback is None:
            return
        summaries = self._summaries_callback() or []
        if not summaries:
            self._info_label.setText("实时相机参数读取就绪。")
            return
        target = int(self._target_combo.currentData())
        idx = 0 if target < 0 else min(target, len(summaries) - 1)
        info = summaries[idx]
        model = info.get("model_name") or info.get("device_id", "")
        w, h = info.get("width"), info.get("height")
        dim_text = f" · {w}×{h}" if w and h else ""
        self._info_label.setText(f"当前读取：{model}{dim_text}")

        self._syncing = True
        if info.get("exposuretime") is not None:
            exp_val = float(info["exposuretime"])
            self._exp_spin.setValue(exp_val)
            self._exp_slider.setValue(int(min(max(exp_val, 50.0), 200_000.0)))
        if info.get("gain") is not None:
            gain_val = float(info["gain"])
            self._gain_spin.setValue(gain_val)
            self._gain_slider.setValue(int(round(min(max(gain_val * 10.0, 0.0), 240.0))))
        if info.get("acquisitionframerateenable") is not None:
            self._fps_enable_check.setChecked(bool(info["acquisitionframerateenable"]))
        if info.get("acquisitionframerate") is not None:
            self._fps_spin.setValue(float(info["acquisitionframerate"]))
        if info.get("gammaenable") is not None:
            self._gamma_enable_check.setChecked(bool(info["gammaenable"]))
        if info.get("gamma") is not None:
            self._gamma_spin.setValue(float(info["gamma"]))
        self._syncing = False

    def build_params_payload(self) -> dict:
        """收集当前对话框中用户配置的全部参数字典。"""
        payload: dict = {
            "exposure_auto": self._exp_mode_combo.currentData(),
            "exposure_us": float(self._exp_spin.value()),
            "gain_auto": self._gain_mode_combo.currentData(),
            "gain": float(self._gain_spin.value()),
            "frame_rate_enable": self._fps_enable_check.isChecked(),
            "frame_rate": float(self._fps_spin.value()),
            "gamma_enable": self._gamma_enable_check.isChecked(),
            "gamma": float(self._gamma_spin.value()),
        }
        wb = self._wb_mode_combo.currentData()
        if wb:
            payload["balance_white_auto"] = wb
        return payload

    def set_feedback(self, text: str, *, ok: bool = True) -> None:
        self._status.setText(text)
        color = "#1b7f37" if ok else "#c62828"
        self._status.setStyleSheet(f"font-size: 11px; color: {color};")

    def _on_apply(self) -> None:
        target = int(self._target_combo.currentData())
        params = self.build_params_payload()
        try:
            self._apply_callback(target, params)
            self.set_feedback("已提交参数更新，实时画面即将生效。", ok=True)
        except Exception as exc:  # noqa: BLE001
            self.set_feedback(f"参数应用失败：{exc}", ok=False)
