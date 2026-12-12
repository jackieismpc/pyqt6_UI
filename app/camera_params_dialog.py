"""实时模式工业相机参数（曝光/增益）在线调节对话框。"""

from __future__ import annotations

from typing import Callable, Optional

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class CameraParamsDialog(QDialog):
    """在实时预览期间在线调节海康 MVS 相机曝光时间与增益。"""

    def __init__(
        self,
        camera_ids: list[str],
        apply_callback: Callable[[int, dict], None],
        initial_values: Optional[dict] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("实时相机参数调节")
        self.setMinimumWidth(420)
        self.setStyleSheet("background-color: #f5f5f7;")

        self._camera_ids = list(camera_ids)
        self._apply_callback = apply_callback

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(14)

        title = QLabel("工业相机实时参数（曝光 / 增益）")
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #1d1d1f;")
        root.addWidget(title)

        desc = QLabel(
            "针对透明晶体拍摄场景，可直接关闭自动曝光并锁定固定曝光/增益，"
            "避免切回 MVS Viewer 导致相机占用冲突。"
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("font-size: 12px; color: #6e6e73;")
        root.addWidget(desc)

        form = QFormLayout()
        form.setSpacing(12)

        self._target_combo = QComboBox()
        if len(self._camera_ids) >= 2:
            self._target_combo.addItem("同步应用到双相机（A + B）", -1)
        for idx, cid in enumerate(self._camera_ids):
            tag = "相机 A" if idx == 0 else "相机 B"
            self._target_combo.addItem(f"{tag} ({cid})", idx)
        form.addRow("目标相机", self._target_combo)

        vals = initial_values or {}
        self._auto_exp_check = QCheckBox("自动曝光（Continuous）")
        self._auto_exp_check.setChecked(False)
        form.addRow("曝光模式", self._auto_exp_check)

        self._exp_spin = QDoubleSpinBox()
        self._exp_spin.setRange(50.0, 1_000_000.0)
        self._exp_spin.setSingleStep(500.0)
        self._exp_spin.setDecimals(1)
        self._exp_spin.setSuffix(" μs")
        self._exp_spin.setValue(float(vals.get("exposuretime", 15000.0)))
        form.addRow("曝光时间", self._exp_spin)

        self._auto_gain_check = QCheckBox("自动增益（Continuous）")
        self._auto_gain_check.setChecked(False)
        form.addRow("增益模式", self._auto_gain_check)

        self._gain_spin = QDoubleSpinBox()
        self._gain_spin.setRange(0.0, 24.0)
        self._gain_spin.setSingleStep(0.5)
        self._gain_spin.setDecimals(2)
        self._gain_spin.setSuffix(" dB")
        self._gain_spin.setValue(float(vals.get("gain", 0.0)))
        form.addRow("增益", self._gain_spin)

        self._auto_exp_check.toggled.connect(lambda c: self._exp_spin.setEnabled(not c))
        self._auto_gain_check.toggled.connect(lambda c: self._gain_spin.setEnabled(not c))

        root.addLayout(form)

        self._status = QLabel("提示：仅对海康 MVS 工业相机生效；修改后立即作用于实时预览。")
        self._status.setWordWrap(True)
        self._status.setStyleSheet("font-size: 11px; color: #6e6e73;")
        root.addWidget(self._status)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_apply = QPushButton("立即应用")
        btn_apply.setObjectName("primaryButton")
        btn_apply.clicked.connect(self._on_apply)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_apply)
        btn_row.addWidget(btn_close)
        root.addLayout(btn_row)

    def _on_apply(self) -> None:
        target = int(self._target_combo.currentData())
        params = {
            "auto_exposure": self._auto_exp_check.isChecked(),
            "exposure_us": float(self._exp_spin.value()),
            "auto_gain": self._auto_gain_check.isChecked(),
            "gain": float(self._gain_spin.value()),
        }
        try:
            self._apply_callback(target, params)
            self._status.setText("已提交参数更新，实时画面即将生效。")
            self._status.setStyleSheet("font-size: 11px; color: #1b7f37;")
        except Exception as exc:  # noqa: BLE001
            self._status.setText(f"参数应用失败：{exc}")
            self._status.setStyleSheet("font-size: 11px; color: #c62828;")
