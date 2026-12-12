"""海康 MVS SDK 路径设置与诊断对话框（PyQt6）。"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .sdk_config import (
    LOCAL_SETTINGS_PATH,
    MVSSdkStatus,
    apply_and_save_mvs_sdk_path,
    load_saved_mvs_sdk_path,
    resolve_mvs_sdk_status,
    setup_mvs_runtime,
)


def format_sdk_status_text(status: MVSSdkStatus) -> str:
    """生成人类可读的简短状态摘要。"""
    source_labels = {
        "runtime": "当前指定",
        "env": "环境变量",
        "local_settings": "本地配置",
        "auto_detect": "自动搜索",
        "none": "未找到",
    }
    src = source_labels.get(status.source, status.source)
    if status.importable:
        return f"已就绪（{src}）：{status.resolved_root}"
    if status.available:
        return f"已找到目录但模块导入失败（{src}）：{status.error}"
    return f"未就绪：{status.error}"


class SdkSettingsDialog(QDialog):
    """允许用户浏览、测试并持久化当前操作系统的海康 MVS SDK 路径。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("海康 MVS SDK 路径设置")
        self.setMinimumWidth(520)
        self.setStyleSheet("background-color: #f5f5f7;")

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        title = QLabel("海康机器人 MVS SDK 路径配置")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #1d1d1f;")
        root.addWidget(title)

        desc = QLabel(
            "程序优先在系统常用目录自动查找 MVS SDK；换机部署到其他目录时，"
            "可在此选择 SDK 根目录（如 D:\\MVS 或 /Library/MVS_SDK）或 MvImport 目录。\n"
            f"配置按操作系统分别保存在 {LOCAL_SETTINGS_PATH.name}（不会提交 Git）。"
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("font-size: 12px; color: #6e6e73;")
        root.addWidget(desc)

        form = QFormLayout()
        form.setSpacing(10)

        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        self._path_edit = QLineEdit()
        self._path_edit.setPlaceholderText("留空则自动搜索当前系统常用安装路径")
        saved = load_saved_mvs_sdk_path()
        if saved:
            self._path_edit.setText(saved)
        path_row.addWidget(self._path_edit, 1)

        btn_browse = QPushButton("浏览…")
        btn_browse.clicked.connect(self._browse_dir)
        path_row.addWidget(btn_browse)

        btn_clear = QPushButton("恢复自动")
        btn_clear.setToolTip("清除手动配置，恢复按当前操作系统常用路径自动搜索")
        btn_clear.clicked.connect(self._clear_path)
        path_row.addWidget(btn_clear)

        path_widget = QWidget()
        path_widget.setLayout(path_row)
        form.addRow("SDK 目录", path_widget)

        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        form.addRow("当前状态", self._status_label)

        self._detail_label = QLabel("")
        self._detail_label.setWordWrap(True)
        self._detail_label.setStyleSheet("font-size: 11px; color: #6e6e73;")
        form.addRow("解析详情", self._detail_label)

        self._camera_label = QLabel("")
        self._camera_label.setWordWrap(True)
        self._camera_label.setStyleSheet("font-size: 11px; color: #1d1d1f;")
        form.addRow("相机检测", self._camera_label)

        root.addLayout(form)

        action_row = QHBoxLayout()
        btn_test = QPushButton("测试并扫描海康相机")
        btn_test.clicked.connect(self._test_current_path)
        action_row.addWidget(btn_test)
        action_row.addStretch(1)
        root.addLayout(action_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self._last_status: MVSSdkStatus = resolve_mvs_sdk_status()
        self._refresh_status_display(self._last_status)

    def _browse_dir(self) -> None:
        current = self._path_edit.text().strip()
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择海康 MVS SDK 根目录或 MvImport 目录",
            current,
        )
        if chosen:
            self._path_edit.setText(chosen)
            self._test_current_path()

    def _clear_path(self) -> None:
        self._path_edit.clear()
        self._test_current_path()

    def _refresh_status_display(self, status: MVSSdkStatus) -> None:
        self._last_status = status
        self._status_label.setText(format_sdk_status_text(status))
        if status.importable:
            self._status_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #1b7f37;")
        elif status.available:
            self._status_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #b25000;")
        else:
            self._status_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #c62828;")

        details = [
            f"Python 绑定：{status.python_path or '未找到'}",
            f"Native 动态库：{status.library_path or '未找到（使用系统搜索路径）'}",
        ]
        self._detail_label.setText("\n".join(details))

    def _test_current_path(self) -> None:
        raw = self._path_edit.text().strip() or None
        status = setup_mvs_runtime(raw, verify_import=True)
        self._refresh_status_display(status)
        if not status.importable:
            self._camera_label.setText("SDK 尚未就绪，跳过设备枚举。")
            return
        try:
            from .hikrobot_camera import enumerate_mvs_devices

            devices = enumerate_mvs_devices()
            if not devices:
                self._camera_label.setText("SDK 加载成功，当前未检测到在线的海康相机。")
            else:
                names = [f"{d.model_name or '工业相机'} ({d.device_id})" for d in devices]
                self._camera_label.setText(f"检测到 {len(devices)} 台海康相机：" + "；".join(names))
        except Exception as exc:  # noqa: BLE001
            self._camera_label.setText(f"SDK 已导入，但枚举设备出错：{exc}")

    def _on_save(self) -> None:
        raw = self._path_edit.text().strip() or None
        self._last_status = apply_and_save_mvs_sdk_path(raw, persist=True)
        self.accept()

    @property
    def sdk_status(self) -> MVSSdkStatus:
        return self._last_status
