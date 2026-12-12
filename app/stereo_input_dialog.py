"""双目离线输入选择对话框（同时选择左/右相机图片目录或左/右视频）。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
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

_VIDEO_FILTER = "视频文件 (*.mp4 *.mov *.avi *.mkv *.m4v);;所有文件 (*)"


class StereoInputDialog(QDialog):
    """选择同步双目左/右输入的模态对话框。"""

    def __init__(
        self,
        input_type: str = "image",
        initial_left: str = "",
        initial_right: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self._input_type = input_type
        is_video = input_type == "video"
        self.setWindowTitle("选择双目视频输入" if is_video else "选择双目图片目录")
        self.setMinimumWidth(520)
        self.setStyleSheet("background-color: #f5f5f7;")

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        title = QLabel("双目 3D 离线输入" + ("（同步左右视频）" if is_video else "（同步左右图片目录）"))
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #1d1d1f;")
        root.addWidget(title)

        desc = QLabel(
            "请选择左右相机的同步输入。程序将按顺序配对左右帧，"
            "使用双目标定参数进行极线校正、3D 三角化与双视角体积重建。"
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("font-size: 12px; color: #6e6e73;")
        root.addWidget(desc)

        form = QFormLayout()
        form.setSpacing(12)

        self._left_edit = QLineEdit(initial_left)
        self._left_edit.setPlaceholderText("左相机视频文件" if is_video else "左相机图片目录")
        left_row = self._make_browse_row(self._left_edit, is_left=True)
        form.addRow("左相机输入", left_row)

        self._right_edit = QLineEdit(initial_right)
        self._right_edit.setPlaceholderText("右相机视频文件" if is_video else "右相机图片目录")
        right_row = self._make_browse_row(self._right_edit, is_left=False)
        form.addRow("右相机输入", right_row)

        root.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _make_browse_row(self, edit: QLineEdit, *, is_left: bool) -> QWidget:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(edit, 1)
        btn = QPushButton("浏览…")
        btn.clicked.connect(lambda: self._browse(edit, is_left=is_left))
        row.addWidget(btn)
        box = QWidget()
        box.setLayout(row)
        return box

    def _browse(self, edit: QLineEdit, *, is_left: bool) -> None:
        side = "左相机" if is_left else "右相机"
        start = edit.text().strip()
        if self._input_type == "video":
            path, _ = QFileDialog.getOpenFileName(self, f"选择{side}视频文件", start, _VIDEO_FILTER)
        else:
            path = QFileDialog.getExistingDirectory(self, f"选择{side}图片目录", start)
        if path:
            edit.setText(path)

    def _validate_and_accept(self) -> None:
        left = self._left_edit.text().strip()
        right = self._right_edit.text().strip()
        if not left or not right:
            QMessageBox.warning(self, "路径不完整", "请同时选择左相机与右相机输入。")
            return
        lp, rp = Path(left), Path(right)
        if not lp.exists() or not rp.exists():
            QMessageBox.warning(self, "路径不存在", "所选左/右输入路径不存在，请重新选择。")
            return
        if lp.resolve() == rp.resolve():
            QMessageBox.warning(self, "输入重复", "左右相机不能指向同一个路径，请分别选择左右视角输入。")
            return
        self.accept()

    def selected_paths(self) -> Tuple[str, str]:
        return self._left_edit.text().strip(), self._right_edit.text().strip()

    @classmethod
    def get_stereo_paths(
        cls,
        input_type: str = "image",
        initial_left: str = "",
        initial_right: str = "",
        parent=None,
    ) -> Optional[Tuple[str, str]]:
        dlg = cls(input_type, initial_left, initial_right, parent=parent)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            return dlg.selected_paths()
        return None
