"""海康工业相机采集与普通黑白棋盘格单/双目标定子系统（集成自 hkcamera）。

所有命令统一通过 ``uv run python -m calibration <subcommand>`` 执行：
- ``list``：枚举海康 USB3 相机序列号
- ``single`` / ``stereo``：单/双相机无损 PNG 拍照采集
- ``record``：单/双相机软件触发录像
- ``calibrate``：离线单/双目普通黑白棋盘格标定，默认自动同步到 ``params/``
- ``pose``：基于已有内参更新固定或近似平均参考外参，默认自动同步到 ``params/``
- ``apply``：将任意历史 ``calibration.json`` 一键应用为软件当前标定参数
"""

from .export_app_params import (
    apply_calibration_to_app,
    convert_hkcamera_calibration,
    load_active_calibration_profile,
)

__all__ = [
    "apply_calibration_to_app",
    "convert_hkcamera_calibration",
    "load_active_calibration_profile",
]
