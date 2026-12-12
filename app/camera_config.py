"""前端运行时相机选项与自动标定参数加载。

相机内参、畸变和外参全部由后端 ``crystalvol.camera_parameters`` 读取；本模块
保存用户在启动对话框中选择的 UI 选项，并在启动时自动读取标定命令生成的最新配置，
避免每次标定后再手动选择参数文件。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class CameraConfig:
    mode: str = "monocular"
    extrinsic_index: int = 0
    scale_anchor_value: Optional[float] = None
    scale_anchor_edge: str = "length"
    parameter_path: Optional[str] = None
    left_parameter_path: Optional[str] = None
    right_parameter_path: Optional[str] = None
    stereo_parameter_path: Optional[str] = None


def load_default_camera_config(
    params_dir: str | Path | None = None,
) -> tuple[CameraConfig, dict[str, Any] | None]:
    """自动读取最新标定同步的参数配置，返回 (CameraConfig, profile_or_None)。"""
    try:
        from calibration.export_app_params import load_active_calibration_profile

        profile = load_active_calibration_profile(params_dir=params_dir)
    except Exception:
        profile = None

    if profile is not None:
        mode = "stereo" if profile.get("mode") == "stereo" else "monocular"
        return (
            CameraConfig(
                mode=mode,
                extrinsic_index=0,
                parameter_path=profile.get("parameter_path"),
                stereo_parameter_path=(
                    profile.get("stereo_parameter_path") if mode == "stereo" else None
                ),
            ),
            profile,
        )

    target_dir = (
        Path(params_dir).expanduser().resolve()
        if params_dir
        else Path(__file__).resolve().parents[1] / "params"
    )
    default_stereo = target_dir / "stereo_camera_parameters.json"
    default_mono = target_dir / "camera_parameters.json"
    if default_stereo.is_file():
        return (
            CameraConfig(
                mode="stereo",
                extrinsic_index=0,
                parameter_path=str(default_mono) if default_mono.is_file() else None,
                stereo_parameter_path=str(default_stereo),
            ),
            None,
        )
    return (
        CameraConfig(
            mode="monocular",
            extrinsic_index=0,
            parameter_path=str(default_mono) if default_mono.is_file() else None,
        ),
        None,
    )
