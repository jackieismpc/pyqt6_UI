"""将 hkcamera 棋盘格标定结果自动转换并应用到主软件参数目录（params/）。

职责：
1. 把 ``calibration.json``（单目或双目）转换为 ``crystalvol.camera_parameters`` 所需的
   ``params/camera_parameters.json`` 与 ``params/stereo_camera_parameters.json``；
2. 更新 ``params/local_settings.json`` 中的 ``active_calibration`` 记录（保留已有 MVS SDK 路径），
   让桌面端启动时自动选中最新的单目/双目模式与标定文件，无需手动重新选择。
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARAMS_DIR = PROJECT_ROOT / "params"


def _atomic_write_json(path: Path, value: dict[str, Any]) -> Path:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def _build_camera_section(cam_data: dict[str, Any], image_size: list[int]) -> dict[str, Any]:
    width, height = int(image_size[0]), int(image_size[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"无效的标定图像尺寸: {image_size}")
    matrix = np.asarray(cam_data["K"], dtype=float).reshape(3, 3)
    dist = np.asarray(cam_data["D"], dtype=float).reshape(-1)
    return {
        "image_width": width,
        "image_height": height,
        "camera_matrix": matrix.tolist(),
        "distortion_coeffs": dist.tolist(),
        "distortion_model": "opencv_radtan",
    }


def _extract_workspace_extrinsics(payload: dict[str, Any], role: str) -> list[dict[str, Any]]:
    """提取工作参考系到相机坐标系的刚体变换（忽略平移为零的纯相机坐标系）。"""
    workspace = payload.get("workspace")
    if not isinstance(workspace, dict):
        return []
    poses = workspace.get("poses")
    if not isinstance(poses, dict):
        return []
    pose = poses.get(role)
    if not isinstance(pose, dict):
        return []
    rot = pose.get("R_camera_from_world")
    tvec = pose.get("t_camera_from_world_mm")
    if rot is None or tvec is None:
        return []
    rot_arr = np.asarray(rot, dtype=float).reshape(3, 3)
    tvec_arr = np.asarray(tvec, dtype=float).reshape(3)
    dist_mm = float(np.linalg.norm(tvec_arr))
    if not np.isfinite(dist_mm) or dist_mm <= 1e-3:
        return []
    kind = str(workspace.get("kind", "workspace"))
    return [
        {
            "id": f"hkcamera-{kind}-{role}",
            "rotation_matrix": rot_arr.tolist(),
            "translation_vector": tvec_arr.tolist(),
            "translation_unit": "mm",
            "coordinate_convention": "object_to_camera",
            "source_image": str(workspace.get("source_session") or ""),
            "distance_to_object_center": dist_mm,
            "workspace_kind": kind,
        }
    ]


def convert_hkcamera_calibration(
    payload: dict[str, Any],
    source_path: str | Path | None = None,
) -> dict[str, Any]:
    """把 hkcamera 的 calibration.json 转换为软件参数 payload。"""
    if int(payload.get("schema_version", 0)) != 1:
        raise ValueError(f"不支持的标定文件 schema_version: {payload.get('schema_version')}")
    mode = payload.get("mode")
    if mode not in ("single", "stereo"):
        raise ValueError(f"不支持的标定模式: {mode}")
    image_size = payload.get("image_size")
    if not isinstance(image_size, list) or len(image_size) != 2:
        raise ValueError("标定文件缺少有效的 image_size")
    cameras = payload.get("cameras")
    if not isinstance(cameras, dict):
        raise ValueError("标定文件缺少 cameras 字段")

    workspace_kind = (payload.get("workspace") or {}).get("kind", "camera")
    src_str = str(Path(source_path).expanduser().resolve()) if source_path else None

    if mode == "single":
        cam = cameras["camera"]
        mono_payload = {
            "schema_version": 1,
            "camera": _build_camera_section(cam, image_size),
            "extrinsics": _extract_workspace_extrinsics(payload, "camera"),
            "calibration": {
                "generator": "hkcamera_chessboard",
                "mode": "single",
                "board": payload.get("board"),
                "reprojection_error_px": float(cam["rms_px"]),
                "workspace_kind": workspace_kind,
                "source_calibration": src_str,
                "created_at": payload.get("created_at"),
            },
        }
        return {
            "mode": "monocular",
            "mono_payload": mono_payload,
            "stereo_payload": None,
            "rms_px": float(cam["rms_px"]),
            "baseline_mm": None,
            "workspace_kind": workspace_kind,
        }

    # stereo
    stereo = payload.get("stereo")
    if not isinstance(stereo, dict):
        raise ValueError("双目标定文件缺少 stereo 字段")
    left_cam = _build_camera_section(cameras["left"], image_size)
    right_cam = _build_camera_section(cameras["right"], image_size)
    left_extrinsics = _extract_workspace_extrinsics(payload, "left")

    rot_lr = np.asarray(stereo["R_right_from_left"], dtype=float).reshape(3, 3)
    t_lr = np.asarray(stereo["t_right_from_left_mm"], dtype=float).reshape(3)
    baseline_mm = float(stereo.get("baseline_mm", float(np.linalg.norm(t_lr))))
    stereo_rms = float(stereo["rms_px"])
    left_serial = str((cameras["left"].get("capture_settings") or {}).get("serial") or "")
    right_serial = str((cameras["right"].get("capture_settings") or {}).get("serial") or "")

    cal_meta = {
        "generator": "hkcamera_chessboard",
        "mode": "stereo",
        "board": payload.get("board"),
        "left_rms_px": float(cameras["left"]["rms_px"]),
        "right_rms_px": float(cameras["right"]["rms_px"]),
        "stereo_rms_px": stereo_rms,
        "baseline_mm": baseline_mm,
        "left_serial": left_serial or None,
        "right_serial": right_serial or None,
        "workspace_kind": workspace_kind,
        "source_calibration": src_str,
        "created_at": payload.get("created_at"),
    }
    stereo_payload = {
        "schema_version": 1,
        "camera": left_cam,
        "right_camera": right_cam,
        "extrinsics": left_extrinsics,
        "stereo": {
            "rotation_matrix_left_to_right": rot_lr.tolist(),
            "translation_vector_left_to_right": t_lr.tolist(),
            "translation_unit": "mm",
            "baseline_mm": baseline_mm,
            "reprojection_error_px": stereo_rms,
            "left_serial": left_serial or None,
            "right_serial": right_serial or None,
            "rectification": stereo.get("rectification"),
        },
        "calibration": cal_meta,
    }
    mono_payload = {
        "schema_version": 1,
        "camera": left_cam,
        "extrinsics": left_extrinsics,
        "calibration": {
            **cal_meta,
            "reprojection_error_px": float(cameras["left"]["rms_px"]),
            "note": "由双目标定的左相机内参与工作参考外参同步导出",
        },
    }
    return {
        "mode": "stereo",
        "mono_payload": mono_payload,
        "stereo_payload": stereo_payload,
        "rms_px": stereo_rms,
        "baseline_mm": baseline_mm,
        "left_serial": left_serial or None,
        "right_serial": right_serial or None,
        "workspace_kind": workspace_kind,
    }


def apply_calibration_to_app(
    calibration_path: str | Path,
    *,
    params_dir: str | Path | None = None,
    update_local_settings: bool = True,
) -> dict[str, Any]:
    """解析标定结果并自动写入 params/ 及本地自动加载配置。"""
    from .calibration import read_json, resolve_calibration

    resolved = resolve_calibration(calibration_path)
    raw = read_json(resolved)
    converted = convert_hkcamera_calibration(raw, source_path=resolved)

    target_dir = Path(params_dir).expanduser().resolve() if params_dir else DEFAULT_PARAMS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    mono_path = _atomic_write_json(target_dir / "camera_parameters.json", converted["mono_payload"])
    stereo_path: Path | None = None
    if converted["stereo_payload"] is not None:
        stereo_path = _atomic_write_json(
            target_dir / "stereo_camera_parameters.json",
            converted["stereo_payload"],
        )

    profile = {
        "mode": converted["mode"],
        "parameter_path": str(mono_path),
        "stereo_parameter_path": str(stereo_path) if stereo_path else None,
        "source_calibration": str(resolved),
        "rms_px": converted["rms_px"],
        "baseline_mm": converted["baseline_mm"],
        "left_serial": converted.get("left_serial"),
        "right_serial": converted.get("right_serial"),
        "workspace_kind": converted["workspace_kind"],
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }

    if update_local_settings:
        settings_path = target_dir / "local_settings.json"
        existing: dict[str, Any] = {}
        if settings_path.is_file():
            try:
                loaded = json.loads(settings_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = {}
        existing["active_calibration"] = profile
        _atomic_write_json(settings_path, existing)

    return profile


def load_active_calibration_profile(params_dir: str | Path | None = None) -> dict[str, Any] | None:
    """读取最近一次自动应用到软件的标定配置（若对应文件存在）。"""
    target_dir = Path(params_dir).expanduser().resolve() if params_dir else DEFAULT_PARAMS_DIR
    settings_path = target_dir / "local_settings.json"
    if not settings_path.is_file():
        return None
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    profile = data.get("active_calibration") if isinstance(data, dict) else None
    if not isinstance(profile, dict):
        return None
    mode = profile.get("mode")
    if mode == "stereo":
        sp = profile.get("stereo_parameter_path")
        if sp and Path(sp).is_file():
            return profile
    elif mode == "monocular":
        mp = profile.get("parameter_path")
        if mp and Path(mp).is_file():
            return profile
    return None
