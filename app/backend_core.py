"""纯 Python 后端核心层（不依赖 PyQt）。

Qt 前端（app/backend_interface.py）与 Web 前端（web/）共用这一层：结果目录加载、
公制换算、Stage1 编排、实时增量会话。Qt 适配层只负责线程/信号等 UI 侧差异。
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2

from .camera_config import CameraConfig
from .models import FrameResult, Stage1Result

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _PROJECT_ROOT / "backend"


def _imwrite_safe(path: str, image) -> bool:
    """跨平台安全保存图片，支持非 ASCII 路径。"""
    try:
        extension = Path(path).suffix or ".png"
        ok, encoded = cv2.imencode(extension, image)
        if not ok:
            return False
        Path(path).write_bytes(encoded.tobytes())
        return True
    except (OSError, cv2.error):
        logger.exception("保存图片失败: %s", path)
        return False


def _ensure_backend_importable() -> None:
    """把 backend 源码目录加入导入路径，并保持推理离线。"""
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["ULTRALYTICS_OFFLINE"] = "1"
    backend_string = str(_BACKEND_DIR)
    if backend_string not in sys.path:
        sys.path.insert(0, backend_string)


class BackendCore:
    """前端（Qt/Web 共用）使用的后端门面。"""

    RESULTS_DIR = _PROJECT_ROOT / "data" / "results"

    def __init__(self, camera_config: CameraConfig | None = None) -> None:
        self._session = None
        self._camera_config = camera_config or CameraConfig()
        self._camera_params = None
        self._realtime_previous_length_cm: float | None = None
        self._realtime_pair_mode = False
        self._temporary_output_dirs: set[Path] = set()

    @staticmethod
    def _load_backend_camera_parameters(parameter_path: str | None = None):
        _ensure_backend_importable()
        from crystalvol.camera_parameters import load_camera_parameters  # noqa: WPS433

        try:
            return load_camera_parameters(parameter_path)
        except Exception:
            if parameter_path:
                raise
            logger.exception("项目相机参数加载失败，回退到后端内置默认参数")
            from crystalvol.camera_parameters import DEFAULT_PARAMETERS_PATH  # noqa: WPS433
            return load_camera_parameters(DEFAULT_PARAMETERS_PATH)

    def camera_parameter_summary(self) -> dict:
        """返回启动配置所需摘要，不加载 Torch、SAM2 或其他重模型。"""
        _ensure_backend_importable()
        from crystalvol.camera_parameters import camera_parameters_summary  # noqa: WPS433

        params = self._load_backend_camera_parameters(self._camera_config.parameter_path)
        self._camera_params = params
        return camera_parameters_summary(params)

    def _compute_metric(
        self,
        aggregate_geometry: dict,
        previous_length_cm: float | None = None,
        image_size: tuple[int, int] | None = None,
    ) -> dict | None:
        if not aggregate_geometry or not aggregate_geometry.get("length_px"):
            return None
        if self._camera_params is None:
            self._camera_params = self._load_backend_camera_parameters(
                self._camera_config.parameter_path
            )

        _ensure_backend_importable()
        from crystalvol.calibration import (  # noqa: WPS433
            apply_scale_anchor_correction,
            apply_growth_constraints,
            pinhole_pixel_to_cm,
        )

        try:
            metric = pinhole_pixel_to_cm(
                aggregate_geometry,
                self._camera_params,
                self._camera_config.extrinsic_index,
                image_size=image_size,
            )
        except (IndexError, RuntimeError, ValueError) as exc:
            logger.warning("无法完成公制换算: %s", exc)
            return None
        if not metric:
            return None
        if self._camera_config.scale_anchor_value is not None:
            metric = apply_scale_anchor_correction(
                metric,
                self._camera_config.scale_anchor_edge,
                self._camera_config.scale_anchor_value,
            )
        return apply_growth_constraints(metric, previous_length_cm)

    @staticmethod
    def check_disk_space(
        target_dir: Path,
        *,
        min_free_mb: float = 100.0,
        warn_free_mb: float = 512.0,
    ) -> float:
        """检查目标目录所在磁盘剩余空间（MB）。低于下限时抛友好错误，避免写入中途崩溃。"""
        probe = target_dir
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            free_mb = shutil.disk_usage(probe).free / (1024.0 * 1024.0)
        except OSError:
            return float("inf")
        if free_mb < float(min_free_mb):
            raise RuntimeError(
                f"磁盘剩余空间不足（当前仅剩 {free_mb:.0f} MB，至少需要 {min_free_mb:.0f} MB）。\n"
                "请清理磁盘或取消勾选「保存结果」后再试。"
            )
        if free_mb < float(warn_free_mb):
            logger.warning("磁盘剩余空间偏低：%.0f MB（目录 %s）", free_mb, probe)
        return free_mb

    def _make_output_dir(self, save: bool, prefix: str) -> str:
        if save:
            self.check_disk_space(self.RESULTS_DIR)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            output = self.RESULTS_DIR / stamp
            if output.exists():
                output = self.RESULTS_DIR / f"{stamp}-{datetime.now().strftime('%f')[:3]}"
            output.mkdir(parents=True, exist_ok=True)
            return str(output)
        temp_root = Path(tempfile.gettempdir())
        self.check_disk_space(temp_root)
        path = Path(tempfile.mkdtemp(prefix=prefix))
        self._temporary_output_dirs.add(path)
        return str(path)

    def _cleanup_temporary_outputs(self) -> None:
        """清理本适配层创建的临时产物，避免长时间运行占满系统磁盘。"""
        paths = list(self._temporary_output_dirs)
        self._temporary_output_dirs.clear()
        for path in paths:
            try:
                shutil.rmtree(path)
            except FileNotFoundError:
                continue
            except OSError:
                logger.warning("临时结果目录清理失败: %s", path, exc_info=True)

    def update_camera_config(self, camera_config: CameraConfig) -> None:
        """运行时更新相机配置（免重启切换单/双目、外参或尺度锚点）。"""
        self._camera_config = camera_config
        self._camera_params = None

    @property
    def camera_config(self) -> CameraConfig:
        return self._camera_config

    def _build_image_paths(self, base_dir: Path, name: str) -> dict:
        stereo_path = None
        for suffix in ("_left", "_right"):
            if name.endswith(suffix):
                prefix = name[: -len(suffix)]
                cand = base_dir / "debug" / f"{prefix}_stereo.png"
                if cand.exists():
                    stereo_path = cand
                    break
        candidates = {
            "raw": base_dir / "inputs" / f"{name}.png",
            "enhanced": base_dir / "enhanced" / f"{name}_enhanced.png",
            "edges": base_dir / "edges" / f"{name}_edge.png",
            "mask": base_dir / "masks" / f"{name}_mask.png",
            "overlay": base_dir / "overlays" / f"{name}_overlay.png",
            "contour": base_dir / "contours" / f"{name}_wireframe.png",
            "stereo": stereo_path,
        }
        return {
            key: (str(path) if path is not None and path.exists() else None)
            for key, path in candidates.items()
        }

    def _load_result_dir(self, base_dir: Path, data: Optional[dict] = None) -> Stage1Result:
        base_dir = Path(base_dir)
        if data is None:
            with (base_dir / "stage1_result.json").open("r", encoding="utf-8") as handle:
                data = json.load(handle)

        frames = []
        for frame_data in data.get("frames", []):
            name = frame_data["name"]
            geometry_px = frame_data.get("geometry_px", {})
            frames.append(
                FrameResult(
                    name=name,
                    backend=frame_data.get("backend", ""),
                    fit_ready=frame_data.get("fit_ready", False),
                    visible_ratio=frame_data.get("visible_ratio", 0.0),
                    coverage_ratio=frame_data.get("coverage_ratio", 0.0),
                    volume_px3=geometry_px.get("volume_px3", 0.0),
                    geometry=geometry_px,
                    warnings=frame_data.get("warnings", []),
                    images=self._build_image_paths(base_dir, name),
                    localization_mode=frame_data.get("localization_mode", "auto"),
                    roi_bbox=tuple(frame_data["roi_bbox"])
                    if isinstance(frame_data.get("roi_bbox"), (list, tuple)) else None,
                    roi_anchor_bbox=tuple(frame_data["roi_anchor_bbox"])
                    if isinstance(frame_data.get("roi_anchor_bbox"), (list, tuple)) else None,
                    roi_search_bbox=tuple(frame_data["roi_search_bbox"])
                    if isinstance(frame_data.get("roi_search_bbox"), (list, tuple)) else None,
                    camera_id=str(frame_data.get("camera_id", "default")),
                )
            )

        aggregate_geometry = data.get("geometry_px", {})
        raw_size = data.get("processing_image_size")
        processing_image_size = None
        if isinstance(raw_size, (list, tuple)) and len(raw_size) == 2:
            try:
                width, height = int(raw_size[0]), int(raw_size[1])
                if width > 0 and height > 0:
                    processing_image_size = (width, height)
            except (TypeError, ValueError):
                processing_image_size = None
        preview_path = base_dir / "geometry" / "standard_geometry_pixel_preview.png"
        return Stage1Result(
            input=data.get("input", ""),
            frame_count=data.get("frame_count", 0),
            fit_ready_count=data.get("fit_ready_count", 0),
            edge_backend=data.get("edge_backend", ""),
            consensus_frames=data.get("consensus_frames", []),
            consensus_frame_count=data.get("consensus_frame_count", 0),
            representative_frame=data.get("representative_frame", ""),
            aggregate_volume_px3=aggregate_geometry.get("volume_px3", 0.0),
            aggregate_geometry=aggregate_geometry,
            metric=data.get("metric"),
            geometry_preview=str(preview_path) if preview_path.exists() else None,
            frames=frames,
            processing_image_size=processing_image_size,
            output_dir=str(base_dir),
        )

    def run(
        self,
        input_path: Optional[str],
        input_type: str,
        options: Optional[dict] = None,
        progress_callback=None,
        should_cancel=None,
    ) -> Stage1Result:
        """执行一次视频或图片目录推理；调用方必须在后台线程中运行。

        progress_callback: 每处理一帧调用（参数为已处理帧数），供 Web 轮询进度。
        should_cancel:     返回 True 时任务安全中断（抛 Stage1Cancelled）。
        """
        if not input_path:
            raise ValueError("input_path 为空：请先选择视频文件或图片目录。")
        _ensure_backend_importable()
        from crystalvol.config import Stage1Config  # noqa: WPS433
        from crystalvol.stage1 import run_stage1  # noqa: WPS433

        options = options or {}
        self._cleanup_temporary_outputs()
        output_dir = self._make_output_dir(bool(options.get("save")), "crystalvol_ui_")
        config = Stage1Config(
            input_path=str(input_path),
            output_dir=output_dir,
            clean_output=True,
            camera_parameters=self._camera_config.parameter_path,
            undistort=True,
        )
        if input_type == "video" and "num_frames" in options:
            config.num_frames = int(options["num_frames"])
        if options.get("device"):
            config.device = str(options["device"])

        # UI 的首帧预选以归一化坐标传入，避免输入缩放后像素坐标失效。
        # 仅在明确启用且框有效时打开硬锚定模式；未启用时保持原有自动定位行为。
        preselection = options.get("preselection")
        if isinstance(preselection, dict) and preselection.get("enabled"):
            roi = preselection.get("roi_norm")
            if isinstance(roi, (list, tuple)) and len(roi) == 4:
                config.localize.preselection_roi = tuple(float(value) for value in roi)
                point = preselection.get("point_norm")
                if isinstance(point, (list, tuple)) and len(point) == 2:
                    config.localize.preselection_point = tuple(float(value) for value in point)
                config.localize.preselection_enabled = True
                # 图片目录默认逐图独立定位；有首帧锚点时必须启用跨图跟踪。
                config.localize.tracking_force = True
                if "search_margin" in preselection:
                    config.localize.preselection_search_margin = max(
                        float(preselection["search_margin"]), 0.0
                    )
                if "max_jump_ratio" in preselection:
                    config.localize.preselection_max_jump_ratio = max(
                        float(preselection["max_jump_ratio"]), 1e-3
                    )

        summary = run_stage1(
            config,
            progress_callback=progress_callback,
            should_cancel=should_cancel,
        )
        result = self._load_result_dir(Path(summary["output_dir"]), data=summary)
        metric = self._compute_metric(
            result.aggregate_geometry, image_size=result.processing_image_size
        )
        if metric:
            result.metric = metric
            self._refresh_geometry_preview_with_metric(result, metric)
        return result

    def run_stereo(
        self,
        left_path: str,
        right_path: str,
        input_type: str,
        options: Optional[dict] = None,
        progress_callback=None,
        should_cancel=None,
    ) -> Stage1Result:
        """执行离线双目批处理推理（左右图片目录或左右视频）。"""
        if not left_path or not right_path:
            raise ValueError("双目离线推理需要同时提供左、右相机输入路径。")
        _ensure_backend_importable()
        from crystalvol.calibration import (  # noqa: WPS433
            apply_growth_constraints,
            apply_scale_anchor_correction,
        )
        from crystalvol.config import Stage1Config  # noqa: WPS433
        from crystalvol.stereo import run_stereo_batch  # noqa: WPS433

        options = options or {}
        self._cleanup_temporary_outputs()
        output_dir = self._make_output_dir(bool(options.get("save")), "crystalvol_stereo_")
        base_cfg = Stage1Config(
            input_path=str(left_path),
            output_dir=output_dir,
            clean_output=True,
        )
        if input_type == "video" and "num_frames" in options:
            base_cfg.num_frames = int(options["num_frames"])
        if options.get("device"):
            base_cfg.device = str(options["device"])

        summary = run_stereo_batch(
            str(left_path),
            str(right_path),
            self._camera_config.stereo_parameter_path,
            output_dir=output_dir,
            base_cfg=base_cfg,
            clean_output=True,
            progress_callback=progress_callback,
            should_cancel=should_cancel,
        )
        result = self._load_result_dir(Path(summary["output_dir"]), data=summary)
        metric = summary.get("metric")
        if isinstance(metric, dict) and metric.get("volume") is not None:
            if self._camera_config.scale_anchor_value is not None:
                metric = apply_scale_anchor_correction(
                    metric,
                    self._camera_config.scale_anchor_edge,
                    self._camera_config.scale_anchor_value,
                )
            result.metric = apply_growth_constraints(metric)
        return result

    def load_first_input_frame(
        self,
        input_path: str,
        input_type: str,
        max_input_side: int = 2304,
    ) -> dict:
        """读取批处理输入的第一帧，供 UI 首帧预选使用。

        该方法只做解码、统一缩放和可用时的去畸变，不加载 SAM2/边缘模型，
        因此可以在主线程中快速完成；返回的图像坐标与 stage1 的处理坐标一致。
        """
        if not input_path:
            raise ValueError("input_path 为空：无法读取首帧。")
        _ensure_backend_importable()
        from crystalvol.io import iter_inputs  # noqa: WPS433
        from crystalvol.camera_parameters import (  # noqa: WPS433
            load_camera_calibration,
            undistort_image_for_calibration,
        )

        frame = next(iter_inputs(str(input_path), num_frames=1, max_input_side=max_input_side))
        image = frame.image_bgr
        if image is None:
            raise RuntimeError("首帧图像为空，无法进行预选。")

        # stage1 的去畸变失败时会保留原图继续处理；这里采用相同的容错策略，
        # 不能因为预览阶段缺少标定文件而阻断用户框选。
        if self._camera_config.parameter_path:
            try:
                calibration = load_camera_calibration(self._camera_config.parameter_path)
                image = undistort_image_for_calibration(image, calibration)
            except Exception:
                logger.debug("首帧预选去畸变跳过", exc_info=True)

        height, width = image.shape[:2]
        return {
            "name": frame.name,
            "image_bgr": image,
            "image_size": (int(width), int(height)),
        }

    @staticmethod
    def _resolve_parameter_reference(reference: str | None, base_dir: Path | None = None) -> str | None:
        if not reference:
            return None
        path = Path(reference).expanduser()
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        return str(path.resolve())

    def _dual_parameter_paths(self) -> tuple[str | None, str | None]:
        """解析双相机左右内参；优先使用配置，其次读取双目标定文件引用。"""
        left = self._camera_config.left_parameter_path
        right = self._camera_config.right_parameter_path
        stereo_path = self._camera_config.stereo_parameter_path
        default_stereo = _PROJECT_ROOT / "params" / "stereo_camera_parameters.json"
        if not stereo_path and default_stereo.is_file():
            stereo_path = str(default_stereo)
        if stereo_path and Path(stereo_path).is_file():
            try:
                payload = json.loads(Path(stereo_path).read_text(encoding="utf-8"))
                stereo = payload.get("stereo", {})
                base = Path(stereo_path).expanduser().resolve().parent
                left = left or self._resolve_parameter_reference(stereo.get("left_parameters"), base)
                right = right or self._resolve_parameter_reference(stereo.get("right_parameters"), base)
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("读取双目标定文件引用失败：%s", exc)

        project_params = _PROJECT_ROOT / "params"
        left = left or (str(project_params / "camera_parameters_left.json")
                        if (project_params / "camera_parameters_left.json").is_file() else None)
        right = right or (str(project_params / "camera_parameters_right.json")
                          if (project_params / "camera_parameters_right.json").is_file() else None)
        return left, right

    def start_realtime_session(
        self,
        save: bool = False,
        camera_ids: list[str] | None = None,
    ) -> None:
        _ensure_backend_importable()
        from crystalvol.config import Stage1Config  # noqa: WPS433
        from crystalvol.session import Stage1Session  # noqa: WPS433

        self._cleanup_temporary_outputs()
        output_dir = self._make_output_dir(save, "crystalvol_rt_")
        ids = list(camera_ids or [])
        self._camera_params = None
        self._realtime_pair_mode = len(ids) >= 2
        camera_calibrations = {}
        stereo_parameters = None
        if len(ids) >= 2:
            # 优先加载完整双目标定参数（含 R/T），用于真正的双目 3D 三角化与反投影重建
            try:
                from crystalvol.camera_parameters import load_stereo_parameters  # noqa: WPS433

                stereo_parameters = load_stereo_parameters(self._camera_config.stereo_parameter_path)
                self._camera_params = stereo_parameters.left
                logger.info(
                    "实时双相机模式已加载双目标定参数：%s（基线 %.1f mm，夹角 %.1f°）",
                    stereo_parameters.source_path,
                    stereo_parameters.baseline_m * 1000.0,
                    stereo_parameters.convergence_angle_deg,
                )
            except Exception as exc:
                logger.info("未加载到双目标定 R/T（%s），将退回左右内参独立去畸变模式", exc)
            left_path, right_path = self._dual_parameter_paths()
            for camera_id, path in ((ids[0], left_path), (ids[1], right_path)):
                if path:
                    try:
                        camera_calibrations[camera_id] = self._load_backend_camera_parameters(path)
                    except Exception as exc:
                        logger.warning("双相机 %s 内参加载失败，将跳过去畸变：%s", camera_id, exc)
            if self._camera_params is None and ids[0] in camera_calibrations:
                self._camera_params = camera_calibrations[ids[0]]
        elif self._camera_config.parameter_path:
            try:
                camera_calibrations[ids[0] if ids else "default"] = self._load_backend_camera_parameters(
                    self._camera_config.parameter_path
                )
                self._camera_params = next(iter(camera_calibrations.values()))
            except Exception:
                logger.warning("单相机实时内参加载失败，将跳过去畸变", exc_info=True)

        session_config = Stage1Config(
            input_path="realtime://camera",
            output_dir=output_dir,
            clean_output=True,
            # 双相机由 camera_calibrations / stereo_parameters 分发；避免把左内参误用于右图。
            camera_parameters=(self._camera_config.parameter_path if not self._realtime_pair_mode else None),
            undistort=True,
        )
        self._session = Stage1Session(
            output_dir=output_dir,
            cfg=session_config,
            clean=True,
            camera_calibrations=camera_calibrations,
            stereo_parameters=stereo_parameters,
        )
        self._realtime_previous_length_cm = None

    def add_realtime_photo(self, image_bgr, camera_id: str = "default") -> Stage1Result:
        if self._session is None:
            self.start_realtime_session(camera_ids=[camera_id])
        summary = self._session.add_frame(image_bgr, camera_id=camera_id)
        return self._result_from_realtime_summary(summary)

    def add_realtime_pair(
        self,
        left_bgr,
        right_bgr,
        left_camera_id: str = "left",
        right_camera_id: str = "right",
    ) -> Stage1Result:
        if self._session is None:
            self.start_realtime_session(camera_ids=[left_camera_id, right_camera_id])
        summary = self._session.add_pair(
            left_bgr,
            right_bgr,
            left_camera_id=left_camera_id,
            right_camera_id=right_camera_id,
        )
        return self._result_from_realtime_summary(summary)

    def _result_from_realtime_summary(self, summary: dict) -> Stage1Result:
        result = self._load_result_dir(Path(summary["output_dir"]), data=summary)
        # 双目 3D 模式下 session 已直接产出公制体积（scale_info.method == "stereo_3d"）；
        # 保留该公制结果并叠加可选尺度锚点与实时生长约束，不再被单目针孔覆盖。
        existing_metric = summary.get("metric")
        is_stereo_metric = (
            isinstance(existing_metric, dict)
            and isinstance(existing_metric.get("scale_info"), dict)
            and existing_metric["scale_info"].get("method") == "stereo_3d"
        )
        if is_stereo_metric:
            _ensure_backend_importable()
            from crystalvol.calibration import (  # noqa: WPS433
                apply_growth_constraints,
                apply_scale_anchor_correction,
            )

            metric = dict(existing_metric)
            if self._camera_config.scale_anchor_value is not None:
                metric = apply_scale_anchor_correction(
                    metric,
                    self._camera_config.scale_anchor_edge,
                    self._camera_config.scale_anchor_value,
                )
            metric = apply_growth_constraints(metric, self._realtime_previous_length_cm)
        else:
            metric = self._compute_metric(
                result.aggregate_geometry,
                previous_length_cm=self._realtime_previous_length_cm,
                image_size=result.processing_image_size,
            )
        if metric:
            result.metric = metric
            if not is_stereo_metric:
                self._refresh_geometry_preview_with_metric(result, metric)
            constraints = metric.get("physical_constraints", {})
            if constraints.get("accepted_for_growth"):
                self._realtime_previous_length_cm = float(
                    metric["dimensions_cm"]["length"]
                )
        return result

    @staticmethod
    def _refresh_geometry_preview_with_metric(result: Stage1Result, metric: dict) -> None:
        """当单目推算出公制尺寸后，用真实 cm / cm³ 重绘 3D 预览图。"""
        if not result.geometry_preview or not result.aggregate_geometry:
            return
        try:
            _ensure_backend_importable()
            from crystalvol.io import _imwrite  # noqa: WPS433
            from crystalvol.visualize import render_geometry_preview  # noqa: WPS433

            preview_img = render_geometry_preview(result.aggregate_geometry, metric=metric)
            _imwrite(Path(result.geometry_preview), preview_img)
        except Exception:
            logger.debug("公制 3D 预览图重绘失败（保留原预览）", exc_info=True)

    def realtime_count(self) -> int:
        if self._session is None:
            return 0
        return self._session.pair_count if self._realtime_pair_mode else self._session.count

    def end_realtime_session(self) -> None:
        if self._session is not None:
            close = getattr(self._session, "close", None)
            if close is not None:
                close()
        self._session = None
        self._realtime_previous_length_cm = None
        self._realtime_pair_mode = False

    def close(self, *, release_models: bool = True) -> None:
        """应用退出或任务结束时释放实时会话和未保存的临时产物。

        release_models=False 时保留进程内 SAM2 / PiDiNet 模型缓存，供 Web 连续请求复用。
        """
        self.end_realtime_session()
        self._cleanup_temporary_outputs()
        if not release_models:
            return
        try:
            _ensure_backend_importable()
            from crystalvol.edges import clear_deep_detector_cache  # noqa: WPS433
            from crystalvol.segmentation import clear_segmenter_cache  # noqa: WPS433
            clear_deep_detector_cache()
            clear_segmenter_cache()
        except Exception:
            logger.debug("模型缓存清理失败", exc_info=True)
