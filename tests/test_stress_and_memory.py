"""长期运行压力测试、内存泄漏检测（tracemalloc）、离线校验与实时相机调参回归测试。"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import tempfile
import tracemalloc
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication

from app.backend_core import _ensure_backend_importable
from app.camera_params_dialog import CameraParamsDialog
from app.controls import ControlBar
from app.hikrobot_camera import HikRobotCamera
from app.workers import _downscale_for_preview
from backend.crystalvol.camera_parameters import CameraParameters, StereoParameters
from backend.crystalvol.config import EdgeConfig, SegmentationConfig, Stage1Config
from backend.crystalvol.session import Stage1Session


def _make_synthetic_frame(width: int = 320, height: int = 240, shift_x: int = 0) -> np.ndarray:
    img = np.full((height, width, 3), 20, dtype=np.uint8)
    cx = width // 2 + shift_x
    pts = np.array([
        [cx, 45],
        [cx + 36, 85],
        [cx + 36, 185],
        [cx - 36, 185],
        [cx - 36, 85],
    ], dtype=np.int32)
    cv2.fillConvexPoly(img, pts, (210, 215, 220))
    return img


def _make_virtual_stereo_320() -> StereoParameters:
    w, h, f = 320, 240, 360.0
    K = np.array([[f, 0.0, w * 0.5], [0.0, f, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    cam_l = CameraParameters(K, D, w, h, "opencv_radtan", (), 0.2, "mem_l", {})
    cam_r = CameraParameters(K.copy(), D.copy(), w, h, "opencv_radtan", (), 0.2, "mem_r", {})
    return StereoParameters(
        left=cam_l,
        right=cam_r,
        rotation_left_to_right=np.eye(3, dtype=np.float64),
        translation_left_to_right=np.array([-100.0, 0.0, 0.0], dtype=np.float64),
        translation_unit="mm",
        reprojection_error=0.2,
        source_path="mem_stereo",
        payload={},
    )


class _MockMvsHandle:
    """模拟海康 MVS 相机底层句柄，用于无实体相机环境下验证参数下发。"""

    def __init__(self) -> None:
        self.enum_calls: dict[str, str] = {}
        self.float_calls: dict[str, float] = {}
        self.bool_calls: dict[str, bool] = {}

    def MV_CC_SetEnumValueByString(self, key: str, value: str) -> int:
        if key == "BalanceWhiteAuto":
            return 0x80000106  # 模拟黑白相机不支持白平衡，验证优雅降级
        self.enum_calls[key] = value
        return 0

    def MV_CC_SetFloatValue(self, key: str, value: float) -> int:
        self.float_calls[key] = float(value)
        return 0

    def MV_CC_SetBoolValue(self, key: str, value: bool) -> int:
        self.bool_calls[key] = bool(value)
        return 0


class StressAndMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_long_running_monocular_session_memory_is_bounded(self) -> None:
        """连续写入超过滑动窗口 2.5 倍的帧数，验证无内存泄漏且大图像缓冲全部释放。"""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Stage1Config(
                input_path="realtime://stress",
                output_dir=tmp,
                clean_output=True,
                max_session_frames=12,
                undistort=False,
                edge=EdgeConfig(backend="canny"),
                segmentation=SegmentationConfig(enable=False),
            )
            session = Stage1Session(output_dir=tmp, cfg=cfg, clean=True)
            frame = _make_synthetic_frame()

            # 预热：填满滑动窗口
            for _ in range(12):
                session.add_frame(frame)
            gc.collect()
            tracemalloc.start()
            mem_start, _ = tracemalloc.get_traced_memory()

            # 稳态压力循环：继续写入 30 帧
            for i in range(30):
                session.add_frame(_make_synthetic_frame(shift_x=(i % 5) - 2))

            gc.collect()
            mem_end, _ = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            self.assertEqual(len(session.frame_outputs), 12)
            for out in session.frame_outputs:
                self.assertIsNone(out.frame.image_bgr)
                self.assertIsNone(out.enhanced_bgr)
                self.assertIsNone(out.roi_bgr)
                self.assertIsNone(out.edge_map)
                self.assertIsNone(out.mask)
                self.assertEqual(out.roi.saliency.size, 0)

            growth_mb = (mem_end - mem_start) / (1024.0 * 1024.0)
            self.assertLess(growth_mb, 5.0, f"稳态连续运行内存增长过大: {growth_mb:.2f} MB")

            session.close()
            self.assertEqual(len(session.frame_outputs), 0)

    def test_long_running_stereo_session_window_and_memory(self) -> None:
        """连续写入 16 组双目对（超出窗口），验证双目会话窗口受控且无泄漏。"""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Stage1Config(
                input_path="realtime://stereo_stress",
                output_dir=tmp,
                clean_output=True,
                max_session_frames=10,
                undistort=False,
                edge=EdgeConfig(backend="canny"),
                segmentation=SegmentationConfig(enable=False),
            )
            stereo_params = _make_virtual_stereo_320()
            session = Stage1Session(
                output_dir=tmp, cfg=cfg, clean=True, stereo_parameters=stereo_params
            )
            left_img = _make_synthetic_frame(shift_x=18)
            right_img = _make_synthetic_frame(shift_x=-18)

            for _ in range(5):
                session.add_pair(left_img, right_img)
            gc.collect()
            tracemalloc.start()
            mem_start, _ = tracemalloc.get_traced_memory()

            for _ in range(11):
                summary = session.add_pair(left_img, right_img)

            gc.collect()
            mem_end, _ = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            self.assertEqual(len(session.frame_outputs), 10)
            self.assertEqual(len(session.stereo_pair_results), 5)
            self.assertEqual(summary["metric"]["scale_info"]["method"], "stereo_3d")
            growth_mb = (mem_end - mem_start) / (1024.0 * 1024.0)
            self.assertLess(growth_mb, 8.0, f"双目稳态连续运行内存增长过大: {growth_mb:.2f} MB")
            session.close()

    def test_preview_downscale_caps_high_res_industrial_frame(self) -> None:
        from types import SimpleNamespace
        from app.hikrobot_camera import _pixel_to_bgr

        huge = np.zeros((3000, 4000, 3), dtype=np.uint8)
        small = _downscale_for_preview(huge, max_side=640)
        self.assertLessEqual(max(small.shape[:2]), 640)
        self.assertEqual(small.shape[2], 3)

        # 验证 Mono8 大图在 _pixel_to_bgr 内部直接降采样，避免分配全尺寸 3 通道 BGR 原图
        mono_raw = np.zeros(2400 * 3200, dtype=np.uint8)
        info = SimpleNamespace(nWidth=3200, nHeight=2400, enPixelType=0x01080001)
        preview_bgr = _pixel_to_bgr(mono_raw, info, frame_len=mono_raw.size, max_side=480)
        self.assertLessEqual(max(preview_bgr.shape[:2]), 480)
        self.assertEqual(preview_bgr.shape[2], 3)

    def test_hikrobot_apply_imaging_params_and_graceful_degradation(self) -> None:
        cam = HikRobotCamera("hikrobot:TEST001")
        mock_handle = _MockMvsHandle()
        cam._camera = mock_handle  # noqa: SLF001

        applied, warnings = cam.apply_imaging_params({
            "exposure_auto": "Off",
            "exposure_us": 18000.0,
            "gain_auto": "Off",
            "gain": 4.5,
            "balance_white_auto": "Once",  # 模拟不支持节点
            "frame_rate_enable": True,
            "frame_rate": 20.0,
            "gamma_enable": True,
            "gamma": 0.65,
        })
        self.assertIn("ExposureAuto", applied)
        self.assertIn("ExposureTime", applied)
        self.assertIn("Gain", applied)
        self.assertIn("AcquisitionFrameRate", applied)
        self.assertIn("Gamma", applied)
        self.assertEqual(mock_handle.float_calls["ExposureTime"], 18000.0)
        self.assertEqual(mock_handle.float_calls["Gain"], 4.5)
        self.assertTrue(mock_handle.bool_calls["AcquisitionFrameRateEnable"])
        self.assertTrue(any("BalanceWhiteAuto" in w for w in warnings))

    def test_camera_params_button_only_visible_in_realtime_mode(self) -> None:
        bar = ControlBar()
        self.assertTrue(bar.btn_camera_params.isHidden())
        bar.set_realtime_active(True)
        self.assertFalse(bar.btn_camera_params.isHidden())
        bar.set_realtime_active(False)
        self.assertTrue(bar.btn_camera_params.isHidden())
        bar.close()

    def test_camera_params_dialog_reads_summary_and_submits_payload(self) -> None:
        submitted: list[tuple[int, dict]] = []
        summaries = [{
            "device_id": "hikrobot:DA8434226",
            "model_name": "MV-CH250-90UM",
            "width": 5120,
            "height": 5120,
            "exposuretime": 22000.0,
            "gain": 3.5,
            "acquisitionframerateenable": True,
            "acquisitionframerate": 12.0,
            "gammaenable": True,
            "gamma": 0.75,
        }]
        dlg = CameraParamsDialog(
            camera_ids=["hikrobot:DA8434226", "hikrobot:DA8434222"],
            apply_callback=lambda idx, p: submitted.append((idx, p)),
            summaries_callback=lambda: summaries,
        )
        payload = dlg.build_params_payload()
        self.assertAlmostEqual(payload["exposure_us"], 22000.0, places=1)
        self.assertAlmostEqual(payload["gain"], 3.5, places=2)
        self.assertTrue(payload["frame_rate_enable"])
        self.assertAlmostEqual(payload["frame_rate"], 12.0, places=1)
        self.assertTrue(payload["gamma_enable"])
        self.assertAlmostEqual(payload["gamma"], 0.75, places=2)
        dlg._on_apply()  # noqa: SLF001
        self.assertEqual(len(submitted), 1)
        self.assertEqual(submitted[0][0], -1)  # 默认双相机同步应用
        dlg.close()

    def test_offline_environment_flags_enforced(self) -> None:
        _ensure_backend_importable()
        for key in (
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_DATASETS_OFFLINE",
            "HF_HUB_DISABLE_TELEMETRY",
            "WANDB_DISABLED",
            "WANDB_MODE",
            "ULTRALYTICS_OFFLINE",
        ):
            self.assertTrue(bool(os.environ.get(key)), f"离线环境变量未设置: {key}")

    def test_rotating_log_and_crash_hook_prevent_silent_exit(self) -> None:
        from app.logging_setup import install_exception_hooks, setup_logging

        with tempfile.TemporaryDirectory() as tmp:
            log_file = setup_logging(Path(tmp) / "test.log")
            self.assertTrue(log_file.parent.is_dir())
            captured: list[tuple[str, str]] = []
            install_exception_hooks(
                on_gui_error=lambda title, detail: captured.append((title, detail)),
                log_path=log_file,
            )
            import sys
            try:
                raise ValueError("simulated_user_error")
            except ValueError as exc:
                sys.excepthook(type(exc), exc, exc.__traceback__)
            self.assertEqual(len(captured), 1)
            self.assertIn("simulated_user_error", captured[0][1])

    def test_disk_space_guard_raises_friendly_error_when_below_limit(self) -> None:
        from pathlib import Path
        from app.backend_core import BackendCore

        with tempfile.TemporaryDirectory() as tmp:
            # 正常剩余空间校验应返回正值 MB
            free_mb = BackendCore.check_disk_space(Path(tmp), min_free_mb=1.0)
            self.assertGreater(free_mb, 1.0)
            # 当要求极端大空间时应抛出清晰中文提示
            with self.assertRaises(RuntimeError) as ctx:
                BackendCore.check_disk_space(Path(tmp), min_free_mb=1e12)
            self.assertIn("磁盘剩余空间不足", str(ctx.exception))

    def test_segmenter_cache_reuses_instance_and_clears_cleanly(self) -> None:
        _ensure_backend_importable()
        from crystalvol.config import SegmentationConfig as BackendSegConfig
        from crystalvol.segmentation import clear_segmenter_cache, get_cached_segmenter
        from app.backend_core import BackendCore

        clear_segmenter_cache()
        cfg = BackendSegConfig(enable=True, device="cpu")
        seg1 = get_cached_segmenter(cfg)
        seg2 = get_cached_segmenter(cfg)
        self.assertIs(seg1, seg2)

        # release_models=False 应保留模型缓存（供 Web 连续请求复用）
        core = BackendCore()
        core.close(release_models=False)
        seg_after_soft = get_cached_segmenter(cfg)
        self.assertIs(seg1, seg_after_soft)

        # release_models=True 应彻底释放模型缓存
        core.close(release_models=True)
        seg3 = get_cached_segmenter(cfg)
        self.assertIsNot(seg1, seg3)
        clear_segmenter_cache()

    def test_web_extract_zip_rejects_zip_slip_and_task_history_is_capped(self) -> None:
        import zipfile
        from web.tasks import MAX_TASK_HISTORY, TaskManager, TaskRecord, extract_zip

        with tempfile.TemporaryDirectory() as tmp:
            bad_zip = Path(tmp) / "evil.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../escape.txt", "boom")
            with self.assertRaises(ValueError) as ctx:
                extract_zip(bad_zip)
            self.assertIn("路径穿越", str(ctx.exception))

        # 验证任务历史修剪逻辑不会无限累积
        mgr = TaskManager.__new__(TaskManager)
        mgr._tasks = {}  # noqa: SLF001
        mgr._order = []  # noqa: SLF001
        for i in range(MAX_TASK_HISTORY + 15):
            tid = f"t{i}"
            mgr._tasks[tid] = TaskRecord(id=tid, input_type="dir", input_label="/tmp", status="done")  # noqa: SLF001
            mgr._order.append(tid)  # noqa: SLF001
        mgr._prune_history_locked()  # noqa: SLF001
        self.assertEqual(len(mgr._order), MAX_TASK_HISTORY)  # noqa: SLF001
        self.assertEqual(len(mgr._tasks), MAX_TASK_HISTORY)  # noqa: SLF001


if __name__ == "__main__":
    unittest.main()
