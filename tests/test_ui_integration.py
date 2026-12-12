"""UI 交互与双目/单目模式集成回归测试（无头 Qt + 纯数据验证）。"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from app.backend_core import BackendCore
from app.camera_config import CameraConfig
from app.controls import ControlBar
from app.models import FrameResult, Stage1Result
from app.result_bar import ResultBar
from app.startup_dialog import StartupDialog


class UiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_startup_dialog_reloads_initial_stereo_config(self) -> None:
        init_cfg = CameraConfig(
            mode="stereo",
            extrinsic_index=0,
            scale_anchor_value=12.5,
            scale_anchor_edge="body_height",
            stereo_parameter_path="/tmp/stereo_test.json",
        )
        dlg = StartupDialog(
            parameter_summary={"extrinsics": [{"distance_m": 0.8}]},
            initial_config=init_cfg,
        )
        out = dlg.get_config()
        self.assertEqual(out.mode, "stereo")
        self.assertEqual(out.stereo_parameter_path, "/tmp/stereo_test.json")
        self.assertAlmostEqual(out.scale_anchor_value or 0.0, 12.5, places=2)
        self.assertEqual(out.scale_anchor_edge, "body_height")
        dlg.close()

    def test_control_bar_switches_monocular_and_stereo_mode_and_progress(self) -> None:
        bar = ControlBar()
        bar.set_camera_mode("stereo")
        self.assertIn("双目", bar.btn_camera_config.text())
        self.assertIn("双目", bar.btn_run.text())
        self.assertFalse(bar.btn_preselect.isVisible())

        bar.set_camera_mode("monocular")
        self.assertIn("单目", bar.btn_camera_config.text())
        self.assertEqual(bar.btn_run.text(), "选择并运行")
        self.assertFalse(hasattr(bar, "trigger_combo"))
        self.assertEqual(bar.current_trigger_mode(), "continuous")
        bar.set_realtime_active(True)
        self.assertTrue(bar.cam_b_combo.isHidden())
        bar.set_realtime_active(False)

        bar.set_busy_progress(True, done=3, total=7)
        self.assertFalse(bar.progress_bar.isHidden())
        self.assertFalse(bar.btn_cancel.isHidden())
        self.assertEqual(bar.progress_bar.value(), 3)
        bar.set_busy_progress(False)
        self.assertTrue(bar.progress_bar.isHidden())
        self.assertTrue(bar.btn_cancel.isHidden())
        bar.close()

    def test_result_bar_renders_stereo_3d_metrics_and_enables_export(self) -> None:
        bar = ResultBar()
        fr = FrameResult(
            name="pair_0001_left",
            backend="canny",
            fit_ready=True,
            visible_ratio=0.92,
            coverage_ratio=0.25,
            volume_px3=1_000_000.0,
            geometry={"length_px": 100.0, "width_px": 80.0},
            warnings=[],
            images={"stereo": "/tmp/pair_0001_stereo.png"},
        )
        res = Stage1Result(
            input="/tmp/left",
            frame_count=2,
            fit_ready_count=2,
            edge_backend="canny",
            consensus_frames=["pair_0001_left", "pair_0001_right"],
            consensus_frame_count=2,
            representative_frame="pair_0001_left",
            aggregate_volume_px3=1_000_000.0,
            aggregate_geometry={"length_px": 100.0, "width_px": 80.0},
            metric={
                "volume": 1250.5,
                "unit": "cm³",
                "dimensions_cm": {
                    "length": 10.0,
                    "width": 8.0,
                    "body_height": 14.0,
                    "pyramid_height": 5.0,
                    "total_height": 19.0,
                },
                "scale_info": {
                    "method": "stereo_3d",
                    "distance_m": 0.80,
                    "baseline_m": 0.14,
                    "convergence_angle_deg": 4.0,
                    "epipolar_error_px": 1.2,
                    "reprojection_iou": 0.91,
                },
                "stereo_metrics": {
                    "depth_source": "stereo_triangulation_with_shape_prior",
                    "volume_uncertainty_pct": 12.5,
                },
            },
            geometry_preview=None,
            frames=[fr],
            output_dir="/tmp/out",
        )
        bar.set_result(res)
        self.assertIn("1,250.5 cm³", bar.volume_label.text())
        self.assertIn("双目三角化", bar.volume_sub_label.text())
        self.assertIn("双目基线", bar.volume_label.toolTip())
        self.assertTrue(bar.btn_open_dir.isEnabled())
        self.assertTrue(bar.btn_export_csv.isEnabled())
        bar.close()

    def test_backend_core_discovers_stereo_diagnostic_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "debug").mkdir(parents=True)
            stereo_img = base / "debug" / "pair_0001_stereo.png"
            stereo_img.write_bytes(b"png")
            core = BackendCore()
            paths = core._build_image_paths(base, "pair_0001_left")
            self.assertEqual(paths["stereo"], str(stereo_img))


if __name__ == "__main__":
    unittest.main()
