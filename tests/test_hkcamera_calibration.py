"""集成 hkcamera 普通黑白棋盘格单/双目标定与软件参数自动同步回归测试。"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from app.camera_config import load_default_camera_config
from backend.crystalvol.camera_parameters import (
    load_camera_parameters,
    load_stereo_parameters,
)
from calibration import calibration as cal
from calibration import capture as cal_capture
from calibration.export_app_params import (
    apply_calibration_to_app,
    load_active_calibration_profile,
)


def _fake_settings(role: str, serial: str) -> dict:
    return {
        "role": role,
        "serial": serial,
        "model": "MV-CH250-90UM",
        "pixel_format": "Mono8",
        "geometry": {"Width": 960, "Height": 720},
    }


class HkCameraCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cal.dependencies()
        cls.board = {"cols": 7, "rows": 6, "square_mm": 20.0, "unit": "mm"}
        cls.points = cal.object_points(cls.board)
        cls.K = np.array([[900.0, 0.0, 480.0], [0.0, 880.0, 360.0], [0.0, 0.0, 1.0]])
        cls.D = np.zeros(5)
        cls.rig = cal.transform(np.array([0.006, -0.015, 0.003]), np.array([-120.0, 2.0, 1.0]))
        cls.poses = []
        rng = np.random.default_rng(19)
        for _ in range(16):
            cls.poses.append(
                cal.transform(
                    rng.uniform([-0.4, -0.45, -0.2], [0.4, 0.45, 0.2]),
                    rng.uniform([-95, -75, 500], [-25, -20, 700]),
                )
            )
        cls.source = SimpleNamespace(
            mode="stereo",
            roles=["left", "right"],
            settings={r: _fake_settings(r, s) for r, s in (("left", "DA8434222"), ("right", "DA8434226"))},
            path=Path("synthetic_session"),
        )

    def _observations(self, reverse: bool = True) -> list[dict]:
        rng = np.random.default_rng(37)
        data = []
        for i, pose in enumerate(self.poses):
            corners = {}
            for role, matrix in (("left", pose), ("right", self.rig @ pose)):
                xy = cv.projectPoints(
                    self.points,
                    cv.Rodrigues(matrix[:3, :3])[0],
                    matrix[:3, 3],
                    self.K,
                    self.D,
                )[0]
                xy = (xy + rng.normal(0, 0.02, xy.shape)).astype(np.float32)
                corners[role] = xy[::-1].copy() if reverse and role == "right" and i % 2 else xy
            data.append(
                {
                    "group": f"{i + 1:06d}",
                    "corners": corners,
                    "files": {"left": "synthetic.png", "right": "synthetic.png"},
                }
            )
        return data

    def test_stereo_calibration_recovers_intrinsics_baseline_and_reversed_corners(self) -> None:
        rejected: list[dict] = []
        used, cameras, stereo = cal.solve(
            self._observations(reverse=True),
            self.source,
            self.board,
            (960, 720),
            10,
            1.0,
            rejected,
        )
        self.assertEqual(len(used), 16)
        self.assertEqual(rejected, [])
        for cam in cameras.values():
            np.testing.assert_allclose(np.array(cam["K"])[[0, 1], [0, 1]], [900.0, 880.0], rtol=0.01)
        estimated = np.array(stereo["T_right_from_left"])
        np.testing.assert_allclose(estimated[:3, :3], self.rig[:3, :3], atol=1e-3)
        np.testing.assert_allclose(estimated[:3, 3], self.rig[:3, 3], atol=1.0)
        self.assertLess(abs(stereo["baseline_mm"] - np.linalg.norm(self.rig[:3, 3])), 0.5)
        self.assertLess(stereo["rms_px"], 0.1)
        self.assertGreater(sum(o["right_order"] == "180" for o in used), 0)

    def test_outlier_pair_rejected_together(self) -> None:
        data = self._observations(reverse=False)
        rng = np.random.default_rng(4)
        data[0]["corners"]["right"] += rng.normal(0, 8, data[0]["corners"]["right"].shape).astype(np.float32)
        rejected: list[dict] = []
        used, _, _ = cal.solve(data, self.source, self.board, (960, 720), 10, 1.0, rejected)
        self.assertNotIn("000001", [o["group"] for o in used])
        self.assertTrue(any(r["group"] == "000001" for r in rejected))

    def test_auto_apply_stereo_calibration_loads_in_backend_and_app_config(self) -> None:
        rejected: list[dict] = []
        obs = self._observations(reverse=True)
        used, cameras, stereo = cal.solve(obs, self.source, self.board, (960, 720), 10, 1.0, rejected)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal_dir = root / "cal_run"
            cal_dir.mkdir()
            params_dir = root / "params"
            params_dir.mkdir()
            # 预先写入一条 MVS SDK 路径，验证自动同步标定时不会覆盖丢失
            (params_dir / "local_settings.json").write_text(
                json.dumps({"mvs_sdk_paths": {"darwin": "/Library/Frameworks/MvCameraControl.framework"}}),
                encoding="utf-8",
            )

            result = {
                "schema_version": 1,
                "created_at": "2026-12-13T00:00:00+08:00",
                "opencv_version": cv.__version__,
                "mode": "stereo",
                "board": self.board,
                "image_size": [960, 720],
                "source_session": str(self.source.path),
                "accepted_groups": [o["group"] for o in used],
                "rejected_groups": rejected,
                "max_error_px": 1.0,
                "cameras": cameras,
                "stereo": stereo,
            }
            fake_img = np.full((720, 960, 3), 200, np.uint8)
            with patch("calibration.calibration.image_write"), \
                 patch("calibration.calibration.np.fromfile", return_value=np.array([1], np.uint8)), \
                 patch("calibration.calibration.cv.imdecode", return_value=fake_img), \
                 redirect_stdout(io.StringIO()):
                result["workspace"] = cal.workspace(
                    result, self.source, used, "average", 1.0, False, None, cal_dir
                )

            cal.save_parameters(cal_dir, result)
            profile = apply_calibration_to_app(cal_dir, params_dir=params_dir)

            self.assertEqual(profile["mode"], "stereo")
            self.assertIsNotNone(profile["stereo_parameter_path"])

            # 后端可直接加载双目标定参数、单目兼容参数，以及原始 hkcamera calibration.json
            loaded_stereo = load_stereo_parameters(profile["stereo_parameter_path"])
            loaded_raw_stereo = load_stereo_parameters(cal_dir / "calibration.json")
            self.assertAlmostEqual(loaded_stereo.baseline_m * 1000.0, stereo["baseline_mm"], places=2)
            self.assertAlmostEqual(loaded_raw_stereo.baseline_m * 1000.0, stereo["baseline_mm"], places=2)
            np.testing.assert_allclose(
                loaded_stereo.rotation_left_to_right,
                np.array(stereo["R_right_from_left"]),
                atol=1e-6,
            )

            loaded_mono = load_camera_parameters(profile["parameter_path"])
            loaded_raw_mono = load_camera_parameters(cal_dir / "calibration.json")
            self.assertEqual(loaded_mono.image_width, 960)
            self.assertEqual(loaded_raw_mono.image_width, 960)
            self.assertEqual(len(loaded_mono.extrinsics), 1)
            self.assertGreater(loaded_mono.extrinsics[0].distance_m, 0.3)

            # 验证左右相机 SN 同步导出，供实时模式自动对齐左右顺序
            self.assertEqual(profile["left_serial"], "DA8434222")
            self.assertEqual(profile["right_serial"], "DA8434226")

            # 前端启动自动加载配置无需手动选择
            cfg, active = load_default_camera_config(params_dir=params_dir)
            self.assertEqual(cfg.mode, "stereo")
            self.assertEqual(cfg.stereo_parameter_path, profile["stereo_parameter_path"])
            self.assertIsNotNone(active)
            self.assertEqual(active["mode"], "stereo")

            # 原有 MVS SDK 路径设置被完整保留
            saved_local = json.loads((params_dir / "local_settings.json").read_text(encoding="utf-8"))
            self.assertEqual(
                saved_local["mvs_sdk_paths"]["darwin"],
                "/Library/Frameworks/MvCameraControl.framework",
            )

    def test_auto_apply_monocular_calibration_switches_default_mode(self) -> None:
        mono_source = SimpleNamespace(
            mode="single",
            roles=["camera"],
            settings={"camera": _fake_settings("camera", "DA8434222")},
            path=Path("mono_session"),
        )
        obs = [
            {"group": o["group"], "corners": {"camera": o["corners"]["left"]}, "files": {"camera": "s.png"}}
            for o in self._observations(reverse=False)
        ]
        used, cameras, stereo = cal.solve(obs, mono_source, self.board, (960, 720), 10, 1.0, [])
        self.assertIsNone(stereo)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal_dir = root / "mono_run"
            cal_dir.mkdir()
            params_dir = root / "params"
            result = {
                "schema_version": 1,
                "created_at": "2026-12-13T00:00:00+08:00",
                "opencv_version": cv.__version__,
                "mode": "single",
                "board": self.board,
                "image_size": [960, 720],
                "source_session": str(mono_source.path),
                "accepted_groups": [o["group"] for o in used],
                "rejected_groups": [],
                "max_error_px": 1.0,
                "cameras": cameras,
                "stereo": None,
                "workspace": cal.camera_world({"mode": "single"}),
            }
            cal.save_parameters(cal_dir, result)
            profile = apply_calibration_to_app(cal_dir / "calibration.json", params_dir=params_dir)

            self.assertEqual(profile["mode"], "monocular")
            self.assertIsNone(profile["stereo_parameter_path"])
            loaded_active = load_active_calibration_profile(params_dir=params_dir)
            self.assertIsNotNone(loaded_active)
            cfg, _ = load_default_camera_config(params_dir=params_dir)
            self.assertEqual(cfg.mode, "monocular")
            self.assertEqual(cfg.parameter_path, profile["parameter_path"])

    def test_cli_parser_exposes_all_hkcamera_subcommands(self) -> None:
        p = cal_capture.parser()
        args_cal = p.parse_args([
            "calibrate",
            "--input", "data/calibration_capture/双目标定",
            "--cols", "7",
            "--rows", "6",
            "--square-mm", "20",
            "--world-frame", "average-board",
        ])
        self.assertEqual(args_cal.command, "calibrate")
        self.assertFalse(args_cal.no_auto_apply)

        args_apply = p.parse_args(["apply", "--calibration", "data/calibration_results"])
        self.assertEqual(args_apply.command, "apply")


if __name__ == "__main__":
    unittest.main()
