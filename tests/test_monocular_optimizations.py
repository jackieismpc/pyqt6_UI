"""单目算法优化回归测试（倾角校正、分段线性剖面、旋转包络、高光抑制、外参距离）。"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from backend.crystalvol.camera_parameters import ExtrinsicParameters
from backend.crystalvol.config import PreprocessConfig, WireframeConfig
from backend.crystalvol.preprocess import compute_specular_mask
from backend.crystalvol.segmentation import CrystalSegmenter
from backend.crystalvol.silhouette import SilhouetteResult
from backend.crystalvol.stage1 import _estimate_cross_frame_length_width
from backend.crystalvol.wireframe import fit_wireframe


def _make_crystal_silhouette(
    length: int = 80,
    body_h: int = 120,
    pyr_h: int = 40,
    angle_deg: float = 0.0,
    canvas_size: int = 320,
) -> tuple[np.ndarray, np.ndarray]:
    """合成带可选面内旋转的「长方体 + 四棱锥」2D 剪影与边缘图。"""
    mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    cx = canvas_size // 2
    total_h = body_h + pyr_h
    top_y = (canvas_size - total_h) // 2
    shoulder_y = top_y + pyr_h
    base_y = top_y + total_h
    half_l = length // 2

    pts = np.array([
        [cx, top_y],
        [cx + half_l, shoulder_y],
        [cx + half_l, base_y],
        [cx - half_l, base_y],
        [cx - half_l, shoulder_y],
    ], dtype=np.int32)
    cv2.fillConvexPoly(mask, pts, 255)
    if abs(angle_deg) > 1e-3:
        mat = cv2.getRotationMatrix2D((cx, canvas_size / 2.0), angle_deg, 1.0)
        mask = cv2.warpAffine(mask, mat, (canvas_size, canvas_size), flags=cv2.INTER_NEAREST)

    edges = cv2.morphologyEx(
        mask, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    return mask, edges


class MonocularOptimizationTests(unittest.TestCase):
    def test_roll_correction_recovers_tilted_crystal_dimensions(self) -> None:
        mask, edges = _make_crystal_silhouette(length=76, body_h=120, pyr_h=44, angle_deg=15.0)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        sil = SilhouetteResult(
            mask=mask,
            contour=contours[0].reshape(-1, 2).astype(np.float32),
            coverage_ratio=float(np.count_nonzero(mask)) / float(mask.size),
        )
        wf = fit_wireframe(sil, edges, WireframeConfig())
        geom = wf.geometry_px

        # 倾角校正应检测出约 -15° 或 +15° 的主轴倾角，并准确恢复尺寸
        self.assertGreater(abs(geom["roll_angle_deg"]), 10.0)
        self.assertAlmostEqual(geom["length_px"], 76.0, delta=4.0)
        self.assertAlmostEqual(geom["body_height_px"], 120.0, delta=6.0)
        self.assertAlmostEqual(geom["pyramid_height_px"], 44.0, delta=6.0)
        self.assertGreater(geom["profile_fit_r2"], 0.85)

    def test_cross_frame_rotating_prism_envelope_recovers_length_and_width(self) -> None:
        true_l, true_w = 120.0, 80.0
        angles = np.linspace(0.0, np.pi, 19)
        projected = true_l * np.abs(np.cos(angles)) + true_w * np.abs(np.sin(angles))
        weights = np.ones_like(projected)

        est_l, est_w, source, conf = _estimate_cross_frame_length_width(
            projected, weights, fallback_ratio=0.85, min_spread=0.15
        )
        self.assertEqual(source, "cross_frame_projection_envelope")
        self.assertGreater(conf, 0.7)
        self.assertAlmostEqual(est_l, true_l, delta=8.0)
        self.assertAlmostEqual(est_w, true_w, delta=6.0)

    def test_sam2_prompt_points_include_negative_background_and_skip_specular(self) -> None:
        specular = np.zeros((100, 100), dtype=np.uint8)
        specular[45:55, 45:55] = 255  # 正中心落在高光上
        pts, labels = CrystalSegmenter._box_center_points((25, 25, 75, 75), (100, 100), specular)
        self.assertTrue(np.any(labels == 1))
        self.assertTrue(np.any(labels == 0))
        # 正点不应包含被高光覆盖的中心点 (50, 50)
        pos_pts = pts[labels == 1]
        for px, py in pos_pts:
            self.assertEqual(int(specular[int(py), int(px)]), 0)

    def test_hsv_specular_mask_ignores_colorful_bright_face(self) -> None:
        img = np.zeros((80, 80, 3), dtype=np.uint8)
        # 左侧：高饱和亮蓝（非镜面高光）
        img[20:40, 10:30] = (245, 100, 10)
        # 右侧：低饱和纯白高光
        img[20:40, 50:70] = (250, 250, 250)
        cfg = PreprocessConfig(specular_percentile=95.0, specular_min_value=240, specular_dilate=0)
        mask = compute_specular_mask(img, cfg)
        self.assertEqual(int(mask[30, 20]), 0)
        self.assertEqual(int(mask[30, 60]), 255)

    def test_extrinsic_distance_prefers_distance_to_object_center(self) -> None:
        ext = ExtrinsicParameters(
            identifier="center",
            rotation_matrix=np.eye(3),
            translation_vector=np.array([0.0, 0.0, 1000.0]),
            translation_unit="mm",
            coordinate_convention="object_to_camera",
            distance_to_object_center=850.0,
        )
        self.assertAlmostEqual(ext.distance_m, 0.85, places=6)


if __name__ == "__main__":
    unittest.main()
