"""双目 3D 晶体重建端到端合成测试（近似平行双目 + 大夹角双视图 + 参数加载）。"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend.crystalvol.camera_parameters import (
    CameraParameters,
    StereoParameters,
    load_stereo_parameters,
)
from backend.crystalvol.config import WireframeConfig
from backend.crystalvol.geometry import compute_volume
from backend.crystalvol.silhouette import SilhouetteResult
from backend.crystalvol.stereo import (
    _crystal_vertices_camera_frame,
    _project_points,
    build_stereo_geometry,
    consolidate_stereo_pairs,
    reconstruct_stereo_pair,
)
from backend.crystalvol.wireframe import fit_wireframe


def _make_virtual_stereo(
    baseline_mm: float = 120.0,
    angle_deg: float = 0.0,
    width: int = 800,
    height: int = 600,
    focal: float = 900.0,
) -> StereoParameters:
    K = np.array([
        [focal, 0.0, width * 0.5],
        [0.0, focal, height * 0.5],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    rad = math.radians(angle_deg)
    # 绕 Y 轴旋转（右相机向内汇聚看同一晶体）
    R = np.array([
        [math.cos(rad), 0.0, math.sin(rad)],
        [0.0, 1.0, 0.0],
        [-math.sin(rad), 0.0, math.cos(rad)],
    ], dtype=np.float64)
    # 右相机在左相机右侧 baseline 处，绕目标 (0, 0, Z) 旋转
    z_focus = 800.0  # mm
    if abs(angle_deg) < 1e-3:
        T = np.array([-baseline_mm, 0.0, 0.0], dtype=np.float64)
    else:
        # 令左相机坐标下目标中心 (0, 0, z_focus) 仍投影到右相机主点附近
        target_l = np.array([0.0, 0.0, z_focus], dtype=np.float64)
        T = target_l - R @ target_l
    cam_l = CameraParameters(K, D, width, height, "opencv_radtan", (), 0.2, "mem_left", {})
    cam_r = CameraParameters(K.copy(), D.copy(), width, height, "opencv_radtan", (), 0.2, "mem_right", {})
    return StereoParameters(
        left=cam_l,
        right=cam_r,
        rotation_left_to_right=R,
        translation_left_to_right=T,
        translation_unit="mm",
        reprojection_error=0.25,
        source_path="mem_stereo",
        payload={},
    )


def _render_projected_mask(P: np.ndarray, verts_3d: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    pts_2d = _project_points(P, verts_3d)
    hull = cv2.convexHull(np.round(pts_2d).astype(np.int32))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    edges = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return mask, edges


def _wireframe_from_mask(mask: np.ndarray, edges: np.ndarray):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    sil = SilhouetteResult(
        mask=mask,
        contour=contours[0].reshape(-1, 2).astype(np.float32),
        coverage_ratio=float(np.count_nonzero(mask)) / float(mask.size),
    )
    return fit_wireframe(sil, edges, WireframeConfig())


class StereoReconstructionTests(unittest.TestCase):
    def test_parallel_stereo_recovers_distance_and_metric_dimensions(self) -> None:
        stereo_params = _make_virtual_stereo(baseline_mm=140.0, angle_deg=0.0)
        geom = build_stereo_geometry(stereo_params, (800, 600))
        self.assertEqual(geom.mode, "rectified_parallel")

        # 真实晶体：L=10cm, W=8cm, Hb=14cm, Hp=5cm，位于 Z=0.80m
        verts = _crystal_vertices_camera_frame(0.10, 0.08, 0.14, 0.05, 0.02, 0.09, 0.80, yaw=0.0)
        mask_l, edge_l = _render_projected_mask(geom.P_left, verts, 800, 600)
        mask_r, edge_r = _render_projected_mask(geom.P_right, verts, 800, 600)
        wf_l = _wireframe_from_mask(mask_l, edge_l)
        wf_r = _wireframe_from_mask(mask_r, edge_r)

        pr = reconstruct_stereo_pair(wf_l, wf_r, geom, left_mask_full=mask_l, right_mask_full=mask_r)
        self.assertTrue(pr.valid)
        self.assertLess(pr.epipolar_error_px, 4.0)
        self.assertAlmostEqual(pr.triangulated_distance_m, 0.80, delta=0.03)
        self.assertAlmostEqual(pr.dimensions_m["length"], 0.10, delta=0.01)
        self.assertAlmostEqual(pr.dimensions_m["body_height"], 0.14, delta=0.015)
        self.assertAlmostEqual(pr.dimensions_m["pyramid_height"], 0.05, delta=0.012)
        self.assertGreater(pr.reprojection_iou_left, 0.80)
        self.assertGreater(pr.reprojection_iou_right, 0.80)

        metric = consolidate_stereo_pairs([pr])
        self.assertEqual(metric["scale_info"]["method"], "stereo_3d")
        self.assertTrue(metric["physical_constraints"]["valid"])

    def test_large_angle_two_view_recovers_both_length_and_width(self) -> None:
        stereo_params = _make_virtual_stereo(baseline_mm=400.0, angle_deg=60.0)
        geom = build_stereo_geometry(stereo_params, (800, 600))
        self.assertEqual(geom.mode, "general_unrectified")

        # 明显非方形底面：L=12cm, W=7cm, Hb=15cm, Hp=5cm
        true_l, true_w, true_hb, true_hp = 0.12, 0.07, 0.15, 0.05
        verts = _crystal_vertices_camera_frame(true_l, true_w, true_hb, true_hp, 0.0, 0.09, 0.80, yaw=0.0)
        mask_l, edge_l = _render_projected_mask(geom.P_left, verts, 800, 600)
        mask_r, edge_r = _render_projected_mask(geom.P_right, verts, 800, 600)
        wf_l = _wireframe_from_mask(mask_l, edge_l)
        wf_r = _wireframe_from_mask(mask_r, edge_r)

        pr = reconstruct_stereo_pair(wf_l, wf_r, geom, left_mask_full=mask_l, right_mask_full=mask_r)
        self.assertTrue(pr.valid)
        self.assertEqual(pr.depth_source, "stereo_two_view_visual_hull")
        self.assertAlmostEqual(pr.dimensions_m["length"], true_l, delta=0.015)
        self.assertAlmostEqual(pr.dimensions_m["width"], true_w, delta=0.015)
        true_vol = compute_volume(true_l, true_w, true_hb, true_hp)
        rel_err = abs(pr.volume_m3 - true_vol) / true_vol
        self.assertLess(rel_err, 0.15)

    def test_downward_30deg_pitched_stereo_recovers_pitch_and_true_height(self) -> None:
        """左右放置且向下俯拍 30° 的双目相机：自动估计俯拍角并避免 cos(30°) 高度缩短误差。"""
        stereo_params = _make_virtual_stereo(baseline_mm=160.0, angle_deg=10.0)
        geom = build_stereo_geometry(stereo_params, (800, 600))

        true_l, true_w, true_hb, true_hp = 0.11, 0.08, 0.14, 0.05
        pitch_30 = math.radians(30.0)
        verts = _crystal_vertices_camera_frame(
            true_l, true_w, true_hb, true_hp, 0.0, 0.08, 0.78, yaw=0.0, pitch=pitch_30
        )
        mask_l, edge_l = _render_projected_mask(geom.P_left, verts, 800, 600)
        mask_r, edge_r = _render_projected_mask(geom.P_right, verts, 800, 600)
        wf_l = _wireframe_from_mask(mask_l, edge_l)
        wf_r = _wireframe_from_mask(mask_r, edge_r)

        pr = reconstruct_stereo_pair(wf_l, wf_r, geom, left_mask_full=mask_l, right_mask_full=mask_r)
        self.assertTrue(pr.valid)
        est_pitch_deg = math.degrees(pr.pitch_rad)
        self.assertAlmostEqual(est_pitch_deg, 30.0, delta=6.0)
        self.assertAlmostEqual(pr.dimensions_m["length"], true_l, delta=0.012)
        self.assertAlmostEqual(pr.dimensions_m["total_height"], true_hb + true_hp, delta=0.025)
        self.assertGreater(pr.reprojection_iou_left, 0.80)
        self.assertGreater(pr.reprojection_iou_right, 0.80)

        metric = consolidate_stereo_pairs([pr])
        self.assertAlmostEqual(metric["stereo_metrics"]["estimated_pitch_deg"], 30.0, delta=6.0)

    def test_load_stereo_parameters_from_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "stereo_camera_parameters.json"
            cam = {
                "image_width": 800,
                "image_height": 600,
                "camera_matrix": [[900.0, 0.0, 400.0], [0.0, 900.0, 300.0], [0.0, 0.0, 1.0]],
                "distortion_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
                "distortion_model": "opencv_radtan",
            }
            payload = {
                "schema_version": 1,
                "camera": cam,
                "right_camera": cam,
                "extrinsics": [],
                "stereo": {
                    "rotation_matrix_left_to_right": np.eye(3).tolist(),
                    "translation_vector_left_to_right": [-120.0, 0.0, 0.0],
                    "translation_unit": "mm",
                    "reprojection_error_px": 0.35,
                },
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            loaded = load_stereo_parameters(p)
            self.assertAlmostEqual(loaded.baseline_m, 0.12, places=6)
            self.assertAlmostEqual(loaded.convergence_angle_deg, 0.0, places=4)

    def test_swapped_left_right_cameras_emits_diagnostic_warning(self) -> None:
        stereo = _make_virtual_stereo(baseline_mm=140.0, angle_deg=0.0)
        geom = build_stereo_geometry(stereo, (800, 600))
        verts = _crystal_vertices_camera_frame(0.10, 0.08, 0.14, 0.05, 0.02, 0.09, 0.80, yaw=0.0)
        mask_l, edge_l = _render_projected_mask(geom.P_left, verts, 800, 600)
        mask_r, edge_r = _render_projected_mask(geom.P_right, verts, 800, 600)
        wf_l = _wireframe_from_mask(mask_l, edge_l)
        wf_r = _wireframe_from_mask(mask_r, edge_r)

        # 故意把右图当左图、左图当右图输入，触发负视差/接反诊断告警
        pr = reconstruct_stereo_pair(wf_r, wf_l, geom, left_mask_full=mask_r, right_mask_full=mask_l)
        self.assertFalse(pr.valid)
        self.assertTrue(
            any("负视差" in w or "选反" in w for w in pr.warnings),
            f"未触发左右相机接反提示: {pr.warnings}",
        )


if __name__ == "__main__":
    unittest.main()
