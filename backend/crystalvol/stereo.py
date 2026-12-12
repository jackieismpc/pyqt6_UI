# -*- coding: utf-8 -*-
"""双目 3D 透明晶体重建引擎（极线校正 + 三角化定尺 + 双视角轮廓反投影优化）。

设计原则（针对透明晶体强折射、高光、弱纹理特点）：
1. 不依赖内部稠密视差匹配（SGBM 在透明介质内会因折射失效）；
2. 自适应双目几何模式：
   - 近似平行双目（光轴夹角 <= 25°）：使用 ``cv2.stereoRectify`` 极线校正，
     极线严格水平对齐（y_L == y_R）；
   - 大夹角/正交双视图（光轴夹角 > 25°）：各自去畸变，直接使用原始投影矩阵
     ``P_L = K_L[I|0]``、``P_R = K_R[R|T]`` 与基本矩阵 ``F``；
3. Level 1（无外参三角化定尺）：利用左右关键点（apex/shoulder/base）及柱体中心线
   三角化恢复真实 3D 质心 ``(Xc, Yc, Zc)`` 与公制高度 ``Hb/Hp``；
4. Level 2（双视角 3D 参数化模型联合优化）：将 9 顶点「长方体 + 四棱锥」模型投影到
   左右相机，最小化左右轮廓与关键点重投影误差，结合夹角自适应正则化恢复 ``(L, W, Hb, Hp)``；
5. Level 3（多组双目公制聚合）：在公制空间（cm/m）做质量加权 + MAD 离群剔除，
   并应用 1–70 cm 物理约束与生长质量控制。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from .camera_parameters import (
    StereoParameters,
    load_stereo_parameters,
    resolve_camera_matrix_for_image,
    undistort_image_for_calibration,
)
from .config import Stage1Config
from .geometry import build_vertices, compute_volume, edge_index_pairs
from .io import InputFrame, OutputLayout, _imwrite, iter_inputs
from .logging_utils import log, section, warn
from .physical_constraints import apply_growth_constraints
from .wireframe import WireframeResult


@dataclass
class StereoGeometry:
    """运行时分辨率下的双目投影与极线校正几何。"""

    mode: str  # "rectified_parallel" | "general_unrectified"
    image_size: Tuple[int, int]  # (width, height)
    P_left: np.ndarray  # (3, 4) 米为单位
    P_right: np.ndarray  # (3, 4) 米为单位
    F: np.ndarray  # (3, 3) 基本矩阵
    baseline_m: float
    convergence_angle_deg: float
    focal_length_px: float
    stereo_params: StereoParameters
    map1_left: Optional[np.ndarray] = None
    map2_left: Optional[np.ndarray] = None
    map1_right: Optional[np.ndarray] = None
    map2_right: Optional[np.ndarray] = None


@dataclass
class StereoPairResult:
    """单组同步双视图的 3D 重建结果（公制单位：米 / cm）。"""

    pair_name: str
    valid: bool
    mode: str
    dimensions_m: Dict[str, float]  # length, width, body_height, pyramid_height, total_height
    center_3d_m: Tuple[float, float, float]
    yaw_rad: float
    pitch_rad: float
    volume_m3: float
    epipolar_error_px: float
    triangulated_distance_m: float
    reprojection_iou_left: float
    reprojection_iou_right: float
    baseline_m: float
    convergence_angle_deg: float
    depth_source: str
    quality_weight: float
    relocalized_side: Optional[str] = None
    left_wireframe_2d: Optional[np.ndarray] = None   # (9, 2) 3D 顶点重投影到左图
    right_wireframe_2d: Optional[np.ndarray] = None  # (9, 2) 3D 顶点重投影到右图
    warnings: List[str] = field(default_factory=list)


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ], dtype=np.float64)


def build_stereo_geometry(
    stereo_params: StereoParameters,
    image_size: Tuple[int, int],
    parallel_angle_threshold_deg: float = 25.0,
) -> StereoGeometry:
    """构造指定运行分辨率的双目投影矩阵与极线校正映射表。"""
    width, height = int(image_size[0]), int(image_size[1])
    K_left, D_left = resolve_camera_matrix_for_image(stereo_params.left, width, height)
    K_right, D_right = resolve_camera_matrix_for_image(stereo_params.right, width, height)
    R = stereo_params.rotation_left_to_right.astype(np.float64)
    T_m = stereo_params.translation_m.astype(np.float64).reshape(3, 1)
    angle_deg = stereo_params.convergence_angle_deg
    baseline_m = stereo_params.baseline_m

    if angle_deg <= float(parallel_angle_threshold_deg):
        R1, R2, P1, P2, _Q, _roi1, _roi2 = cv2.stereoRectify(
            K_left, D_left, K_right, D_right,
            (width, height), R, T_m,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )
        map1_l, map2_l = cv2.initUndistortRectifyMap(
            K_left, D_left, R1, P1, (width, height), cv2.CV_16SC2
        )
        map1_r, map2_r = cv2.initUndistortRectifyMap(
            K_right, D_right, R2, P2, (width, height), cv2.CV_16SC2
        )
        # 校正后极线水平，F = [[0, 0, 0], [0, 0, -1], [0, 1, 0]]
        F_rect = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        return StereoGeometry(
            mode="rectified_parallel",
            image_size=(width, height),
            P_left=P1.astype(np.float64),
            P_right=P2.astype(np.float64),
            F=F_rect,
            baseline_m=baseline_m,
            convergence_angle_deg=angle_deg,
            focal_length_px=float(P1[0, 0]),
            stereo_params=stereo_params,
            map1_left=map1_l,
            map2_left=map2_l,
            map1_right=map1_r,
            map2_right=map2_r,
        )

    # 大夹角/正交双视图：各自去畸变，保留真实双视角投影矩阵
    P_left = K_left @ np.hstack([np.eye(3, dtype=np.float64), np.zeros((3, 1), dtype=np.float64)])
    P_right = K_right @ np.hstack([R, T_m])
    E = _skew(T_m.reshape(3)) @ R
    K_left_inv = np.linalg.inv(K_left)
    K_right_inv = np.linalg.inv(K_right)
    F = K_right_inv.T @ E @ K_left_inv
    return StereoGeometry(
        mode="general_unrectified",
        image_size=(width, height),
        P_left=P_left.astype(np.float64),
        P_right=P_right.astype(np.float64),
        F=F.astype(np.float64),
        baseline_m=baseline_m,
        convergence_angle_deg=angle_deg,
        focal_length_px=float(0.5 * (K_left[0, 0] + K_left[1, 1])),
        stereo_params=stereo_params,
    )


def prepare_stereo_pair(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    geom: StereoGeometry,
) -> Tuple[np.ndarray, np.ndarray]:
    """对左右图像执行极线校正（平行模式）或各自去畸变（大夹角模式）。"""
    if geom.mode == "rectified_parallel" and geom.map1_left is not None and geom.map1_right is not None:
        left_out = cv2.remap(left_bgr, geom.map1_left, geom.map2_left, cv2.INTER_LINEAR)
        right_out = cv2.remap(right_bgr, geom.map1_right, geom.map2_right, cv2.INTER_LINEAR)
        return left_out, right_out
    left_out = undistort_image_for_calibration(left_bgr, geom.stereo_params.left)
    right_out = undistort_image_for_calibration(right_bgr, geom.stereo_params.right)
    return left_out, right_out


def triangulate_points(
    P_left: np.ndarray,
    P_right: np.ndarray,
    pts_left: np.ndarray,
    pts_right: np.ndarray,
) -> np.ndarray:
    """三角化 N 对 2D 对应点，返回左相机坐标系下的 (N, 3) 3D 点（米）。"""
    p_l = np.asarray(pts_left, dtype=np.float64).reshape(-1, 2)
    p_r = np.asarray(pts_right, dtype=np.float64).reshape(-1, 2)
    if len(p_l) == 0:
        return np.empty((0, 3), dtype=np.float64)
    hom = cv2.triangulatePoints(P_left, P_right, p_l.T, p_r.T)  # (4, N)
    w = hom[3:4, :]
    safe_w = np.where(np.abs(w) > 1e-12, w, 1e-12)
    pts_3d = (hom[:3, :] / safe_w).T
    return pts_3d.astype(np.float64)


def _sampson_epipolar_error_px(F: np.ndarray, p_l: np.ndarray, p_r: np.ndarray) -> float:
    """计算一对对应点的对称极线距离（像素）。"""
    x1 = np.array([float(p_l[0]), float(p_l[1]), 1.0], dtype=np.float64)
    x2 = np.array([float(p_r[0]), float(p_r[1]), 1.0], dtype=np.float64)
    l2 = F @ x1
    l1 = F.T @ x2
    num = abs(float(x2 @ l2))
    d2 = num / max(float(np.hypot(l2[0], l2[1])), 1e-9)
    d1 = num / max(float(np.hypot(l1[0], l1[1])), 1e-9)
    return 0.5 * (d1 + d2)


def _canonical_landmarks(wf: WireframeResult) -> Dict[str, Tuple[float, float]]:
    """提取全图坐标系下的 apex / shoulder_center / base_center。"""
    pts = wf.canonical_points
    if not pts or "apex" not in pts or "base_left" not in pts or "base_right" not in pts:
        return {}
    sl = pts.get("shoulder_left", pts["apex"])
    sr = pts.get("shoulder_right", pts["apex"])
    bl = pts["base_left"]
    br = pts["base_right"]
    return {
        "apex": (float(pts["apex"][0]), float(pts["apex"][1])),
        "shoulder_center": (0.5 * (sl[0] + sr[0]), 0.5 * (sl[1] + sr[1])),
        "base_center": (0.5 * (bl[0] + br[0]), 0.5 * (bl[1] + br[1])),
    }


def _crystal_vertices_camera_frame(
    length: float,
    width: float,
    body_height: float,
    pyramid_height: float,
    xc: float,
    y_base: float,
    zc: float,
    yaw: float,
    pitch: float = 0.0,
) -> np.ndarray:
    """将 9 顶点标准晶体模型变换到左相机坐标系（X 右、Y 下、Z 前，米）。

    支持相机向下俯拍角 ``pitch``（弧度，向下俯拍为正，如 30° ≈ 0.5236 rad）：
    - 晶体竖直向上单位向量在相机坐标系下为 ``(0, -cos(pitch), -sin(pitch))``（顶点比底面更靠近相机）；
    - 水平纵深（远离相机）单位向量为 ``(0, -sin(pitch), cos(pitch))``；
    - 当 ``pitch = 0`` 时精确退化为水平平视模型。
    """
    verts_obj = build_vertices(length, width, body_height, pyramid_height)  # (9, 3), z_obj 向上
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    cp, sp = float(np.cos(pitch)), float(np.sin(pitch))
    xo = verts_obj[:, 0]
    yo = verts_obj[:, 1]
    zo = verts_obj[:, 2]
    # 先在水平底面内绕晶体竖轴旋转方位角 yaw
    xr = xo * cy - yo * sy
    yr = xo * sy + yo * cy
    # 再应用相机向下俯拍角 pitch
    xc_pts = xc + xr
    yc_pts = y_base - yr * sp - zo * cp
    zc_pts = zc + yr * cp - zo * sp
    return np.stack([xc_pts, yc_pts, zc_pts], axis=1)


def _estimate_pitch_from_spine(apex_3d: np.ndarray, base_3d: np.ndarray) -> float:
    """由三角化得到的 3D 晶体竖轴向量 (apex - base) 估计相机向下俯拍角（弧度）。"""
    spine = np.asarray(apex_3d, dtype=np.float64) - np.asarray(base_3d, dtype=np.float64)
    # 相机坐标系下竖直向上为 (0, -cos(pitch), -sin(pitch))
    up_y = -float(spine[1])
    up_z = -float(spine[2])
    if up_y <= 1e-4:
        return 0.0
    pitch = float(np.arctan2(up_z, up_y))
    return float(np.clip(pitch, np.radians(-10.0), np.radians(60.0)))


def _boundary_distance_transform(mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """计算观测剪影外边界的 2D 欧氏距离变换图，用于轮廓 Chamfer 精配准。"""
    if mask is None or mask.size == 0 or np.count_nonzero(mask) < 20:
        return None
    boundary = cv2.morphologyEx(
        (mask > 0).astype(np.uint8) * 255,
        cv2.MORPH_GRADIENT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    if np.count_nonzero(boundary) == 0:
        return None
    inv = np.where(boundary > 0, 0, 255).astype(np.uint8)
    return cv2.distanceTransform(inv, cv2.DIST_L2, 3).astype(np.float32)


def _sample_projected_hull_distances(
    pts_2d: np.ndarray,
    dt: Optional[np.ndarray],
    n_samples: int = 16,
) -> np.ndarray:
    """沿投影 2D 凸包周长均匀采样，查询到观测剪影边界的距离（像素）。"""
    if dt is None or len(pts_2d) < 3:
        return np.zeros(n_samples, dtype=np.float64)
    h, w = dt.shape[:2]
    hull = cv2.convexHull(pts_2d.astype(np.float32)).reshape(-1, 2)
    if len(hull) < 3:
        return np.zeros(n_samples, dtype=np.float64)
    # 沿闭合多边形边按弧长均匀采样
    closed = np.vstack([hull, hull[0:1]])
    seg_vecs = np.diff(closed, axis=0)
    seg_lens = np.hypot(seg_vecs[:, 0], seg_vecs[:, 1])
    total_len = float(np.sum(seg_lens))
    if total_len < 1e-3:
        return np.zeros(n_samples, dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    targets = np.linspace(0.0, total_len, n_samples, endpoint=False)
    dists = np.empty(n_samples, dtype=np.float64)
    for i, s in enumerate(targets):
        idx = int(np.searchsorted(cum, s, side="right")) - 1
        idx = max(0, min(idx, len(seg_lens) - 1))
        frac = (s - cum[idx]) / max(float(seg_lens[idx]), 1e-6)
        px = float(closed[idx, 0] + frac * seg_vecs[idx, 0])
        py = float(closed[idx, 1] + frac * seg_vecs[idx, 1])
        ix = int(np.clip(round(px), 0, w - 1))
        iy = int(np.clip(round(py), 0, h - 1))
        out_pen = max(0.0, -px, px - (w - 1), -py, py - (h - 1))
        dists[i] = float(dt[iy, ix]) + out_pen
    return dists


def _project_points(P: np.ndarray, pts_3d: np.ndarray) -> np.ndarray:
    """用 3x4 投影矩阵把 (N, 3) 3D 点投影为 (N, 2) 像素坐标。"""
    ones = np.ones((len(pts_3d), 1), dtype=np.float64)
    hom = np.hstack([pts_3d, ones]) @ P.T  # (N, 3)
    z = np.where(np.abs(hom[:, 2:3]) > 1e-6, hom[:, 2:3], 1e-6)
    return hom[:, :2] / z


def _hull_iou(pts_2d: np.ndarray, mask: Optional[np.ndarray]) -> float:
    """计算投影 2D 凸包与观测剪影掩膜的 IoU。"""
    if mask is None or mask.size == 0 or len(pts_2d) < 3:
        return 0.0
    h, w = mask.shape[:2]
    hull = cv2.convexHull(np.round(pts_2d).astype(np.int32))
    pred = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(pred, hull, 255)
    obs = mask > 0
    prd = pred > 0
    inter = int(np.count_nonzero(obs & prd))
    union = int(np.count_nonzero(obs | prd))
    return float(inter / max(union, 1))


def _row_centerline_correspondences(
    left_mask: Optional[np.ndarray],
    right_mask: Optional[np.ndarray],
    lm_left: Dict[str, Tuple[float, float]],
    lm_right: Dict[str, Tuple[float, float]],
    mode: str,
    n_samples: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """在柱体区域采样左右剪影中心线对应点，提高三角化测距稳定性。"""
    if left_mask is None or right_mask is None or not lm_left or not lm_right:
        return np.empty((0, 2)), np.empty((0, 2))
    h_l, _ = left_mask.shape[:2]
    h_r, _ = right_mask.shape[:2]
    pts_l: list[list[float]] = []
    pts_r: list[list[float]] = []

    if mode == "rectified_parallel":
        y_top = int(max(lm_left["shoulder_center"][1], lm_right["shoulder_center"][1]))
        y_bot = int(min(lm_left["base_center"][1], lm_right["base_center"][1]))
        if y_bot - y_top < 4:
            return np.empty((0, 2)), np.empty((0, 2))
        for y in np.linspace(y_top, y_bot, n_samples).astype(int):
            if not (0 <= y < min(h_l, h_r)):
                continue
            xs_l = np.where(left_mask[y] > 0)[0]
            xs_r = np.where(right_mask[y] > 0)[0]
            if len(xs_l) >= 3 and len(xs_r) >= 3:
                pts_l.append([0.5 * (float(xs_l[0]) + float(xs_l[-1])), float(y)])
                pts_r.append([0.5 * (float(xs_r[0]) + float(xs_r[-1])), float(y)])
    else:
        for frac in np.linspace(0.1, 0.9, n_samples):
            yl = int(round(lm_left["shoulder_center"][1] + frac * (lm_left["base_center"][1] - lm_left["shoulder_center"][1])))
            yr = int(round(lm_right["shoulder_center"][1] + frac * (lm_right["base_center"][1] - lm_right["shoulder_center"][1])))
            if not (0 <= yl < h_l and 0 <= yr < h_r):
                continue
            xs_l = np.where(left_mask[yl] > 0)[0]
            xs_r = np.where(right_mask[yr] > 0)[0]
            if len(xs_l) >= 3 and len(xs_r) >= 3:
                pts_l.append([0.5 * (float(xs_l[0]) + float(xs_l[-1])), float(yl)])
                pts_r.append([0.5 * (float(xs_r[0]) + float(xs_r[-1])), float(yr)])
    return np.asarray(pts_l, dtype=np.float64), np.asarray(pts_r, dtype=np.float64)


def reconstruct_stereo_pair(
    left_wf_full: WireframeResult,
    right_wf_full: WireframeResult,
    geom: StereoGeometry,
    *,
    left_mask_full: Optional[np.ndarray] = None,
    right_mask_full: Optional[np.ndarray] = None,
    pair_name: str = "pair_0001",
    max_epipolar_error_ratio: float = 0.04,
    pitch_hint_deg: Optional[float] = None,
    relocalized_side: Optional[str] = None,
) -> StereoPairResult:
    """对单组同步左右线框/剪影执行双目 3D 重建（三角化 + 俯拍倾角 + 轮廓距离变换联合优化）。"""
    warnings: List[str] = []
    if relocalized_side:
        warnings.append(f"已触发极线互助重定位（修正 {relocalized_side} 侧视图）。")
    w_img, h_img = geom.image_size
    lm_l = _canonical_landmarks(left_wf_full)
    lm_r = _canonical_landmarks(right_wf_full)
    if not lm_l or not lm_r:
        warnings.append("左右视图缺少完整线框关键点，无法完成双目三角化。")
        return _invalid_pair_result(pair_name, geom, warnings)

    # 1) 极线一致性检查
    if geom.mode == "rectified_parallel":
        epi_errors = [
            abs(lm_l[k][1] - lm_r[k][1]) for k in ("apex", "shoulder_center", "base_center")
        ]
    else:
        epi_errors = [
            _sampson_epipolar_error_px(geom.F, np.asarray(lm_l[k]), np.asarray(lm_r[k]))
            for k in ("apex", "shoulder_center", "base_center")
        ]
    epipolar_error_px = float(np.mean(epi_errors))
    max_epi_px = max(20.0, float(h_img) * float(max_epipolar_error_ratio))
    if epipolar_error_px > max_epi_px:
        warnings.append(
            f"双目极线误差偏大（{epipolar_error_px:.1f} px > {max_epi_px:.1f} px），"
            "左右视图可能未对准同一晶体或存在遮挡漂移。"
        )

    # 2) Level 1: 关键点 + 柱体中心线三角化
    key_l = np.array([lm_l["apex"], lm_l["shoulder_center"], lm_l["base_center"]], dtype=np.float64)
    key_r = np.array([lm_r["apex"], lm_r["shoulder_center"], lm_r["base_center"]], dtype=np.float64)
    cl_l, cl_r = _row_centerline_correspondences(left_mask_full, right_mask_full, lm_l, lm_r, geom.mode)
    all_l = np.vstack([key_l, cl_l]) if len(cl_l) else key_l
    all_r = np.vstack([key_r, cl_r]) if len(cl_r) else key_r

    pts_3d = triangulate_points(geom.P_left, geom.P_right, all_l, all_r)
    finite_mask = np.isfinite(pts_3d).all(axis=1)
    valid_z = finite_mask & (pts_3d[:, 2] > 0.05) & (pts_3d[:, 2] < 20.0)
    if int(np.count_nonzero(valid_z)) < 2:
        neg_z = finite_mask & (pts_3d[:, 2] < -0.05)
        if int(np.count_nonzero(neg_z)) >= 2:
            warnings.append(
                "检测到负视差（三角化深度为负），疑似左/右相机顺序选反；"
                "请在实时控制栏互换相机 A 与相机 B，或检查双目标定与左右输入目录顺序。"
            )
        else:
            warnings.append("双目三角化深度无效（视差非正或超出合理工作距离 0.05–20 m）。")
        return _invalid_pair_result(pair_name, geom, warnings, epipolar_error_px=epipolar_error_px)

    key_3d = pts_3d[:3]
    valid_pts = pts_3d[valid_z]
    zc_init = float(np.median(valid_pts[:, 2]))
    xc_init = float(np.median(valid_pts[:, 0]))
    y_base_init = float(key_3d[2, 1]) if valid_z[2] else float(np.max(valid_pts[:, 1]))

    # 俯拍倾角初值：优先由三角化的 3D 晶体竖轴向量 (apex - base) 自动反推
    if pitch_hint_deg is not None:
        pitch_init = float(np.radians(np.clip(float(pitch_hint_deg), -10.0, 60.0)))
    elif valid_z[0] and valid_z[2]:
        pitch_init = _estimate_pitch_from_spine(key_3d[0], key_3d[2])
    else:
        pitch_init = 0.0

    # 由 3D 三角化直接获取初始公制高度（对俯拍角天然不变）；若个别关键点异常则按 cos(pitch) 补偿针孔换算
    f_px = max(geom.focal_length_px, 1.0)
    obs_l_len_px = float(left_wf_full.geometry_px.get("length_px", 0.0))
    obs_r_len_px = float(right_wf_full.geometry_px.get("length_px", 0.0))
    obs_l_hb_px = float(left_wf_full.geometry_px.get("body_height_px", 0.0))
    obs_l_hp_px = float(left_wf_full.geometry_px.get("pyramid_height_px", 0.0))
    cos_p = max(float(np.cos(pitch_init)), 0.35)

    if valid_z[0] and valid_z[1] and valid_z[2]:
        hb_init = float(np.linalg.norm(key_3d[2] - key_3d[1]))
        hp_init = float(np.linalg.norm(key_3d[1] - key_3d[0]))
    else:
        hb_init = (obs_l_hb_px * zc_init / f_px) / cos_p
        hp_init = (obs_l_hp_px * zc_init / f_px) / cos_p

    l_init_left = obs_l_len_px * zc_init / f_px
    l_init_right = obs_r_len_px * zc_init / f_px
    l_init = max(l_init_left, l_init_right, 0.01)
    prior_ratio = float(
        0.5 * (
            left_wf_full.geometry_px.get("depth_ratio_estimate", 0.85)
            + right_wf_full.geometry_px.get("depth_ratio_estimate", 0.85)
        )
    )
    prior_ratio = float(np.clip(prior_ratio, 0.45, 1.25))
    w_init = float(np.clip(min(l_init_left, l_init_right) if geom.convergence_angle_deg >= 25.0 else l_init * prior_ratio, 0.005, 0.8))
    hb_init = float(np.clip(hb_init, 0.005, 1.5))
    hp_init = float(np.clip(hp_init, 0.002, 1.0))

    # 3) Level 2: 双视角 9 自由度 3D 参数化模型联合优化 (L, W, Hb, Hp, Xc, Y_base, Zc, yaw, pitch)
    obs_l_apex = np.asarray(lm_l["apex"], dtype=np.float64)
    obs_l_sh = np.asarray(lm_l["shoulder_center"], dtype=np.float64)
    obs_l_base = np.asarray(lm_l["base_center"], dtype=np.float64)
    obs_r_apex = np.asarray(lm_r["apex"], dtype=np.float64)
    obs_r_sh = np.asarray(lm_r["shoulder_center"], dtype=np.float64)
    obs_r_base = np.asarray(lm_r["base_center"], dtype=np.float64)

    # 预计算左右观测剪影边界的 2D 距离变换（用于俯拍与斜角姿态下的轮廓 Chamfer 精配准）
    dt_left = _boundary_distance_transform(left_mask_full)
    dt_right = _boundary_distance_transform(right_mask_full)
    use_dt = dt_left is not None and dt_right is not None

    # 夹角 + 俯拍角自适应深度先验正则：
    # 大汇聚角（>=35°）或大俯拍角（>=20° 且有轮廓 DT）时 W 的可观测性显著增强，减小先验权重。
    alpha = geom.convergence_angle_deg
    pitch_deg_init = float(np.degrees(pitch_init))
    if alpha >= 35.0:
        reg_weight = 1.5
    elif alpha >= 20.0 or (pitch_deg_init >= 20.0 and use_dt):
        reg_weight = 5.0
    else:
        reg_weight = 16.0

    def _residuals(params: np.ndarray) -> np.ndarray:
        L, W, Hb, Hp, xc, yb, zc, yaw, pitch = params
        verts_3d = _crystal_vertices_camera_frame(L, W, Hb, Hp, xc, yb, zc, yaw, pitch)
        proj_l = _project_points(geom.P_left, verts_3d)
        proj_r = _project_points(geom.P_right, verts_3d)

        # 左/右图预测关键点（俯拍时可见底边为前景最低点 max(y)，平视时 max == mean）
        pred_l_apex = proj_l[8]
        pred_l_sh_y = float(np.mean(proj_l[4:8, 1]))
        pred_l_base_y = float(proj_l[0:4, 1].max())
        pred_l_cx = float(0.5 * (proj_l[0:8, 0].min() + proj_l[0:8, 0].max()))
        pred_l_w = float(proj_l[0:8, 0].max() - proj_l[0:8, 0].min())

        pred_r_apex = proj_r[8]
        pred_r_sh_y = float(np.mean(proj_r[4:8, 1]))
        pred_r_base_y = float(proj_r[0:4, 1].max())
        pred_r_cx = float(0.5 * (proj_r[0:8, 0].min() + proj_r[0:8, 0].max()))
        pred_r_w = float(proj_r[0:8, 0].max() - proj_r[0:8, 0].min())

        core = np.array([
            pred_l_apex[0] - obs_l_apex[0],
            pred_l_apex[1] - obs_l_apex[1],
            pred_l_cx - obs_l_base[0],
            pred_l_sh_y - obs_l_sh[1],
            pred_l_base_y - obs_l_base[1],
            pred_l_w - obs_l_len_px,
            pred_r_apex[0] - obs_r_apex[0],
            pred_r_apex[1] - obs_r_apex[1],
            pred_r_cx - obs_r_base[0],
            pred_r_sh_y - obs_r_sh[1],
            pred_r_base_y - obs_r_base[1],
            pred_r_w - obs_r_len_px,
            reg_weight * (W / max(L, 1e-4) - prior_ratio),
            # 轻度约束俯拍角不要偏离三角化初值过远
            6.0 * (pitch - pitch_init),
        ], dtype=np.float64)

        if use_dt:
            d_l = _sample_projected_hull_distances(proj_l, dt_left, n_samples=16) * 0.45
            d_r = _sample_projected_hull_distances(proj_r, dt_right, n_samples=16) * 0.45
            return np.concatenate([core, d_l, d_r])
        return core

    x0 = np.array([l_init, w_init, hb_init, hp_init, xc_init, y_base_init, zc_init, 0.0, pitch_init], dtype=np.float64)
    lower = np.array([
        0.005, 0.005, 0.005, 0.001,
        xc_init - 0.5, y_base_init - 0.5, max(0.05, zc_init * 0.4),
        -np.pi * 0.5, np.radians(-15.0),
    ])
    upper = np.array([
        0.80, 0.80, 1.50, 1.00,
        xc_init + 0.5, y_base_init + 0.5, zc_init * 2.5,
        np.pi * 0.5, np.radians(60.0),
    ])
    x0 = np.clip(x0, lower + 1e-5, upper - 1e-5)

    try:
        opt = least_squares(_residuals, x0, bounds=(lower, upper), loss="soft_l1", max_nfev=140)
        L_opt, W_opt, Hb_opt, Hp_opt, xc_opt, yb_opt, zc_opt, yaw_opt, pitch_opt = [float(v) for v in opt.x]
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"双视角联合优化回退三角化初值：{exc}")
        L_opt, W_opt, Hb_opt, Hp_opt, xc_opt, yb_opt, zc_opt, yaw_opt, pitch_opt = [float(v) for v in x0]

    # 保证 L >= W（长边为 length，侧向深度为 width）
    if W_opt > L_opt:
        L_opt, W_opt = W_opt, L_opt
        yaw_opt = float(yaw_opt + np.pi * 0.5)

    verts_final = _crystal_vertices_camera_frame(L_opt, W_opt, Hb_opt, Hp_opt, xc_opt, yb_opt, zc_opt, yaw_opt, pitch_opt)
    proj_l_final = _project_points(geom.P_left, verts_final)
    proj_r_final = _project_points(geom.P_right, verts_final)
    iou_l = _hull_iou(proj_l_final, left_mask_full)
    iou_r = _hull_iou(proj_r_final, right_mask_full)

    if geom.convergence_angle_deg >= 25.0:
        depth_source = "stereo_two_view_visual_hull"
    elif float(np.degrees(pitch_opt)) >= 15.0 and use_dt:
        depth_source = "stereo_pitched_contour_fit"
    else:
        depth_source = "stereo_triangulation_with_shape_prior"

    vol_m3 = compute_volume(L_opt, W_opt, Hb_opt, Hp_opt)
    epi_factor = float(np.clip(1.0 - epipolar_error_px / max(max_epi_px * 2.0, 1.0), 0.1, 1.0))
    vis_factor = 0.5 * (float(left_wf_full.visible_ratio) + float(right_wf_full.visible_ratio))
    iou_factor = 0.5 * (iou_l + iou_r) if (left_mask_full is not None and right_mask_full is not None) else 0.7
    quality_weight = float(max(0.05, epi_factor * (0.4 + 0.3 * vis_factor + 0.3 * iou_factor)))

    return StereoPairResult(
        pair_name=pair_name,
        valid=True,
        mode=geom.mode,
        dimensions_m={
            "length": L_opt,
            "width": W_opt,
            "body_height": Hb_opt,
            "pyramid_height": Hp_opt,
            "total_height": Hb_opt + Hp_opt,
        },
        center_3d_m=(xc_opt, yb_opt - 0.5 * (Hb_opt + Hp_opt) * float(np.cos(pitch_opt)), zc_opt),
        yaw_rad=yaw_opt,
        pitch_rad=pitch_opt,
        volume_m3=vol_m3,
        epipolar_error_px=epipolar_error_px,
        triangulated_distance_m=zc_opt,
        reprojection_iou_left=iou_l,
        reprojection_iou_right=iou_r,
        baseline_m=geom.baseline_m,
        convergence_angle_deg=geom.convergence_angle_deg,
        depth_source=depth_source,
        quality_weight=quality_weight,
        relocalized_side=relocalized_side,
        left_wireframe_2d=proj_l_final,
        right_wireframe_2d=proj_r_final,
        warnings=warnings,
    )


def _invalid_pair_result(
    pair_name: str,
    geom: StereoGeometry,
    warnings: List[str],
    epipolar_error_px: float = 0.0,
) -> StereoPairResult:
    return StereoPairResult(
        pair_name=pair_name,
        valid=False,
        mode=geom.mode,
        dimensions_m={"length": 0.0, "width": 0.0, "body_height": 0.0, "pyramid_height": 0.0, "total_height": 0.0},
        center_3d_m=(0.0, 0.0, 0.0),
        yaw_rad=0.0,
        pitch_rad=0.0,
        volume_m3=0.0,
        epipolar_error_px=epipolar_error_px,
        triangulated_distance_m=0.0,
        reprojection_iou_left=0.0,
        reprojection_iou_right=0.0,
        baseline_m=geom.baseline_m,
        convergence_angle_deg=geom.convergence_angle_deg,
        depth_source="stereo_failed",
        quality_weight=0.0,
        warnings=warnings,
    )


def _epipolar_band_box_norm(
    strong_bbox: Tuple[int, int, int, int],
    geom: StereoGeometry,
    *,
    strong_is_left: bool,
    min_depth_m: float = 0.15,
    max_depth_m: float = 3.5,
) -> Tuple[float, float, float, float]:
    """将高质量一侧的晶体框沿极线约束映射到另一侧的归一化搜索窗 (x1, y1, x2, y2)。"""
    w_img, h_img = geom.image_size
    x1, y1, x2, y2 = strong_bbox
    bh = max(y2 - y1, 10)
    bw = max(x2 - x1, 10)

    if geom.mode == "rectified_parallel":
        # 平行极线校正：y 范围一致，x 按合法工作深度范围的视差区间平移
        d_min = geom.focal_length_px * geom.baseline_m / max(max_depth_m, 0.1)
        d_max = geom.focal_length_px * geom.baseline_m / max(min_depth_m, 0.05)
        if strong_is_left:
            tx1 = max(0.0, x1 - d_max)
            tx2 = min(float(w_img), x2 - d_min + bw * 0.25)
        else:
            tx1 = max(0.0, x1 + d_min - bw * 0.25)
            tx2 = min(float(w_img), x2 + d_max)
        ty1 = max(0.0, y1 - bh * 0.18)
        ty2 = min(float(h_img), y2 + bh * 0.18)
    else:
        # 通用大夹角模式：把强侧四角点映射为弱侧极线，取在图像范围内的 y 包络
        F_use = geom.F if strong_is_left else geom.F.T
        ys_hit: list[float] = []
        for cx, cy in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
            line = F_use @ np.array([float(cx), float(cy), 1.0], dtype=np.float64)
            a, b, c = float(line[0]), float(line[1]), float(line[2])
            if abs(b) > 1e-6:
                for x_test in (0.0, float(w_img) * 0.5, float(w_img)):
                    y_test = -(a * x_test + c) / b
                    if -h_img * 0.2 <= y_test <= h_img * 1.2:
                        ys_hit.append(y_test)
        if ys_hit:
            ty1 = max(0.0, min(ys_hit) - bh * 0.15)
            ty2 = min(float(h_img), max(ys_hit) + bh * 0.15)
        else:
            ty1 = max(0.0, y1 - bh * 0.25)
            ty2 = min(float(h_img), y2 + bh * 0.25)
        tx1, tx2 = 0.0, float(w_img)

    if tx2 - tx1 < w_img * 0.08:
        tx1, tx2 = 0.0, float(w_img)
    if ty2 - ty1 < h_img * 0.08:
        ty1 = max(0.0, y1 - bh * 0.25)
        ty2 = min(float(h_img), y2 + bh * 0.25)
    return (
        float(np.clip(tx1 / w_img, 0.0, 0.98)),
        float(np.clip(ty1 / h_img, 0.0, 0.98)),
        float(np.clip(tx2 / w_img, 0.02, 1.0)),
        float(np.clip(ty2 / h_img, 0.02, 1.0)),
    )


def epipolar_guided_relocalize(
    out_l: Any,
    out_r: Any,
    frame_l: InputFrame,
    frame_r: InputFrame,
    geom: StereoGeometry,
    cfg: Stage1Config,
    segmenter: Any,
    *,
    max_epipolar_error_ratio: float = 0.04,
) -> Tuple[Any, Any, Optional[str]]:
    """当双目极线误差过大或单侧拟合失败时，用强侧极线带引导弱侧重定位。

    返回 ``(final_out_l, final_out_r, relocalized_side)``。
    """
    from dataclasses import replace as _replace
    from .stage1 import _process_frame, _shift_wireframe

    wf_l = _shift_wireframe(out_l.wireframe, out_l.roi.bbox[0], out_l.roi.bbox[1])
    wf_r = _shift_wireframe(out_r.wireframe, out_r.roi.bbox[0], out_r.roi.bbox[1])
    lm_l = _canonical_landmarks(wf_l)
    lm_r = _canonical_landmarks(wf_r)
    h_img = geom.image_size[1]
    max_epi_px = max(20.0, float(h_img) * float(max_epipolar_error_ratio))

    def _pair_epi_err(l_map: dict, r_map: dict) -> float:
        if not l_map or not r_map:
            return float("inf")
        if geom.mode == "rectified_parallel":
            return float(np.mean([abs(l_map[k][1] - r_map[k][1]) for k in ("apex", "shoulder_center", "base_center")]))
        return float(np.mean([
            _sampson_epipolar_error_px(geom.F, np.asarray(l_map[k]), np.asarray(r_map[k]))
            for k in ("apex", "shoulder_center", "base_center")
        ]))

    old_err = _pair_epi_err(lm_l, lm_r)
    needs_retry = (
        old_err > max_epi_px
        or (out_l.wireframe.fit_ready != out_r.wireframe.fit_ready)
    )
    if not needs_retry:
        return out_l, out_r, None

    score_l = (1.0 if out_l.wireframe.fit_ready else 0.0) + float(out_l.selection_confidence)
    score_r = (1.0 if out_r.wireframe.fit_ready else 0.0) + float(out_r.selection_confidence)
    strong_is_left = score_l >= score_r
    strong_out = out_l if strong_is_left else out_r
    weak_frame = frame_r if strong_is_left else frame_l
    if weak_frame.image_bgr is None:
        return out_l, out_r, None

    comp = strong_out.roi.component_bbox
    strong_box = comp if (comp[2] > comp[0] and comp[3] > comp[1]) else strong_out.roi.bbox
    band_norm = _epipolar_band_box_norm(strong_box, geom, strong_is_left=strong_is_left)
    retry_cfg = _replace(
        cfg,
        localize=_replace(
            cfg.localize,
            preselection_enabled=True,
            preselection_roi=band_norm,
            preselection_search_margin=0.25,
        ),
    )
    try:
        retried = _process_frame(weak_frame, retry_cfg, segmenter, calibration=None)
    except Exception:  # noqa: BLE001
        return out_l, out_r, None

    retried_wf = _shift_wireframe(retried.wireframe, retried.roi.bbox[0], retried.roi.bbox[1])
    retried_lm = _canonical_landmarks(retried_wf)
    new_err = _pair_epi_err(lm_l, retried_lm) if strong_is_left else _pair_epi_err(retried_lm, lm_r)

    if new_err < old_err * 0.85 or (not (out_r if strong_is_left else out_l).wireframe.fit_ready and retried.wireframe.fit_ready):
        side = "right" if strong_is_left else "left"
        log(f"[{weak_frame.name}] 极线互助重定位生效（{side}）：极线误差 {old_err:.1f}px -> {new_err:.1f}px")
        if strong_is_left:
            return out_l, retried, side
        return retried, out_r, side
    return out_l, out_r, None


def _mad_weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 1:
        return float(values[0])
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med))) + 1e-9
    keep = np.abs(values - med) <= 3.5 * mad
    if np.any(keep):
        values, weights = values[keep], weights[keep]
    return float(np.sum(values * weights) / max(float(np.sum(weights)), 1e-9))


def consolidate_stereo_pairs(
    pair_results: List[StereoPairResult],
    previous_length_cm: Optional[float] = None,
) -> Dict[str, Any]:
    """将多组同步双目 3D 重建结果在公制空间做稳健聚合，返回与前端兼容的 metric 字典。"""
    valid_pairs = [p for p in pair_results if p.valid and p.dimensions_m["length"] > 0]
    if not valid_pairs:
        return {}

    weights = np.array([max(p.quality_weight, 1e-3) for p in valid_pairs], dtype=np.float64)
    length_arr = np.array([p.dimensions_m["length"] for p in valid_pairs], dtype=np.float64)
    width_arr = np.array([p.dimensions_m["width"] for p in valid_pairs], dtype=np.float64)
    length_m = _mad_weighted_mean(length_arr, weights)
    width_m = _mad_weighted_mean(width_arr, weights)
    body_m = _mad_weighted_mean(np.array([p.dimensions_m["body_height"] for p in valid_pairs]), weights)
    pyr_m = _mad_weighted_mean(np.array([p.dimensions_m["pyramid_height"] for p in valid_pairs]), weights)
    total_m = body_m + pyr_m
    dist_m = _mad_weighted_mean(np.array([p.triangulated_distance_m for p in valid_pairs]), weights)
    pitch_deg = float(np.degrees(_mad_weighted_mean(np.array([p.pitch_rad for p in valid_pairs]), weights)))

    # 多组双目对覆盖不同旋转角度时，在公制域利用旋转包络进一步收紧 (L, W)
    depth_source = valid_pairs[-1].depth_source
    if len(valid_pairs) >= 4:
        med_l = float(np.median(length_arr))
        spread = (float(length_arr.max()) - float(length_arr.min())) / max(med_l, 1e-6)
        if spread >= 0.15:
            p_min = float(length_arr.min())
            p_max = float(length_arr.max())
            if p_max > p_min * 1.05:
                l_env = float(np.sqrt(max(p_max * p_max - p_min * p_min, p_min * p_min)))
                w_env = float(np.clip(min(p_min, l_env), 0.25 * l_env, l_env))
                length_m = 0.5 * length_m + 0.5 * l_env
                width_m = 0.5 * width_m + 0.5 * w_env
                depth_source = "stereo_multipair_metric_envelope"

    length_cm = length_m * 100.0
    width_cm = width_m * 100.0
    body_cm = body_m * 100.0
    pyr_cm = pyr_m * 100.0
    total_cm = total_m * 100.0
    volume_cm3 = compute_volume(length_cm, width_cm, body_cm, pyr_cm)
    volume_m3 = volume_cm3 * 1e-6

    mean_epi = float(np.mean([p.epipolar_error_px for p in valid_pairs]))
    mean_iou = float(np.mean([0.5 * (p.reprojection_iou_left + p.reprojection_iou_right) for p in valid_pairs]))
    angle_deg = float(valid_pairs[-1].convergence_angle_deg)
    baseline_m = float(valid_pairs[-1].baseline_m)

    # 透明的相对误差估计：大夹角、俯拍轮廓配准或多组旋转双目具有更低的深度不确定性
    if angle_deg >= 25.0 or depth_source == "stereo_multipair_metric_envelope":
        uncertainty_pct = round(max(4.0, 10.0 - min(len(valid_pairs), 5) * 0.8 + mean_epi * 0.15), 1)
    elif depth_source == "stereo_pitched_contour_fit":
        uncertainty_pct = round(max(6.0, 13.0 - min(len(valid_pairs), 5) * 0.9 + mean_epi * 0.18), 1)
    else:
        uncertainty_pct = round(max(8.0, 18.0 - min(len(valid_pairs), 5) * 1.0 + mean_epi * 0.2), 1)

    metric: Dict[str, Any] = {
        "volume": volume_cm3,
        "volume_m3": volume_m3,
        "unit": "cm³",
        "dimensions_cm": {
            "length": length_cm,
            "width": width_cm,
            "body_height": body_cm,
            "pyramid_height": pyr_cm,
            "total_height": total_cm,
        },
        "scale_info": {
            "method": "stereo_3d",
            "mode": valid_pairs[-1].mode,
            "distance_m": dist_m,
            "baseline_m": baseline_m,
            "convergence_angle_deg": angle_deg,
            "estimated_pitch_deg": round(pitch_deg, 1),
            "valid_pair_count": len(valid_pairs),
            "total_pair_count": len(pair_results),
            "epipolar_error_px": mean_epi,
            "reprojection_iou": mean_iou,
            "depth_source": depth_source,
            "volume_uncertainty_pct": uncertainty_pct,
        },
        "stereo_metrics": {
            "baseline_m": baseline_m,
            "convergence_angle_deg": angle_deg,
            "estimated_pitch_deg": round(pitch_deg, 1),
            "triangulated_distance_m": dist_m,
            "epipolar_error_px": mean_epi,
            "reprojection_iou_left": float(np.mean([p.reprojection_iou_left for p in valid_pairs])),
            "reprojection_iou_right": float(np.mean([p.reprojection_iou_right for p in valid_pairs])),
            "depth_source": depth_source,
            "volume_uncertainty_pct": uncertainty_pct,
            "valid_pair_count": len(valid_pairs),
        },
    }
    return apply_growth_constraints(metric, previous_length_cm)


def render_stereo_diagnostic(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    pair_result: StereoPairResult,
) -> np.ndarray:
    """渲染左右并排双目诊断图（含水平极线参考线与 3D 晶体线框重投影）。"""
    l_vis = left_bgr.copy()
    r_vis = right_bgr.copy()
    edges = edge_index_pairs()

    def _draw_wireframe(img: np.ndarray, pts_2d: Optional[np.ndarray]) -> None:
        if pts_2d is None or len(pts_2d) < 9:
            return
        thickness = max(2, int(min(img.shape[:2]) / 450))
        for a, b in edges:
            p1 = (int(round(pts_2d[a, 0])), int(round(pts_2d[a, 1])))
            p2 = (int(round(pts_2d[b, 0])), int(round(pts_2d[b, 1])))
            cv2.line(img, p1, p2, (0, 255, 255), thickness, cv2.LINE_AA)

    _draw_wireframe(l_vis, pair_result.left_wireframe_2d)
    _draw_wireframe(r_vis, pair_result.right_wireframe_2d)

    if l_vis.shape[0] != r_vis.shape[0]:
        th = min(l_vis.shape[0], r_vis.shape[0])
        l_vis = cv2.resize(l_vis, (round(l_vis.shape[1] * th / l_vis.shape[0]), th))
        r_vis = cv2.resize(r_vis, (round(r_vis.shape[1] * th / r_vis.shape[0]), th))

    combined = cv2.hconcat([l_vis, r_vis])
    if pair_result.mode == "rectified_parallel":
        step = max(40, combined.shape[0] // 10)
        for y in range(step, combined.shape[0], step):
            cv2.line(combined, (0, y), (combined.shape[1] - 1, y), (80, 180, 80), 1)
    return combined


def run_stereo_batch(
    left_input: str,
    right_input: str,
    stereo_parameters_path: Optional[str],
    output_dir: str = "data/results/stereo",
    *,
    base_cfg: Optional[Stage1Config] = None,
    clean_output: bool = True,
    progress_callback: Optional[Callable[[int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """离线双目批处理入口：读取同步左右图片目录或左右视频，输出公制 3D 体积。"""
    from .stage1 import (
        FrameOutput,
        Stage1Cancelled,
        _process_frame,
        _release_frame_buffers,
        _shift_wireframe,
        build_segmenter,
        finalize_stage1,
        write_frame_products,
    )

    section("双目 3D 晶体体积估计（批处理）")
    stereo_params = load_stereo_parameters(stereo_parameters_path)
    log(
        f"已加载双目标定：{stereo_params.source_path}，"
        f"基线={stereo_params.baseline_m * 1000:.1f} mm，夹角={stereo_params.convergence_angle_deg:.1f}°"
    )

    cfg = base_cfg or Stage1Config(input_path=left_input, output_dir=output_dir, clean_output=clean_output)
    cfg.output_dir = output_dir
    cfg.undistort = False  # 由 prepare_stereo_pair 统一完成极线校正/去畸变

    layout = OutputLayout(Path(output_dir).expanduser().resolve()).prepare(clean=clean_output)
    left_frames = list(iter_inputs(left_input, cfg.num_frames, cfg.frame_start_ratio, cfg.frame_end_ratio, cfg.max_input_side))
    right_frames = list(iter_inputs(right_input, cfg.num_frames, cfg.frame_start_ratio, cfg.frame_end_ratio, cfg.max_input_side))
    pair_count = min(len(left_frames), len(right_frames))
    if pair_count == 0:
        raise RuntimeError("左右输入中没有可配对的有效图像帧。")
    if len(left_frames) != len(right_frames):
        warn(f"左右输入帧数不一致（左={len(left_frames)}，右={len(right_frames)}），按前 {pair_count} 组配对。")

    segmenter = build_segmenter(cfg)
    frame_outputs: List[FrameOutput] = []
    pair_results: List[StereoPairResult] = []
    failed_pairs: List[Dict[str, str]] = []
    geom_cache: Optional[StereoGeometry] = None

    try:
        for idx in range(pair_count):
            if should_cancel is not None and should_cancel():
                raise Stage1Cancelled("双目任务已被取消")
            pair_name = f"pair_{idx + 1:04d}"
            try:
                lf = left_frames[idx]
                rf = right_frames[idx]
                if lf.image_bgr is None or rf.image_bgr is None:
                    raise ValueError("左右输入图像为空")
                h, w = lf.image_bgr.shape[:2]
                if rf.image_bgr.shape[:2] != (h, w):
                    rf.image_bgr = cv2.resize(rf.image_bgr, (w, h), interpolation=cv2.INTER_AREA)
                if geom_cache is None or geom_cache.image_size != (w, h):
                    geom_cache = build_stereo_geometry(stereo_params, (w, h))

                l_prep, r_prep = prepare_stereo_pair(lf.image_bgr, rf.image_bgr, geom_cache)
                f_l = InputFrame(f"{pair_name}_left", l_prep, lf.source_path, idx * 2, camera_id="left")
                f_r = InputFrame(f"{pair_name}_right", r_prep, rf.source_path, idx * 2 + 1, camera_id="right")

                out_l = _process_frame(f_l, cfg, segmenter, calibration=None)
                out_r = _process_frame(f_r, cfg, segmenter, calibration=None)
                out_l, out_r, reloc_side = epipolar_guided_relocalize(
                    out_l, out_r, f_l, f_r, geom_cache, cfg, segmenter
                )

                mask_l_full = np.zeros((h, w), dtype=np.uint8)
                lx1, ly1, lx2, ly2 = out_l.roi.bbox
                if out_l.mask is not None:
                    mask_l_full[ly1:ly2, lx1:lx2] = out_l.mask
                mask_r_full = np.zeros((h, w), dtype=np.uint8)
                rx1, ry1, rx2, ry2 = out_r.roi.bbox
                if out_r.mask is not None:
                    mask_r_full[ry1:ry2, rx1:rx2] = out_r.mask

                wf_l_full = _shift_wireframe(out_l.wireframe, lx1, ly1)
                wf_r_full = _shift_wireframe(out_r.wireframe, rx1, ry1)
                pr = reconstruct_stereo_pair(
                    wf_l_full, wf_r_full, geom_cache,
                    left_mask_full=mask_l_full, right_mask_full=mask_r_full,
                    pair_name=pair_name,
                    relocalized_side=reloc_side,
                )
                pair_results.append(pr)

                diag = render_stereo_diagnostic(l_prep, r_prep, pr)
                _imwrite(str(layout.debug(pair_name, "stereo")), diag)

                write_frame_products(layout, out_l)
                write_frame_products(layout, out_r)
                _release_frame_buffers(out_l)
                _release_frame_buffers(out_r)
                frame_outputs.extend([out_l, out_r])
            except Stage1Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                failed_pairs.append({"pair_name": pair_name, "error": f"{type(exc).__name__}: {exc}"})
                warn(f"[{pair_name}] 双目对处理失败，跳过并继续：{exc}")
                continue
            if progress_callback is not None:
                progress_callback(idx + 1)

        if not frame_outputs:
            details = "；".join(f"{item['pair_name']}: {item['error']}" for item in failed_pairs)
            raise RuntimeError(f"所有双目图像对均处理失败。{details}")
        summary = finalize_stage1(cfg, layout, frame_outputs)
    except Exception:
        raise

    stereo_metric = consolidate_stereo_pairs(pair_results)
    if stereo_metric:
        from .visualize import render_geometry_preview

        summary["metric"] = stereo_metric
        summary["stereo_metrics"] = stereo_metric.get("stereo_metrics", {})
        _imwrite(
            str(layout.geometry_preview()),
            render_geometry_preview(summary["geometry_px"], metric=stereo_metric),
        )
    summary["failed_pairs"] = failed_pairs
    summary["stereo_pairs"] = [
        {
            "pair_name": p.pair_name,
            "valid": p.valid,
            "mode": p.mode,
            "dimensions_cm": {k: v * 100.0 for k, v in p.dimensions_m.items()},
            "volume_cm3": p.volume_m3 * 1e6,
            "triangulated_distance_m": p.triangulated_distance_m,
            "epipolar_error_px": p.epipolar_error_px,
            "reprojection_iou_left": p.reprojection_iou_left,
            "reprojection_iou_right": p.reprojection_iou_right,
            "depth_source": p.depth_source,
            "warnings": p.warnings,
        }
        for p in pair_results
    ]
    layout.result_json().write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


__all__ = [
    "StereoGeometry",
    "StereoPairResult",
    "build_stereo_geometry",
    "consolidate_stereo_pairs",
    "epipolar_guided_relocalize",
    "prepare_stereo_pair",
    "reconstruct_stereo_pair",
    "render_stereo_diagnostic",
    "run_stereo_batch",
    "triangulate_points",
]
