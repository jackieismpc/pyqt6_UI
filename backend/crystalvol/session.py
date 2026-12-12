# -*- coding: utf-8 -*-
"""增量多视角联合估计会话（实时拍摄用）。

用于「实时」模式：用户对同一个晶体从不同视角连续拍多张照片，每拍一张就在原来
已建好的几何模型上继续优化。语义是「累积 + 重新联合拟合」：

- 分割器（SAM2）与配置只初始化一次，常驻整个会话，避免每张照片重复加载模型；
- 每调用一次 add_frame()，就把这张照片处理成一帧、并入已累积的帧集合，
  然后对「当前累积的全部帧」重新做跨帧稳健联合拟合（复用 stage1 的
  _select_consensus_pool / _consolidate_geometry），得到在旧模型基础上被这张
  新照片进一步约束、优化后的单一晶体几何；
- 产物目录布局与命名与批处理 stage1 完全一致，因此前端展示逻辑无需区分两条路径。

与「单目单视角深度为启发式」的现实一致：视角越多、约束越强，联合拟合越稳。
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import Stage1Config
from .camera_parameters import CameraParameters, StereoParameters, load_camera_calibration
from .io import InputFrame, OutputLayout, _imwrite, _resize_max_side
from .logging_utils import log, section, warn
from .segmentation import CrystalSegmenter
from .stage1 import (
    FrameOutput,
    _process_frame,
    _release_frame_buffers,
    _shift_wireframe,
    build_segmenter,
    finalize_stage1,
    write_frame_products,
)
from .stereo import (
    StereoGeometry,
    StereoPairResult,
    build_stereo_geometry,
    consolidate_stereo_pairs,
    epipolar_guided_relocalize,
    prepare_stereo_pair,
    reconstruct_stereo_pair,
    render_stereo_diagnostic,
)


class Stage1Session:
    """一个晶体的增量多视角会话（支持单目多拍及双目 3D 立体联合估计）。"""

    def __init__(self, output_dir: str, cfg: Optional[Stage1Config] = None,
                 clean: bool = True,
                 camera_calibrations: Optional[Dict[str, CameraParameters]] = None,
                 stereo_parameters: Optional[StereoParameters] = None) -> None:
        self.cfg: Stage1Config = cfg or Stage1Config(
            input_path="realtime://camera", output_dir=output_dir, device="auto",
        )
        # 以传入的 output_dir 为准
        self.cfg.output_dir = output_dir
        self.layout = OutputLayout(Path(output_dir).expanduser().resolve()).prepare(clean=clean)
        section("实时增量会话：初始化分割前端（仅一次）")
        self.segmenter: Optional[CrystalSegmenter] = build_segmenter(self.cfg)
        self.frame_outputs: List[FrameOutput] = []
        self.calibration: Optional[CameraParameters] = None
        self.camera_calibrations: Dict[str, CameraParameters] = dict(camera_calibrations or {})
        self.stereo_parameters: Optional[StereoParameters] = stereo_parameters
        self._stereo_geometry: Optional[StereoGeometry] = None
        self.stereo_pair_results: List[StereoPairResult] = []
        if self.cfg.undistort and self.stereo_parameters is None:
            try:
                self.calibration = load_camera_calibration(self.cfg.camera_parameters)
                log(f"实时会话启用相机去畸变：{self.calibration.source_path}")
            except Exception as exc:  # noqa: BLE001
                warn(f"实时会话相机参数加载失败，跳过去畸变：{exc}")
        elif self.stereo_parameters is not None:
            log(
                f"实时会话启用双目 3D 重建：{self.stereo_parameters.source_path} "
                f"(基线={self.stereo_parameters.baseline_m * 1000:.1f}mm, "
                f"夹角={self.stereo_parameters.convergence_angle_deg:.1f}°)"
            )
        self.previous_roi = None
        self.previous_rois: Dict[str, object] = {}
        self._total_count = 0
        self._pair_count = 0

    @property
    def count(self) -> int:
        """已累积并成功处理的照片数。"""
        return self._total_count

    @property
    def pair_count(self) -> int:
        """已成功加入的双视图组数。单相机会话始终为 0。"""
        return self._pair_count

    def _append_frame(
        self,
        image_bgr: np.ndarray,
        frame_name: str,
        camera_id: str = "default",
        *,
        skip_undistort: bool = False,
        return_full_mask: bool = False,
    ) -> tuple[FrameOutput, Optional[np.ndarray]]:
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            raise ValueError("传入的图像为空，无法加入会话。")

        index = self._total_count
        image = _resize_max_side(image_bgr, self.cfg.max_input_side)
        frame = InputFrame(
            name=frame_name,
            image_bgr=image,
            source_path=f"realtime://{frame_name}",
            index=index,
            camera_id=str(camera_id or "default"),
        )
        calibration = None if skip_undistort else self.camera_calibrations.get(frame.camera_id, self.calibration)
        previous_roi = self.previous_rois.get(frame.camera_id)
        out = _process_frame(
            frame,
            self.cfg,
            self.segmenter,
            previous_roi=previous_roi,
            calibration=calibration,
        )
        full_mask = None
        if return_full_mask and out.mask is not None:
            h, w = image.shape[:2]
            full_mask = np.zeros((h, w), dtype=np.uint8)
            x1, y1, x2, y2 = out.roi.bbox
            full_mask[y1:y2, x1:x2] = out.mask
        write_frame_products(self.layout, out)
        _release_frame_buffers(out)
        self.frame_outputs.append(out)
        self.previous_rois[frame.camera_id] = out.roi
        self.previous_roi = out.roi
        self._total_count += 1
        max_frames = max(int(self.cfg.max_session_frames), 1)
        if len(self.frame_outputs) > max_frames:
            # 历史产物文件保留在 data/results 供追溯，但只保留最近窗口参与
            # 联合拟合，防止实时会话的 CPU/元数据成本无限增长。
            del self.frame_outputs[:-max_frames]
        return out, full_mask

    def _finalize(self) -> Dict[str, object]:
        import json

        summary = finalize_stage1(self.cfg, self.layout, self.frame_outputs)
        if self.stereo_pair_results:
            stereo_metric = consolidate_stereo_pairs(self.stereo_pair_results)
            if stereo_metric:
                from .visualize import render_geometry_preview

                summary["metric"] = stereo_metric
                summary["stereo_metrics"] = stereo_metric.get("stereo_metrics", {})
                _imwrite(
                    str(self.layout.geometry_preview()),
                    render_geometry_preview(summary["geometry_px"], metric=stereo_metric),
                )
        self.layout.result_json().write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if self._total_count > 0 and self._total_count % 20 == 0:
            gc.collect()
        log(f"实时增量：已并入第 {self._total_count} 张图像，"
            f"当前双视图组数={self._pair_count}，"
            f"volume_px3={summary['geometry_px']['volume_px3']:.3e}")
        return summary

    def add_frame(
        self,
        image_bgr: np.ndarray,
        name: Optional[str] = None,
        camera_id: str = "default",
    ) -> Dict[str, object]:
        """并入一张新照片，重新联合拟合，返回与 stage1 一致的 summary。

        参数：
            image_bgr: 摄像头/文件读入的 BGR 图（np.ndarray）。
            name:      帧名，缺省自动编号 frame_01/frame_02/...
        返回：
            summary dict —— 结构与 stage1_result.json 完全一致，可直接喂给前端。
        """
        index = self._total_count
        frame_name = name or f"frame_{index + 1:02d}"
        self._append_frame(image_bgr, frame_name, camera_id=camera_id)
        return self._finalize()

    def add_pair(
        self,
        left_bgr: np.ndarray,
        right_bgr: np.ndarray,
        pair_name: Optional[str] = None,
        left_camera_id: str = "left",
        right_camera_id: str = "right",
    ) -> Dict[str, object]:
        """把一次双相机触发得到的左右图像作为一个双视图组加入。

        若会话已加载双目标定参数（StereoParameters），自动执行极线校正/去畸变、
        三角化测距与双视角 3D 参数化模型联合优化，直接输出真实公制体积。
        """
        pair_index = self._pair_count + 1
        prefix = pair_name or f"pair_{pair_index:04d}"

        if self.stereo_parameters is not None:
            import cv2

            l_img = _resize_max_side(left_bgr, self.cfg.max_input_side)
            r_img = _resize_max_side(right_bgr, self.cfg.max_input_side)
            h, w = l_img.shape[:2]
            if r_img.shape[:2] != (h, w):
                r_img = cv2.resize(r_img, (w, h), interpolation=cv2.INTER_AREA)
            if self._stereo_geometry is None or self._stereo_geometry.image_size != (w, h):
                self._stereo_geometry = build_stereo_geometry(self.stereo_parameters, (w, h))
            l_prep, r_prep = prepare_stereo_pair(l_img, r_img, self._stereo_geometry)
            f_l = InputFrame(f"{prefix}_left", l_prep, f"realtime://{prefix}_left", self._total_count, camera_id=left_camera_id)
            f_r = InputFrame(f"{prefix}_right", r_prep, f"realtime://{prefix}_right", self._total_count + 1, camera_id=right_camera_id)
            out_l = _process_frame(
                f_l, self.cfg, self.segmenter,
                previous_roi=self.previous_rois.get(left_camera_id), calibration=None,
            )
            out_r = _process_frame(
                f_r, self.cfg, self.segmenter,
                previous_roi=self.previous_rois.get(right_camera_id), calibration=None,
            )
            out_l, out_r, reloc_side = epipolar_guided_relocalize(
                out_l, out_r, f_l, f_r, self._stereo_geometry, self.cfg, self.segmenter
            )
            mask_l = np.zeros((h, w), dtype=np.uint8)
            lx1, ly1, lx2, ly2 = out_l.roi.bbox
            if out_l.mask is not None:
                mask_l[ly1:ly2, lx1:lx2] = out_l.mask
            mask_r = np.zeros((h, w), dtype=np.uint8)
            rx1, ry1, rx2, ry2 = out_r.roi.bbox
            if out_r.mask is not None:
                mask_r[ry1:ry2, rx1:rx2] = out_r.mask

            write_frame_products(self.layout, out_l)
            write_frame_products(self.layout, out_r)
            _release_frame_buffers(out_l)
            _release_frame_buffers(out_r)
            self.frame_outputs.extend([out_l, out_r])
            self.previous_rois[left_camera_id] = out_l.roi
            self.previous_rois[right_camera_id] = out_r.roi
            self.previous_roi = out_r.roi
            self._total_count += 2
            max_frames = max(int(self.cfg.max_session_frames), 1)
            if len(self.frame_outputs) > max_frames:
                del self.frame_outputs[:-max_frames]

            wf_l_full = _shift_wireframe(out_l.wireframe, lx1, ly1)
            wf_r_full = _shift_wireframe(out_r.wireframe, rx1, ry1)
            pr = reconstruct_stereo_pair(
                wf_l_full, wf_r_full, self._stereo_geometry,
                left_mask_full=mask_l, right_mask_full=mask_r,
                pair_name=prefix,
                relocalized_side=reloc_side,
            )
            self.stereo_pair_results.append(pr)
            max_pairs = max(int(self.cfg.max_session_frames) // 2, 1)
            if len(self.stereo_pair_results) > max_pairs:
                del self.stereo_pair_results[:-max_pairs]
            diag = render_stereo_diagnostic(l_prep, r_prep, pr)
            _imwrite(str(self.layout.debug(prefix, "stereo")), diag)
            self._pair_count += 1
            return self._finalize()

        self._append_frame(left_bgr, f"{prefix}_left", camera_id=left_camera_id)
        try:
            self._append_frame(right_bgr, f"{prefix}_right", camera_id=right_camera_id)
        except Exception:
            # 左图已经写入产物，保留诊断信息；本次 pair 不计数，调用方会收到异常。
            raise
        self._pair_count += 1
        return self._finalize()

    def reset(self, clean: bool = True) -> None:
        """清空累积帧（开始对一个新晶体建模）；分割器常驻不重建。"""
        self.frame_outputs.clear()
        self.stereo_pair_results.clear()
        self._total_count = 0
        self._pair_count = 0
        self.previous_roi = None
        self.previous_rois.clear()
        self.layout.prepare(clean=clean)

    def close(self) -> None:
        """结束会话并释放历史元数据（共享分割器缓存由应用退出时统一释放）。"""
        self.frame_outputs.clear()
        self.stereo_pair_results.clear()
        self._stereo_geometry = None
        self.previous_roi = None
        self.previous_rois.clear()
        self._pair_count = 0
        self.segmenter = None
