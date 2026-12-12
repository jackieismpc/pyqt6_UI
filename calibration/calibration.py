"""Offline OpenCV chessboard calibration. Capture does not import NumPy/OpenCV."""

from datetime import datetime
import json
import math
from pathlib import Path
import uuid

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_RESULTS_OUTPUT = _PROJECT_ROOT / "data" / "calibration_results"

cv = np = None


def dependencies():
    global cv, np
    try:
        import cv2 as cv_module
        import numpy as np_module
    except ImportError as exc:
        raise RuntimeError("标定需要 OpenCV/NumPy。先执行 python3 -m venv .venv，"
                           "再执行 .venv/bin/python -m pip install -r requirements-calibration.txt；"
                           "使用 .venv/bin/python capture.py 运行标定。") from exc
    cv, np = cv_module, np_module


def add_commands(commands, positive_int, positive_float):
    c = commands.add_parser("calibrate", help="离线单目/双目棋盘格标定及外参保存，不需要连接相机")
    c.add_argument("--input", type=Path, required=True, help="拍照会话目录，或包含会话的分类目录（选最新）")
    c.add_argument("--mode", choices=("auto", "single", "stereo"), default="auto")
    c.add_argument("--cols", type=positive_int, required=True, help="棋盘格内角点列数，不是方格数")
    c.add_argument("--rows", type=positive_int, required=True, help="棋盘格内角点行数")
    c.add_argument("--square-mm", type=positive_float, required=True, help="一个方格的实测边长，毫米")
    c.add_argument("--min-views", type=positive_int, default=10, help="最少有效照片/对数，默认 10")
    c.add_argument("--world-frame", choices=("camera", "board", "average-board"), default="camera",
                   help="固定参考系：相机/指定棋盘格/多姿态棋盘格的近似平均，默认 camera")
    c.add_argument("--reference", type=Path, help="固定/平均参考的采集会话或图片组目录")
    c.add_argument("--reference-group", help="指定参考组编号，如 000001")
    c.add_argument("--flip-reference", action="store_true", help="参考棋盘格角点顺序旋转 180 度")
    c.add_argument("--world-from-board", type=Path, help="board 模式可选：已知 T_world_from_board 的 JSON，平移单位 mm")
    p = commands.add_parser("pose", help="加载已有标定，计算固定或近似平均参考外参")
    p.add_argument("--calibration", type=Path, required=True, help="calibration.json 或标定输出分类目录")
    p.add_argument("--input", type=Path, required=True, help="参考会话/图片组目录，须与标定相机及成像几何一致")
    p.add_argument("--method", choices=("fixed", "average"), default="fixed")
    p.add_argument("--group", help="固定参考组编号，如 000001")
    p.add_argument("--flip-reference", action="store_true")
    p.add_argument("--world-from-board", type=Path, help="fixed 模式可选：已知 T_world_from_board JSON")
    for parser in (c, p):
        parser.add_argument("--output", type=Path, default=_DEFAULT_RESULTS_OUTPUT,
                            help="结果根目录，每次建立新子目录，默认 data/calibration_results")
        parser.add_argument("--max-error-px", type=positive_float, default=1.0,
                            help="最大允许重投影/极线 RMS，默认 1 像素；超限不发布参数")
        parser.add_argument("--detect-max-size", type=positive_int, default=1600,
                            help="角点初检图长边上限，默认 1600，随后在原分辨率精化")
        parser.add_argument("--params-dir", type=Path, default=_PROJECT_ROOT / "params",
                            help="自动写入软件参数文件的目标目录，默认 params/")
        parser.add_argument("--no-auto-apply", action="store_true",
                            help="仅保存 calibration.json，不自动同步到软件 params/ 目录")


def write_json(path, value):
    from .capture import write_json as save
    save(path, value)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Session:
    def __init__(self, path):
        path = Path(path).expanduser().resolve()
        self.selected_group = None
        if path.name == "session.json":
            path = path.parent
        if (path / "metadata.json").is_file():
            self.selected_group = path.name
            path = path.parent.parent
        if not (path / "session.json").is_file():
            choices = sorted(p for p in path.glob("*") if (p / "session.json").is_file())
            if not choices:
                raise ValueError(f"找不到采集会话 session.json: {path}")
            path = choices[-1]
        self.path, self.manifest = path, read_json(path / "session.json")
        self.mode = self.manifest.get("mode")
        if self.mode not in ("single", "stereo"):
            raise ValueError("标定只读取 single/stereo 的无损照片会话，不能读取录像")
        if self.manifest.get("status") == "running":
            raise ValueError("请先结束拍摄，再运行标定")
        self.roles = ["camera"] if self.mode == "single" else ["left", "right"]
        try:
            self.settings = {s["role"]: s for s in self.manifest["settings"]}
        except (KeyError, TypeError) as exc:
            raise ValueError("采集会话缺少有效 settings 相机配置") from exc
        if set(self.settings) != set(self.roles):
            raise ValueError("采集会话的相机角色信息不完整")
        serials = [self.settings[r].get("serial") for r in self.roles]
        if not all(serials) or len(set(serials)) != len(serials):
            raise ValueError("采集会话的相机 SN 缺失或重复")
        self.groups, self.rejected = [], []
        for folder in sorted((path / "images").glob("*")):
            if not folder.is_dir() or not folder.name.isdigit():
                continue
            if self.selected_group and folder.name != self.selected_group:
                continue
            try:
                meta = read_json(folder / "metadata.json")
                if meta.get("status") != "complete":
                    raise ValueError("该组尚未完整提交")
                for role in self.roles:
                    frame = meta["frames"][role]
                    filename = f"{folder.name}_{role}.png"
                    if frame.get("file") != filename or not (folder / filename).is_file():
                        raise ValueError(f"{role} 图片缺失或文件名不匹配")
                    if frame.get("serial") != self.settings[role]["serial"]:
                        raise ValueError(f"{role} SN 与会话不符")
                self.groups.append((folder.name, folder, meta))
            except (ValueError, KeyError, OSError) as exc:
                self.rejected.append({"group": folder.name, "reason": str(exc)})
        if not self.groups:
            raise ValueError(f"没有完整照片组: {path}")
        print(f"使用采集会话: {path}（{self.mode}，{len(self.groups)} 组）", flush=True)


def object_points(board):
    cols, rows, size = board["cols"], board["rows"], board["square_mm"]
    if cols < 3 or rows < 3 or not math.isfinite(size) or size <= 0:
        raise ValueError("棋盘格至少为 3×3 内角点，格长须为正有限数")
    points = np.zeros((rows * cols, 3), np.float32)
    points[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * size
    return points


def detect(gray, board, maximum):
    height, width = gray.shape
    scale = min(1.0, maximum / max(width, height))
    small = cv.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv.INTER_AREA) if scale < 1 else gray
    pattern = (board["cols"], board["rows"])
    found, corners = cv.findChessboardCornersSB(small, pattern, cv.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        found, corners = cv.findChessboardCorners(
            small, pattern, cv.CALIB_CB_ADAPTIVE_THRESH | cv.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None
    corners = corners.astype(np.float32)
    corners[:, :, 0] = (corners[:, :, 0] + 0.5) * width / small.shape[1] - 0.5
    corners[:, :, 1] = (corners[:, :, 1] + 0.5) * height / small.shape[0] - 0.5
    return cv.cornerSubPix(gray, corners, (7, 7), (-1, -1),
                           (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 50, 0.0001))


def image_write(path, image):
    ok, data = cv.imencode(Path(path).suffix, image)
    if not ok:
        raise RuntimeError(f"无法保存角点检查图: {path}")
    data.tofile(str(path))


def collect(session, board, maximum, out, group=None, prefix=""):
    observations, rejected = [], list(session.rejected)
    size = None
    (out / "corners").mkdir(exist_ok=True)
    for name, folder, meta in session.groups:
        if group and name != group:
            continue
        row = {"group": name, "corners": {}, "files": {}}
        reasons = []
        for role in session.roles:
            path = folder / f"{name}_{role}.png"
            gray = cv.imdecode(np.fromfile(str(path), dtype=np.uint8), cv.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f"无法解码 PNG: {path}")
            current = (gray.shape[1], gray.shape[0])
            expected = session.settings[role]["geometry"]
            if current != (expected["Width"], expected["Height"]):
                raise ValueError(f"图片尺寸与采集配置不一致: {path}")
            if size is not None and current != size:
                raise ValueError("标定照片尺寸不一致，不能混用 ROI/分辨率")
            size = current
            corners = detect(gray, board, maximum)
            if corners is None:
                reasons.append(f"{role} 未检测到完整 {board['cols']}×{board['rows']} 内角点")
                continue
            row["corners"][role], row["files"][role] = corners, str(path)
            preview = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
            cv.drawChessboardCorners(preview, (board["cols"], board["rows"]), corners, True)
            factor = min(1.0, 1400 / max(current))
            preview = cv.resize(preview, None, fx=factor, fy=factor)
            image_write(out / "corners" / f"{prefix}{name}_{role}.jpg", preview)
        if reasons:
            rejected.append({"group": name, "reason": "; ".join(reasons)})
        else:
            observations.append(row)
        print(f"角点 {name}: {'通过' if not reasons else '；'.join(reasons)}", flush=True)
    return observations, size, rejected


def rms(points, projected):
    return float(np.sqrt(np.mean(np.sum((points.reshape(-1, 2) - projected.reshape(-1, 2)) ** 2, axis=1))))


def transform(rvec, tvec):
    matrix = np.eye(4)
    matrix[:3, :3] = cv.Rodrigues(np.asarray(rvec, dtype=float))[0]
    matrix[:3, 3] = np.asarray(tvec).reshape(3)
    return matrix


def variants(corners, board):
    options = [("detected", corners), ("180", corners[::-1].copy())]
    if board["cols"] == board["rows"]:
        grid = corners.reshape(board["rows"], board["cols"], 2)
        options += [("90", np.rot90(grid, 1).reshape(-1, 1, 2).copy()),
                    ("270", np.rot90(grid, 3).reshape(-1, 1, 2).copy())]
    return options


def pnp(points, corners, K, D):
    ok, r, t = cv.solvePnP(points, corners, K, D, flags=cv.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("棋盘格位姿求解失败")
    r, t = cv.solvePnPRefineLM(points, corners, K, D, r, t)
    matrix = transform(r, t)
    if np.any((points @ matrix[:3, :3].T + matrix[:3, 3])[:, 2] <= 0):
        raise ValueError("棋盘格位于相机后方，位姿无效")
    projected = cv.projectPoints(points, r, t, K, D)[0]
    return matrix, rms(corners, projected)


def mono_solve(observations, role, points, size):
    error, K, D, rs, ts = cv.calibrateCamera(
        [points] * len(observations), [o["corners"][role] for o in observations], size, None, None)
    if not np.isfinite(error) or not np.isfinite(K).all() or not np.isfinite(D).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("内参求解无效，请增加棋盘格角度变化与覆盖范围")
    per_view = []
    for o, r, t in zip(observations, rs, ts):
        per_view.append({"group": o["group"], "rvec_board_to_camera": r.reshape(3).tolist(),
                         "tvec_board_to_camera_mm": t.reshape(3).tolist(),
                         "rms_px": rms(o["corners"][role], cv.projectPoints(points, r, t, K, D)[0])})
    normals = np.array([cv.Rodrigues(r)[0][:, 2] for r in rs])
    normal_span = float(np.degrees(np.arccos(np.clip(normals @ normals.T, -1, 1))).max())
    if normal_span < 3:
        raise ValueError("棋盘格倾角变化不足 3 度，不能可靠标定内参；请重新拍摄多种倾斜角度")
    return {"K": K.tolist(), "D": D.reshape(-1).tolist(), "rms_px": float(error),
            "normal_span_deg": normal_span, "per_view_board_poses": per_view}


def relative_distance(a, b, scale):
    return float(np.linalg.norm(a[:3, :3] - b[:3, :3]) + np.linalg.norm(a[:3, 3] - b[:3, 3]) / scale)


def align_stereo(observations, cameras, points, board):
    """Resolve plain-board 180/90-degree corner order by multi-view rig consensus."""
    KL, DL = np.array(cameras["left"]["K"]), np.array(cameras["left"]["D"])
    KR, DR = np.array(cameras["right"]["K"]), np.array(cameras["right"]["D"])
    candidates = []
    for o in observations:
        left, _ = pnp(points, o["corners"]["left"], KL, DL)
        row = []
        for name, corners in variants(o["corners"]["right"], board):
            right, _ = pnp(points, corners, KR, DR)
            row.append((right @ np.linalg.inv(left), name, corners))
        candidates.append(row)
    scale = max(float(np.linalg.norm(points[-1])), board["square_mm"])
    seeds = [item[0] for row in candidates for item in row]
    def score(seed):
        costs = sorted(min(relative_distance(seed, x[0], scale) for x in row) for row in candidates)
        return np.mean(costs[:max(3, math.ceil(0.8 * len(costs)))])
    seed = min(seeds, key=score)
    result = []
    for o, row in zip(observations, candidates):
        _, name, corners = min(row, key=lambda x: relative_distance(seed, x[0], scale))
        result.append({**o, "corners": {**o["corners"], "right": corners}, "right_order": name})
    return result


def stereo_solve(observations, cameras, points, size):
    KL, DL = np.array(cameras["left"]["K"]), np.array(cameras["left"]["D"])
    KR, DR = np.array(cameras["right"]["K"]), np.array(cameras["right"]["D"])
    error, _, _, _, _, R, T, E, F = cv.stereoCalibrate(
        [points] * len(observations), [o["corners"]["left"] for o in observations],
        [o["corners"]["right"] for o in observations], KL, DL, KR, DR, size,
        flags=cv.CALIB_FIX_INTRINSIC,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 100, 1e-8))
    if not np.isfinite(error) or not np.isfinite(R).all() or not np.isfinite(T).all() or np.linalg.norm(T) < 1e-6:
        raise ValueError("双目外参无效或基线近于零")
    per_view = []
    for o in observations:
        l = cv.undistortPoints(o["corners"]["left"], KL, DL, P=KL).reshape(-1, 2)
        r = cv.undistortPoints(o["corners"]["right"], KR, DR, P=KR).reshape(-1, 2)
        lh, rh = np.c_[l, np.ones(len(l))], np.c_[r, np.ones(len(r))]
        lines_r, lines_l = lh @ F.T, rh @ F
        numerator = np.sum(rh * lines_r, axis=1) ** 2
        denom_l = np.maximum(np.sum(lines_l[:, :2] ** 2, axis=1), 1e-20)
        denom_r = np.maximum(np.sum(lines_r[:, :2] ** 2, axis=1), 1e-20)
        per_view.append({"group": o["group"], "right_corner_order": o["right_order"],
                         "epipolar_rms_px": float(np.sqrt(np.mean(numerator * (1 / denom_l + 1 / denom_r) / 2)))})
    RL, RR, PL, PR, Q, roiL, roiR = cv.stereoRectify(KL, DL, KR, DR, size, R, T, alpha=0)
    matrix = np.eye(4); matrix[:3, :3], matrix[:3, 3] = R, T.reshape(3)
    return {"rms_px": float(error), "R_right_from_left": R.tolist(), "t_right_from_left_mm": T.reshape(3).tolist(),
            "T_right_from_left": matrix.tolist(), "T_left_from_right": np.linalg.inv(matrix).tolist(),
            "baseline_mm": float(np.linalg.norm(T)), "E": E.tolist(), "F": F.tolist(),
            "rectification": {"R_left": RL.tolist(), "R_right": RR.tolist(), "P_left": PL.tolist(),
                              "P_right": PR.tolist(), "Q": Q.tolist(), "roi_left": list(roiL), "roi_right": list(roiR)},
            "per_view": per_view}


def solve(observations, session, board, size, minimum, maximum, rejected):
    points = object_points(board)
    if minimum < 5:
        raise ValueError("--min-views 至少为 5；默认建议保留 10 张/对以上")
    while True:
        if len(observations) < minimum:
            raise ValueError(f"有效照片仅 {len(observations)} 组，至少需要 {minimum} 组；请检查角点检查图与 report.json")
        cameras = {r: mono_solve(observations, r, points, size) for r in session.roles}
        bad = {v["group"] for c in cameras.values() for v in c["per_view_board_poses"] if v["rms_px"] > maximum}
        stereo = None
        if not bad and session.mode == "stereo":
            observations = align_stereo(observations, cameras, points, board)
            stereo = stereo_solve(observations, cameras, points, size)
            bad = {v["group"] for v in stereo["per_view"] if v["epipolar_rms_px"] > maximum}
        if not bad:
            if any(c["rms_px"] > maximum for c in cameras.values()) or (stereo and stereo["rms_px"] > maximum):
                raise ValueError("整体重投影 RMS 超过阈值，请检查棋盘格尺寸、成像质量和配对")
            for role in session.roles:
                cameras[role]["capture_settings"] = session.settings[role]
            return observations, cameras, stereo
        errors = {o["group"]: {} for o in observations}
        for role, camera in cameras.items():
            for v in camera["per_view_board_poses"]:
                errors[v["group"]][role + "_reprojection"] = v["rms_px"]
        if stereo:
            for v in stereo["per_view"]:
                errors[v["group"]]["epipolar"] = v["epipolar_rms_px"]
        rejected.extend({"group": g, "reason": f"重投影或极线 RMS 超过 {maximum:g} px",
                         "errors_px": errors[g]} for g in sorted(bad))
        observations = [o for o in observations if o["group"] not in bad]


def rigid_matrix(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-6)):
        raise ValueError("坐标变换必须是有效的 4×4 刚体矩阵，平移单位 mm")
    return matrix


def frame_poses(base_pose, result):
    base = "camera" if result["mode"] == "single" else "left"
    poses = {base: base_pose}
    if result["mode"] == "stereo":
        poses["right"] = np.array(result["stereo"]["T_right_from_left"]) @ base_pose
    return {r: {"T_camera_from_world": t.tolist(), "T_world_from_camera": np.linalg.inv(t).tolist(),
                "R_camera_from_world": t[:3, :3].tolist(), "t_camera_from_world_mm": t[:3, 3].tolist()}
            for r, t in poses.items()}


def camera_world(result):
    return {"kind": "camera", "origin": "camera" if result["mode"] == "single" else "left_camera",
            "description": "固定参考系取基准相机坐标系；不是晶体中心坐标系。",
            "is_measured_crystal_center": False, "poses": frame_poses(np.eye(4), result)}


def workspace(result, session, observations, method, maximum, flip, world_from_board, out):
    if session.mode != result["mode"]:
        raise ValueError("参考会话的单/双目模式与标定结果不一致")
    for role in session.roles:
        old, new = result["cameras"][role]["capture_settings"], session.settings[role]
        for key in ("serial", "model", "geometry", "pixel_format"):
            if old.get(key) != new.get(key):
                raise ValueError(f"参考图片 {role} 的 {key} 与内参标定不一致；不能混用相机或成像几何")
    if method == "fixed" and len(observations) != 1:
        raise ValueError("固定外参需要明确的一组参考照片；使用 --reference-group/--group 选择，或只采一组参考图")
    if not observations:
        raise ValueError("没有可用参考棋盘格照片")
    board, base = result["board"], session.roles[0]
    points = object_points(board)
    K, D = np.array(result["cameras"][base]["K"]), np.array(result["cameras"][base]["D"])
    samples, transforms = [], []
    anchor = None
    for o in observations:
        corners = o["corners"][base][::-1].copy() if flip else o["corners"][base]
        pose, error = pnp(points, corners, K, D)
        if method == "average" and anchor is not None:
            choices = [pnp(points, p, K, D) for _, p in variants(corners, board)]
            pose, error = min(choices, key=lambda x: np.linalg.norm(x[0][:3, :3] - anchor[:3, :3]))
        anchor = pose if anchor is None else anchor
        if error > maximum:
            raise ValueError(f"参考组 {o['group']} 重投影 RMS {error:.3f} px 超过阈值")
        sample = {"group": o["group"], "rms_px": error, "T_camera_from_board": pose.tolist()}
        if result["mode"] == "stereo":
            predicted = np.array(result["stereo"]["T_right_from_left"]) @ pose
            KR, DR = np.array(result["cameras"]["right"]["K"]), np.array(result["cameras"]["right"]["D"])
            projected = cv.projectPoints(points, cv.Rodrigues(predicted[:3, :3])[0], predicted[:3, 3], KR, DR)[0]
            right_error = min(rms(c, projected) for _, c in variants(o["corners"]["right"], board))
            if right_error > maximum:
                raise ValueError(f"参考组 {o['group']} 右图与双目外参不一致（RMS {right_error:.3f} px）")
            sample["right_consistency_rms_px"] = right_error
        samples.append(sample)
        if method == "average":
            # Centre the board before averaging, so a 180-degree corner reorder
            # does not move the origin from one board corner to another.
            pose = pose.copy()
            pose[:3, 3] += pose[:3, :3] @ points.mean(axis=0)
            sample["T_camera_from_board_center"] = pose.tolist()
        transforms.append(pose)
    if method == "average":
        if len(transforms) < 3:
            raise ValueError("平均参考至少需要 3 组棋盘格图像")
        if world_from_board:
            raise ValueError("平均参考不能与已知工装坐标变换混用")
        mean = np.mean([t[:3, :3] for t in transforms], axis=0)
        u, singular, vt = np.linalg.svd(mean)
        if singular[-1] < 0.05:
            raise ValueError("多姿态平均方向退化，无法定义稳定平均轴；请改用 camera 参考系")
        average = np.eye(4)
        average[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        average[:3, 3] = np.mean([t[:3, 3] for t in transforms], axis=0)
        spread = [float(np.linalg.norm(t[:3, 3] - average[:3, 3])) for t in transforms]
        angles = [float(np.degrees(np.arccos(np.clip(
            (np.trace(average[:3, :3].T @ t[:3, :3]) - 1) / 2, -1, 1)))) for t in transforms]
        result_pose = {"kind": "approximate_average_board", "is_measured_crystal_center": False,
                       "description": "棋盘格中心位姿的算术平移平均与 SO(3) 投影平均，定义虚拟固定参考系；不是实测晶体旋转中心，也不是每张棋盘格真实姿态。",
                       "translation_spread_rms_mm": float(np.sqrt(np.mean(np.square(spread)))),
                       "translation_spread_max_mm": max(spread),
                       "rotation_spread_rms_deg": float(np.sqrt(np.mean(np.square(angles)))),
                       "rotation_spread_max_deg": max(angles), "poses": frame_poses(average, result)}
        print("提示：平均外参仅定义近似虚拟参考系，不代表已测得晶体中心。", flush=True)
    else:
        matrix = transforms[0]
        known = np.eye(4)
        if world_from_board:
            value = read_json(world_from_board)
            known = rigid_matrix(value.get("T_world_from_board", value) if isinstance(value, dict) else value)
            matrix = matrix @ np.linalg.inv(known)
        result_pose = {"kind": "fixed_board", "is_measured_crystal_center": False,
                       "description": ("世界坐标由提供的 T_world_from_board 工装变换定义。" if world_from_board else
                                       "世界坐标由参考棋盘格的第一个检测内角点和沿列/行的 X/Y 轴定义；Z=X叉乘Y。"),
                       "T_world_from_board": known.tolist(), "poses": frame_poses(matrix, result)}
    result_pose.update(source_session=str(session.path), samples=samples,
                       corner_order_note="普通棋盘格没有唯一物理原点；请检查参考图。flip-reference 可调整 180 度；平均模式将各图方向对齐到首图附近。")
    # Show physical reference samples, never draw an averaged pose as if it
    # were the true pose of each moving board.
    for o, sample in zip(observations, samples):
        matrix = np.array(sample.get("T_camera_from_board_center", sample["T_camera_from_board"]))
        image = cv.imdecode(np.fromfile(o["files"][base], np.uint8), cv.IMREAD_COLOR)
        cv.drawFrameAxes(image, K, D, cv.Rodrigues(matrix[:3, :3])[0], matrix[:3, 3], board["square_mm"] * 3)
        s = min(1.0, 1400 / max(image.shape[:2]))
        image_write(out / "corners" / f"reference_{o['group']}_{base}.jpg", cv.resize(image, None, fx=s, fy=s))
    return result_pose


def save_parameters(out, result):
    arrays = {}
    for role, c in result["cameras"].items():
        arrays[role + "_K"], arrays[role + "_D"] = np.array(c["K"]), np.array(c["D"])
    if result.get("stereo"):
        for key in ("R_right_from_left", "t_right_from_left_mm", "T_right_from_left", "T_left_from_right", "E", "F"):
            arrays[key] = np.array(result["stereo"][key])
        for key, value in result["stereo"]["rectification"].items():
            arrays["rectify_" + key] = np.array(value)
    for role, pose in result["workspace"]["poses"].items():
        for key, value in pose.items():
            arrays[role + "_" + key] = np.array(value)
    arrays["metadata_json"] = np.asarray(json.dumps(result, ensure_ascii=False, allow_nan=False))
    np.savez_compressed(str(out / "calibration.npz"), **arrays)
    write_json(out / "calibration.json", result)  # Publish last, only after all checks.


def resolve_calibration(path):
    path = Path(path).expanduser().resolve()
    if path.is_file():
        return path
    if (path / "calibration.json").is_file():
        return path / "calibration.json"
    choices = sorted(path.glob("*/calibration.json"))
    if not choices:
        raise ValueError(f"找不到成功标定的 calibration.json: {path}")
    return choices[-1]


def run(args):
    dependencies()
    source = Session(args.input)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:6]
    out = args.output.expanduser().resolve() / name
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "operation": args.command, "source_session": str(source.path), "rejected": []}
    write_json(out / "report.json", report)
    try:
        if args.command == "calibrate":
            if args.mode != "auto" and args.mode != source.mode:
                raise ValueError("--mode 与采集会话模式不符")
            board = {"cols": args.cols, "rows": args.rows, "square_mm": args.square_mm, "unit": "mm"}
            object_points(board)
            observations, size, rejected = collect(source, board, args.detect_max_size, out)
            report["rejected"] = rejected
            used, cameras, stereo = solve(observations, source, board, size, args.min_views, args.max_error_px, rejected)
            result = {"schema_version": 1, "created_at": datetime.now().astimezone().isoformat(),
                      "opencv_version": cv.__version__, "mode": source.mode, "board": board,
                      "image_size": list(size), "source_session": str(source.path),
                      "accepted_groups": [o["group"] for o in used], "rejected_groups": rejected,
                      "max_error_px": args.max_error_px, "cameras": cameras, "stereo": stereo,
                      "conventions": {"length": "mm", "K": "pixel", "T_A_from_B": "X_A = T_A_from_B @ X_B; homogeneous 4x4",
                                      "per_view_board_poses": "每幅移动棋盘格的姿态，不是固定工作区域外参。"}}
            if args.world_frame == "camera":
                if args.reference or args.world_from_board or args.reference_group or args.flip_reference:
                    raise ValueError("指定参考照片/坐标变换时请使用 --world-frame board 或 average-board")
                result["workspace"] = camera_world(result)
            else:
                if args.world_frame == "board" and not args.reference:
                    raise ValueError("board 参考系必须提供 --reference 明确指定参考照片")
                ref = Session(args.reference) if args.reference else source
                if ref is source and not args.reference_group:
                    ref_obs = used
                else:
                    ref_obs, _, ref_reject = collect(ref, board, args.detect_max_size, out,
                                                   args.reference_group, prefix="reference_detect_")
                    report["reference_rejected"] = ref_reject
                result["workspace"] = workspace(result, ref, ref_obs,
                    "fixed" if args.world_frame == "board" else "average", args.max_error_px,
                    args.flip_reference, args.world_from_board, out)
        else:
            path = resolve_calibration(args.calibration)
            print(f"使用标定结果: {path}", flush=True)
            result = read_json(path)
            if result.get("schema_version") != 1:
                raise ValueError("不支持的标定文件版本")
            observations, size, rejected = collect(source, result["board"], args.detect_max_size, out, args.group)
            report["rejected"] = rejected
            if list(size or ()) != result["image_size"]:
                raise ValueError("参考照片分辨率与内参标定不一致")
            result["workspace"] = workspace(result, source, observations, args.method, args.max_error_px,
                                             args.flip_reference, args.world_from_board, out)
            result["pose_source_calibration"] = str(path)
            result["pose_updated_at"] = datetime.now().astimezone().isoformat()
        report.update(status="complete", accepted_groups=result["accepted_groups"],
                      camera_rms_px={r: c["rms_px"] for r, c in result["cameras"].items()},
                      stereo_rms_px=result["stereo"]["rms_px"] if result.get("stereo") else None,
                      workspace_kind=result["workspace"]["kind"],
                      reference_groups=[s["group"] for s in result["workspace"].get("samples", [])],
                      intrinsic_per_view={r: c["per_view_board_poses"] for r, c in result["cameras"].items()},
                      stereo_per_view=result["stereo"]["per_view"] if result.get("stereo") else None)
        save_parameters(out, result)
        print(f"标定完成。内参 RMS: {report['camera_rms_px']}；参考系: {report['workspace_kind']}")
        print(f"结果目录: {out}\n参数: {out / 'calibration.json'}\n检查图: {out / 'corners'}", flush=True)
        if not getattr(args, "no_auto_apply", False):
            from .export_app_params import apply_calibration_to_app

            profile = apply_calibration_to_app(
                out / "calibration.json",
                params_dir=getattr(args, "params_dir", _PROJECT_ROOT / "params"),
            )
            print(f"已自动同步到软件参数（模式: {profile['mode']}）：{profile['parameter_path']}", flush=True)
            if profile.get("stereo_parameter_path"):
                print(f"双目标定参数已同步：{profile['stereo_parameter_path']}", flush=True)
            print("下次启动软件将自动加载本次标定配置，无需手动设置。", flush=True)
        return 0
    except (cv.error, ValueError, RuntimeError, KeyError, OSError) as exc:
        report.update(status="failed", error=str(exc))
        raise RuntimeError(f"标定未通过：{exc}。检查报告: {out / 'report.json'}") from exc
    finally:
        write_json(out / "report.json", report)
