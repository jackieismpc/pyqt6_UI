# params：项目运行参数

这个目录保存标定生成的相机内外参文件。主软件默认自动读取：

```text
params/camera_parameters.json         # 单目内参/外参（双目标定时同步导出左相机参数）
params/stereo_camera_parameters.json  # 双目 3D 标定参数（左/右内参 + R/T + 基线）
params/local_settings.json            # 本机配置（.gitignore 忽略）：MVS SDK 路径 + 最新自动应用的标定模式
```

## 自动生成与自动应用

执行普通黑白棋盘格标定命令后，程序会**自动**转换并写入上述文件，同时在 `params/local_settings.json` 记录最新激活的单目/双目模式；下次启动主软件时自动加载，无需手动选择参数文件：

```bash
# 双目棋盘格标定（自动同步 params/stereo_camera_parameters.json 与 params/camera_parameters.json）
uv run python -m calibration calibrate \
  --input data/calibration_capture/双目标定 \
  --cols 7 --rows 6 --square-mm 20 \
  --world-frame average-board

# 单目棋盘格标定（自动同步 params/camera_parameters.json）
uv run python -m calibration calibrate \
  --input data/calibration_capture/单目标定 \
  --cols 7 --rows 6 --square-mm 20 \
  --world-frame average-board

# 如需切换回历史某次标定结果
uv run python -m calibration apply --calibration data/calibration_results
```

## 读取优先级

- **单目参数**：显式路径 > `CRYSTAL_CAMERA_PARAMETERS` > `params/camera_parameters.json` > `backend/crystalvol/defaults/camera_parameters.json`。
- **双目参数**：显式路径 > `CRYSTAL_STEREO_PARAMETERS` > `params/stereo_camera_parameters.json`。

## 字段说明

- `schema_version`：当前为 `1`；
- `camera` / `right_camera`：`image_width`、`image_height`、`camera_matrix`（3×3）、`distortion_coeffs`、`distortion_model`（`opencv_radtan`）；
- `stereo`：`rotation_matrix_left_to_right`、`translation_vector_left_to_right`、`translation_unit`（`mm`）、`baseline_mm`、`reprojection_error_px`、`rectification`；
- `extrinsics`：工作参考系到相机坐标系的外参数组（`object_to_camera`，`mm`），用于单目尺度换算；
- `calibration`：棋盘格规格、重投影误差、来源 `calibration.json` 路径等审计信息。
