# calibration：海康工业相机采集与普通黑白棋盘格标定

本子系统集成自 `hkcamera`（基于海康 MVS SDK 二次开发 + OpenCV 普通黑白棋盘格标定），支持：
- **单目 / 双目无损 PNG 拍摄采集**（自动识别 SN、软件触发、USB 读写异常自动恢复）；
- **单目 / 双目软件触发录像**（MP4 / AVI，结构完整校验）；
- **离线单目 / 双目普通黑白棋盘格标定**（自动处理 180° / 方形 90° 角点顺序、整对离群剔除、固定或近似平均参考外参）；
- **标定完成自动同步到主软件**：执行 `calibrate` 或 `pose` 通过后，默认自动生成并写入 `params/camera_parameters.json`、`params/stereo_camera_parameters.json` 以及 `params/local_settings.json` 中的 `active_calibration` 配置，**下次启动主软件自动选中对应单目/双目模式与参数，无需手动选择**。

统一入口：`uv run python -m calibration <子命令>`（无需单独安装环境，直接复用主项目 `.venv`）。

---

## 一、先准备普通黑白棋盘格参数

只需明确三个值：
- `--cols`：内角点列数（**不是方格数**，例如 8×7 方格对应 `7×6` 内角点）
- `--rows`：内角点行数
- `--square-mm`：单个方格实测边长（毫米，用尺子量连续多格总长再除以格数，务必将棋盘格贴在平整硬板上）

---

## 二、推荐流程：采集 → 一键标定并自动应用到软件

### 1. 查看已连接的海康相机（可选）

```bash
uv run python -m calibration list
```

单机默认按 SN 从小到大选第 1 台（加 `--camera-index 2` 可选第 2 台）；双机自动以较小 SN 为 `left`、较大 SN 为 `right`。

### 2. 采集无损棋盘格照片（约 20–30 张/对）

#### 单相机拍照
```bash
uv run python -m calibration single \
  --label 单目标定 \
  --exposure-us 10000 \
  --count 30 \
  --interactive
```

#### 双相机同步拍照
```bash
uv run python -m calibration stereo \
  --label 双目标定 \
  --exposure-us 10000 \
  --count 30 \
  --interactive
```

采集照片默认保存在 `data/calibration_capture/<label>/<时间戳_唯一标识>/`。每调整一次棋盘格角度并保持静止后按回车拍摄，输入 `q` 回车结束。

### 3. 一键标定并自动同步软件参数

#### 单目标定（内参 + 近似平均外参，自动更新 `params/camera_parameters.json`）
```bash
uv run python -m calibration calibrate \
  --input data/calibration_capture/单目标定 \
  --cols 7 --rows 6 --square-mm 20 \
  --world-frame average-board
```

#### 双目标定（左右内参 + 双目相对外参 R/T + 近似平均外参，自动更新 `params/stereo_camera_parameters.json` 与 `params/camera_parameters.json`）
```bash
uv run python -m calibration calibrate \
  --input data/calibration_capture/双目标定 \
  --cols 7 --rows 6 --square-mm 20 \
  --world-frame average-board
```

> 说明：
> - 不需要指定单目/双目或 SN，程序从采集会话 `session.json` 自动识别；`--input` 指向分类目录时自动选择最新一次会话。
> - 默认开启自动同步到软件 `params/` 目录；若只想生成独立归档文件、不覆盖当前软件参数，可附加 `--no-auto-apply`。
> - 完整标定归档（`calibration.json`、`calibration.npz`、`report.json`、`corners/` 检查图）默认保存在 `data/calibration_results/<时间戳_唯一标识>/`。
> - 标定完成后，直接启动主程序 `uv run python main.py`，启动对话框会自动加载本次单目/双目模式与标定参数并显示绿色状态提示。

---

## 三、已有内参后单独更新参考外参（`pose`）

相机内参和双目相对位置未变时，只需补拍参考棋盘格即可更新外参并自动同步到软件：

```bash
# 多姿态近似平均参考外参
uv run python -m calibration pose \
  --calibration data/calibration_results \
  --input data/calibration_capture/双目标定 \
  --method average

# 固定棋盘格参考外参（需先拍 1 组固定参考图）
uv run python -m calibration stereo --label 固定参考 --count 1 --interactive
uv run python -m calibration pose \
  --calibration data/calibration_results \
  --input data/calibration_capture/固定参考 \
  --method fixed
```

---

## 四、一键切换/重新应用历史标定结果（`apply`）

如需将任意历史 `calibration.json` 或结果目录切换为当前软件默认参数：

```bash
uv run python -m calibration apply --calibration data/calibration_results
```

---

## 五、录像功能（`record`）

```bash
# 双相机录像（自动按连接数量选择单/双机，Ctrl+C 结束）
uv run python -m calibration record \
  --mode stereo \
  --label 双目录像 \
  --exposure-us 10000 \
  --fps 2 \
  --duration 30
```

---

## 六、模块结构与代码复用

海康 MVS SDK 底层能力已统一抽离至顶层共享包 `hikrobot/`，供主软件 `app/` 与标定子系统 `calibration/` 共同复用：
- `hikrobot/sdk_config.py`：跨平台 MVS SDK 路径自动探测（macOS Framework / Windows 注册表）与本地持久化
- `hikrobot/mvs_abi.py`：经过 ABI 校验的 64 位 MVS SDK 4.7 ctypes 绑定、错误码与兼容适配层
- `hikrobot/camera.py`：主软件实时预览与双目采集封装（直接复用 `hikrobot/mvs_abi.py`）
- `calibration/capture.py`：统一 CLI 入口、SN 自动识别、单/双目拍照与 USB 异常恢复
- `calibration/record_video.py`：SDK 软件触发录像与容器结构校验
- `calibration/calibration.py`：离线单/双目普通黑白棋盘格标定与固定/平均参考外参求解
- `calibration/export_app_params.py`：将 `calibration.json` 自动转换为软件 `params/camera_parameters.json` / `params/stereo_camera_parameters.json` 并写入自动加载配置
