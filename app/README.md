# app：PyQt6 前端

`app/` 只负责桌面交互和展示，不解析相机参数文件，也不在主线程执行推理。后端唯一适配点是 `backend_interface.py`。

## 启动流程与免重启切换

根目录 `main.py` 创建 `BackendInterface`，先请求后端的轻量相机参数摘要，再打开启动配置对话框。对话框保存以下 UI 选项：

- `mode`：`monocular`（单目）或 `stereo`（双目 3D）；
- `stereo_parameter_path`：双目模式下可选指定 `params/stereo_camera_parameters.json`；
- `extrinsic_index`：选择后端参数中的外参组；
- `scale_anchor_edge` / `scale_anchor_value`：可选的真实边长锚点，单位 cm；
- `parameter_path`：可选显式 JSON 路径；
- **海康 MVS SDK 路径**：启动框展示当前自动搜索/配置状态，点击「设置路径…」可浏览目录、测试导入并保存到本地 `params/local_settings.json`（按 OS 独立保存，不提交 Git）。

进入主窗口后，顶部控制栏提供「单目/双目 3D · 配置」与「SDK 设置」按钮，支持免重启切换模式、外参、尺度锚点或热重载 MVS SDK 路径。

内参矩阵、畸变系数、外参单位、双目 `R/T` 和相机距离始终由 `backend/crystalvol/camera_parameters.py` 读取。这样前后端不会各自维护一份格式或产生不同的优先级。

## 输入模式与交互体验

顶部控制栏支持：

1. **视频**：单目模式选单个视频均匀抽帧；双目模式通过 `StereoInputDialog` 一次选择同步左/右视频；
2. **图片目录**：单目模式选单个目录；双目模式一次选择同步左/右图片目录；
3. **实时摄像头**：支持单相机或相机 A/B 双视图；软件触发分别调用两个 MVS 句柄的 `TriggerSoftware`，硬件触发等待 Line 0 外部脉冲；实时模式下控制栏专属显示「相机参数」按钮，支持手动 / 单次自动 / 连续自动控制海康相机的曝光时间、模拟增益、白平衡、帧率限制与 Gamma 校正（支持双相机同步下发并实时生效）。

长期运行与防崩溃稳定性保障：
- **全局滚动日志与防闪退兜底**：`app/logging_setup.py` 将未捕获异常写入 `data/logs/crystal_vol.log`（5 MB × 3 份封顶）并弹窗提示，绝不静默闪退；
- **异步摄像头扫描与友好回退**：`CameraScanWorker` 在后台枚举海康 MVS / 免驱相机（优先 MVS，不阻塞主线程）；未连接相机时提供「重新扫描 / SDK 设置 / 切回图片模式」三个明确出口，双目仅检到 1 台相机时支持单相机继续或重扫，绝不让用户卡死；
- **断线自动重连与磁盘保护**：`RealtimeWorker` 在相机偶发断线或连续取流超时时自动尝试有限次重连；`BackendCore.check_disk_space()` 在写入前校验磁盘剩余空间；
- **零抖动内存与模型缓存**：`HikRobotCamera` 预分配复用取流缓冲、`RealtimeWorker` 线程内先将预览缩放到 `<= 640 px` 再发往主线程、`ScaledImageLabel` 仅在状态切换时重算 QSS、SAM2 分割器支持进程级缓存复用（退出时统一释放）；
- 配套长期运行内存与压力测试位于 `tests/test_stress_and_memory.py`。

批处理运行期间顶部显示实时进度条与「取消」按钮，可随时安全中断任务。结果加载后，双目模式在中间面板自动提供「双目极线/3D重投影」诊断图；底部结果栏支持一键「打开目录」与「导出 CSV」（UTF-8 BOM）。

“保存结果”关闭时使用系统临时目录；打开时写入 `data/results/<时间戳>/`。所有中间图都通过后端返回的结果路径加载，不把大图缓存到 Qt 对象之外。

原始输入面板只显示预览：静态图片通过 `QImageReader` 限制最长边为 1280 px 后再交给 Qt，视频预览最多 15 FPS、最长边 1280 px；不会把 4K/8K 原图作为长期 `QPixmap` 保留。实时摄像头预览仍限制为约 640 px，算法拍摄帧由后端单独处理。

## 线程与异常恢复

`workers.py` 中有两个线程：

- `RunWorker`：一次性视频/图片目录推理。支持中断请求，异常通过 `failed` 信号回传；
- `RealtimeWorker`：摄像头预览和拍摄任务。预览限制为约 15 FPS，最长边缩放到 640 px；拍摄请求使用锁保护，双相机只在左右图像都返回后才组成一个视图组。

主线程不得直接调用 `BackendInterface.run()`、`add_realtime_photo()` 或 `add_realtime_pair()`。耗时操作要通过 worker 信号更新 UI。实时 worker 在 `finally` 中释放 OpenCV/工业相机资源、结束后端会话并发出 `stopped`，所以摄像头打开失败、单张处理失败或窗口关闭都不会遗留句柄。

窗口关闭时会先请求停止实时线程或取消一次性任务，并等待有限时间；没有完成的任务不会继续向已销毁的窗口发信号。摄像头枚举是延迟执行的，启动时不会因为没有权限或没有设备而阻塞。

一次性任务线程结束后会调用 `deleteLater` 并清除引用；视频面板切换到静态图或关闭窗口时会停止 `QTimer` 并释放 `VideoCapture`。未勾选保存的临时输出会在下一次任务或程序退出时清理。

## UI 与结果模型

- `models.py`：`Stage1Result`、`FrameResult` 和置信度计算；
- `image_panel.py`：三面板等比显示，图片缺失时显示可读的占位提示；
- `result_bar.py`：总体体积、深度来源与不确定性、双目指标 tooltip、一键打开目录与导出 CSV；
- `main_window.py`：只编排信号与展示，不实现图像算法；
- `camera_config.py`：仅保存 UI 选择，不保存 K、畸变或外参；
- `sdk_config.py` / `sdk_settings_dialog.py` / `platform_utils.py` / `camera_scanner.py`：处理跨平台 MVS SDK 路径配置、热重载、工业相机发现和动态库加载；
- `stereo_input_dialog.py` / `camera_params_dialog.py`：双目离线双路径选择对话框与实时相机曝光/增益在线调参对话框。

## 调试方式

```bash
uv run python main.py
```

运行结果和后端警告在 `data/results/` 对应任务目录中查看。遇到问题时优先检查：

1. `data/results/.../stage1_result.json` 是否有 `failed_frames` 或逐帧 `warnings`；
2. 右侧线框预览和中间的边缘/剪影产物是否贴合晶体；
3. `params/camera_parameters.json` 是否被后端成功加载；
4. 摄像头权限、MVS SDK 和 Git LFS 权重是否准备好。
