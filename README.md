# 透明晶体体积估计

这是一个完全模块化的 PyQt6 桌面工程：前端负责交互，后端负责参数读取和晶体重建，`calibration/` 是独立的 OpenCV 相机标定子项目。当前版本不读取旧的 `camera_params.txt` 或旧的标定脚本。

## 顶层结构

项目按职责清晰拆分为六个顶层模块：

```text
pyqt6_UI/
├── app/          PyQt6 桌面前端（交互界面、后台线程、错误恢复）
├── web/          FastAPI Web 服务（无桌面环境自动启用）
├── hikrobot/     共享海康 MVS SDK 二次开发层（SDK 路径探测、ABI 校验 ctypes 绑定、相机封装；app 与 calibration 共同复用）
├── backend/      crystalvol 单/双目算法后端、默认参数、Git LFS 权重
├── calibration/  普通黑白棋盘格单/双目标定与采集子系统（集成自 hkcamera，标定完成自动同步到 params/）
├── params/       标定生成的运行参数（camera_parameters.json / stereo_camera_parameters.json，启动自动加载）
└── data/         原始数据、标定采集与结果、运行产物（不进 Git）
```

每个目录的详细说明：

- [app/README.md](app/README.md)：界面、后台线程、摄像头和错误恢复。
- [backend/README.md](backend/README.md)：算法流水线、后端 CLI、输出和性能参数。
- [calibration/README.md](calibration/README.md)：海康 SDK 拍照/录像与普通黑白棋盘格单/双目标定命令（标定后自动同步软件参数）。
- [params/README.md](params/README.md)：统一相机参数 JSON schema 和加载优先级。
- [data/README.md](data/README.md)：原始数据与结果的目录约定。

## 安装与运行

项目使用 uv 管理 Python 3.13 环境。模型权重由 Git LFS 管理，首次克隆前先初始化 LFS：

```bash
git lfs install
git clone <仓库地址>
cd pyqt6_UI
```

macOS、Linux：

```bash
SAM2_BUILD_CUDA=0 uv sync
uv run python main.py
```

Windows PowerShell：

```powershell
$env:SAM2_BUILD_CUDA = "0"
uv sync
uv run python main.py
```

### 离线运行和跨平台启动

日常运行建议直接使用项目根目录的启动脚本，不需要手工输入 Python 命令：

```text
Windows 双击或命令行：start_offline.bat
Windows PowerShell：.\start_offline.ps1
Linux/macOS：./start_offline.sh
```

Linux/macOS 首次使用时执行一次 `chmod +x start_offline.sh`；之后即可直接运行该脚本。

脚本会自动进入项目目录，优先使用项目内 `.venv`，然后执行离线预检，最后启动 `main.py`。可以把参数继续传给程序，例如：

```powershell
.\start_offline.ps1 --web --port 8000
```

只检查环境而不启动界面，可使用 `--check`。脚本统一设置 Hugging Face、Ultralytics、Weights & Biases 和 uv 的离线开关；运行时不会下载模型、访问模型仓库或发送遥测。Web 模式默认只显示本机地址；如果确实需要提示一个已知的局域网地址，可手工设置 `CRYSTAL_LAN_IP`，程序不会主动探测外部地址。

如果项目内没有 `.venv`，脚本只会尝试执行 `uv sync --offline --locked --no-python-downloads`，也就是使用本机已有缓存完成同步；缓存不完整时会直接失败，不会回退到联网安装。建议在目标机器所属的操作系统和 CPU 架构上预置依赖。`.venv`、PyTorch、OpenCV 和 PyQt6 含有平台相关的原生组件，不能把 Windows 环境直接复制给 Linux 或 macOS；本项目提供的是同一份源码、配置和模型资产的跨平台离线包，依赖环境需要按目标系统分别准备。

### 首帧预选晶体区域（可选）

视频或图片目录中的晶体位置固定、但姿态会随圆盘旋转变化时，可以点击界面顶部的「预选晶体区域」，在视频第一帧或图片第一张上拖动矩形框选晶体。确认后，后续帧会在首帧锚点附近局部搜索，并将该区域作为 SAM2 提示，图片目录也会自动启用跨图跟踪，从而降低跳到高光或台面反光区域的风险。

预选框只需要覆盖晶体并保留少量上下文，不等同于精确分割轮廓；最终轮廓仍由后端自动细化。再次点击「取消预选」即可恢复自动定位。预选结果会写入输出 JSON，并在叠加图中以青色显示人工锚点、黄色显示当前处理搜索窗。

### 单目 / 双目 3D 模式与实时采集

启动时在「相机配置」对话框中选择 **单目相机** 或 **双相机（双目 3D）**，进入主界面后也可点击顶部「单目/双目 3D · 配置」免重启随时切换：

- **单目模式**：支持单路径视频/图片目录与实时单相机拍摄；支持首帧人工预选、倾角校正、分段线性肩线拟合以及旋转长方体投影包络深度估计；
- **双目 3D 模式**：
  - 离线批处理：点击「选择双目并运行」可一次选择左右相机图片目录或左右同步视频（命令行可用 `uv run python backend/run.py stereo <左输入> <右输入>`）；
  - 实时双相机：由海康 MVS SDK 直接驱动相机 A/B 实时预览，点击「拍摄」同步采集左右视图对并直接计算真实 3D 公制体积；
  - 若存在 `params/stereo_camera_parameters.json`（含左右内参及 `R/T`），后端按光轴夹角自动选择平行极线校正或大夹角双视角投影，自动估计相机向下俯拍倾角（支持约 30° 俯拍安装，避免高度缩短误差），并结合极线互助重定位、无外参三角化测距与轮廓距离变换（Distance Transform）9 自由度联合优化输出真实公制体积与「双目极线/3D重投影」诊断图；
  - 实时模式下顶部控制栏提供「相机参数」按钮（仅实时模式显示），支持手动 / 单次自动 / 连续自动控制海康相机的曝光时间、增益、白平衡、帧率限制与 Gamma 校正，支持单相机或双相机同步即时生效，无需切回 MVS Viewer。

### 跨机器海康 MVS SDK 路径配置

程序优先按当前操作系统常用默认位置自动搜索海康 MVS SDK（如 macOS `/Library/MVS_SDK`、Windows `D:\MVS` / `C:\Program Files (x86)\MVS`、Linux `/opt/Client` / `/opt/MVS`）。换机部署到自定义安装路径时，可通过以下任一方式配置（无需重启程序）：

1. 启动框「海康 MVS SDK → 设置路径…」或主界面顶部「SDK 设置」按钮（支持浏览目录、测试导入与立即刷新海康相机列表）；
2. 环境变量 `CRYSTAL_MVS_SDK_PATH`（或在标定采集命令传 `--mvs-sdk-path`）；
3. Web 服务 API：`GET /api/sdk/status`、`POST /api/sdk/config`。

手动路径按操作系统分别持久化到项目本地 `params/local_settings.json`（已加入 `.gitignore`，macOS 与 Windows 之间拷贝项目互不冲突）。双目标定图采集、左右内参和相对位姿标定命令见 [calibration/README.md](calibration/README.md)。

启动脚本会检查 Python 3.13、核心依赖、SAM2/PiDiNet/HED/YOLO 本地权重和相机参数文件。若权重显示为几百字节的文本指针，说明 LFS 没有拉取成功：运行 `git lfs pull`，或从已有机器复制 `backend/weights/` 下的四个真实权重文件。权重较大但属于模型资产，继续由 Git LFS 跟踪；原始视频、图片和结果不应放入 Git。

## 相机参数统一规则

前端不解析相机文件。`app/backend_interface.py` 只调用后端 `crystalvol.camera_parameters`，后端按以下顺序选取参数：

1. 调用命令或前端显式传入的 JSON 路径；
2. 环境变量 `CRYSTAL_CAMERA_PARAMETERS`；
3. 项目参数 `params/camera_parameters.json`；
4. 后端默认参数 `backend/crystalvol/defaults/camera_parameters.json`。

因此，标定完成后会自动生成 `params/camera_parameters.json` / `params/stereo_camera_parameters.json` 并记录到 `params/local_settings.json`，主软件启动时自动加载，无需手动选择参数文件。

## 相机标定快速开始（普通黑白棋盘格）

项目已完整集成 `hkcamera` 海康 SDK 采集与 OpenCV 普通黑白棋盘格标定流程。所有命令在项目根目录通过 `uv run python -m calibration` 执行。

### 1. 准备普通黑白棋盘格

确认三个参数：`--cols`（内角点列数，非方格数）、`--rows`（内角点行数）、`--square-mm`（实测单格边长，毫米），并将棋盘格平整贴于硬板。

### 2. 使用海康 SDK 采集无损棋盘格照片（约 20–30 张/对）

```bash
# 单目采集
uv run python -m calibration single \
  --label 单目标定 --exposure-us 10000 --count 30 --interactive

# 双目同步采集（自动按 SN 区分 left / right）
uv run python -m calibration stereo \
  --label 双目标定 --exposure-us 10000 --count 30 --interactive
```

### 3. 一键标定并自动同步到主软件

```bash
# 单目标定（自动写入 params/camera_parameters.json 并设为单目默认）
uv run python -m calibration calibrate \
  --input data/calibration_capture/单目标定 \
  --cols 7 --rows 6 --square-mm 20 \
  --world-frame average-board

# 双目标定（自动写入 params/stereo_camera_parameters.json 与 params/camera_parameters.json 并设为双目默认）
uv run python -m calibration calibrate \
  --input data/calibration_capture/双目标定 \
  --cols 7 --rows 6 --square-mm 20 \
  --world-frame average-board
```

标定通过后：
- 完整归档（`calibration.json`、`calibration.npz`、`report.json`、`corners/` 角点检查图）保存在 `data/calibration_results/<时间戳>/`；
- 软件参数已**自动同步**到 `params/`，直接运行 `uv run python main.py` 即可自动加载对应单目/双目模式与标定参数，无需手动选择。
- 单独更新参考外参（`pose`）、切换历史标定（`apply`）与录像（`record`）详见 [calibration/README.md](calibration/README.md)。

## 后端独立运行

后端输入可以是单张图片、图片目录或视频。第一阶段输出像素域剪影、线框和跨帧共识：

```bash
uv run python backend/run.py stage1 /path/to/input \
  --device auto \
  --edge-backend auto \
  --edge-candidates auto \
  --candidate-top-k 3 \
  --num-frames 7 \
  --output-dir data/results/stage1 \
  --clean-output
```

`auto` 会按帧比较 `pidinet+canny` 与 `canny`；如果希望扩大候选池，可使用
`--edge-candidates canny,pidinet+canny,hed+canny,lsd`。第一阶段会保存每帧候选的
评分明细和跨帧聚合候选，第二阶段会再次结合尺度锚点、体积范围和 1–70 cm 物理约束
复评，而不是盲目接受第一阶段的单一结果。

只有在需要绝对尺寸时才运行第二阶段。若已有外参，会自动从参数文件取相机到目标的距离；若只有内参，推荐用一条实际可测的边作尺度锚点：

```bash
uv run python backend/run.py full /path/to/input \
  --camera-parameters params/camera_parameters.json \
  --scale-reference-edge length \
  --scale-reference-value 10 \
  --metric-length-unit cm \
  --output-dir data/results/stage1 \
  --stage2-output-dir data/results/stage2 \
  --clean-output
```

`--camera-parameters` 可省略，后端会按统一优先级读取。完整参数和默认值见 [backend/README.md](backend/README.md)。

第二阶段结果中的 `candidate_selection` 包含最终候选、综合置信度、第一名与第二名的
分数差和 `ambiguous` 标记。分数差低于 `--selection-margin-threshold` 时仍会返回
最佳结果，但会明确提示候选接近，需要人工或更多视角复核。

### 双目 3D 离线批处理

完成双目标定生成 `params/stereo_camera_parameters.json` 后，可直接对同步左右图片目录或左右视频运行双目 3D 重建（无需外参或尺度锚点）：

```bash
uv run python backend/run.py stereo data/stereo/left data/stereo/right \
  --stereo-parameters params/stereo_camera_parameters.json \
  --output-dir data/results/stereo \
  --clean-output
```

## 单目重建与物理约束

模型仍以“长方体 + 四棱锥”为可解释几何先验，并针对单目拍摄做了多项精度优化：

- 剪影主轴二阶矩自动校正面内倾角（Roll），并在规范竖直坐标系下用自适应平滑与分段线性模型联合拟合屋顶与柱体肩线；
- 侧向深度比例根据总高/可见长度、屋顶比例自适应，多视角旋转序列采用旋转长方体投影包络 $P(\phi)=L|\cos\phi|+W|\sin\phi|$ 反解 $(L, W)$；
- 预处理采用 LAB-L 通道 Gamma 提亮与 HSV 低饱和高光抑制，SAM2 结合背景负点与边缘对齐度择优；
- 输出 `depth_ratio_estimate`、`shape_prior_confidence`、`roll_angle_deg` 和 `profile_fit_r2`，明确区分观测值与单目先验；
- 视频、图片目录和实时多拍会用跨帧共识降低反光、遮挡和单帧分割错误的影响。

单目图像无法从数学上唯一恢复被遮挡的深度，所以这个深度仍是可解释先验；要提高绝对精度，应使用多个角度、可靠外参或尺度锚点。后端还会把晶体长边限制在 **1–70 cm**；实时序列中单帧突然收缩超过 25% 会标记为异常，不会让异常帧成为下一帧的生长基准，但原始结果仍保留供诊断。

体积公式为：`V = L × W × (Hb + Hp / 3)`，其中 `L/W` 是长方体底面两边，`Hb` 是柱体高度，`Hp` 是四棱锥高度。

## 工程运行约定

- 前端耗时任务全部在 `QThread` 中运行；主线程只负责界面和信号，关闭窗口时会等待后台任务安全结束。
- 原始输入面板只显示压缩预览：静态图最长边限制为 1280 px，视频预览限制为 15 FPS/1280 px，实时预览限制为 640 px；算法后端仍按自己的输入缩放参数处理。
- 单帧处理失败会记录到结果 JSON 并继续处理其他帧；全部失败才返回清晰错误。
- 后端目录和实时会话采用流式读取，帧产物写盘后释放大数组；临时结果、摄像头、模型缓存和 Qt 视频定时器都有退出清理路径。
- CLI 对可恢复错误返回非零状态和简短中文提示，不打印不可操作的长 traceback。
- `data/` 除 README 外全部被 `.gitignore` 忽略，包含原始视频、标定图片、调试图、临时文件和结果。
- `backend/weights/` 继续由 Git LFS 跟踪；不要把权重复制到 `data/` 或提交普通 Git blob。

提交前建议运行：

```bash
git lfs ls-files
git status --short
uv run python -m compileall -q app backend calibration
```
