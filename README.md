# 透明晶体体积估计

这是一个完全模块化的 PyQt6 桌面工程：前端负责交互，后端负责参数读取和晶体重建，`calibration/` 是独立的 OpenCV 相机标定子项目。当前版本不读取旧的 `camera_params.txt` 或旧的标定脚本。

## 顶层结构

业务运行时只保留五个顶层目录：

```text
pyqt6_UI/
├── app/          PyQt6 前端
├── backend/      crystalvol 算法后端、默认参数、Git LFS 权重
├── calibration/  相机标定命令行子项目
├── params/       用户标定后的参数（默认运行时优先读取）
└── data/         原始数据、标定图、临时文件和运行结果（不进 Git）
```

每个目录的详细说明：

- [app/README.md](app/README.md)：界面、后台线程、摄像头和错误恢复。
- [backend/README.md](backend/README.md)：算法流水线、后端 CLI、输出和性能参数。
- [calibration/README.md](calibration/README.md)：ChArUco、内参和单图外参命令。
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
  - 实时双相机：选择相机 A/B 与触发方式（「软件触发」分别调用两台海康相机 `TriggerSoftware`；「硬件触发」等待 Line 0 外部脉冲），一次触发得到左右同步对并直接计算真实 3D 公制体积；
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

因此，标定完成后把输出放在 `params/camera_parameters.json` 即可让前端和后端共同使用；也可以用显式路径临时测试。只有确认稳定的参数才使用 `--update-default` 写入后端默认方案。统一格式是当前版本唯一支持的 JSON schema，不能再传旧 TXT 文件。

## 相机标定快速开始

下面的命令在项目根目录执行。也可以把 `uv run` 换成已激活虚拟环境中的 `python`。

### 1. 生成 ChArUco 标定板

项目默认使用 OpenCV 官方 ChArUco 示例：7 行、5 列方格，30 mm 方格边长、15 mm marker、`DICT_5X5_100` 字典。项目命令统一使用**列 x 行**，因此官方示例写成 `5x7`；也可以使用无歧义的 `--columns 5 --rows 7`。ChArUco 的尺寸是方格数，不是内角点数：

```bash
uv run python -m calibration board \
  --type charuco \
  --columns 5 \
  --rows 7 \
  --square-size 30 \
  --marker-length 15 \
  --dictionary DICT_5X5_100 \
  --unit mm \
  --paper a4 \
  --orientation portrait \
  --dpi 300 \
  --output data/calibration/charuco_a4.svg
```

命令同时生成同名 `.json` 元数据。A4 页面是 210×297 mm 竖版，标定板本体是 150×210 mm；打印时必须选择“实际大小/100%”，关闭“适应页面”。SVG 是打印主文件，PNG 仅用于预览或不支持 SVG 的打印流程。若确实要使用棋盘格，必须显式加入 `--type chessboard`；全部参数见 [calibration/README.md](calibration/README.md)。

### 2. 用图片目录标定内参

目录内图片应为同一块标定板在不同位置、距离和角度的拍摄，建议至少 15 张，覆盖画面四角和不同倾角；所有图片必须分辨率和宽高比一致。

```bash
uv run python -m calibration intrinsics data/calibration/intrinsics \
  --type charuco \
  --columns 5 \
  --rows 7 \
  --square-size 30 \
  --marker-length 15 \
  --dictionary DICT_5X5_100 \
  --unit mm \
  --output params/camera_parameters.json \
  --debug-dir data/calibration/intrinsics_debug
```

如果使用当前相机的镜头标称焦距和像元尺寸，可以把它们作为物理初始值传给 OpenCV：

```bash
uv run python -m calibration intrinsics data/calibration/intrinsics \
  --type charuco --columns 5 --rows 7 \
  --square-size 30 --marker-length 15 --dictionary DICT_5X5_100 \
  --focal-length-mm 8 --pixel-size-um 4.5 \
  --output params/camera_parameters.json
```

这里的 `8 mm` 只作为初始猜测，默认仍允许 OpenCV 根据图片优化有效焦距；不要因为镜筒标的是 8 mm 就直接固定它。只有镜头型号、对焦位置和像元尺寸都已确认，并且实测结果与 8 mm 一致时，才额外使用 `--fix-focal-length`。调整手动对焦环后应重新标定，不能继续复用旧内参。

程序使用 OpenCV `CharucoDetector`、`Board.matchImagePoints` 和 `calibrateCameraExtended`，默认按单视图重投影误差剔除明显异常图，输出内参、畸变、每张图的外参、重投影误差和接受/剔除列表。

如果提示有效标定图为 0，先检查生成板时的列、行、方格边长、marker 边长和字典是否完全一致。旋转同一块板不需要交换列行。旧版项目生成的 `7x5 + marker-length=22` 图片不能与新的官方 `5x7 + marker-length=15` 规格混用，应重新打印和拍摄。

命令顺序只能保证计算流程正确，不能保证输入数据一定能得到准确参数。必须同时检查有效图片数量、画面覆盖、角点检测调试图、`reprojection_error_px`、`per_view_errors_px` 和剔除列表；重投影误差约 10 px 的结果不能安装为默认参数。

### 标定拍摄要求和相机状态

本项目推荐相机刚性固定、移动标定板。标定只依赖相机与标定板的相对姿态变化；如果移动相机也可以，但每次曝光时必须保持相机和标定板静止。

- 使用与生产运行完全相同的分辨率、宽高比、ROI/crop、像素 binning 和镜头安装方式；改变这些项目后要重新标定或换用对应参数文件。
- 固定焦距/变焦位置、对焦位置、镜头与相机的机械连接；自动对焦必须关闭或锁定。变焦和对焦位置变化会改变内参，不能共用一份参数。
- 光圈通常不会直接改变理想针孔模型的内参，但会改变清晰度、景深，并可能引起 focus breathing。工程上应固定为生产光圈；如果更换光圈后重新对焦或镜头光学组件发生移动，应重新验证或标定。
- 自动曝光、自动增益、自动白平衡通常不会改变几何内参，但曝光过暗、过曝、噪声或运动模糊会降低角点精度。工业环境建议固定曝光/增益/白平衡；允许自动曝光时应限制范围并保证每帧板面清晰。
- 不要只在一个距离、一个画面中心位置拍摄。建议 20–30 张，覆盖中心、四角和边缘，并包含近/中/远距离以及不同水平和俯仰倾角；标定板完整可见、平整、无反光和运动模糊。近景可让板覆盖约 40%–80% 的图像高度，远景也必须保留足够大的 marker。
- 标定板应固定在刚性平面上。A4 是打印页面尺寸，不要求相机画面中的标定板占满画面；要求的是方格物理尺寸正确、每张照片中清晰可见。

### 3. 用单张图片求外参

内参已经生成后，用一张能完整检测标定板的图片求该拍摄位置的外参：

```bash
uv run python -m calibration extrinsics \
  --image data/calibration/pose/center.png \
  --parameters params/camera_parameters.json \
  --type charuco \
  --columns 5 \
  --rows 7 \
  --square-size 30 \
  --marker-length 15 \
  --dictionary DICT_5X5_100 \
  --unit mm \
  --pose-method iterative \
  --object-center 0 0 0 \
  --debug-output data/calibration/pose/center_axes.png \
  --output params/camera_parameters_with_extrinsic.json
```

`--object-center X Y Z` 表示“标定板坐标原点到晶体中心”的偏移，单位与标定板相同；如果已知相机到晶体中心距离，可加 `--expected-distance` 和 `--distance-tolerance` 做几何校验。`--pose-method` 可选 `iterative`、`ippe`、`ransac`，默认 iterative，并默认使用 `solvePnPRefineLM` 做位姿细化。若希望保留输入文件已有外参，再加 `--append`。

确认输出无误后，可显式安装为后端默认参数：

```bash
uv run python -m calibration install-default \
  --parameters params/camera_parameters_with_extrinsic.json
```

也可以在 `intrinsics` 或 `extrinsics` 命令末尾直接使用 `--update-default`，但这会覆盖 `backend/crystalvol/defaults/camera_parameters.json`，应在确认重投影误差和距离校验通过后再使用。实现对齐 OpenCV 官方流程，参考：[标定板生成](https://docs.opencv.org/4.x/da/d0d/tutorial_camera_calibration_pattern.html)、[ChArUco 检测](https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html) 和 [calib3d](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)。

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
