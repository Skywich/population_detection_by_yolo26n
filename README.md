# YOLO 人脸检测（纯 CPU · Gradio Web UI）

一个基于 YOLO 的人脸**检测**演示程序：上传一张图片、或打开浏览器摄像头，实时框出画面中的每一张人脸，并在画面上显示人数、单帧耗时与帧率。

**纯 CPU 推理，不需要显卡**；界面是网页，本地运行，画面不出本机。

![演示：一张人群图，单帧检出 250 张人脸（CPU 43.8 ms）](assets/demo.png)

> 上图是 WIDERFace 的密集人群图，一帧检出 250 张脸。注意框的颜色：置信度高的（前排清晰人脸）偏橙红，低的（远处小脸）偏蓝青 —— 这是刻意做的"冷暖映射"。

---

## 目录

- [1. 快速开始](#1-快速开始)
- [2. 项目原理说明](#2-项目原理说明)
  - [2.1 借助的开源仓库](#21-借助的开源仓库)
  - [2.2 项目结构](#22-项目结构)
  - [2.3 代码思路](#23-代码思路)
  - [2.4 性能与精度](#24-性能与精度)
- [3. 使用说明](#3-使用说明)
  - [3.1 启动与命令行参数](#31-启动与命令行参数)
  - [3.2 图片检测页](#32-图片检测页)
  - [3.3 实时摄像头页](#33-实时摄像头页)
  - [3.4 参数含义](#34-参数含义)
  - [3.5 输出文件](#35-输出文件)
  - [3.6 辅助脚本](#36-辅助脚本)
  - [3.7 常见问题](#37-常见问题)
  - [3.8 已知限制](#38-已知限制)

---

## 1. 快速开始

### 环境要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Windows 10 / 11（本项目在 Windows 11 上验证） |
| Python | 3.10 及以上（本项目实测 3.14.7） |
| 显卡 | **不需要**，纯 CPU |
| 磁盘 | 约 1.5 GB（主要是 torch） |

### 三步跑起来

```powershell
# 1) 进入项目目录，创建虚拟环境
cd E:\Projects\智能识别与感知课程项目\project
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) 安装依赖（torch 走 CPU 版；国内用清华镜像）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics opencv-python gradio -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3) 启动
.\.venv\Scripts\python.exe src\app.py
```

浏览器会自动打开 `http://127.0.0.1:7860`，切到「实时摄像头」页点一下摄像头图标即可看到实时框选。

> **本仓库已自带 `.venv`**，所以日常只需要最后一行启动命令。

### 验证环境是否正常

```powershell
.\.venv\Scripts\python.exe scripts\check_env.py
```

全部输出 `[ OK ]`、最后一行是「环境就绪」就说明没问题。这个脚本会一次性核对 Python / torch / CPU / 依赖 / 模型 / 预热后推理耗时。

### 本项目实测版本

| 组件 | 版本 |
|---|---|
| torch | 2.15.0+cpu |
| ultralytics | 8.4.228 |
| opencv-python | 5.1.0.95 |
| gradio | 6.33.0 |
| numpy / pillow | 2.5.5 / 13.0.0 |

---

## 2. 项目原理说明

### 2.1 借助的开源仓库

本项目**不是**从零训练模型，而是直接使用别人训练好的权重：

| 来源 | 说明 |
|---|---|
| **[akanametov/yolo-face](https://github.com/akanametov/yolo-face)** | 在 WIDERFace（人脸检测基准数据集）上微调 YOLO 系列所得的权重发布仓库，**GPL-3.0** 许可 |
| 本地路径 `..\yolo-face\` | 上述仓库的克隆副本，含训练结果、指标曲线与示例图 |
| 官方 `ultralytics`（PyPI） | 实际执行推理的框架，8.4.228 |

**我们只从那个仓库里拿了一样东西：本项目的权重文件**

```
model/yolo26n-face.pt    5.6 MB
  下载自 https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolo26n-face.pt
```

模型属性（实测）：

| 属性 | 值 |
|---|---|
| 任务类型 | `pose`（检测框 + 每张脸 5 个关键点） |
| 类别 | `{0: 'face'}` —— 只有"人脸"一类 |
| 参数量 | 2.744 M |
| 输入 | 任意尺寸，内部 letterbox 到 `imgsz` |

> ⚠️ **一个容易踩的坑**：`../yolo-face/ultralytics/` 里那份源码是 Ultralytics **8.0.17** 的老副本，不认 YOLO26 的网络结构。本项目**不使用它**，而是用 pip 安装的新版 ultralytics。如果你在 `yolo-face/` 目录下运行 Python，`import ultralytics` 会优先命中那份旧代码并报错 —— 请始终在 `project/` 目录下工作。

### 2.2 项目结构

```
project/
├─ model/
│  └─ yolo26n-face.pt        权重文件（唯一的外部资产）
├─ src/
│  ├─ offline_env.py         离线开关：禁用联网检查与匿名遥测
│  ├─ detector.py            FaceDetector：模型封装、预热、推理
│  ├─ draw.py                自绘标注：框、序号、置信度、中文信息板
│  ├─ app.py                 Gradio 界面（入口）
│  └─ gradio/                Gradio 运行缓存（预览图/上传副本），可随时删除
├─ scripts/
│  ├─ check_env.py           环境自检
│  ├─ bench.py               CPU 性能基准（imgsz × 线程数）
│  └─ edge_cases.py          边界情况验证
├─ assets/
│  └─ demo.png               文档配图（README 顶部的演示效果图）
├─ outputs/                  结果截图、CSV、图表
├─ pip.ini                   可选：把 pip 默认源固定为清华镜像
├─ todolist.md               开发过程的任务清单（含实测记录）
└─ .venv/                    虚拟环境
```

各文件职责：

| 文件 | 行数 | 作用 |
|---|---|---|
| `src/detector.py` | ~334 | 加载模型、预热、`predict()` 返回 `{boxes, scores, count, ms}` |
| `src/draw.py` | ~355 | 用 OpenCV 画框 + PIL 写中文，**不调用** `result.plot()` |
| `src/app.py` | ~528 | 两个页签的 Gradio 界面 + 浏览器摄像头取流 |
| `src/offline_env.py` | ~116 | 必须在 `import ultralytics` 之前导入 |
| `scripts/*.py` | 330~390 | 自检、基准、边界测试，都是可重复运行的 |

### 2.3 代码思路

```
图片 / 浏览器摄像头帧
        │
        ▼  转成 BGR（Gradio 给的是 RGB）
   FaceDetector.predict()          ← YOLO26n 推理，固定 CPU
        │
        ▼  boxes(N,4) / scores(N) / count / ms
     annotate()                    ← 自绘：框 + 序号 + 置信度 + 信息板
        │
        ▼  转回 RGB
    Gradio 组件显示
```

分四层看：

**① `offline_env.py` —— 离线开关**

项目所在环境不能直连 GitHub，所以在导入任何框架之前，先把三个环境变量设好：

| 变量 | 作用 |
|---|---|
| `YOLO_OFFLINE=True` | ultralytics 的 `is_online()` 直接返回 False → 跳过版本检查与匿名统计 |
| `GRADIO_ANALYTICS_ENABLED=False` | 关掉 Gradio 的遥测上报 |
| `HF_HUB_DISABLE_TELEMETRY=1` | 关掉 huggingface_hub 的遥测 |

实测：设了开关后，"加载模型 + 推理"全程**零次网络调用、零次下载**（拦截 `socket.connect` 与 `downloads.download` 验证过）。

**② `detector.py` —— 模型封装**

```python
det = FaceDetector()          # 只加载一次
det.warmup(3, frame=...)      # 必须预热
out = det.predict(frame_bgr)  # {"boxes","scores","count","ms"}
```

四个关键设计：

1. **模型只加载一次**。Gradio 会反复回调，绝不能每帧 new 一个 `YOLO()`。
2. **必须预热，而且要用真实分辨率的帧**。CPU 上 oneDNN 的算子缓存按输入形状建立，第一次遇到新尺寸要重新初始化（实测冷启动 129 ms、预热后 64 ms；形状不匹配等于没预热）。所以 `warmup()` 接受 `frame` 参数。
3. **线程数设为 8，不是 14**。这台机器是 Intel 混合架构（P 核 + E 核），线程拉满反而慢 15% —— 这是 `scripts/bench.py` 实测出来的，见 [2.4](#24-性能与精度)。
4. **推理加锁**。ultralytics 每次 `predict` 都会改写内部 `predictor.args`，图片页和摄像头页并发时会互相覆盖参数，所以用一把 `threading.Lock` 串行化。

**③ `draw.py` —— 自绘标注**

**刻意不用 `result.plot()`**，原因有三个：
- 这个模型是 `pose` 任务，`plot()` 会同时画出 5 个关键点和骨架，而我们只要框；
- `plot()` 的标签是英文，且依赖 Arial 字体（离线环境可能触发下载）；
- 做不了中文信息板和自定义配色。

所以改成自己画：框用 `cv2.rectangle`（带深色描边打底，亮背景也看得清），文字用 PIL + 系统自带字体 `C:/Windows/Fonts/msyh.ttc`（微软雅黑，无需下载），中文不会乱码。

配色用 HSV 色相从 **115（蓝）** 线性过渡到 **5（红）**，途经青、绿、黄 —— 置信度越低越偏冷，一眼能看出哪些框不太可靠。

**④ `app.py` —— Gradio 界面**

两个页签，共用一个模型实例：

| 页签 | 取流方式 |
|---|---|
| 图片检测 | 上传 / 粘贴图片 → 推理一次 → 显示结果 |
| 实时摄像头 | **浏览器 `getUserMedia`** 采集 → 每 0.12 s 送一帧到本机 → 推理 → 回传标注图 |

**为什么摄像头是浏览器采集而不是 OpenCV？** 这不是随手换的方案，是排查后的结论：

| 排查项 | 结果 |
|---|---|
| 设备是否存在 | `FHD Camera`，`Status: Started` ✅ |
| 系统相机权限 | HKCU / HKLM 都是 `Allow`，无组策略 ✅ |
| 浏览器能否出画面 | 能（webcammictest.com 实测） ✅ |
| `cv2.VideoCapture(0)` | ❌ 所有后端、所有索引都失败 |
| `ffmpeg -f dshow` | ❌ `Unable to BindToObject` |

也就是说：**摄像头、驱动、系统权限都是好的，坏的是 Windows 上那条老的 DirectShow 取流栈**（OpenCV 5.x 的 DSHOW / MSMF 后端会在能力检查阶段直接跳过，`ffmpeg` 走 DirectShow 也创建不了设备实例）。

而浏览器走的是 **Media Foundation**，完全绕开 DirectShow —— 所以浏览器能开、OpenCV 不能。本项目因此改成：

```
浏览器 getUserMedia  →  每 0.12 s 一帧  →  POST 到 127.0.0.1:7860  →  本机推理  →  回传标注图
```

全程只走本机回环，画面不出设备。代价是每帧要过一次 HTTP，端到端约 120 ms（约 8 FPS）。

> 代码里保留了服务端 OpenCV 取流的实现（`camera_stream`），但**没有接入界面** —— 留给"原生取流正常"的机器，接回去即可。

### 2.4 性能与精度

**CPU 推理耗时**（14 逻辑核 Intel，`threads=8`，中位数）：

| imgsz | 单帧耗时 | 等效 FPS | 适用场景 |
|---|---|---|---|
| 320 | ~33 ms | ~31 | 摄像头低延迟 |
| 416 | ~43 ms | ~23 | **摄像头默认** |
| 640 | ~63 ms | ~16 | 图片较小脸多 |
| 960 | ~100 ms | ~10 | **图片页默认**，召回最高 |

`imgsz` 越大召回越好但越慢，这是最典型的工程权衡。完整基准（含线程数扫描）可用 `scripts/bench.py` 复现，结果在 `outputs/bench_cpu.csv` 与 `outputs/bench_cpu.png`。

**上游模型的精度**（来自 `../yolo-face/results/*/results.csv`，WIDERFace 验证集）：

| 模型 | 任务 | mAP@50 | mAP@50-95 |
|---|---|---|---|
| `yolov11n-face` | detect | 0.665 | 0.359 |
| `yolov11s-face` | detect | 0.713 | 0.392 |
| `yolo26m-face` | pose | **0.781** | **0.466** |

> 本项目用的 `yolo26n-face` 是同系列里更小的 n 版，仓库里没有它的单独训练记录；上表用于说明该系列的精度量级。

---

## 3. 使用说明

### 3.1 启动与命令行参数

```powershell
cd E:\Projects\智能识别与感知课程项目\project
.\.venv\Scripts\python.exe src\app.py
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--host` | `127.0.0.1` | 监听地址。**改它可能导致摄像头无法授权**，见 3.3 |
| `--port` | `7860` | 端口，被占用时换一个 |
| `--camera` | `0` | 服务端 OpenCV 的摄像头索引（当前界面不用，留给备用实现） |
| `--no-browser` | 关 | 启动后不自动打开浏览器 |
| `--smoke` | 关 | 自检：启动服务、GET 一次首页后退出（不开浏览器） |
| `--probe-camera` | 关 | 诊断：打印"后端 × 索引"的摄像头打开结果表后退出 |

启动过程会打印：

```
 模型        yolo26n-face.pt  (2.744M 参数)
 设备        CPU  (threads=8)
 摄像头索引  0
 预热完成    3.4 s (imgsz=416/960)
 输出目录    ...\project\outputs
 地址        http://127.0.0.1:7860
```

> 启动那 3~4 秒是**一次性预热**（按 1280×720 / 640×480 两种常见分辨率各预热一次），不是卡死。预热后点开摄像头就不会有首帧卡顿。

### 3.2 图片检测页

1. 切到「图片检测」页签；
2. 把图片**拖进**左侧方框，或者点框内按钮选择文件，或者直接 `Ctrl+V` 粘贴；
3. 点「开始检测」；
4. 右侧显示标注结果，下方状态栏显示：`检出 N 张人脸 ｜ 耗时 xx ms ｜ 图像 WxH ｜ imgsz=... ｜ max_det=...`；
5. 需要留档就点「保存结果到 outputs/」，文件名为 `image_年月日_时分秒_微秒.png`；
6. 「清空」按钮同时清掉输入和输出。

图片页默认 `imgsz=960`（召回优先），单张图约 100 ms 推理。

### 3.3 实时摄像头页

1. 切到「实时摄像头」页签；
2. 点左侧方框里的**摄像头图标**（或中间的拍摄按钮）；
3. 浏览器会弹出权限请求 → 选「允许」；
4. 左侧显示原始画面，右侧显示带框的结果，状态栏显示：`人数 N ｜ 推理 xx ms ｜ 回传 x.x FPS ｜ 画面 WxH ｜ imgsz=... ｜ 累计 N 帧`；
5. 「截图保存到 outputs/」保存当前结果帧。

**⚠️ 必须用 `http://127.0.0.1:7860` 访问。**

`getUserMedia` 只在"安全上下文"下可用（HTTPS 或 localhost）。如果你把 `--host` 改成 `0.0.0.0`、再用 `http://192.168.x.x:7860` 从别的设备访问，**浏览器会直接拒绝摄像头授权**，页面上永远没画面。课堂演示就在本机用 localhost。

### 3.4 参数含义

两个页签下方的参数面板，**改动立即生效，不需要重启**：

| 参数 | 范围 | 默认 | 说明 |
|---|---|---|---|
| 置信度 `conf` | 0.05 ~ 0.90 | 0.25 | 调低 → 检出更多（含误检）；调高 → 只留高把握的框 |
| NMS `IoU` | 0.10 ~ 0.90 | 0.50 | 重叠框合并阈值。人群密集时调高（如 0.7）可保留更多相邻人脸 |
| 推理尺寸 `imgsz` | 320 ~ 1280 | 图片 960 / 摄像头 416 | **最关键的性能旋钮**。人脸小就调大，卡就调小 |
| 最大检出数 `max_det` | 1 ~ 2000 | 1000 | 单帧最多输出多少个框。人群图建议 1000，否则会被截断 |
| 显示序号 | 开 / 关 | 开 | 在框上标 `#1`、`#2`… |
| 显示置信度 | 开 / 关 | 开 | 在框上标 `0.87` 这样的数值 |

调参建议：

- **画面卡** → 把 `imgsz` 降到 320，帧率能到 30 左右；
- **远处小脸漏检** → 把 `imgsz` 提到 640 或 960，同时 `conf` 降到 0.15；
- **误检太多** → 把 `conf` 提到 0.4~0.5。

### 3.5 输出文件

运行结果都写在 `outputs/`（该目录内容不入库）：

| 文件 | 内容 |
|---|---|
| `image_*.png` / `camera_*.png` | 「保存」「截图」按钮存下的画面 |
| `bench_cpu.csv` | 基准原始数据（每组 12 列指标） |
| `bench_cpu.png` | 基准柱状图，可直接放进报告 |
| `t1_2_*.png` | 关键点剥离前后的对比图 |
| `t2_1_*.png` | 标注层自检图（密集场景 / 局部放大 / 空结果 / 越界框） |

另外，README 顶部的演示图存在 `assets/demo.png`（文档配图，随仓库一起提交）。

### 3.6 辅助脚本

```powershell
# 环境自检：13 项，全过才算就绪
.\.venv\Scripts\python.exe scripts\check_env.py

# CPU 性能基准：imgsz × 线程数，输出 CSV + 柱状图（约 20 秒）
.\.venv\Scripts\python.exe scripts\bench.py

# 边界情况验证：无人脸 / 极多人脸 / 灰度·RGBA·超大图 / 摄像头断流
.\.venv\Scripts\python.exe scripts\edge_cases.py

# 摄像头诊断（原生取流不可用时看这个）
.\.venv\Scripts\python.exe src\app.py --probe-camera
```

`bench.py` 建议在**空闲**时跑（关掉浏览器和 IDE），否则耗时波动会超过 10%，数据不可信。常用选项：`--imgsz 320,416,640`、`--threads 4,8`、`--runs 15`、`--no-chart`。

### 3.7 常见问题

**Q：打开摄像头页一直没有画面？**

按顺序检查：
1. 地址栏是不是 `http://127.0.0.1:7860`（不能是局域网 IP，见 3.3）；
2. 浏览器地址栏左侧的摄像头图标，权限是不是"允许"；
3. 有没有别的程序开着摄像头（微信、QQ、腾讯会议、Teams、OBS）；
4. Windows 设置 → 隐私和安全性 → 相机：「相机访问」和「让桌面应用访问相机」都打开。

**Q：终端报 `VIDEOIO(DSHOW): backend is generally available but can't be used to capture by index`？**

这是 OpenCV 5.x 在 Windows 上的已知问题，和本项目代码无关。当前界面走浏览器取流，不受影响；这条警告只在跑 `--probe-camera` 时出现。想确认详情就执行 `--probe-camera`，它会列出每个后端、每个索引的结果。

**Q：启动要等 3~4 秒，是卡住了吗？**

不是。那是按真实分辨率做的预热（一次性初始化）。预热后摄像头首帧才不卡。想跳过就只能牺牲首帧体验。

**Q：中文显示成方块？**

`draw.py` 会自动寻找系统中的中文字体（雅黑 → 黑体 → 等线 → 宋体）。如果全都没有，信息板会自动退化成英文，不会画成方块。可以运行 `python src/draw.py` 看它选中了哪个字体。

**Q：`import ultralytics` 报错 / 版本不对？**

确认是在 `project/` 目录下运行，并且用的是 `.venv` 里的 Python。不要在 `../yolo-face/` 目录下运行 —— 那里有一份 8.0.17 的旧源码会抢占导入。

**Q：想换更准的模型？**

把 `yolov11s-face.pt` 等权重下到 `model/`，然后：

```python
det = FaceDetector(weights="model/yolov11s-face.pt")
```

（本项目的 `FaceDetector` 支持传 `weights`，只是默认用 `yolo26n-face.pt`。）

### 3.8 已知限制

- **只做检测，不做身份识别**。输出是"这里有一张脸"，不是"这是谁"。要认人需要再叠加人脸特征提取模型（如 ArcFace / InsightFace）做相似度比对。
- **密集场景标签会重叠**。每张脸都标序号和置信度，几十张脸挤在一起时文字会叠住（见顶部演示图）。人少时（课堂摄像头前 1~3 人）完全正常。
- **浏览器摄像头约 8 FPS**。瓶颈是每帧要走一次 HTTP + 47 ms 推理，不是模型本身慢。
- **灰度图召回会下降**。模型在彩色图上训练，把画面转灰度后检出数会明显减少（实测 202 → 113）。
- **CPU 长时间运行会热降频**。连续跑十几分钟帧率可能掉一档。

### 3.9 许可

- 本项目使用的权重与参考实现来自 [akanametov/yolo-face](https://github.com/akanametov/yolo-face)，遵循 **GPL-3.0**。
- 推理框架 [Ultralytics](https://github.com/ultralytics/ultralytics) 亦为 GPL-3.0。
- 因此本项目作为衍生作品同样应以 **GPL-3.0** 分发；仅用于课程学习与演示。
