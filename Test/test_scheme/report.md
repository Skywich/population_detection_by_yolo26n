# 人脸检测算法质量测评报告

> 由 `Test/scripts/report_gen.py` 自动生成。所有数字均可追溯到 `Test/results/` 下的 CSV；图表存放在 `Test/assets/`（随仓库提交，保证 GitHub 上可见）。

## 1. 测评概况

| 项目 | 内容 |
|---|---|
| 被测模型 | `yolo26n-face.pt`（Ultralytics YOLO26n，单类 `face`，pose 任务，仅用检测框） |
| 测试集 | WIDER FACE **val** 划分 |
| 图片数 | 3226 |
| GT 人脸数 | 39708 |
| 预测框数（conf=0.001） | 404743 |
| 推理尺寸 | imgsz = 960 |
| NMS IoU / max_det | 0.6 / 1000 |

**指标口径**：COCO 风格 mAP（all-point 插值），**不是** WIDERFace 官方的 Easy/Medium/Hard 协议，
因此数值不能与 WIDERFace 排行榜直接对比，仅用于本项目内部评估。

## 2. 核心指标

| 指标 | 数值 |
|---|---|
| **mAP@50** | **0.762142** |
| **mAP@50-95** | **0.404031** |
| Precision @ conf=0.25 | 0.835576 |
| Recall @ conf=0.25 | 0.694293 |
| F1 @ conf=0.25 | 0.758411 |
| TP / FP / FN | 27569 / 5425 / 12139 |

各 IoU 阈值下的 AP：

| IoU | AP |
|---|---|
| 0.50 | 0.7621 |
| 0.55 | 0.7178 |
| 0.60 | 0.6635 |
| 0.65 | 0.5908 |
| 0.70 | 0.5004 |
| 0.75 | 0.3894 |
| 0.80 | 0.2613 |
| 0.85 | 0.1249 |
| 0.90 | 0.0292 |
| 0.95 | 0.0009 |

![PR 曲线](../assets/pr_curve.png)

## 3. 分层鲁棒性（WIDERFace 自带属性标签）

| 属性 | 条件 | GT 数 | 命中 | 召回率 |
|---|---|---|---|---|
| blur | 清晰 | 5686 | 4953 | **0.8711** |
| blur | 轻度模糊 | 10381 | 9221 | **0.8883** |
| blur | 严重模糊 | 23641 | 12558 | **0.5312** |
| occlusion | 无遮挡 | 23812 | 19577 | **0.8221** |
| occlusion | 部分遮挡 | 7185 | 4028 | **0.5606** |
| occlusion | 严重遮挡 | 8711 | 3127 | **0.3590** |
| pose | 正脸 | 38053 | 25778 | **0.6774** |
| pose | 侧脸 | 1655 | 954 | **0.5764** |
| illumination | 正常光照 | 37410 | 24917 | **0.6661** |
| illumination | 极端光照 | 2298 | 1815 | **0.7898** |

![分层召回](../assets/stratified_recall.png)

## 4. 尺寸分层召回

| 人脸尺寸 | GT 数 | 命中 | 召回率 |
|---|---|---|---|
| 小脸 <32px | 30112 | 17861 | **0.5932** |
| 中脸 32~96px | 7700 | 7053 | **0.9160** |
| 大脸 >96px | 1896 | 1818 | **0.9589** |

## 5. 人数计数准确度

| 指标 | 数值 |
|---|---|
| 计数的置信度阈值 | 0.30 |
| GT 总人数 | 39708 |
| 预测总人数 | 30674（偏差 -9034） |
| MAE（平均绝对误差） | **3.120 张/图** |
| 误差 ≤ 2 张的图片占比 | 83.2% |
| 完全正确的图片占比 | 62.2% |

![计数散点](../assets/count_error.png)

## 6. 置信度阈值推荐

- **F1 最优**：conf = **0.30**（P=0.8715, R=0.6732, F1=0.7596）

![阈值扫描](../assets/conf_sweep.png)

## 7. 失败案例（TOP 5）

绿框 = 人工标注(GT)，红框 = 模型预测。按「漏检数 + 误检数」从高到低排序。

| # | 图片 | GT | 预测 | TP | 漏检 FN | 误检 FP |
|---|---|---|---|---|---|---|
| 1 | `35--Basketball/35_Basketball_basketballgame_ball_35_479.jpg` | 590 | 27 | 15 | 575 | 12 |
| 2 | `2--Demonstration/2_Demonstration_Demonstration_Or_Protest_2_476.jpg` | 696 | 455 | 356 | 340 | 99 |
| 3 | `2--Demonstration/2_Demonstration_Demonstration_Or_Protest_2_687.jpg` | 709 | 450 | 376 | 333 | 74 |
| 4 | `35--Basketball/35_Basketball_basketballgame_ball_35_375.jpg` | 524 | 396 | 286 | 238 | 110 |
| 5 | `47--Matador_Bullfighter/47_Matador_Bullfighter_matadorbullfighting_47_511.jpg` | 368 | 69 | 51 | 317 | 18 |

**1. 01_35_Basketball_basketballgame_ball_35_479.jpg**（35--Basketball/35_Basketball_basketballgame_ball_35_479.jpg）

![失败案例1](../assets/worst_cases/01_35_Basketball_basketballgame_ball_35_479.jpg)

**2. 02_2_Demonstration_Demonstration_Or_Protest_2_476.jpg**（2--Demonstration/2_Demonstration_Demonstration_Or_Protest_2_476.jpg）

![失败案例2](../assets/worst_cases/02_2_Demonstration_Demonstration_Or_Protest_2_476.jpg)

**3. 03_2_Demonstration_Demonstration_Or_Protest_2_687.jpg**（2--Demonstration/2_Demonstration_Demonstration_Or_Protest_2_687.jpg）

![失败案例3](../assets/worst_cases/03_2_Demonstration_Demonstration_Or_Protest_2_687.jpg)

**4. 04_35_Basketball_basketballgame_ball_35_375.jpg**（35--Basketball/35_Basketball_basketballgame_ball_35_375.jpg）

![失败案例4](../assets/worst_cases/04_35_Basketball_basketballgame_ball_35_375.jpg)

**5. 05_47_Matador_Bullfighter_matadorbullfighting_47_511.jpg**（47--Matador_Bullfighter/47_Matador_Bullfighter_matadorbullfighting_47_511.jpg）

![失败案例5](../assets/worst_cases/05_47_Matador_Bullfighter_matadorbullfighting_47_511.jpg)

## 8. 结论与限制

**结论**：
- 在 WIDERFace val 上，imgsz=960 时 mAP@50 = **0.762142**，mAP@50-95 = **0.404031**。
- 最弱的属性条件为 **occlusion = 严重遮挡**，召回仅 0.3590。
- 小脸(<32px) 召回 0.5932，大脸(>96px) 召回 0.9589，差距说明**远距离小目标是主要短板**。

**限制**：
1. 口径为 COCO 风格 mAP，与 WIDERFace 官方 Easy/Medium/Hard 协议**不可直接对比**。
2. 模型为 pose 任务权重，本测评只使用其检测框，未使用关键点。
3. 测试集全部来自 WIDERFace，场景以新闻/合影/游行等公开数据集为主，
   与课堂摄像头场景存在分布差异，结论用于横向比较而非绝对承诺。
4. 未做真人实拍与硬件性能（延迟/帧率/内存）测评，后者见 `scripts/bench.py`。

## 9. 复现步骤

```powershell
cd E:\Projects\智能识别与感知课程项目\project
.\.venv\Scripts\python.exe Test\scripts\prepare_widerface.py
.\.venv\Scripts\python.exe Test\scripts\infer_val.py
.\.venv\Scripts\python.exe Test\scripts\eval_metrics.py
.\.venv\Scripts\python.exe Test\scripts\eval_conf_sweep.py
.\.venv\Scripts\python.exe Test\scripts\eval_stratified.py
.\.venv\Scripts\python.exe Test\scripts\eval_count.py
.\.venv\Scripts\python.exe Test\scripts\report_gen.py
```
