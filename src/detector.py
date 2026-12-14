#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T1.1 FaceDetector —— YOLO 人脸检测的封装类

设计要点（对应 todolist.md T1.1）：

1. **模型只加载一次**。Gradio 会反复回调，绝不能每帧 ``YOLO(...)``；
   加载动作只在 ``__init__`` 里发生一次。
2. **device 固定为 "cpu"**，不作为构造参数暴露出去（本方案纯 CPU）。
3. ``warmup()`` 必须先调用：首次推理要慢将近一倍（imgsz=640 实测冷启动
   ~129ms、预热后 ~64ms；默认 416 下稳定态约 43ms）。不预热的话演示时
   点"开始"会明显卡一下。
4. ``predict()`` 返回 dict：``boxes`` / ``scores`` / ``count`` / ``ms``。
   关键点（本模型是 pose 任务）**刻意不返回**，避免上层误画（T1.2）。
5. 用 ``torch.inference_mode()`` 包住推理。

关于线程安全：
    ultralytics 的 ``YOLO.predict`` 每次调用都会改写 ``self.predictor.args``，
    两个线程同时调用会互相覆盖参数（图片页 + 摄像头页同时跑时就会踩到）。
    因此这里用一把 ``threading.Lock`` 串行化推理 —— 单帧不到 100ms，
    串行化的代价远小于参数错乱。

关于输入格式：
    必须是 **BGR** 的 ``numpy.uint8`` 数组（即 ``cv2.imread`` 的结果）。
    注意 Gradio 的 ``gr.Image(type="numpy")`` 给的是 **RGB**，
    调用前需要 ``cv2.cvtColor(img, cv2.COLOR_RGB2BGR)``（T3.2 处理）。

用法::

    from detector import FaceDetector

    det = FaceDetector()          # 只加载一次
    det.warmup()                  # 必须
    out = det.predict(frame_bgr)
    out["count"], out["ms"], out["boxes"]   # -> int, float, (N,4) float32

自检（跑 100 次，验证预热生效与内存平稳）::

    .\\.venv\\Scripts\\python.exe src\\detector.py
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any

# --- T0.5 离线加固：必须在 import ultralytics 之前完成 ---
try:
    import offline_env  # noqa: F401  (import 即生效)
except ImportError:  # 从其它目录导入时的兜底
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import offline_env  # noqa: F401

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "model" / "yolo26n-face.pt"

_IMGSZ_STRIDE = 32          # YOLO 的下采样总步长，尺寸需为其整数倍

# ---------------------------------------------------------------------------
# T1.3 基准结论（2026-12-10，scripts/bench.py 实测；14 逻辑核 Intel Model 197）
#
#   * 线程数：imgsz=640 下 threads=8 中位最快（63 ms）；threads=14 反而 73 ms
#     —— 混合架构（P 核 + E 核）把线程拉满会让 E 核参与调度，速度变慢。
#   * 摄像头：416 约 43 ms ≈ 23 FPS，达到 20 FPS 流畅线；
#     320 约 33 ms 更稳但小脸召回下降。
#   * 图片页：960 约 100 ms，单张可接受，召回明显高于 640。
#
# 注意：该次测量 16 个组合里有 15 个波动 > 10%（机器存在其它负载），
#       量级结论与多次独立测量一致，但绝对值建议空闲时重跑 bench.py 覆盖。
# 用法：本类默认值直接采用 RECOMMENDED_CAMERA_IMGSZ，构造时还会把 torch
#       线程数设为 RECOMMENDED_THREADS；T3.1 的 app.py 直接引用这些常量即可。
# ---------------------------------------------------------------------------
RECOMMENDED_THREADS = 8
RECOMMENDED_CAMERA_IMGSZ = 416
RECOMMENDED_IMAGE_IMGSZ = 960

# 类的 imgsz 默认值：以摄像头场景为准（实时性是最紧的约束）
DEFAULT_IMGSZ = RECOMMENDED_CAMERA_IMGSZ


def apply_recommended_threads() -> int:
    """按 T1.3 结论设置 torch 线程数，返回设置前的值。

    这是**进程级全局设置**（影响所有 torch 运算），因此只在一处调用。
    ``FaceDetector.__init__`` 会自动调用它，保证基准测试与实际运行使用
    同一套参数；``check_env.py`` 也做同样的事以保持数据可比。

    Returns:
        设置前的 ``torch.get_num_threads()``。
    """
    previous = torch.get_num_threads()
    if previous != RECOMMENDED_THREADS:
        torch.set_num_threads(RECOMMENDED_THREADS)
    return previous


def _round_imgsz(value: int) -> int:
    """把推理尺寸向上取整到 32 的整数倍（ultralytics 内部也会做，这里显式化）。"""
    value = int(value)
    if value <= 0:
        raise ValueError(f"imgsz 必须为正整数，收到 {value!r}")
    return max(_IMGSZ_STRIDE, -(-value // _IMGSZ_STRIDE) * _IMGSZ_STRIDE)


def _check_unit(value: float, name: str) -> float:
    """校验 [0, 1] 区间的阈值参数。"""
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} 必须落在 [0, 1]，收到 {value!r}")
    return value


class FaceDetector:
    """YOLO 人脸检测器（单类别 ``face``，纯 CPU）。

    Attributes:
        weights: 权重文件路径。
        imgsz: 推理尺寸（32 的倍数），默认 416（= ``RECOMMENDED_CAMERA_IMGSZ``）；
            图片页可临时设为 ``RECOMMENDED_IMAGE_IMGSZ``（960）。
        conf: 置信度阈值，可随时修改，下一次 ``predict`` 立即生效。
        iou: NMS 的 IoU 阈值。
        max_det: 单帧最大检出数；人群图需要 1000，否则会被截断。
        device: 固定 ``"cpu"``。
        model: 已加载的 ``ultralytics.YOLO`` 实例。
        names: 类别名映射，本模型为 ``{0: 'face'}``。
        task: 模型任务类型，本模型为 ``"pose"``。
        load_ms: 模型加载耗时（毫秒）。
        warmed: 是否已执行过 ``warmup``。
    """

    def __init__(
        self,
        weights: str | Path | None = None,
        imgsz: int = DEFAULT_IMGSZ,
        conf: float = 0.25,
        iou: float = 0.5,
        max_det: int = 1000,
    ) -> None:
        """加载模型（**仅一次**）并校验参数。

        构造时会把 ``torch`` 线程数设为 ``RECOMMENDED_THREADS``（T1.3 结论），
        这是本类唯一的全局副作用。

        Args:
            weights: 权重路径，默认 ``project/model/yolo26n-face.pt``。
            imgsz: 推理尺寸，默认 ``416``（T1.3 摄像头最优值），自动向上
                取整到 32 的倍数。图片页可设为 ``RECOMMENDED_IMAGE_IMGSZ``。
            conf: 置信度阈值，[0, 1]。
            iou: NMS IoU 阈值，[0, 1]。
            max_det: 单帧最大检出数，必须为正。

        Raises:
            FileNotFoundError: 权重文件不存在。
            ValueError: 参数越界。
        """
        self.weights = Path(weights) if weights is not None else DEFAULT_WEIGHTS
        if not self.weights.is_file():
            raise FileNotFoundError(
                f"找不到权重文件: {self.weights}\n"
                f"请确认 yolo26n-face.pt 已放在 {DEFAULT_WEIGHTS.parent} 下。"
            )

        self.imgsz = _round_imgsz(imgsz)
        self.conf = _check_unit(conf, "conf")
        self.iou = _check_unit(iou, "iou")

        self.max_det = int(max_det)
        if self.max_det <= 0:
            raise ValueError(f"max_det 必须为正整数，收到 {max_det!r}")

        # 本方案纯 CPU，device 不作为构造参数暴露
        self.device = "cpu"
        self._lock = threading.Lock()

        # 套用 T1.3 的线程数结论（全局、幂等）
        apply_recommended_threads()

        t0 = time.perf_counter()
        self.model = YOLO(str(self.weights))
        self.load_ms = (time.perf_counter() - t0) * 1000.0

        self.names: dict = dict(getattr(self.model, "names", {}) or {})
        self.task: str = str(getattr(self.model, "task", "?"))
        self.params_m: float = (
            sum(p.numel() for p in self.model.model.parameters()) / 1e6
            if getattr(self.model, "model", None) is not None
            else float("nan")
        )
        self.warmed: bool = False

    # ------------------------------------------------------------------ #
    # 推理
    # ------------------------------------------------------------------ #
    def warmup(self, runs: int = 3, frame: np.ndarray | None = None) -> float:
        """预热：跑 ``runs`` 次空推理，触发算子库的惰性初始化。

        **注意输入尺寸**：CPU 上 oneDNN 的算子缓存按输入形状建立，
        首次遇到**新的分辨率**仍会有一次性开销（实测 580x326 首帧 116ms、
        稳定态 64ms）。因此实际使用时请传入一帧与真实输入同尺寸的画面，
        例如摄像头分辨率对应的空白帧。

        Args:
            runs: 预热次数，默认 3。
            frame: 用于预热的画面；``None`` 时使用 480x640 灰色空图。

        Returns:
            预热总耗时（毫秒）。
        """
        if frame is None:
            blank = np.full((480, 640, 3), 114, dtype=np.uint8)
        else:
            blank = self._as_bgr(frame)

        t0 = time.perf_counter()
        for _ in range(max(1, int(runs))):
            self._infer(blank)
        cost_ms = (time.perf_counter() - t0) * 1000.0
        self.warmed = True
        return cost_ms

    def predict(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        """对一帧图像做检测。

        Args:
            frame_bgr: BGR 图像，``numpy.uint8``，形状 ``(H, W, 3)``。
                灰度 ``(H, W)`` 与 BGRA ``(H, W, 4)`` 会自动转换；
                float 输入会被裁剪并转成 uint8。

        Returns:
            dict:
                - ``boxes``: ``(N, 4) float32``，xyxy 像素坐标，相对原图。
                - ``scores``: ``(N,) float32``，置信度，按高到低。
                - ``count``: ``int``，检出人脸数。
                - ``ms``: ``float``，本帧总耗时（毫秒，含预处理/推理/NMS）。

        Raises:
            TypeError: 输入不是 numpy 数组。
            ValueError: 输入为空或通道数不支持。
        """
        frame = self._as_bgr(frame_bgr)

        t0 = time.perf_counter()
        result = self._infer(frame)
        ms = (time.perf_counter() - t0) * 1000.0

        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            xyxy = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
        else:
            xyxy = boxes.xyxy.cpu().numpy().astype(np.float32, copy=False)
            scores = boxes.conf.cpu().numpy().astype(np.float32, copy=False)

        # 本模型是 pose 任务，关键点一律不向外传出（T1.2）
        return {
            "boxes": xyxy,
            "scores": scores,
            "count": int(xyxy.shape[0]),
            "ms": ms,
        }

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _infer(self, frame: np.ndarray):
        """真正调用 ultralytics，串行化 + 关闭梯度追踪。"""
        with self._lock:
            with torch.inference_mode():
                results = self.model(
                    frame,
                    imgsz=self.imgsz,
                    conf=self.conf,
                    iou=self.iou,
                    max_det=self.max_det,
                    device=self.device,
                    verbose=False,
                )
        result = results[0]

        # T1.2 只输出框：本模型是 pose 任务，默认每张脸带 5 个关键点。
        # 这里显式剥离，保证任何拿到 result 的代码（包括 result.plot()）
        # 都画不出骨架。ultralytics 的 Results.plot() 第 649 行即
        # `if self.keypoints is not None:` 才会绘制关键点。
        result.keypoints = None
        return result

    @staticmethod
    def _as_bgr(frame: Any) -> np.ndarray:
        """把输入规整为连续的 uint8 BGR 三通道数组。"""
        if frame is None:
            raise ValueError("输入图像为 None")
        if not isinstance(frame, np.ndarray):
            raise TypeError(f"输入必须是 numpy.ndarray，收到 {type(frame).__name__}")

        arr = frame
        if arr.size == 0:
            raise ValueError("输入图像为空")

        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            pass
        else:
            raise ValueError(f"不支持的图像形状: {arr.shape}")

        return np.ascontiguousarray(arr)

    def __repr__(self) -> str:
        return (
            f"FaceDetector(weights={self.weights.name!r}, imgsz={self.imgsz}, "
            f"conf={self.conf}, iou={self.iou}, max_det={self.max_det}, "
            f"device={self.device!r}, params={self.params_m:.3f}M, warmed={self.warmed})"
        )


# ---------------------------------------------------------------------------
# 自检：T1.1 验收（连续 100 次，内存平稳、首次与第 100 次耗时差异 < 20%）
# ---------------------------------------------------------------------------
def _pick_test_image() -> tuple[np.ndarray, str]:
    """优先用真实人群图，找不到则退化为合成图。"""
    candidates = [
        ROOT.parent / "yolo-face" / "examples" / "face.jpg",
        ROOT / "assets" / "test.jpg",
    ]
    for path in candidates:
        if path.is_file():
            img = cv2.imread(str(path))
            if img is not None:
                return img, str(path)
    return np.full((480, 640, 3), 114, dtype=np.uint8), "（合成灰图）"


def _self_test(calls: int = 100) -> int:
    print("=" * 68)
    print(" T1.1 FaceDetector 自检")
    print("=" * 68)

    det = FaceDetector()
    print(f"  模型        {det.weights.name}  ({det.params_m:.3f}M 参数)")
    print(f"  task        {det.task}   names={det.names}")
    print(f"  加载耗时    {det.load_ms:.1f} ms")
    print(f"  参数        imgsz={det.imgsz}  conf={det.conf}  iou={det.iou}  "
          f"max_det={det.max_det}  threads={torch.get_num_threads()}")

    frame, src = _pick_test_image()
    h, w = frame.shape[:2]
    print(f"  测试图      {Path(src).name}  ({w} x {h})")

    # 用与测试图同尺寸的空白帧预热：oneDNN 算子缓存按输入形状建立，
    # 用别的尺寸预热等于没预热（T1.1 验收踩过这个坑）
    warm_ms = det.warmup(3, frame=np.full((h, w, 3), 114, dtype=np.uint8))
    print(f"  预热        {warm_ms:.1f} ms (3 次, {w}x{h})")
    print(f"  {det!r}")

    # 内存基线（psutil 随 ultralytics 一起装上）
    try:
        import psutil

        proc = psutil.Process()
        rss0 = proc.memory_info().rss
    except Exception:
        proc, rss0 = None, 0

    times: list[float] = []
    counts: list[int] = []
    for _ in range(calls):
        out = det.predict(frame)
        times.append(out["ms"])
        counts.append(out["count"])

    if proc is not None:
        rss1 = proc.memory_info().rss
        delta_mb = (rss1 - rss0) / 1024 / 1024
    else:
        delta_mb = float("nan")

    first, last = times[0], times[-1]
    diff = abs(last - first) / first * 100.0 if first > 0 else 0.0
    med = sorted(times)[len(times) // 2]

    print()
    print(f"  调用次数      {calls}")
    print(f"  首次 call#1   {first:6.1f} ms")
    print(f"  末次 call#{calls:<3d} {last:6.1f} ms")
    print(f"  中位数        {med:6.1f} ms   ({1000 / med:.1f} FPS)")
    print(f"  耗时差异    {diff:.1f} %   {'[ OK ]' if diff < 20 else '[FAIL]'}  (阈值 < 20%)")
    print(f"  内存增量    {delta_mb:+.1f} MB  {'[ OK ]' if delta_mb < 100 else '[WARN]'} (阈值 < 100MB)")
    print(f"  检出数      {counts[-1]}" + ("" if len(set(counts)) == 1 else f"  (各次不完全一致: {sorted(set(counts))})"))

    ok = diff < 20 and delta_mb < 100
    print()
    print(f"  -> {'T1.1 验收通过' if ok else 'T1.1 验收未通过，见上方 FAIL/WARN'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
