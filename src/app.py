#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T3.1~T3.8 Gradio 界面

两个页签：
  * 图片检测：上传/粘贴图片 -> 检测 -> 下载结果；参数可调
  * 实时摄像头：**由浏览器 getUserMedia 采集**（与 webcammictest.com 同一路径），
         逐帧送到本机推理后回传标注图；带服务端处理帧率与累计帧数
  * 服务端 OpenCV 取帧的实现保留在文件末尾，但**未接入 UI**（本机 DirectShow
         不可用，见 `--probe-camera` 诊断）

设计要点（对应 todolist.md 第 4 节）：
  * T3.1 模型在 Blocks 外全局加载一次，并立即 warmup()
  * T3.2 图片页默认 imgsz=960（召回优先），空输入给提示不报错
  * T3.3 摄像头走 cv2.CAP_DSHOW；finally 必 release；开始/停止 + cancels；
         FPS < 10 时自动跳帧复用上一帧结果
  * T3.4 参数改动实时生效（每次推理前按当前控件值设置，不需要重启）
  * T3.5 顶部状态：模型 / 设备 / ultralytics 版本 / 线程；每次操作回报 imgsz、
         FPS、累计帧数；FPS < 8 时提示调小 imgsz
  * T3.7 截图保存到 outputs/（带时间戳）
  * T3.8 摄像头打不开/断流 -> 中文占位图 + 提示，不抛红色堆栈

关于并发：两个页签共用一个模型实例，参数在推理前统一设置并加锁
（``_predict_with``），避免"图片页改了 imgsz、摄像头却按新尺寸跑"的串味问题。

用法：
    .\\.venv\\Scripts\\python.exe src\\app.py
    .\\.venv\\Scripts\\python.exe src\\app.py --port 7861 --no-browser
    .\\.venv\\Scripts\\python.exe src\\app.py --camera 1
    .\\.venv\\Scripts\\python.exe src\\app.py --probe-camera   # 摄像头诊断
    .\\.venv\\Scripts\\python.exe src\\app.py --smoke     # 自检：启动后 GET 一次再退出
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path

# --- T0.5 离线加固：必须在 import ultralytics / gradio 之前 ---
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import offline_env  # noqa: E402,F401  (import 即生效)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import gradio as gr  # noqa: E402
import ultralytics  # noqa: E402

from detector import (  # noqa: E402
    RECOMMENDED_CAMERA_IMGSZ,
    RECOMMENDED_IMAGE_IMGSZ,
    RECOMMENDED_THREADS,
    FaceDetector,
)
from draw import annotate, font_source, load_font  # noqa: E402

OUTPUTS = ROOT / "outputs"

CONF_MIN, CONF_MAX = 0.05, 0.90
IOU_MIN, IOU_MAX = 0.10, 0.90
IMGSZ_MIN, IMGSZ_MAX, IMGSZ_STEP = 320, 1280, 32

# ---------------------------------------------------------------------------
# 全局状态（单用户本地演示足够；多用户需改成 per-session）
# ---------------------------------------------------------------------------
MODEL = FaceDetector()          # T3.1：全局唯一实例，只加载一次
_DET_LOCK = threading.Lock()    # 串行化"设参数 + 推理"，防止两页串味
_CAM_STOP = threading.Event()   # 摄像头停止标志
_CAM_BUSY = threading.Lock()    # 同一时刻只允许一路摄像头
_FRAMES_TOTAL = 0               # 累计处理帧数（T3.5）
_CAM_INDEX = 0


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
class FpsMeter:
    """1 秒滑动窗口的平均帧率。"""

    def __init__(self, window: float = 1.0) -> None:
        self.window = window
        self._t: deque[float] = deque()

    def tick(self) -> float:
        now = time.perf_counter()
        self._t.append(now)
        while self._t and now - self._t[0] > self.window:
            self._t.popleft()
        return self.value

    @property
    def value(self) -> float:
        if len(self._t) < 2:
            return 0.0
        span = self._t[-1] - self._t[0]
        return (len(self._t) - 1) / span if span > 0 else 0.0


# 浏览器推流的服务端处理帧率（每收到一帧算一次）
_BROWSER_FPS = FpsMeter()


def _to_bgr(img: np.ndarray) -> np.ndarray:
    """Gradio 的 ``type="numpy"`` 给的是 RGB，检测前必须转 BGR。"""
    if img is None:
        raise ValueError("空图像")
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"不支持的图像形状: {arr.shape}")


def _to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _predict_with(frame_bgr: np.ndarray, *, imgsz: int, conf: float, iou: float,
                  max_det: int) -> dict:
    """按当前控件值设置参数并推理（加锁，T3.4 的"免重启生效"就靠这里）。"""
    with _DET_LOCK:
        MODEL.imgsz = int(imgsz)
        MODEL.conf = float(conf)
        MODEL.iou = float(iou)
        MODEL.max_det = int(max_det)
        return MODEL.predict(frame_bgr)


def _placeholder(text: str, size: tuple[int, int] = (1280, 720)) -> np.ndarray:
    """生成一张带中文提示的占位图（摄像头异常时用，避免红色堆栈）。"""
    from PIL import Image, ImageDraw

    w, h = size
    img = Image.new("RGB", (w, h), (32, 32, 36))
    draw = ImageDraw.Draw(img)
    font = load_font(30)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    draw.text(((w - (right - left)) / 2, (h - (bottom - top)) / 2), text,
              font=font, fill=(235, 235, 235))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def _save_frame(img_rgb: np.ndarray | None, prefix: str = "shot") -> str:
    """把当前画面存到 outputs/，返回提示文本。"""
    if img_rgb is None:
        return "当前没有可保存的画面"
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
    try:
        cv2.imwrite(str(path), _to_bgr(img_rgb))
    except Exception as exc:                             # noqa: BLE001
        return f"保存失败: {exc.__class__.__name__}: {exc}"
    return f"已保存: {path.name}"


# ---------------------------------------------------------------------------
# 摄像头打开（多后端兜底）
# ---------------------------------------------------------------------------
# Windows 上 MSMF 一般最快，DSHOW 兼容性最好，ANY 让 OpenCV 自己挑。
# 不能只写 DSHOW：OpenCV 5.x 的部分 Windows 构建会报
#   VIDEOIO(DSHOW): backend is generally available but can't be used to
#   capture by index
# 直接在能力检查阶段跳过该后端，表现为"秒失败、根本没碰到设备"。
_CAM_BACKENDS: tuple[tuple[str, int], ...] = (
    ("MSMF", cv2.CAP_MSMF),
    ("DSHOW", cv2.CAP_DSHOW),
    ("ANY", cv2.CAP_ANY),
)


def open_camera(index: int = 0, size: tuple[int, int] = (1280, 720)
                ) -> tuple[object | None, str]:
    """按 MSMF -> DSHOW -> ANY 依次尝试打开摄像头。

    Args:
        index: 设备索引。
        size: 期望分辨率，打开成功后通过 CAP_PROP 设置。

    Returns:
        ``(capture, 说明)``；全部失败时 capture 为 ``None``，说明里列出每个后端的结果。
    """
    tried: list[str] = []
    for name, api in _CAM_BACKENDS:
        try:
            cap = cv2.VideoCapture(index, api)
        except Exception as exc:                         # noqa: BLE001
            tried.append(f"{name}:{exc.__class__.__name__}")
            continue
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            return cap, f"{name} (index={index})"
        cap.release()
        tried.append(f"{name}:打不开")
    return None, f"index={index} 所有后端失败 -> " + " / ".join(tried)


def probe_cameras(indices=(0, 1, 2, 3)) -> int:
    """诊断模式：逐个后端 x 索引尝试，打印表格。返回 0 表示至少有一路可用。"""
    print("=" * 68)
    print(" 摄像头探测")
    print("=" * 68)
    print(f"  OpenCV {cv2.__version__}")
    print("  注：下面若出现 'VIDEOIO(DSHOW): backend is generally available but")
    print("      can't be used to capture by index' 是 OpenCV 自身的告警，属正常输出。")
    print()
    print(f"  {'index':>5}  {'backend':<8} {'isOpened':<9} {'read':<6} shape")
    print("  " + "-" * 52)
    any_ok = False
    for idx in indices:
        for name, api in _CAM_BACKENDS:
            try:
                cap = cv2.VideoCapture(idx, api)
            except Exception as exc:                     # noqa: BLE001
                print(f"  {idx:>5}  {name:<8} {'异常':<9} "
                      f"{exc.__class__.__name__}")
                continue
            opened = cap.isOpened()
            ok, frame = (False, None)
            if opened:
                ok, frame = cap.read()
            shape = None if frame is None else frame.shape
            cap.release()
            any_ok = any_ok or (opened and ok)
            print(f"  {idx:>5}  {name:<8} {opened!s:<9} {ok!s:<6} {shape}")
    print()
    if any_ok:
        print("  -> 至少有一路可用，把对应 index 传给 --camera 即可。")
        return 0
    print("  -> 全部失败。请按顺序排查：")
    print("     1) 关掉可能占用摄像头的程序（微信 / QQ / 腾讯会议 / 飞书 / OBS / 浏览器）")
    print("     2) 设置 -> 隐私和安全性 -> 相机：确认'相机访问'与'让桌面应用访问相机'都开")
    print("     3) 设备管理器 -> 摄像头：禁用再启用该设备（或直接重启电脑）")
    print("     4) 若 1~3 都做了仍失败，说明是 OpenCV 5.x 的 Windows 取流问题：")
    print("          .\\.venv\\Scripts\\python.exe -m pip install opencv-python==4.14.0.94")
    return 1


# ---------------------------------------------------------------------------
# 图片页（T3.2）
# ---------------------------------------------------------------------------
def run_image(img_rgb, conf, iou, imgsz, max_det, show_index, show_conf):
    if img_rgb is None:
        gr.Warning("请先上传或粘贴一张图片")
        return None, "尚未输入图片"
    try:
        bgr = _to_bgr(img_rgb)
    except Exception as exc:                             # noqa: BLE001
        gr.Warning(f"图像无法解析: {exc}")
        return None, f"图像无法解析: {exc}"

    h, w = bgr.shape[:2]
    try:
        out = _predict_with(bgr, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det)
    except Exception as exc:                             # noqa: BLE001
        gr.Warning(f"推理失败: {exc.__class__.__name__}")
        return None, f"推理失败: {exc.__class__.__name__}: {exc}"

    vis = annotate(bgr, out["boxes"], out["scores"], count=out["count"],
                   ms=out["ms"], mode="CPU",
                   show_index=bool(show_index), show_conf=bool(show_conf))
    tip = "  ｜ 建议把 imgsz 调小以提速" if out["ms"] > 300 else ""
    status = (f"检出 {out['count']} 张人脸 ｜ 耗时 {out['ms']:.1f} ms ｜ "
              f"图像 {w}x{h} ｜ imgsz={int(imgsz)} ｜ max_det={int(max_det)}{tip}")
    return _to_rgb(vis), status


# ---------------------------------------------------------------------------
# 摄像头页：浏览器 getUserMedia（与 webcammictest.com 同一条路径）
# ---------------------------------------------------------------------------
def run_frame(img_rgb, conf, iou, imgsz, max_det, show_index, show_conf):
    """处理浏览器摄像头送来的一帧。

    浏览器用 ``navigator.mediaDevices.getUserMedia({video:true})`` 采集，
    把帧作为图片 POST 到本机 Gradio 服务；这里做推理与标注，再把图回传渲染。
    全程只走本地回环，不经过任何外部服务器。
    """
    global _FRAMES_TOTAL
    if img_rgb is None:
        return None, "等待摄像头授权：点组件上的摄像头图标，并在浏览器弹窗里选\"允许\""
    try:
        bgr = _to_bgr(img_rgb)
        out = _predict_with(bgr, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det)
    except Exception as exc:                             # noqa: BLE001
        return None, f"处理失败: {exc.__class__.__name__}: {exc}"

    _FRAMES_TOTAL += 1
    fps = _BROWSER_FPS.tick()
    vis = annotate(bgr, out["boxes"], out["scores"], count=out["count"],
                   ms=out["ms"], fps=fps, mode="CPU",
                   show_index=bool(show_index), show_conf=bool(show_conf))
    h, w = bgr.shape[:2]
    hint = "  ｜ 延迟偏高，可把 imgsz 调到 320" if out["ms"] > 200 else ""
    status = (f"人数 {out['count']} ｜ 推理 {out['ms']:.1f} ms ｜ 回传 {fps:.1f} FPS ｜ "
              f"画面 {w}x{h} ｜ imgsz={int(imgsz)} ｜ 累计 {_FRAMES_TOTAL} 帧{hint}")
    return _to_rgb(vis), status


# ---------------------------------------------------------------------------
# 服务端 OpenCV 取帧（备用，未接入 UI）
#
# 本机实测：DirectShow 连设备实例都创建不了（ffmpeg 报 "Unable to BindToObject"），
# 且 OpenCV 5.x 的 DSHOW / MSMF 后端都会在能力检查阶段被跳过
# （"backend is generally available but can't be used to capture by index"）。
# 因此摄像头改由浏览器 getUserMedia 采集（见 run_frame）。
# 这段保留给"原生取流可用"的机器，需要时把 camera_stream 挂到
# 一个新建 Tab 上，并把开始/停止按钮接回去即可。
# ---------------------------------------------------------------------------
def camera_stream(conf, iou, imgsz, max_det, show_index, show_conf):
    """逐帧生成标注结果；断流/异常一律优雅退出并在 finally 释放设备。"""
    global _FRAMES_TOTAL

    if not _CAM_BUSY.acquire(blocking=False):
        gr.Warning("摄像头页面已在运行，请先点停止")
        yield None, "摄像头已在运行"
        return

    cap = None
    meter = FpsMeter()
    stride = 1
    seen = 0
    last = None
    _CAM_STOP.clear()
    try:
        cap, how = open_camera(_CAM_INDEX)
        if cap is None:
            yield _to_rgb(_placeholder(
                f"无法打开摄像头（索引 {_CAM_INDEX}）\n"
                f"请关闭微信/QQ/会议软件后重试，或用 --camera 1 换设备索引")), \
                f"摄像头不可用：{how}"
            return

        while not _CAM_STOP.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                yield _to_rgb(_placeholder("摄像头断流，已自动停止")), "摄像头断流，已停止"
                return

            seen += 1
            # 跳帧：只在第 1 帧和之后每 stride 帧做一次推理，其余帧复用上一次结果
            if last is None or (seen - 1) % stride == 0:
                try:
                    last = _predict_with(frame, imgsz=imgsz, conf=conf, iou=iou,
                                         max_det=max_det)
                except Exception as exc:                 # noqa: BLE001
                    yield _to_rgb(_placeholder(f"推理失败: {exc.__class__.__name__}")), \
                        f"推理失败: {exc}"
                    return
                _FRAMES_TOTAL += 1

            fps = meter.tick()
            # 自适应跳帧（T3.3 兜底）：<10 FPS 加一档，>20 FPS 减一档
            if 0 < fps < 10 and stride < 4:
                stride += 1
            elif fps > 20 and stride > 1:
                stride -= 1

            vis = annotate(frame, last["boxes"], last["scores"], count=last["count"],
                           ms=last["ms"], fps=fps, mode="CPU",
                           show_index=bool(show_index), show_conf=bool(show_conf))
            hint = "  ｜ FPS 偏低，可把 imgsz 调到 320" if 0 < fps < 8 else ""
            status = (f"人数 {last['count']} ｜ 耗时 {last['ms']:.1f} ms ｜ "
                      f"FPS {fps:.1f} ｜ 跳帧 1/{stride} ｜ imgsz={int(imgsz)} ｜ "
                      f"累计 {_FRAMES_TOTAL} 帧{hint}")
            yield _to_rgb(vis), status
    except Exception as exc:                             # noqa: BLE001
        yield _to_rgb(_placeholder(f"摄像头异常: {exc.__class__.__name__}")), \
            f"摄像头异常: {exc.__class__.__name__}: {exc}"
    finally:
        if cap is not None:
            cap.release()          # 关键：不释放的话第二次点"开始"打不开
        _CAM_BUSY.release()


def stop_camera() -> str:
    """停止标志 + 由 cancels 中断生成器。"""
    _CAM_STOP.set()
    return "已停止"


# ---------------------------------------------------------------------------
# 界面（T3.1 / T3.4 / T3.5）
# ---------------------------------------------------------------------------
def _header_md() -> str:
    return (
        f"**模型** `{MODEL.weights.name}` ｜ **设备** CPU "
        f"｜ **ultralytics** {ultralytics.__version__} "
        f"｜ **线程** {RECOMMENDED_THREADS} "
        f"｜ **类别** {MODEL.names} "
        f"｜ **字体** `{Path(font_source()).name}`"
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="YOLO 人脸检测（CPU）") as demo:
        gr.Markdown("# YOLO 人脸检测")
        header = gr.Markdown(_header_md())

        with gr.Tab("图片检测"):
            with gr.Row():
                with gr.Column(scale=3):
                    img_in = gr.Image(type="numpy", sources=["upload", "clipboard"],
                                      label="上传 / 粘贴图片", height=420)
                    with gr.Row():
                        btn_run = gr.Button("开始检测", variant="primary")
                        btn_clear = gr.Button("清空")
                with gr.Column(scale=3):
                    img_out = gr.Image(type="numpy", label="检测结果",
                                       interactive=False, height=420)
                    img_status = gr.Textbox(label="状态", interactive=False)
                    btn_save = gr.Button("保存结果到 outputs/")

            with gr.Accordion("参数（改动立即生效，无需重启）", open=True):
                with gr.Row():
                    img_conf = gr.Slider(CONF_MIN, CONF_MAX, value=0.25, step=0.01,
                                         label="置信度 conf")
                    img_iou = gr.Slider(IOU_MIN, IOU_MAX, value=0.50, step=0.01,
                                        label="NMS IoU")
                with gr.Row():
                    img_imgsz = gr.Slider(IMGSZ_MIN, IMGSZ_MAX, step=IMGSZ_STEP,
                                          value=RECOMMENDED_IMAGE_IMGSZ,
                                          label="推理尺寸 imgsz（越大越召回、越慢）")
                    img_maxdet = gr.Slider(1, 2000, value=1000, step=50,
                                           label="最大检出数 max_det")
                with gr.Row():
                    img_index = gr.Checkbox(value=True, label="显示序号")
                    img_showconf = gr.Checkbox(value=True, label="显示置信度")

            btn_run.click(
                run_image,
                inputs=[img_in, img_conf, img_iou, img_imgsz, img_maxdet,
                        img_index, img_showconf],
                outputs=[img_out, img_status],
            )
            btn_save.click(lambda im: _save_frame(im, "image"), inputs=img_out,
                           outputs=img_status)
            btn_clear.click(lambda: (None, None, "已清空"),
                            outputs=[img_in, img_out, img_status])

        with gr.Tab("实时摄像头"):
            with gr.Row():
                with gr.Column(scale=3):
                    cam_in = gr.Image(
                        sources=["webcam"], type="numpy", streaming=True,
                        label="浏览器摄像头（首次请点图标并允许权限）", height=400,
                    )
                with gr.Column(scale=3):
                    cam_out = gr.Image(type="numpy", label="检测结果",
                                       interactive=False, height=400)

            with gr.Row():
                cam_status = gr.Textbox(label="状态", interactive=False, scale=4)
                btn_shot = gr.Button("截图保存到 outputs/", scale=1)

            gr.Markdown(
                "摄像头由**浏览器**直接采集（`navigator.mediaDevices.getUserMedia`），"
                "帧只通过本机回环送到本地推理，不经过任何外部服务器。"
            )

            with gr.Accordion("参数（改动立即生效）", open=True):
                with gr.Row():
                    cam_conf = gr.Slider(CONF_MIN, CONF_MAX, value=0.25, step=0.01,
                                         label="置信度 conf")
                    cam_iou = gr.Slider(IOU_MIN, IOU_MAX, value=0.50, step=0.01,
                                        label="NMS IoU")
                with gr.Row():
                    cam_imgsz = gr.Slider(IMGSZ_MIN, IMGSZ_MAX, step=IMGSZ_STEP,
                                          value=RECOMMENDED_CAMERA_IMGSZ,
                                          label="推理尺寸 imgsz（实时建议 320~640）")
                    cam_maxdet = gr.Slider(1, 2000, value=1000, step=50,
                                           label="最大检出数 max_det")
                with gr.Row():
                    cam_index = gr.Checkbox(value=True, label="显示序号")
                    cam_showconf = gr.Checkbox(value=True, label="显示置信度")

            # 浏览器每采集到新帧就触发一次（stream_every 控制最小间隔）
            cam_in.stream(
                run_frame,
                inputs=[cam_in, cam_conf, cam_iou, cam_imgsz, cam_maxdet,
                        cam_index, cam_showconf],
                outputs=[cam_out, cam_status],
                stream_every=0.12,
                concurrency_limit=1,
                show_progress="hidden",
            )
            btn_shot.click(lambda im: _save_frame(im, "camera"), inputs=cam_out,
                           outputs=cam_status)

    return demo


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="YOLO 人脸检测 Gradio 界面")
    parser.add_argument("--host", default="127.0.0.1", help="默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--camera", type=int, default=0, help="摄像头索引，默认 0")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--smoke", action="store_true",
                        help="自检：启动服务、GET 一次首页后退出")
    parser.add_argument("--probe-camera", action="store_true",
                        help="诊断：列出后端 x 索引的摄像头打开结果后退出")
    args = parser.parse_args(argv)

    if args.probe_camera:
        return probe_cameras()

    global _CAM_INDEX
    _CAM_INDEX = args.camera
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print(" YOLO 人脸检测 · Gradio 界面")
    print("=" * 68)
    print(f"  模型        {MODEL.weights.name}  ({MODEL.params_m:.3f}M 参数)")
    print(f"  设备        CPU  (threads={RECOMMENDED_THREADS})")
    print(f"  摄像头索引  {args.camera}")

    # T3.1：加载完立即 warmup。按真实输入形状预热，避免首帧卡顿
    # （oneDNN 的算子缓存按输入形状建立，形状不同要重新初始化）
    t0 = time.perf_counter()
    cam_frame = np.full((720, 1280, 3), 114, dtype=np.uint8)
    low_frame = np.full((480, 640, 3), 114, dtype=np.uint8)
    MODEL.imgsz = RECOMMENDED_CAMERA_IMGSZ
    MODEL.warmup(2, frame=cam_frame)
    # 浏览器摄像头常见 640x480，是另一种输入形状，单独预热一次
    MODEL.warmup(1, frame=low_frame)
    MODEL.imgsz = RECOMMENDED_IMAGE_IMGSZ
    MODEL.warmup(1, frame=cam_frame)
    print(f"  预热完成    {time.perf_counter() - t0:.1f} s "
          f"(imgsz={RECOMMENDED_CAMERA_IMGSZ}/{RECOMMENDED_IMAGE_IMGSZ})")
    print(f"  输出目录    {OUTPUTS}")

    demo = build_demo()
    demo.queue(default_concurrency_limit=2)

    if args.smoke:
        demo.launch(server_name=args.host, server_port=args.port, share=False,
                    inbrowser=False, prevent_thread_lock=True, quiet=True,
                    show_error=True)
        url = demo.local_url
        try:
            code = urllib.request.urlopen(url, timeout=15).getcode()
            print(f"  [smoke] GET {url} -> HTTP {code}")
        finally:
            demo.close()
        return 0 if code == 200 else 1

    print(f"  地址        http://{args.host}:{args.port}")
    print("  Ctrl+C 退出")
    demo.launch(server_name=args.host, server_port=args.port, share=False,
                inbrowser=not args.no_browser, quiet=False, show_error=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
