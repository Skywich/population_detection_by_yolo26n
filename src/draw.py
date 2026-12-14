#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T2.1 自绘标注层

为什么不用 ``result.plot()``（todolist T2.1 的理由）：
  1. 它会把 pose 的 5 个关键点 / 骨架一起画出来（我们只要框，见 T1.2）；
  2. 标签是英文，且字体依赖 ultralytics 的 Arial，离线环境可能触发下载；
  3. 无法做中文信息板与自定义配色。

本模块只做"把检测结果画到图上"这一件事：
  * 矩形框（深色描边 + 置信度配色）
  * 序号 + 置信度文本
  * 左上角中文信息板（人数 / 耗时 / FPS / 模式），半透明底板
  * 置信度越低颜色越偏冷（蓝 -> 青 -> 绿 -> 黄 -> 红）
  * 中文用系统自带字体（Microsoft YaHei 等），**不联网、不下载**

性能：整帧走一次 BGR->PIL->BGR，1280x720 约 2~4 ms，相对 40 ms 的推理可忽略。

用法::

    from draw import annotate

    out = annotate(frame_bgr, boxes=out_now["boxes"], scores=out_now["scores"],
                   count=out_now["count"], ms=out_now["ms"], fps=fps)

自检（生成 outputs/ 下的示例图，用于肉眼检查中文与越界）::

    .\\.venv\\Scripts\\python.exe src\\draw.py
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

# 系统自带中文字体（离线可用），按优先级排列
FONT_CANDIDATES: tuple[str, ...] = (
    "C:/Windows/Fonts/msyh.ttc",        # 微软雅黑（todolist T2.1 指定）
    "C:/Windows/Fonts/msyhbd.ttc",      # 微软雅黑 粗体
    "C:/Windows/Fonts/simhei.ttf",      # 黑体
    "C:/Windows/Fonts/Deng.ttf",        # 等线
    "C:/Windows/Fonts/simsun.ttc",      # 宋体
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",   # Linux 兜底
)

# 置信度 -> 颜色 的映射区间：0.2 以下全蓝，0.9 以上全红
_SCORE_LO = 0.20
_SCORE_HI = 0.90


# ---------------------------------------------------------------------------
# 字体
# ---------------------------------------------------------------------------
@lru_cache(maxsize=16)
def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """按字号加载中文字体（带缓存，避免每帧重复读盘）。

    Args:
        size: 字号（像素）。

    Returns:
        PIL 字体对象；找不到任何中文字体时退回 PIL 默认位图字体。
    """
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def font_source(size: int = 20) -> str:
    """返回当前实际使用的字体路径，供自检与报告引用。"""
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                ImageFont.truetype(path, size)
                return path
            except OSError:
                continue
    return "(PIL 默认字体，中文将无法显示)"


def has_cjk_font() -> bool:
    """是否存在可用的中文字体（决定信息板用中文还是英文）。"""
    return font_source() != "(PIL 默认字体，中文将无法显示)"


# ---------------------------------------------------------------------------
# 配色
# ---------------------------------------------------------------------------
_COLOR_CACHE: dict[int, tuple[int, int, int]] = {}


def score_color(score: float) -> tuple[int, int, int]:
    """把置信度映射成 BGR 颜色：低分偏冷（蓝），高分偏暖（红）。

    HSV 色相从 115（蓝）线性过渡到 5（红），途经青、绿、黄，
    即经典的"冷暖"渐变。色相只有 110 档，内部按色相缓存，避免逐框调 cvtColor。

    Args:
        score: 置信度，[0, 1]。

    Returns:
        BGR 三元组。
    """
    t = float(np.clip((float(score) - _SCORE_LO) / (_SCORE_HI - _SCORE_LO), 0.0, 1.0))
    hue = int(round(115 - 110 * t))
    cached = _COLOR_CACHE.get(hue)
    if cached is None:
        bgr = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
        cached = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
        _COLOR_CACHE[hue] = cached
    return cached


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
_MEASURE_DRAW = ImageDraw.Draw(Image.new("RGB", (1, 1)))


def _text_size(text: str, font) -> tuple[int, int]:
    """测量文本像素尺寸。"""
    left, top, right, bottom = _MEASURE_DRAW.textbbox((0, 0), text, font=font)
    return right - left, bottom - top


def _clamp_box(box, w: int, h: int) -> tuple[int, int, int, int]:
    """把 float 框转成落在画面内的整数坐标。"""
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w - 1))
    y2 = max(y1 + 1, min(y2, h - 1))
    return x1, y1, x2, y2


def _blend_rect(img: np.ndarray, x: int, y: int, w: int, h: int,
                color=(0, 0, 0), alpha: float = 0.55) -> None:
    """在原图 ROI 上叠一层半透明底色（就地修改）。"""
    x, y = max(0, x), max(0, y)
    w = min(w, img.shape[1] - x)
    h = min(h, img.shape[0] - y)
    if w <= 0 or h <= 0:
        return
    roi = img[y:y + h, x:x + w]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def annotate(
    frame_bgr: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    *,
    count: int | None = None,
    ms: float | None = None,
    fps: float | None = None,
    mode: str = "CPU",
    show_index: bool = True,
    show_conf: bool = True,
    show_panel: bool = True,
    font_size: int | None = None,
    line_width: int | None = None,
) -> np.ndarray:
    """把检测结果画到图上（返回新图，不修改入参）。

    Args:
        frame_bgr: 原始 BGR 图，``uint8``。
        boxes: ``(N, 4)`` xyxy 像素坐标。
        scores: ``(N,)`` 置信度。
        count: 人数；``None`` 时取 ``len(boxes)``。
        ms: 本帧耗时（毫秒），用于信息板。
        fps: 实时帧率，用于信息板。
        mode: 信息板上的运行模式，默认 ``"CPU"``。
        show_index: 是否在框上标序号。
        show_conf: 是否在框上标置信度。
        show_panel: 是否画左上角信息板。
        font_size: 字号；``None`` 时按画面短边自适应。
        line_width: 框线宽；``None`` 时按画面短边自适应。

    Returns:
        标注后的 BGR 图（新数组）。
    """
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("frame_bgr 为空")
    if frame_bgr.ndim == 2:
        frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
    elif frame_bgr.shape[2] == 4:
        frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2BGR)

    img = frame_bgr.copy()
    h, w = img.shape[:2]

    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if count is None:
        count = int(len(boxes))

    if font_size is None:
        font_size = int(max(14, min(30, round(min(h, w) / 36))))
    if line_width is None:
        line_width = int(max(2, round(min(h, w) / 260)))
    font = load_font(font_size)
    small_font = load_font(max(12, int(font_size * 0.82)))

    # ---- 1) 框 + 标签底板（cv2 负责几何，快） ----
    labels: list[tuple[str, tuple[int, int, int], int, int]] = []
    for i, (box, score) in enumerate(zip(boxes, scores), start=1):
        x1, y1, x2, y2 = _clamp_box(box, w, h)
        color = score_color(score)

        # 深色描边打底：亮背景上也能看清框
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), line_width + 2, cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_width, cv2.LINE_AA)

        if not (show_index or show_conf):
            continue
        parts = []
        if show_index:
            parts.append(f"#{i}")
        if show_conf:
            parts.append(f"{float(score):.2f}")
        text = " ".join(parts)

        tw, th = _text_size(text, small_font)
        pad = max(2, int(font_size * 0.16))
        bw, bh = tw + pad * 2, th + pad * 2
        # 默认放框上方，贴边时移到框内顶部
        bx = x1
        by = y1 - bh
        if by < 0:
            by = y1
        bx = max(0, min(bx, w - bw))
        by = max(0, min(by, h - bh))
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), color, -1, cv2.LINE_AA)
        labels.append((text, color, bx + pad, by + pad))

    # ---- 2) 信息板底板（先算尺寸，再半透明填充） ----
    panel_lines: list[str] = []
    if show_panel:
        zh = has_cjk_font()
        if zh:
            panel_lines.append(f"人数: {count}")
            if ms is not None:
                panel_lines.append(f"耗时: {ms:.1f} ms")
            if fps is not None:
                panel_lines.append(f"FPS: {fps:.1f}")
            panel_lines.append(f"模式: {mode}")
        else:
            panel_lines.append(f"Faces: {count}")
            if ms is not None:
                panel_lines.append(f"Latency: {ms:.1f} ms")
            if fps is not None:
                panel_lines.append(f"FPS: {fps:.1f}")
            panel_lines.append(f"Mode: {mode}")

    panel_box = None
    if panel_lines:
        pad = max(8, int(font_size * 0.55))
        gap = max(2, int(font_size * 0.25))
        widths, heights = [], []
        for line in panel_lines:
            tw, th = _text_size(line, font)
            widths.append(tw)
            heights.append(th)
        pw = max(widths) + pad * 2
        ph = sum(heights) + gap * (len(panel_lines) - 1) + pad * 2
        px, py = max(6, int(w * 0.012)), max(6, int(h * 0.02))
        _blend_rect(img, px, py, pw, ph, color=(0, 0, 0), alpha=0.55)
        # 顶部再压一条浅色细线，避免和深色画面糊在一起
        cv2.rectangle(img, (px, py), (px + pw, py + ph), (255, 255, 255), 1, cv2.LINE_AA)
        panel_box = (px, py, pad, gap, heights)

    # ---- 3) 统一用 PIL 画文字（中文） ----
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)

    for text, color, tx, ty in labels:
        # BGR -> RGB；深色标签上白字更清楚，浅色标签用黑字
        r, g, b = color[2], color[1], color[0]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        draw.text((tx, ty), text, font=small_font,
                  fill=(0, 0, 0) if luma > 150 else (255, 255, 255))

    if panel_box is not None:
        px, py, pad, gap, heights = panel_box
        y = py + pad
        for line, th in zip(panel_lines, heights):
            draw.text((px + pad, y), line, font=font, fill=(255, 255, 255))
            y += th + gap

    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# 自检：生成示例图供肉眼检查（中文、越界、配色）
# ---------------------------------------------------------------------------
def _self_test() -> int:
    from detector import FaceDetector          # 仅自检用，模块本身不依赖 detector

    outdir = ROOT / "outputs"
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print(" T2.1 自绘标注自检")
    print("=" * 68)
    print(f"  字体        {font_source(20)}")
    print(f"  中文字体    {'可用' if has_cjk_font() else '缺失（信息板将退化为英文）'}")

    src = ROOT.parent / "yolo-face" / "examples" / "face.jpg"
    frame = cv2.imread(str(src)) if src.is_file() else None
    if frame is None:
        frame = np.full((480, 640, 3), 114, np.uint8)
        print("  ! 未找到 face.jpg，使用合成图")

    det = FaceDetector()
    det.warmup(3, frame=frame)
    out = det.predict(frame)

    print(f"  测试图      {Path(src).name} {frame.shape[1]}x{frame.shape[0]}")
    print(f"  检出        {out['count']} 张  ({out['ms']:.1f} ms)")

    # 1) 完整画面（拥挤场景，考察密集标签是否糊成一团）
    full = annotate(frame, out["boxes"], out["scores"],
                    count=out["count"], ms=out["ms"], fps=1000 / max(out["ms"], 1e-6),
                    mode="CPU")
    p1 = outdir / "t2_1_full.png"
    cv2.imwrite(str(p1), full)

    p2 = None
    # 2) 放大局部（考察中文、序号、配色是否清晰）
    if out["count"]:
        areas = (out["boxes"][:, 2] - out["boxes"][:, 0]) * (out["boxes"][:, 3] - out["boxes"][:, 1])
        i = int(areas.argmax())
        x1, y1, x2, y2 = (int(v) for v in out["boxes"][i])
        pad = int(max(x2 - x1, y2 - y1) * 1.6) + 16
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2 = min(frame.shape[1], x2 + pad)
        y2 = min(frame.shape[0], y2 + pad)
        crop = frame[y1:y2, x1:x2]
        sub = det.predict(crop)
        zoom = annotate(crop, sub["boxes"], sub["scores"], count=sub["count"],
                        ms=sub["ms"], fps=1000 / max(sub["ms"], 1e-6), mode="CPU")
        zoom = cv2.resize(zoom, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        p2 = outdir / "t2_1_zoom.png"
        cv2.imwrite(str(p2), zoom)
        print(f"  局部放大    {crop.shape[1]}x{crop.shape[0]} -> x3  ({sub['count']} 张)")

    # 3) 空结果（考察 人数: 0 与空数组不崩）
    blank = np.full((360, 640, 3), 60, np.uint8)
    empty = annotate(blank, np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                     count=0, ms=41.2, fps=24.3, mode="CPU")
    p3 = outdir / "t2_1_empty.png"
    cv2.imwrite(str(p3), empty)

    # 4) 越界框（坐标超出画面，考察裁剪）
    edge = np.full((360, 640, 3), 60, np.uint8)
    edge = annotate(edge,
                    np.array([[-50, -30, 200, 180], [560, 300, 900, 500]], np.float32),
                    np.array([0.31, 0.95], np.float32), count=2, ms=12.0, fps=60.0)
    p4 = outdir / "t2_1_edge.png"
    cv2.imwrite(str(p4), edge)

    print(f"\n  输出        {outdir}")
    for p in (p1, p2, p3, p4):
        if p:
            print(f"    - {p.name}")

    # 基本断言：越界框不得把画面画坏（尺寸不变、类型不变）
    ok = (full.shape == frame.shape) and (full.dtype == np.uint8)
    print(f"\n  -> {'自检通过' if ok else '自检失败：输出尺寸/类型异常'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
