#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测评公共工具：路径约定、GT 解析、IoU 匹配、AP 计算

所有测评脚本共用本模块，保证指标口径完全一致。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
TESTS_ROOT = Path(__file__).resolve().parents[1]        # project/Test
PROJECT_ROOT = TESTS_ROOT.parent                        # project
SRC_DIR = PROJECT_ROOT / "src"

DATA = TESTS_ROOT / "data"
IMAGES_DIR = DATA / "WIDER_val" / "images"
SPLIT_FILE = DATA / "wider_face_split" / "wider_face_val_bbx_gt.txt"
PREPARED = DATA / "prepared"
RESULTS = TESTS_ROOT / "results"

GT_JSON = PREPARED / "gt.json"
META_JSON = PREPARED / "meta.json"
PRED_JSONL = RESULTS / "pred.jsonl"
RAW_NPZ = RESULTS / "raw_scores_tp.npz"

# ---------------------------------------------------------------------------
# WIDERFace 标注属性
# ---------------------------------------------------------------------------
ATTRS = ("blur", "expression", "illumination", "invalid", "occlusion", "pose")

ATTR_LABELS = {
    "blur": {0: "清晰", 1: "轻度模糊", 2: "严重模糊"},
    "occlusion": {0: "无遮挡", 1: "部分遮挡", 2: "严重遮挡"},
    "pose": {0: "正脸", 1: "侧脸"},
    "illumination": {0: "正常光照", 1: "极端光照"},
}

# 按 GT 框短边分档
SIZE_BINS = (
    ("小脸 <32px", 0.0, 32.0),
    ("中脸 32~96px", 32.0, 96.0),
    ("大脸 >96px", 96.0, float("inf")),
)

IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))   # 0.50..0.95


# ---------------------------------------------------------------------------
# GT 解析
# ---------------------------------------------------------------------------
def load_gt(path: Path = SPLIT_FILE) -> dict[str, dict]:
    """解析 ``wider_face_val_bbx_gt.txt``。

    文件格式：图片相对路径 / 人脸数 n / 随后 n 行 ``x y w h blur expression
    illumination invalid occlusion pose``。

    Returns:
        ``{图片相对路径: {"boxes": (N,4) float32 xyxy, "attrs": (N,6) int16}}``
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到标注文件: {path}")

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    gt: dict[str, dict] = {}
    i = 0
    while i < total:
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        if not line.lower().endswith((".jpg", ".jpeg", ".png")):
            raise ValueError(f"第 {i} 行应为图片路径，实际是: {line[:60]!r}")

        name = line.replace("\\", "/")
        while i < total and not lines[i].strip():
            i += 1
        if i >= total:
            break
        count = int(lines[i].strip())
        i += 1

        boxes: list[list[float]] = []
        attrs: list[list[int]] = []
        for _ in range(count):
            while i < total and not lines[i].strip():
                i += 1
            parts = lines[i].split()
            i += 1
            if len(parts) < 10:
                raise ValueError(f"{name}: 标注列数不足 {len(parts)} 列")
            x, y, w, h = (float(v) for v in parts[:4])
            boxes.append([x, y, x + max(w, 1.0), y + max(h, 1.0)])
            attrs.append([int(float(v)) for v in parts[4:10]])

        gt[name] = {
            "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            "attrs": np.asarray(attrs, dtype=np.int16).reshape(-1, 6),
        }
    return gt


def gt_to_json(gt: dict[str, dict]) -> dict:
    """转成可序列化的结构（坐标保留 1 位小数，体积可控）。"""
    return {
        name: {
            "boxes": np.round(v["boxes"], 1).tolist(),
            "attrs": v["attrs"].tolist(),
        }
        for name, v in gt.items()
    }


def load_gt_json(path: Path = GT_JSON) -> dict[str, dict]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        name: {
            "boxes": np.asarray(v["boxes"], dtype=np.float32).reshape(-1, 4),
            "attrs": np.asarray(v["attrs"], dtype=np.int16).reshape(-1, 6),
        }
        for name, v in raw.items()
    }


# ---------------------------------------------------------------------------
# 指标基础运算
# ---------------------------------------------------------------------------
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """计算两组 xyxy 框的 IoU 矩阵，返回 ``(len(a), len(b))``。"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = a[:, 0][:, None], a[:, 1][:, None], a[:, 2][:, None], a[:, 3][:, None]
    bx1, by1, bx2, by2 = b[:, 0][None, :], b[:, 1][None, :], b[:, 2][None, :], b[:, 3][None, :]

    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0.0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0.0, None)
    inter = iw * ih

    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter

    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def greedy_match(iou: np.ndarray, order: np.ndarray, thr: float):
    """按置信度降序做贪心一对一匹配。

    Args:
        iou: ``(P, G)`` IoU 矩阵。
        order: 预测下标，已按置信度降序排列。
        thr: IoU 阈值。

    Returns:
        ``(tp, matched_gt)``：``tp`` 是 ``(P,)`` 布尔数组，``matched_gt`` 是
        ``(P,)`` int 数组（-1 表示该预测未匹配到 GT）。
    """
    p_num, g_num = iou.shape
    tp = np.zeros(p_num, dtype=bool)
    matched = np.full(p_num, -1, dtype=np.int32)
    if g_num == 0 or p_num == 0:
        return tp, matched

    used = np.zeros(g_num, dtype=bool)
    for p in order:
        row = iou[p]
        cand = np.where(used, -1.0, row)
        g = int(np.argmax(cand))
        if cand[g] >= thr:
            tp[p] = True
            matched[p] = g
            used[g] = True
    return tp, matched


def compute_ap(scores: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    """用 all-point 插值计算单个 IoU 阈值下的 AP。

    Args:
        scores: ``(N,)`` 全部预测的置信度。
        tp: ``(N,)`` 对应的是否为 TP。
        n_gt: 全数据集 GT 总数。
    """
    if n_gt == 0 or len(scores) == 0:
        return 0.0

    order = np.argsort(-scores, kind="mergesort")
    tp = tp[order].astype(np.float64)

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(1.0 - tp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    # all-point 插值：先向右取最大精度，再积分
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def prf_at_conf(scores: np.ndarray, tp: np.ndarray, n_gt: int, conf: float):
    """在给定置信度阈值下计算 P / R / F1。"""
    keep = scores >= conf
    tp_keep = tp[keep]
    tp_sum = int(tp_keep.sum())
    fp_sum = int(len(tp_keep) - tp_sum)
    fn_sum = int(n_gt - tp_sum)
    precision = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) else 0.0
    recall = tp_sum / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "conf": conf, "tp": tp_sum, "fp": fp_sum, "fn": fn_sum,
        "precision": precision, "recall": recall, "f1": f1,
    }


def size_bin_of(box: np.ndarray) -> int:
    """按 GT 框短边判断所属尺寸档，返回 SIZE_BINS 的下标。"""
    short = float(min(box[2] - box[0], box[3] - box[1]))
    for idx, (_, lo, hi) in enumerate(SIZE_BINS):
        if lo <= short < hi:
            return idx
    return len(SIZE_BINS) - 1


# ---------------------------------------------------------------------------
# 路径安全的图像读写
#
# 本机实测：GetACP() = 936（GBK），而 Python 把路径以 UTF-8 传给 OpenCV，
# OpenCV 在 Windows 上用 ANSI 接口打开文件，导致**任何含中文的绝对路径**
# 下 cv2.imread / cv2.imwrite 都失败（返回 None / False），
# 但 cv2.imdecode / cv2.imencode + numpy 的 fromfile / tofile 正常。
# 因此测评脚本一律走下面这两个封装。
# ---------------------------------------------------------------------------
def imread_safe(path) -> np.ndarray | None:
    """读图（对非 ASCII 路径安全）。失败返回 None。"""
    import cv2

    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_safe(path, img: np.ndarray) -> bool:
    """写图（对非 ASCII 路径安全）。"""
    import cv2

    path = Path(path)
    suffix = path.suffix or ".png"
    ok, buf = cv2.imencode(suffix, img)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
    return True


# ---------------------------------------------------------------------------
# 读写
# ---------------------------------------------------------------------------
def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def iter_preds(path: Path = PRED_JSONL):
    """流式读取预测结果（每行一张图），避免一次性占满内存。"""
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)
