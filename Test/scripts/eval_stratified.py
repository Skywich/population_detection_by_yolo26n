#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T5 分层统计（鲁棒性）

利用 WIDERFace 官方标注自带的属性列，把 GT 按
「模糊 / 遮挡 / 姿态 / 光照」和「人脸尺寸」分组，分别统计召回率。

这是本方案里唯一不需要额外拍摄就能拿到的鲁棒性结论。

产出：
  Test/results/per_attribute_recall.csv + .png
  Test/results/per_size_recall.csv + .png

用法：
  .\\.venv\\Scripts\\python.exe Test\\scripts\\eval_stratified.py
  .\\.venv\\Scripts\\python.exe Test\\scripts\\eval_stratified.py --conf 0.25
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPORT_ATTRS = ("blur", "occlusion", "pose", "illumination")


def setup_font() -> bool:
    from matplotlib import font_manager

    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def resolve_conf(arg_conf: float | None) -> float:
    """未指定时，从 conf_recommendation.txt 读取最佳 F1 阈值。"""
    if arg_conf is not None:
        return float(arg_conf)
    rec = C.RESULTS / "conf_recommendation.txt"
    if rec.is_file():
        for line in rec.read_text(encoding="utf-8").splitlines():
            if line.startswith("best_f1_conf="):
                return float(line.split("=", 1)[1])
    return 0.25


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T5 分层召回统计")
    ap.add_argument("--conf", type=float, default=None,
                    help="置信度阈值；缺省自动取 conf_sweep 的最佳 F1 阈值")
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args(argv)

    print("=" * 68)
    print(" T5 分层统计（鲁棒性）")
    print("=" * 68)

    if not C.PRED_JSONL.is_file():
        print(f"[FAIL] 缺少 {C.PRED_JSONL}")
        return 1

    conf = resolve_conf(args.conf)
    print(f"  置信度阈值  {conf:.2f}（{'命令行指定' if args.conf is not None else '取最佳 F1'}）")
    print(f"  匹配 IoU    {args.iou:.2f}")

    gt = C.load_gt_json()

    # 统计容器：{(属性, 取值): [总数, 命中数]}，尺寸同理
    attr_stat: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0])
    size_stat: dict[int, list[int]] = defaultdict(lambda: [0, 0])

    n_imgs = 0
    for rec in C.iter_preds():
        name = rec["name"]
        item = gt.get(name)
        if item is None:
            continue
        n_imgs += 1
        gt_boxes = item["boxes"]
        gt_attrs = item["attrs"]
        if len(gt_boxes) == 0:
            continue

        boxes = np.asarray(rec.get("boxes", []), dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(rec.get("scores", []), dtype=np.float32).reshape(-1)
        keep = scores >= conf
        boxes, scores = boxes[keep], scores[keep]

        matched_gt: set[int] = set()
        if len(boxes):
            order = np.argsort(-scores, kind="mergesort")
            iou = C.iou_matrix(boxes, gt_boxes)
            tp, mg = C.greedy_match(iou, order, args.iou)
            matched_gt = {int(g) for g in mg[tp] if g >= 0}

        for j in range(len(gt_boxes)):
            hit = 1 if j in matched_gt else 0
            for col, key in enumerate(C.ATTRS):
                if key not in REPORT_ATTRS:
                    continue
                attr_stat[(key, int(gt_attrs[j, col]))][0] += 1
                attr_stat[(key, int(gt_attrs[j, col]))][1] += hit
            sb = C.size_bin_of(gt_boxes[j])
            size_stat[sb][0] += 1
            size_stat[sb][1] += hit

    if n_imgs == 0:
        print("[FAIL] 没有可用的预测记录")
        return 1

    # ---------------- 属性分层 ----------------
    rows_attr = []
    for key in REPORT_ATTRS:
        for val in sorted(C.ATTR_LABELS[key]):
            total, hit = attr_stat.get((key, val), [0, 0])
            recall = hit / total if total else 0.0
            rows_attr.append({
                "attribute": key,
                "value": val,
                "label": C.ATTR_LABELS[key][val],
                "gt_count": total,
                "matched": hit,
                "recall": recall,
            })

    print("\n  属性分层召回:")
    print(f"    {'属性':<13}{'取值':<10}{'GT数':>8}{'命中':>8}{'召回':>9}")
    for r in rows_attr:
        print(f"    {r['attribute']:<13}{r['label']:<10}{r['gt_count']:>8}"
              f"{r['matched']:>8}{r['recall']:>9.4f}")

    out_attr = C.RESULTS / "per_attribute_recall.csv"
    with out_attr.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["attribute", "value", "label", "gt_count", "matched", "recall", "conf"])
        for r in rows_attr:
            w.writerow([r["attribute"], r["value"], r["label"], r["gt_count"],
                        r["matched"], f"{r['recall']:.6f}", f"{conf:.2f}"])

    # ---------------- 尺寸分层 ----------------
    rows_size = []
    for idx, (label, lo, hi) in enumerate(C.SIZE_BINS):
        total, hit = size_stat.get(idx, [0, 0])
        rows_size.append({
            "bin": label, "gt_count": total, "matched": hit,
            "recall": hit / total if total else 0.0,
        })

    print("\n  尺寸分层召回:")
    for r in rows_size:
        print(f"    {r['bin']:<14}{r['gt_count']:>8}{r['matched']:>8}{r['recall']:>9.4f}")

    out_size = C.RESULTS / "per_size_recall.csv"
    with out_size.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["bin", "gt_count", "matched", "recall", "conf"])
        for r in rows_size:
            w.writerow([r["bin"], r["gt_count"], r["matched"],
                        f"{r['recall']:.6f}", f"{conf:.2f}"])

    # ---------------- 画图 ----------------
    zh = setup_font()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [2, 1]})

    ax = axes[0]
    labels, recalls, colors = [], [], []
    palette = {"blur": "#4C78A8", "occlusion": "#F58518",
               "pose": "#54A24B", "illumination": "#B279A2"}
    for r in rows_attr:
        labels.append(f"{r['label']}")
        recalls.append(r["recall"])
        colors.append(palette.get(r["attribute"], "#888888"))
    bars = ax.bar(range(len(labels)), recalls, color=colors)
    for b, v in zip(bars, recalls):
        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall" if not zh else "召回率")
    ax.set_title(("不同属性条件下的召回率" if zh else "Recall by attribute")
                 + f"  (conf={conf:.2f}, IoU={args.iou:.2f})", fontsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    ax = axes[1]
    labels2 = [r["bin"] for r in rows_size]
    recalls2 = [r["recall"] for r in rows_size]
    bars = ax.bar(range(len(labels2)), recalls2, color="#72B7B2")
    for b, v in zip(bars, recalls2):
        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(labels2)))
    ax.set_xticklabels(labels2, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall" if not zh else "召回率")
    ax.set_title("不同人脸尺寸的召回率" if zh else "Recall by face size", fontsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.tight_layout()
    out_png = C.RESULTS / "stratified_recall.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(f"\n  产出        {out_attr}")
    print(f"              {out_size}")
    print(f"              {out_png}")
    print("\n  -> T5 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
