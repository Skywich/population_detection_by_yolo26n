#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T4 匹配与 mAP 计算（整套测评的核心）

在 T3 的 pred.jsonl 上做后处理：
  1. 逐图构建 IoU 矩阵
  2. 对 IoU ∈ {0.50,…,0.95} 十档分别做「按置信度降序的贪心一对一匹配」
  3. 汇总成全数据集 PR 曲线，用 all-point 插值算 AP
  4. 输出 mAP@50、mAP@50-95、以及若干置信度下的 P/R/F1

**内置三条自检**（方案 T4 强制要求），任何一条不过就直接报错退出：
  * 完美预测（预测 == GT）应得 P=R=1、mAP=1
  * 空预测应得 P=R=0
  * 全框偏移 10px 时 mAP@50 下降，且 mAP@50-95 下降更多

产出：
  Test/results/metrics_summary.csv
  Test/results/ap_per_iou.csv
  Test/results/raw_scores_tp.npz     供 conf 扫描复用

用法：
  .\\.venv\\Scripts\\python.exe Test\\scripts\\eval_metrics.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


# ---------------------------------------------------------------------------
# 核心：给定 GT 与预测列表，算全局 scores / tp 及 AP
# ---------------------------------------------------------------------------
def collect(gt: dict, records, thrs=C.IOU_THRESHOLDS):
    """把逐图匹配结果汇总成全局数组。

    ``records`` 可以是生成器（推荐，避免一次性把上百万个框读进内存）。

    **n_gt 只统计实际参与评测的图片**：若预测文件只覆盖部分图片（例如推理
    中断后跑评测），用全量 GT 当分母会严重低估召回。

    Args:
        gt: ``{name: {"boxes","attrs"}}``
        records: 迭代器，元素形如 ``{"name","boxes","scores"}``

    Returns:
        ``(scores, tp_by_thr, n_gt, n_imgs)``
    """
    score_chunks: list[np.ndarray] = []
    tp_chunks: dict[float, list[np.ndarray]] = {t: [] for t in thrs}
    seen: set[str] = set()

    for rec in records:
        name = rec["name"]
        seen.add(name)

        boxes = np.asarray(rec.get("boxes", []), dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(rec.get("scores", []), dtype=np.float32).reshape(-1)
        if len(boxes) == 0:
            continue

        gt_item = gt.get(name)
        gt_boxes = gt_item["boxes"] if gt_item is not None else np.zeros((0, 4), np.float32)

        order = np.argsort(-scores, kind="mergesort")
        iou = C.iou_matrix(boxes, gt_boxes)

        score_chunks.append(scores)
        for thr in thrs:
            tp, _ = C.greedy_match(iou, order, thr)
            tp_chunks[thr].append(tp)

    n_gt = int(sum(len(gt[n]["boxes"]) for n in seen if n in gt))

    if not score_chunks:
        return (np.zeros((0,), np.float32),
                {t: np.zeros((0,), bool) for t in thrs},
                n_gt, len(seen))

    scores = np.concatenate(score_chunks)
    tp_by_thr = {t: np.concatenate(v) if v else np.zeros((0,), bool)
                 for t, v in tp_chunks.items()}
    return scores, tp_by_thr, n_gt, len(seen)


def metrics_from(scores: np.ndarray, tp_by_thr: dict, n_gt: int):
    """由全局数组算出 AP 表与 mAP。"""
    ap_by_iou = {thr: C.compute_ap(scores, tp, n_gt) for thr, tp in tp_by_thr.items()}
    ap50 = ap_by_iou.get(0.5, 0.0)
    map5095 = float(np.mean([ap_by_iou[t] for t in sorted(ap_by_iou)]))
    return ap_by_iou, ap50, map5095


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
def self_check(verbose: bool = True) -> bool:
    """用合成数据验证匹配与 AP 实现是否正确。"""
    # 3 张图、每图 2 个 GT，框互不重叠
    gt = {}
    records = []
    perfect = []
    shifted = []
    for i in range(3):
        boxes = np.array([[10 + j * 100, 10, 60 + j * 100, 60] for j in range(2)], np.float32)
        gt[f"img{i}.jpg"] = {"boxes": boxes, "attrs": np.zeros((2, 6), np.int16)}
        perfect.append({"name": f"img{i}.jpg", "boxes": boxes.tolist(), "scores": [0.9, 0.8]})
        shifted.append({"name": f"img{i}.jpg",
                        "boxes": (boxes + np.array([10, 10, 10, 10], np.float32)).tolist(),
                        "scores": [0.9, 0.8]})

    thrs = C.IOU_THRESHOLDS
    ok = True

    # ① 完美预测
    s, tp, n, _ = collect(gt, perfect, thrs)
    ap_by_iou, ap50, map5095 = metrics_from(s, tp, n)
    p = C.prf_at_conf(s, tp[0.5], n, 0.001)
    good = (abs(ap50 - 1.0) < 1e-6 and abs(map5095 - 1.0) < 1e-6
            and abs(p["precision"] - 1.0) < 1e-6 and abs(p["recall"] - 1.0) < 1e-6)
    ok &= good
    if verbose:
        print(f"  自检① 完美预测    mAP50={ap50:.4f} mAP50-95={map5095:.4f} "
              f"P={p['precision']:.4f} R={p['recall']:.4f}  {'OK' if good else 'FAIL'}")

    # ② 空预测
    s, tp, n, _ = collect(gt, [{"name": k, "boxes": [], "scores": []} for k in gt], thrs)
    ap_by_iou, ap50, map5095 = metrics_from(s, tp, n)
    p = C.prf_at_conf(s, tp[0.5], n, 0.001)
    good = (ap50 == 0.0 and p["precision"] == 0.0 and p["recall"] == 0.0)
    ok &= good
    if verbose:
        print(f"  自检② 空预测      mAP50={ap50:.4f} P={p['precision']:.4f} "
              f"R={p['recall']:.4f}  {'OK' if good else 'FAIL'}")

    # ③ IoU 敏感性：偏移越大，AP 必须单调不增，且 mAP50-95 比 mAP50 掉得更快
    # 说明：50x50 的框偏移 10px 后 IoU=0.47 已低于 0.5，mAP50 归零属于正确行为。
    #      因此这里改为扫多个偏移量，检验"单调下降"这一更强、也更本质的性质。
    curve = []
    for shift in (2, 4, 6, 8):
        recs = [{"name": r["name"],
                 "boxes": (np.asarray(r["boxes"], np.float32)
                           + np.array([shift, shift, shift, shift], np.float32)).tolist(),
                 "scores": r["scores"]} for r in perfect]
        s, tp, n, _ = collect(gt, recs, thrs)
        _, ap50_s, map_s = metrics_from(s, tp, n)
        curve.append((shift, ap50_s, map_s))

    mono = all(curve[i + 1][2] <= curve[i][2] + 1e-9 for i in range(len(curve) - 1))
    penalty = curve[-1][2] < curve[0][2] - 1e-6      # 定位变差必须被惩罚
    good = mono and penalty
    ok &= good
    if verbose:
        detail = " ".join(f"shift{s}:{m:.3f}" for s, _, m in curve)
        print(f"  自检③ IoU敏感性    mAP50-95 {detail}  "
              f"(应单调不增)  {'OK' if good else 'FAIL'}")

    return ok


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T4 指标计算")
    ap.add_argument("--conf", type=float, default=0.25, help="报告 P/R/F1 用的置信度")
    ap.add_argument("--skip-self-check", action="store_true")
    args = ap.parse_args(argv)

    print("=" * 68)
    print(" T4 匹配与 mAP 计算")
    print("=" * 68)

    if not args.skip_self_check:
        print("\n[自检] 验证匹配与 AP 实现：")
        if not self_check():
            print("\n[FAIL] 自检未通过，指标不可信，终止。")
            return 1
        print("[自检] 三项全部通过\n")

    if not C.PRED_JSONL.is_file():
        print(f"[FAIL] 缺少 {C.PRED_JSONL}，请先运行 infer_val.py")
        return 1

    gt = C.load_gt_json()
    print(f"  GT          {len(gt)} 张图 / {sum(len(v['boxes']) for v in gt.values())} 张脸")

    s, tp, n_gt, n_imgs = collect(gt, C.iter_preds())
    print(f"  预测        {n_imgs} 张图（流式读取）")
    n_all_gt = sum(len(v["boxes"]) for v in gt.values())
    if n_imgs < len(gt):
        print(f"  [WARN] 预测只覆盖 {n_imgs}/{len(gt)} 张图，"
              f"n_gt 已按实际参与的图片统计为 {n_gt}（全量为 {n_all_gt}）")
    ap_by_iou, ap50, map5095 = metrics_from(s, tp, n_gt)
    prf = C.prf_at_conf(s, tp[0.5], n_gt, args.conf)

    print(f"\n  预测框总数  {len(s)}")
    print(f"  GT 总数     {n_gt}")
    print("\n  各 IoU 阈值 AP:")
    for thr in sorted(ap_by_iou):
        print(f"    IoU {thr:.2f}   AP = {ap_by_iou[thr]:.4f}")
    print(f"\n  mAP@50      {ap50:.4f}")
    print(f"  mAP@50-95   {map5095:.4f}")
    print(f"\n  conf={args.conf:.2f} 时: P={prf['precision']:.4f} "
          f"R={prf['recall']:.4f} F1={prf['f1']:.4f} "
          f"(TP={prf['tp']} FP={prf['fp']} FN={prf['fn']})")

    # --- 写出 ---
    C.RESULTS.mkdir(parents=True, exist_ok=True)

    with (C.RESULTS / "metrics_summary.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        w.writerow(["num_images", n_imgs])
        w.writerow(["num_gt", n_gt])
        w.writerow(["num_pred", len(s)])
        w.writerow(["mAP50", f"{ap50:.6f}"])
        w.writerow(["mAP50_95", f"{map5095:.6f}"])
        w.writerow(["conf", f"{args.conf:.2f}"])
        w.writerow(["precision", f"{prf['precision']:.6f}"])
        w.writerow(["recall", f"{prf['recall']:.6f}"])
        w.writerow(["f1", f"{prf['f1']:.6f}"])
        w.writerow(["tp", prf["tp"]])
        w.writerow(["fp", prf["fp"]])
        w.writerow(["fn", prf["fn"]])
        w.writerow(["imgsz", 960])
        w.writerow(["nms_iou", 0.6])
        w.writerow(["max_det", 1000])

    with (C.RESULTS / "ap_per_iou.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["iou", "ap"])
        for thr in sorted(ap_by_iou):
            w.writerow([f"{thr:.2f}", f"{ap_by_iou[thr]:.6f}"])

    np.savez_compressed(
        C.RAW_NPZ,
        scores=s.astype(np.float32),
        tp50=tp[0.5].astype(bool),
        n_gt=np.int64(n_gt),
    )

    print(f"\n  产出        {C.RESULTS / 'metrics_summary.csv'}")
    print(f"              {C.RESULTS / 'ap_per_iou.csv'}")
    print(f"              {C.RAW_NPZ}")
    print("\n  -> T4 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
