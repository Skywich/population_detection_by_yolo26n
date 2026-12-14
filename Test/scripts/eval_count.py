#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T6 计数误差

业务侧最关心的问题其实是「画面里有几个人」，所以单独测：
每张图 |预测数 − 真实数|，统计 MAE、中位误差、以及误差 ≤2 的图片占比。

产出：
  Test/results/count_error.csv      逐图明细
  Test/results/count_summary.csv    汇总指标
  Test/results/count_error.png      散点图（横轴 GT 数，纵轴预测数）

用法：
  .\\.venv\\Scripts\\python.exe Test\\scripts\\eval_count.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def setup_font() -> bool:
    from matplotlib import font_manager

    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def resolve_conf(arg_conf: float | None) -> float:
    if arg_conf is not None:
        return float(arg_conf)
    rec = C.RESULTS / "conf_recommendation.txt"
    if rec.is_file():
        for line in rec.read_text(encoding="utf-8").splitlines():
            if line.startswith("best_f1_conf="):
                return float(line.split("=", 1)[1])
    return 0.25


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T6 计数误差")
    ap.add_argument("--conf", type=float, default=None)
    args = ap.parse_args(argv)

    print("=" * 68)
    print(" T6 计数误差")
    print("=" * 68)

    if not C.PRED_JSONL.is_file():
        print(f"[FAIL] 缺少 {C.PRED_JSONL}")
        return 1

    conf = resolve_conf(args.conf)
    print(f"  置信度阈值  {conf:.2f}")

    gt = C.load_gt_json()
    rows = []
    for rec in C.iter_preds():
        name = rec["name"]
        item = gt.get(name)
        if item is None:
            continue
        scores = np.asarray(rec.get("scores", []), dtype=np.float32).reshape(-1)
        n_pred = int((scores >= conf).sum())
        n_gt = int(len(item["boxes"]))
        rows.append({"name": name, "gt_count": n_gt, "pred_count": n_pred,
                     "abs_err": abs(n_pred - n_gt), "signed_err": n_pred - n_gt})

    if not rows:
        print("[FAIL] 没有可统计的记录")
        return 1

    errs = np.array([r["abs_err"] for r in rows], dtype=np.float32)
    signed = np.array([r["signed_err"] for r in rows], dtype=np.float32)
    mae = float(errs.mean())
    med = float(np.median(errs))
    within2 = float((errs <= 2).mean())
    exact = float((errs == 0).mean())
    total_gt = sum(r["gt_count"] for r in rows)
    total_pred = sum(r["pred_count"] for r in rows)

    print(f"\n  图片数      {len(rows)}")
    print(f"  GT 总人数   {total_gt}")
    print(f"  预测总人数  {total_pred}  (系统偏差 {total_pred - total_gt:+d})")
    print(f"  MAE         {mae:.3f} 张/图")
    print(f"  中位误差    {med:.1f} 张")
    print(f"  完全正确    {exact * 100:.1f}% 的图片")
    print(f"  误差 <= 2   {within2 * 100:.1f}% 的图片")

    # --- 逐图 CSV ---
    out_csv = C.RESULTS / "count_error.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "gt_count", "pred_count", "abs_err", "signed_err"])
        for r in sorted(rows, key=lambda x: -x["abs_err"]):
            w.writerow([r["name"], r["gt_count"], r["pred_count"],
                        r["abs_err"], r["signed_err"]])

    # --- 汇总 CSV ---
    out_sum = C.RESULTS / "count_summary.csv"
    with out_sum.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        w.writerow(["conf", f"{conf:.2f}"])
        w.writerow(["num_images", len(rows)])
        w.writerow(["gt_total", total_gt])
        w.writerow(["pred_total", total_pred])
        w.writerow(["bias", total_pred - total_gt])
        w.writerow(["mae", f"{mae:.4f}"])
        w.writerow(["median_abs_err", f"{med:.2f}"])
        w.writerow(["exact_ratio", f"{exact:.4f}"])
        w.writerow(["within2_ratio", f"{within2:.4f}"])

    # --- 散点图 ---
    zh = setup_font()
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    gx = np.array([r["gt_count"] for r in rows])
    py = np.array([r["pred_count"] for r in rows])
    ax.scatter(gx, py, s=10, alpha=0.45, edgecolors="none")
    hi = max(gx.max(), py.max()) * 1.05
    ax.plot([0, hi], [0, hi], "r--", linewidth=1,
            label="理想 y=x" if zh else "ideal y=x")
    ax.set_xlabel("真实人数 (GT)" if zh else "ground-truth count")
    ax.set_ylabel("预测人数" if zh else "predicted count")
    ax.set_title(("人数计数：预测 vs 真实" if zh else "Count: predicted vs GT")
                 + f"  (conf={conf:.2f})", fontsize=11)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_png = C.RESULTS / "count_error.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(f"\n  产出        {out_csv}")
    print(f"              {out_sum}")
    print(f"              {out_png}")
    print("\n  -> T6 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
