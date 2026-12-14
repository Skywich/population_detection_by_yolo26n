#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T7 置信度阈值扫描

复用 T4 存下的全局 (score, tp@IoU0.5)，扫 conf ∈ [0.05, 0.90]，
给出 P/R/F1 曲线与**有依据的推荐阈值**（而不是拍脑袋用 0.25）。

产出：
  Test/results/conf_sweep.csv
  Test/results/conf_sweep.png

用法：
  .\\.venv\\Scripts\\python.exe Test\\scripts\\eval_conf_sweep.py
"""

from __future__ import annotations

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


def main() -> int:
    print("=" * 68)
    print(" T7 置信度阈值扫描")
    print("=" * 68)

    if not C.RAW_NPZ.is_file():
        print(f"[FAIL] 缺少 {C.RAW_NPZ}，请先运行 eval_metrics.py")
        return 1

    data = np.load(C.RAW_NPZ)
    scores = data["scores"]
    tp50 = data["tp50"]
    n_gt = int(data["n_gt"])
    print(f"  预测框 {len(scores)}   GT {n_gt}")

    confs = [round(0.05 + 0.05 * i, 2) for i in range(18)]   # 0.05 ~ 0.90
    rows = []
    for conf in confs:
        m = C.prf_at_conf(scores, tp50, n_gt, conf)
        rows.append(m)

    # --- 写 CSV ---
    out_csv = C.RESULTS / "conf_sweep.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["conf", "tp", "fp", "fn", "precision", "recall", "f1"])
        for r in rows:
            w.writerow([f"{r['conf']:.2f}", r["tp"], r["fp"], r["fn"],
                        f"{r['precision']:.6f}", f"{r['recall']:.6f}", f"{r['f1']:.6f}"])

    print("\n  conf    P        R        F1")
    for r in rows:
        print(f"  {r['conf']:.2f}   {r['precision']:.4f}   {r['recall']:.4f}   {r['f1']:.4f}")

    # --- 推荐阈值 ---
    best_f1 = max(rows, key=lambda r: r["f1"])
    high_recall = [r for r in rows if r["recall"] >= 0.90]
    rec_recall = max(high_recall, key=lambda r: r["conf"]) if high_recall else None

    print(f"\n  [推荐 A] F1 最大 -> conf={best_f1['conf']:.2f} "
          f"(P={best_f1['precision']:.4f} R={best_f1['recall']:.4f} F1={best_f1['f1']:.4f})")
    if rec_recall:
        print(f"  [推荐 B] 召回优先(>=0.90) -> conf={rec_recall['conf']:.2f} "
              f"(P={rec_recall['precision']:.4f} R={rec_recall['recall']:.4f} "
              f"F1={rec_recall['f1']:.4f})")
    else:
        print("  [推荐 B] 召回优先：没有任何阈值能达到 R>=0.90")

    with (C.RESULTS / "conf_recommendation.txt").open("w", encoding="utf-8") as fh:
        fh.write(f"best_f1_conf={best_f1['conf']:.2f}\n")
        fh.write(f"best_f1={best_f1['f1']:.6f}\n")
        if rec_recall:
            fh.write(f"high_recall_conf={rec_recall['conf']:.2f}\n")
            fh.write(f"high_recall_recall={rec_recall['recall']:.6f}\n")

    # --- 画图 ---
    zh = setup_font()
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = [r["conf"] for r in rows]
    ax.plot(xs, [r["precision"] for r in rows], "o-", label="Precision")
    ax.plot(xs, [r["recall"] for r in rows], "s-", label="Recall")
    ax.plot(xs, [r["f1"] for r in rows], "^-", label="F1")
    ax.axvline(best_f1["conf"], color="red", linestyle="--", alpha=0.6,
               label=("最佳 F1 conf=" if zh else "best F1 conf=") + f"{best_f1['conf']:.2f}")
    ax.set_xlabel("confidence" if not zh else "置信度阈值 conf")
    ax.set_ylabel("指标值" if zh else "value")
    ax.set_title("检测性能随置信度阈值变化" if zh else "P / R / F1 vs confidence",
                 fontsize=12)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_png = C.RESULTS / "conf_sweep.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(f"\n  产出        {out_csv}")
    print(f"              {out_png}")
    print("\n  -> T7 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
