#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T9 报告生成

汇总前面所有 CSV/PNG，生成：
  Test/results/pr_curve.png
  Test/results/worst_cases/*.jpg     失败案例（本方案取 5 张）
  Test/test_scheme/report.md         最终测评报告

用法：
  .\\.venv\\Scripts\\python.exe Test\\scripts\\report_gen.py
  .\\.venv\\Scripts\\python.exe Test\\scripts\\report_gen.py --topn 5
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPORT_PATH = C.TESTS_ROOT / "test_scheme" / "report.md"

# 报告里要显示的图必须放在**不被 ignore** 的目录，否则 GitHub 上是裂图。
# 所以 report_gen 把图表统一复制/生成到 Test/assets/（results/ 仍保留一份原始产出）。
ASSETS = C.TESTS_ROOT / "assets"
ASSETS_WORST = ASSETS / "worst_cases"

# 由其它脚本生成、需要在报告里引用的图
FIGURES = ("stratified_recall.png", "count_error.png", "conf_sweep.png")


def setup_font() -> bool:
    from matplotlib import font_manager

    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def read_kv(path: Path) -> dict:
    out = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8-sig") as fh:
        for row in csv.reader(fh):
            if len(row) >= 2 and row[0] != "metric":
                out[row[0]] = row[1]
    return out


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def resolve_conf() -> float:
    rec = C.RESULTS / "conf_recommendation.txt"
    if rec.is_file():
        for line in rec.read_text(encoding="utf-8").splitlines():
            if line.startswith("best_f1_conf="):
                return float(line.split("=", 1)[1])
    return 0.25


# ---------------------------------------------------------------------------
def make_pr_curve(scores, tp50, n_gt, path: Path, zh: bool) -> float:
    """扫描细粒度阈值画 PR 曲线，返回曲线下面积（应接近 mAP50）。"""
    confs = np.concatenate([
        np.linspace(0.001, 0.05, 60),
        np.linspace(0.05, 0.95, 200),
    ])
    prec, rec = [], []
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    tp_sorted = tp50[order].astype(np.float64)
    cum_tp = np.cumsum(tp_sorted)
    cum_fp = np.cumsum(1.0 - tp_sorted)

    for c in confs:
        k = np.searchsorted(-s_sorted, -c, side="right")
        if k == 0:
            continue
        t = cum_tp[k - 1]
        f = cum_fp[k - 1]
        prec.append(t / (t + f) if (t + f) else 0.0)
        rec.append(t / n_gt if n_gt else 0.0)

    prec = np.asarray(prec)
    rec = np.asarray(rec)
    order2 = np.argsort(rec)
    rec, prec = rec[order2], prec[order2]

    fig, ax = plt.subplots(figsize=(7, 5.4))
    ax.plot(rec, prec, "-", linewidth=1.6,
            label="PR curve" if not zh else "PR 曲线")
    ax.fill_between(rec, prec, alpha=0.15)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall" if not zh else "召回率 Recall")
    ax.set_ylabel("Precision" if not zh else "精确率 Precision")
    ax.set_title("Precision-Recall（IoU=0.50）" if zh else "Precision-Recall (IoU=0.50)",
                 fontsize=12)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    # numpy 2.x 把 trapz 改名为 trapezoid，这里兼容两种
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    if trapz_fn is None or len(rec) <= 1:
        return 0.0
    return float(trapz_fn(prec, rec))


# ---------------------------------------------------------------------------
def make_worst_cases(gt, conf: float, iou_thr: float, topn: int,
                     out_dir: Path) -> list[dict]:
    """挑出漏检+误检最多的图，画 GT(绿) 与预测(红) 对照图。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = []
    for rec in C.iter_preds():
        name = rec["name"]
        item = gt.get(name)
        if item is None:
            continue
        gt_boxes = item["boxes"]
        boxes = np.asarray(rec.get("boxes", []), dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(rec.get("scores", []), dtype=np.float32).reshape(-1)
        keep = scores >= conf
        boxes, scores = boxes[keep], scores[keep]

        if len(boxes):
            order = np.argsort(-scores, kind="mergesort")
            m = C.iou_matrix(boxes, gt_boxes)
            tp, _ = C.greedy_match(m, order, iou_thr)
            n_tp = int(tp.sum())
        else:
            n_tp = 0
        fn = len(gt_boxes) - n_tp
        fp = len(boxes) - n_tp
        stats.append({"name": name, "gt": len(gt_boxes), "pred": len(boxes),
                      "tp": n_tp, "fn": fn, "fp": fp, "score": fn + fp,
                      "boxes": boxes, "keep_scores": scores})

    stats.sort(key=lambda s: -s["score"])
    chosen = stats[:topn]

    saved = []
    for i, s in enumerate(chosen, start=1):
        img = C.imread_safe(C.IMAGES_DIR / s["name"])
        if img is None:
            continue
        for x1, y1, x2, y2 in gt[s["name"]]["boxes"]:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
        for b in s["boxes"]:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 1)
        stem = Path(s["name"]).stem + ".jpg"
        out_path = out_dir / f"{i:02d}_{stem}"
        C.imwrite_safe(out_path, img)
        saved.append({**{k: s[k] for k in ("name", "gt", "pred", "tp", "fn", "fp")},
                      "file": out_path.name})
    return saved


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T9 报告生成")
    ap.add_argument("--topn", type=int, default=5, help="失败案例图数量")
    args = ap.parse_args(argv)

    print("=" * 68)
    print(" T9 报告生成")
    print("=" * 68)

    zh = setup_font()
    summary = read_kv(C.RESULTS / "metrics_summary.csv")
    if not summary:
        print("[FAIL] 缺少 metrics_summary.csv，请先跑 eval_metrics.py")
        return 1
    ap_rows = read_rows(C.RESULTS / "ap_per_iou.csv")
    attr_rows = read_rows(C.RESULTS / "per_attribute_recall.csv")
    size_rows = read_rows(C.RESULTS / "per_size_recall.csv")
    count_sum = read_kv(C.RESULTS / "count_summary.csv")
    sweep_rows = read_rows(C.RESULTS / "conf_sweep.csv")
    conf = resolve_conf()

    # PR 曲线（直接生成到 assets）
    ASSETS.mkdir(parents=True, exist_ok=True)
    pr_path = ASSETS / "pr_curve.png"
    data = np.load(C.RAW_NPZ)
    auc = make_pr_curve(data["scores"], data["tp50"], int(data["n_gt"]), pr_path, zh)
    print(f"  PR 曲线     {pr_path}  (曲线下面积 {auc:.4f})")

    # 其余图表从 results/ 复制到 assets/，保证报告引用的图都会入库
    import shutil
    copied = 0
    for name in FIGURES:
        src = C.RESULTS / name
        if src.is_file():
            shutil.copy2(src, ASSETS / name)
            copied += 1
    print(f"  复制图表    {copied}/{len(FIGURES)} 张 -> {ASSETS}")

    # 失败案例（直接生成到 assets）
    gt = C.load_gt_json()
    worst = make_worst_cases(gt, conf, 0.5, args.topn, ASSETS_WORST)
    print(f"  失败案例    {len(worst)} 张 -> {ASSETS_WORST}")

    # ------------------------------------------------------------------
    # 组织报告
    # ------------------------------------------------------------------
    def g(key, default="—"):
        return summary.get(key, default)

    lines: list[str] = []
    A = lines.append

    A("# 人脸检测算法质量测评报告")
    A("")
    A("> 由 `Test/scripts/report_gen.py` 自动生成。所有数字均可追溯到 `Test/results/` 下的 CSV；图表存放在 `Test/assets/`（随仓库提交，保证 GitHub 上可见）。")
    A("")
    A("## 1. 测评概况")
    A("")
    A("| 项目 | 内容 |")
    A("|---|---|")
    A(f"| 被测模型 | `yolo26n-face.pt`（Ultralytics YOLO26n，单类 `face`，pose 任务，仅用检测框） |")
    A(f"| 测试集 | WIDER FACE **val** 划分 |")
    A(f"| 图片数 | {g('num_images')} |")
    A(f"| GT 人脸数 | {g('num_gt')} |")
    A(f"| 预测框数（conf=0.001） | {g('num_pred')} |")
    A(f"| 推理尺寸 | imgsz = {g('imgsz')} |")
    A(f"| NMS IoU / max_det | {g('nms_iou')} / {g('max_det')} |")
    A("")
    A("**指标口径**：COCO 风格 mAP（all-point 插值），**不是** WIDERFace 官方的 Easy/Medium/Hard 协议，")
    A("因此数值不能与 WIDERFace 排行榜直接对比，仅用于本项目内部评估。")
    A("")

    A("## 2. 核心指标")
    A("")
    A("| 指标 | 数值 |")
    A("|---|---|")
    A(f"| **mAP@50** | **{g('mAP50')}** |")
    A(f"| **mAP@50-95** | **{g('mAP50_95')}** |")
    A(f"| Precision @ conf={g('conf')} | {g('precision')} |")
    A(f"| Recall @ conf={g('conf')} | {g('recall')} |")
    A(f"| F1 @ conf={g('conf')} | {g('f1')} |")
    A(f"| TP / FP / FN | {g('tp')} / {g('fp')} / {g('fn')} |")
    A("")
    if ap_rows:
        A("各 IoU 阈值下的 AP：")
        A("")
        A("| IoU | AP |")
        A("|---|---|")
        for r in ap_rows:
            A(f"| {r['iou']} | {float(r['ap']):.4f} |")
        A("")
    A(f"![PR 曲线](../assets/pr_curve.png)")
    A("")

    A("## 3. 分层鲁棒性（WIDERFace 自带属性标签）")
    A("")
    if attr_rows:
        A("| 属性 | 条件 | GT 数 | 命中 | 召回率 |")
        A("|---|---|---|---|---|")
        for r in attr_rows:
            A(f"| {r['attribute']} | {r['label']} | {r['gt_count']} | "
              f"{r['matched']} | **{float(r['recall']):.4f}** |")
        A("")
    A(f"![分层召回](../assets/stratified_recall.png)")
    A("")

    A("## 4. 尺寸分层召回")
    A("")
    if size_rows:
        A("| 人脸尺寸 | GT 数 | 命中 | 召回率 |")
        A("|---|---|---|---|")
        for r in size_rows:
            A(f"| {r['bin']} | {r['gt_count']} | {r['matched']} | **{float(r['recall']):.4f}** |")
        A("")

    A("## 5. 人数计数准确度")
    A("")
    if count_sum:
        A("| 指标 | 数值 |")
        A("|---|---|")
        A(f"| 计数的置信度阈值 | {count_sum.get('conf')} |")
        A(f"| GT 总人数 | {count_sum.get('gt_total')} |")
        A(f"| 预测总人数 | {count_sum.get('pred_total')}（偏差 {count_sum.get('bias')}） |")
        A(f"| MAE（平均绝对误差） | **{float(count_sum.get('mae', 0)):.3f} 张/图** |")
        A(f"| 误差 ≤ 2 张的图片占比 | {float(count_sum.get('within2_ratio', 0)) * 100:.1f}% |")
        A(f"| 完全正确的图片占比 | {float(count_sum.get('exact_ratio', 0)) * 100:.1f}% |")
        A("")
    A(f"![计数散点](../assets/count_error.png)")
    A("")

    A("## 6. 置信度阈值推荐")
    A("")
    if sweep_rows:
        best = max(sweep_rows, key=lambda r: float(r["f1"]))
        A(f"- **F1 最优**：conf = **{best['conf']}**（P={float(best['precision']):.4f}, "
          f"R={float(best['recall']):.4f}, F1={float(best['f1']):.4f}）")
        hi = [r for r in sweep_rows if float(r["recall"]) >= 0.90]
        if hi:
            b2 = max(hi, key=lambda r: float(r["conf"]))
            A(f"- **召回优先（R≥0.90）**：conf = **{b2['conf']}**（P={float(b2['precision']):.4f}, "
              f"R={float(b2['recall']):.4f}）")
        A("")
    A(f"![阈值扫描](../assets/conf_sweep.png)")
    A("")

    A(f"## 7. 失败案例（TOP {len(worst)}）")
    A("")
    A("绿框 = 人工标注(GT)，红框 = 模型预测。按「漏检数 + 误检数」从高到低排序。")
    A("")
    A("| # | 图片 | GT | 预测 | TP | 漏检 FN | 误检 FP |")
    A("|---|---|---|---|---|---|---|")
    for i, w in enumerate(worst, start=1):
        A(f"| {i} | `{w['name']}` | {w['gt']} | {w['pred']} | {w['tp']} | "
          f"{w['fn']} | {w['fp']} |")
    A("")
    for i, w in enumerate(worst, start=1):
        A(f"**{i}. {w['file']}**（{w['name']}）")
        A("")
        A(f"![失败案例{i}](../assets/worst_cases/{w['file']})")
        A("")

    A("## 8. 结论与限制")
    A("")
    A("**结论**：")
    A(f"- 在 WIDERFace val 上，imgsz={g('imgsz')} 时 mAP@50 = **{g('mAP50')}**，"
      f"mAP@50-95 = **{g('mAP50_95')}**。")
    if attr_rows:
        worst_attr = min((r for r in attr_rows if int(r["gt_count"]) > 100),
                         key=lambda r: float(r["recall"]), default=None)
        if worst_attr:
            A(f"- 最弱的属性条件为 **{worst_attr['attribute']} = {worst_attr['label']}**，"
              f"召回仅 {float(worst_attr['recall']):.4f}。")
    if size_rows:
        small = next((r for r in size_rows if "小脸" in r["bin"]), None)
        big = next((r for r in size_rows if "大脸" in r["bin"]), None)
        if small and big:
            A(f"- 小脸(<32px) 召回 {float(small['recall']):.4f}，"
              f"大脸(>96px) 召回 {float(big['recall']):.4f}，"
              f"差距说明**远距离小目标是主要短板**。")
    A("")
    A("**限制**：")
    A("1. 口径为 COCO 风格 mAP，与 WIDERFace 官方 Easy/Medium/Hard 协议**不可直接对比**。")
    A("2. 模型为 pose 任务权重，本测评只使用其检测框，未使用关键点。")
    A("3. 测试集全部来自 WIDERFace，场景以新闻/合影/游行等公开数据集为主，")
    A("   与课堂摄像头场景存在分布差异，结论用于横向比较而非绝对承诺。")
    A("4. 未做真人实拍与硬件性能（延迟/帧率/内存）测评，后者见 `scripts/bench.py`。")
    A("")
    A("## 9. 复现步骤")
    A("")
    A("```powershell")
    A("cd E:\\Projects\\智能识别与感知课程项目\\project")
    for s in ("prepare_widerface.py", "infer_val.py", "eval_metrics.py",
              "eval_conf_sweep.py", "eval_stratified.py", "eval_count.py",
              "report_gen.py"):
        A(f".\\.venv\\Scripts\\python.exe Test\\scripts\\{s}")
    A("```")
    A("")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"  测评报告    {REPORT_PATH}（{len(lines)} 行）")
    print("\n  -> T9 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
