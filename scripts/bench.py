#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T1.3 CPU 性能基准脚本 —— 遍历 imgsz x torch 线程数

为什么需要它：
    CPU 上的耗时同时受 `imgsz` 与 `torch.set_num_threads()` 影响，而后者在
    Intel 混合架构（P 核 + E 核）上**不是越大越好**。之前手工测过三次，
    同一组合得到 28ms / 35ms / 124ms 三种结果，无法定参，所以把测量流程
    固化成本脚本：每个组合 warmup 3 次 + 正式测 9 次，**只认中位数**。

输出：
    outputs/bench_cpu.csv    每个组合一行，含中位/均值/最小/最大/标准差/波动/FPS
    outputs/bench_cpu.png    分组柱状图（可直接当报告插图）
    终端                     表格 + 参数建议

用法：
    .\\.venv\\Scripts\\python.exe scripts\\bench.py
    .\\.venv\\Scripts\\python.exe scripts\\bench.py --imgsz 320,416,640 --threads 4,8
    .\\.venv\\Scripts\\python.exe scripts\\bench.py --runs 15 --image ..\\yolo-face\\examples\\face.jpg

注意：请在**空闲**时运行（关掉浏览器/IDE 的编译任务），否则波动会超标。
      脚本会自动计算波动率，> 10% 时给出提示。
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from pathlib import Path

# --- T0.5 离线加固：必须在 import ultralytics 之前 ---
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import offline_env  # noqa: E402,F401  (import 即生效)

import numpy as np  # noqa: E402
import cv2  # noqa: E402
import torch  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # 无界面后端，避免弹窗
import matplotlib.pyplot as plt  # noqa: E402

from detector import FaceDetector  # noqa: E402

# ---------------------------------------------------------------------------
DEFAULT_IMGSZ = (320, 416, 640, 960)
DEFAULT_OUTDIR = ROOT / "outputs"
CSV_NAME = "bench_cpu.csv"
PNG_NAME = "bench_cpu.png"

# 摄像头实时性的判据（帧率下限）
FPS_SMOOTH = 20.0     # 流畅
FPS_USABLE = 10.0     # 可用


def _default_threads() -> tuple[int, ...]:
    """默认线程集合 {2,4,8,14}，但不超过本机逻辑核数。"""
    cores = os.cpu_count() or 8
    cand = {2, 4, 8, 14, cores}
    return tuple(sorted(t for t in cand if t <= cores))


def _parse_ints(text: str) -> tuple[int, ...]:
    values = sorted({int(x) for x in text.replace(" ", "").split(",") if x})
    if not values:
        raise argparse.ArgumentTypeError("至少需要一个整数")
    return tuple(values)


def _pick_image(explicit: str | None) -> tuple[np.ndarray, str]:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates += [
        ROOT.parent / "yolo-face" / "examples" / "face.jpg",
        ROOT / "assets" / "test.jpg",
    ]
    for path in candidates:
        if path.is_file():
            img = cv2.imread(str(path))
            if img is not None:
                return img, str(path)
    print("! 未找到测试图，改用合成灰图（检出数将为 0）")
    return np.full((480, 640, 3), 114, dtype=np.uint8), "（合成灰图）"


def _resize(frame: np.ndarray, size: str | None) -> np.ndarray:
    """把测试图缩放成指定分辨率，模拟摄像头画面（如 1280x720）。"""
    if not size:
        return frame
    try:
        w, h = (int(v) for v in size.lower().replace("*", "x").split("x"))
    except Exception as exc:
        raise SystemExit(f"--resize 格式应为 WxH，例如 1280x720（{exc}）")
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)


def _setup_font() -> bool:
    """尝试启用中文字体，失败则全程用英文标签。"""
    from matplotlib import font_manager

    wanted = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in wanted:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


# ---------------------------------------------------------------------------
def run_bench(det: FaceDetector, frame: np.ndarray, imgsz_list, threads_list,
              warmup_runs: int, runs: int) -> list[dict]:
    rows: list[dict] = []
    total = len(imgsz_list) * len(threads_list)
    idx = 0

    for imgsz in imgsz_list:
        det.imgsz = imgsz
        for threads in threads_list:
            idx += 1
            torch.set_num_threads(threads)
            print(f"  [{idx:2d}/{total}] imgsz={imgsz:<5d} threads={threads:<3d}", end="", flush=True)

            # 预热：必须用与测试帧同尺寸的画面（oneDNN 算子缓存按形状建立）
            det.warmup(warmup_runs, frame=frame)

            times: list[float] = []
            faces = 0
            for _ in range(runs):
                out = det.predict(frame)
                times.append(out["ms"])
                faces = out["count"]

            med = statistics.median(times)
            row = {
                "imgsz": imgsz,
                "threads": threads,
                "warmup": warmup_runs,
                "runs": runs,
                "median_ms": round(med, 2),
                "mean_ms": round(statistics.fmean(times), 2),
                "min_ms": round(min(times), 2),
                "max_ms": round(max(times), 2),
                "std_ms": round(statistics.pstdev(times), 2),
                "spread_pct": round((max(times) - min(times)) / med * 100.0, 2) if med else 0.0,
                "fps": round(1000.0 / med, 2) if med else 0.0,
                "faces": faces,
            }
            rows.append(row)
            flag = "" if row["spread_pct"] < 10 else "  <- 波动偏大"
            print(f"  median={med:7.2f} ms  {row['fps']:6.2f} FPS  "
                  f"spread={row['spread_pct']:5.1f}%{flag}")
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    # utf-8-sig：Excel 打开不乱码
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_chart(rows: list[dict], imgsz_list, threads_list, path: Path, zh: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    x = np.arange(len(imgsz_list))
    width = 0.8 / max(1, len(threads_list))
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / max(1, len(threads_list) - 1)) for i in range(len(threads_list))]

    lookups = {
        "median_ms": {(r["imgsz"], r["threads"]): r["median_ms"] for r in rows},
        "fps": {(r["imgsz"], r["threads"]): r["fps"] for r in rows},
    }

    for ax, key, title, ylabel in (
        (axes[0], "median_ms",
         "推理耗时 (中位数)" if zh else "Latency (median)", "ms"),
        (axes[1], "fps",
         "等效帧率" if zh else "Throughput", "FPS"),
    ):
        for i, threads in enumerate(threads_list):
            vals = [lookups[key].get((sz, threads), 0.0) for sz in imgsz_list]
            bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width,
                          label=f"{threads} threads", color=colors[i])
            for bar, v in zip(bars, vals):
                if v:
                    ax.annotate(f"{v:.0f}" if key == "median_ms" else f"{v:.1f}",
                                (bar.get_x() + bar.get_width() / 2, v),
                                ha="center", va="bottom", fontsize=7)

        ax.set_xticks(x)
        ax.set_xticklabels([f"imgsz {s}" for s in imgsz_list])
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.legend(fontsize=8, ncol=2)

    fig.suptitle("YOLO26n-face CPU 推理基准 (imgsz x torch threads)" if not zh
                 else "YOLO26n-face CPU 推理基准（imgsz × torch 线程数）",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_table(rows: list[dict]) -> None:
    print()
    header = f"  {'imgsz':>6} {'threads':>8} {'median':>9} {'mean':>8} {'min':>8} {'max':>8} {'spread':>8} {'FPS':>7} {'faces':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in rows:
        print(f"  {r['imgsz']:>6} {r['threads']:>8} {r['median_ms']:>9.2f} "
              f"{r['mean_ms']:>8.2f} {r['min_ms']:>8.2f} {r['max_ms']:>8.2f} "
              f"{r['spread_pct']:>7.1f}% {r['fps']:>7.2f} {r['faces']:>6}")


def print_recommendation(rows: list[dict], imgsz_list) -> None:
    """根据实测中位数给出可直接落地的默认参数。"""
    print("\n" + "=" * 68)
    print(" 参数建议")
    print("=" * 68)

    # 1) 线程数：在 imgsz=640（默认值）下选稳定态最优
    ref_imgsz = 640 if 640 in imgsz_list else imgsz_list[len(imgsz_list) // 2]
    cand = [r for r in rows if r["imgsz"] == ref_imgsz]
    best_threads = min(cand, key=lambda r: r["median_ms"])
    print(f"  线程数   torch.set_num_threads({best_threads['threads']})"
          f"   # imgsz={ref_imgsz} 下中位 {best_threads['median_ms']:.1f} ms 最优")

    # 2) 摄像头：在推荐线程下，挑满足帧率门槛的最大尺寸（越大越清晰）
    same_thr = [r for r in rows if r["threads"] == best_threads["threads"]]
    smooth = [r for r in same_thr if r["fps"] >= FPS_SMOOTH]
    usable = [r for r in same_thr if r["fps"] >= FPS_USABLE]

    if smooth:
        cam = max(smooth, key=lambda r: r["imgsz"])
        print(f"  摄像头   imgsz = {cam['imgsz']:<4d}            "
              f"# {cam['median_ms']:.1f} ms -> {cam['fps']:.1f} FPS（流畅线 {FPS_SMOOTH:.0f}）")
    elif usable:
        cam = max(usable, key=lambda r: r["imgsz"])
        print(f"  摄像头   imgsz = {cam['imgsz']:<4d}            "
              f"# {cam['median_ms']:.1f} ms -> {cam['fps']:.1f} FPS（仅达可用线 {FPS_USABLE:.0f}）")
    else:
        cam = min(same_thr, key=lambda r: r["imgsz"])
        print(f"  摄像头   imgsz = {cam['imgsz']:<4d}  ! 全部低于 {FPS_USABLE:.0f} FPS，"
              f"建议启用 T3.3 跳帧策略")

    # 3) 图片：画质优先，取最大尺寸
    img_rec = max(same_thr, key=lambda r: r["imgsz"])
    print(f"  图片     imgsz = {img_rec['imgsz']:<4d}            "
          f"# {img_rec['median_ms']:.1f} ms（单张可接受）")

    # 4) 波动告警
    noisy = [r for r in rows if r["spread_pct"] >= 10]
    print()
    if noisy:
        print(f"  ! {len(noisy)}/{len(rows)} 个组合波动 >= 10%，本机当时有其它负载。")
        print("    结论仅供参考，建议关掉浏览器/IDE 后重跑一次再定参数。")
    else:
        print(f"  全部 {len(rows)} 个组合波动 < 10%，数据可信。")

    print("\n  落地方式（等 T3.1 写 app.py 时）：")
    print(f"    torch.set_num_threads({best_threads['threads']})   # 全局一次")
    print(f"    det = FaceDetector(imgsz={cam['imgsz']})       # 摄像头")
    print(f"    det.imgsz = {img_rec['imgsz']}                 # 图片页临时调大")


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T1.3 YOLO 人脸检测 CPU 基准")
    parser.add_argument("--imgsz", type=_parse_ints, default=DEFAULT_IMGSZ,
                        help="逗号分隔，默认 320,416,640,960")
    parser.add_argument("--threads", type=_parse_ints, default=None,
                        help="逗号分隔，默认 2,4,8,14（按本机核数裁剪）")
    parser.add_argument("--warmup", type=int, default=3, help="每组预热次数，默认 3")
    parser.add_argument("--runs", type=int, default=9, help="每组计时次数，默认 9")
    parser.add_argument("--image", type=str, default=None, help="测试图路径")
    parser.add_argument("--resize", type=str, default=None,
                        help="把测试图缩放到 WxH，如 1280x720（模拟摄像头）")
    parser.add_argument("--outdir", type=str, default=str(DEFAULT_OUTDIR))
    parser.add_argument("--no-chart", action="store_true", help="跳过绘图（更快）")
    args = parser.parse_args(argv)

    imgsz_list = tuple(args.imgsz)
    threads_list = tuple(args.threads) if args.threads else _default_threads()
    outdir = Path(args.outdir)

    print("=" * 68)
    print(" T1.3 CPU 性能基准")
    print("=" * 68)
    print(f"  imgsz      {', '.join(map(str, imgsz_list))}")
    print(f"  threads    {', '.join(map(str, threads_list))}   (逻辑核 {os.cpu_count()})")
    print(f"  次数       每组 warmup {args.warmup} + 计时 {args.runs}")
    print(f"  输出       {outdir}")

    frame, src = _pick_image(args.image)
    frame = _resize(frame, args.resize)
    h, w = frame.shape[:2]
    print(f"  测试图      {Path(src).name}  ({w} x {h})")

    torch_threads_backup = torch.get_num_threads()
    det = FaceDetector()
    print(f"  模型        {det.weights.name}  ({det.params_m:.3f}M 参数, task={det.task})")
    print("-" * 68)

    t_start = time.perf_counter()
    try:
        rows = run_bench(det, frame, imgsz_list, threads_list, args.warmup, args.runs)
    finally:
        torch.set_num_threads(torch_threads_backup)   # 恢复原线程数
        det.imgsz = 640

    elapsed = time.perf_counter() - t_start
    print(f"\n  基准耗时    {elapsed:.1f} s")

    print_table(rows)

    csv_path = outdir / CSV_NAME
    write_csv(rows, csv_path)
    print(f"\n  CSV        {csv_path}")

    if not args.no_chart:
        zh = _setup_font()
        png_path = outdir / PNG_NAME
        try:
            make_chart(rows, imgsz_list, threads_list, png_path, zh)
            print(f"  图表       {png_path}" + ("" if zh else "  (未找到中文字体，使用英文标签)"))
        except Exception as exc:
            print(f"  图表       生成失败: {exc.__class__.__name__}: {exc}")

    print_recommendation(rows, imgsz_list)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
