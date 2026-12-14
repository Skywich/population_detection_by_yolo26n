#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T3 全量推理（只跑一次，后续所有指标复用）

对 WIDERFace val 的 3226 张图逐张推理，把「原图坐标下的框 + 置信度」
写入 pred.jsonl（每行一张图）。支持断点续跑。

关键参数（均由测评方案决定）：
  imgsz = 960   —— 需求方指定（WIDERFace 人脸偏小，640 会明显吃亏）
  conf  = 0.001 —— COCO 风格 mAP 必须放低阈值，否则 PR 曲线低召回段缺失
  iou   = 0.6   —— NMS 阈值
  max_det = 1000

用法：
  .\\.venv\\Scripts\\python.exe Test\\scripts\\infer_val.py
  .\\.venv\\Scripts\\python.exe Test\\scripts\\infer_val.py --limit 20   # 冒烟
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

sys.path.insert(0, str(C.SRC_DIR))
import offline_env  # noqa: E402,F401  (必须在 ultralytics 之前)
import numpy as np  # noqa: E402

from detector import FaceDetector  # noqa: E402

DEFAULT_IMGSZ = 960
DEFAULT_CONF = 0.001
DEFAULT_IOU = 0.6
DEFAULT_MAX_DET = 1000


def load_done(path: Path) -> set[str]:
    """读取已完成续跑的图片名集合。"""
    done: set[str] = set()
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["name"])
            except (json.JSONDecodeError, KeyError):
                continue          # 忽略最后一行可能写坏的数据
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T3 WIDERFace val 全量推理")
    ap.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF)
    ap.add_argument("--iou", type=float, default=DEFAULT_IOU)
    ap.add_argument("--max-det", type=int, default=DEFAULT_MAX_DET)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（冒烟用）")
    ap.add_argument("--out", type=str, default=str(C.PRED_JSONL))
    ap.add_argument("--no-resume", action="store_true", help="不续跑，从头重跑")
    args = ap.parse_args(argv)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not C.GT_JSON.is_file():
        print(f"[FAIL] 缺少 {C.GT_JSON}，请先运行 prepare_widerface.py")
        return 1

    gt = C.load_gt_json()
    names = sorted(gt)
    if args.limit:
        names = names[: args.limit]
    total = len(names)

    done = set() if (args.no_resume or args.limit) else load_done(out_path)
    todo = [n for n in names if n not in done]

    print("=" * 68)
    print(" T3 WIDERFace val 全量推理")
    print("=" * 68)
    print(f"  图片总数    {total}")
    print(f"  已完成      {len(done)}")
    print(f"  待处理      {len(todo)}")
    print(f"  参数        imgsz={args.imgsz} conf={args.conf} "
          f"iou={args.iou} max_det={args.max_det}")
    print(f"  输出        {out_path}")
    if not todo:
        print("\n  -> 已全部完成，无需重跑")
        return 0

    det = FaceDetector()
    det.imgsz = args.imgsz
    det.conf = args.conf
    det.iou = args.iou
    det.max_det = args.max_det

    # 用 WIDERFace 的真实分辨率预热（1024x768 是本数据集最常见的尺寸）
    warm = np.full((768, 1024, 3), 114, dtype=np.uint8)
    t0 = time.perf_counter()
    det.warmup(2, frame=warm)
    print(f"  预热        {time.perf_counter() - t0:.1f} s")

    mode = "a" if done and not args.no_resume else "w"
    errors: list[str] = []
    t_start = time.perf_counter()
    done_count = 0

    with out_path.open(mode, encoding="utf-8") as fh:
        for idx, name in enumerate(todo, start=1):
            img = C.imread_safe(C.IMAGES_DIR / name)
            if img is None:
                errors.append(name)
                rec = {"name": name, "boxes": [], "scores": [], "error": "decode"}
            else:
                res = det.predict(img)
                rec = {
                    "name": name,
                    "boxes": [[round(float(v), 1) for v in b] for b in res["boxes"]],
                    "scores": [round(float(s), 4) for s in res["scores"]],
                    "ms": round(float(res["ms"]), 1),
                }
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            done_count += 1

            if idx % 100 == 0 or idx == len(todo):
                fh.flush()
                elapsed = time.perf_counter() - t_start
                rate = idx / elapsed if elapsed else 0
                eta = (len(todo) - idx) / rate if rate else 0
                print(f"  [{idx:>4}/{len(todo)}] {rate:5.1f} 张/s  "
                      f"已用 {elapsed / 60:5.1f} 分  预计剩余 {eta / 60:5.1f} 分")

    elapsed = time.perf_counter() - t_start
    print(f"\n  本次完成    {done_count} 张，耗时 {elapsed / 60:.1f} 分钟")
    if errors:
        print(f"  [WARN] 解码失败 {len(errors)} 张: {errors[:5]}")

    # 统计产出
    n_lines = sum(1 for _ in out_path.open("r", encoding="utf-8"))
    n_boxes = 0
    with out_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                n_boxes += len(json.loads(line)["boxes"])
    print(f"  pred.jsonl  {n_lines} 行 / {n_boxes} 个预测框")

    expected = len(names)
    ok = (n_lines >= expected)
    print(f"\n  -> {'T3 完成' if ok else 'T3 未完成（行数不足）'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
