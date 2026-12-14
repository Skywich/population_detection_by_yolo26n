#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T2 标注解析与统一

把 WIDERFace 官方标注（``wider_face_val_bbx_gt.txt``）解析成统一格式，
并做完整性校验；同时导出 YOLO 格式供 T8 交叉验证使用。

产出：
  Test/data/prepared/gt.json     统一 GT（含 6 个属性）
  Test/data/prepared/meta.json   数据集校验信息
  Test/data/prepared/yolo/       YOLO 格式（labels + data.yaml）

用法：
  .\\.venv\\Scripts\\python.exe Test\\scripts\\prepare_widerface.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

# 校验基准：
#   图片张数 3226 与官方一致；
#   人脸数按**标注文件自身**统计为 39708（各图片计数行之和 == 框行数 == 39708，
#   三重交叉核对一致）。论文/多数资料引用的 39726 与本文件不符，差 18 张，
#   以实际标注文件为准。
EXPECT_IMAGES = 3226
EXPECT_FACES = 39708


def main() -> int:
    print("=" * 68)
    print(" T2 标注解析与统一")
    print("=" * 68)

    if not C.SPLIT_FILE.is_file():
        print(f"[FAIL] 找不到标注文件: {C.SPLIT_FILE}")
        return 1
    if not C.IMAGES_DIR.is_dir():
        print(f"[FAIL] 找不到图片目录: {C.IMAGES_DIR}")
        return 1

    print(f"  标注文件    {C.SPLIT_FILE}")
    print(f"  图片目录    {C.IMAGES_DIR}")

    gt = C.load_gt()
    n_images = len(gt)
    n_faces = int(sum(len(v["boxes"]) for v in gt.values()))
    print(f"  解析结果    {n_images} 张图 / {n_faces} 张人脸")

    # --- 校验 1：张数与脸数 ---
    ok_count = (n_images == EXPECT_IMAGES)
    ok_faces = (n_faces == EXPECT_FACES)
    print(f"  校验 张数   {n_images} / 期望 {EXPECT_IMAGES}  {'OK' if ok_count else 'FAIL'}")
    print(f"  校验 脸数   {n_faces} / 期望 {EXPECT_FACES}  {'OK' if ok_faces else 'FAIL'}")

    # --- 校验 2：每张图都能找到文件，且没有多余的图 ---
    missing = []
    for name in gt:
        if not (C.IMAGES_DIR / name).is_file():
            missing.append(name)
    on_disk = {p.relative_to(C.IMAGES_DIR).as_posix()
               for p in C.IMAGES_DIR.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    extra = sorted(on_disk - set(gt))
    print(f"  校验 缺图   {len(missing)} 张  {'OK' if not missing else 'FAIL'}")
    print(f"  校验 多图   {len(extra)} 张  {'OK' if not extra else 'WARN'}")
    if missing[:3]:
        print(f"    缺图示例: {missing[:3]}")
    if extra[:3]:
        print(f"    多图示例: {extra[:3]}")

    # --- 校验 3：坐标合法性 ---
    bad_box = 0
    for v in gt.values():
        b = v["boxes"]
        if len(b) == 0:
            continue
        if np.any(b[:, 2] <= b[:, 0]) or np.any(b[:, 3] <= b[:, 1]):
            bad_box += 1
    print(f"  校验 退化框 {bad_box} 张图含非法框  {'OK' if bad_box == 0 else 'WARN'}")

    # --- 属性分布，确认属性列解析正确 ---
    attrs = np.concatenate([v["attrs"] for v in gt.values()], axis=0)
    print("\n  属性分布（用于确认标注列解析无误）:")
    for idx, key in enumerate(C.ATTRS):
        vals, counts = np.unique(attrs[:, idx], return_counts=True)
        dist = ", ".join(f"{int(v)}={int(c)}" for v, c in zip(vals, counts))
        print(f"    {key:<13} {dist}")

    # --- 抽样叠框校验（T2 要求的肉眼确认） ---
    sample_dir = C.RESULTS / "gt_check"
    sample_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(gt)[:5]
    for name in names:
        img = C.imread_safe(C.IMAGES_DIR / name)
        if img is None:
            print(f"  [WARN] 读不到图: {name}")
            continue
        for x1, y1, x2, y2 in gt[name]["boxes"]:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
        out = sample_dir / Path(name).name
        C.imwrite_safe(out, img)
    print(f"\n  叠框抽样     {len(names)} 张 -> {sample_dir}")

    # --- 写出 gt.json / meta.json ---
    C.write_json(C.GT_JSON, C.gt_to_json(gt))
    meta = {
        "source": "WIDER FACE val",
        "split_file": C.SPLIT_FILE.name,
        "images_dir": str(C.IMAGES_DIR.relative_to(C.PROJECT_ROOT)),
        "num_images": n_images,
        "num_faces": n_faces,
        "expect_images": EXPECT_IMAGES,
        "expect_faces": EXPECT_FACES,
        "missing_images": len(missing),
        "extra_images": len(extra),
        "attribute_totals": {
            key: {str(int(v)): int(c) for v, c in
                  zip(*np.unique(attrs[:, i], return_counts=True))}
            for i, key in enumerate(C.ATTRS)
        },
        "checks": {
            "image_count_ok": ok_count,
            "face_count_ok": ok_faces,
            "missing_ok": len(missing) == 0,
        },
    }
    C.write_json(C.META_JSON, meta)
    print(f"  GT          {C.GT_JSON}")
    print(f"  元信息      {C.META_JSON}")

    # --- 导出 YOLO 格式（供 T8 交叉验证） ---
    yolo = C.PREPARED / "yolo"
    (yolo / "labels").mkdir(parents=True, exist_ok=True)
    (yolo / "images").mkdir(parents=True, exist_ok=True)
    for name, v in gt.items():
        img = C.imread_safe(C.IMAGES_DIR / name)
        if img is None:
            continue
        h_img, w_img = img.shape[:2]
        lines = []
        for box in v["boxes"]:
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2 / w_img
            cy = (y1 + y2) / 2 / h_img
            bw = (x2 - x1) / w_img
            bh = (y2 - y1) / h_img
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        label_path = yolo / "labels" / (Path(name).stem + ".txt")
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    yaml_text = (
        "path: {}\n"
        "train: images\n"
        "val: images\n"
        "names:\n"
        "  0: face\n"
    ).format(yolo.as_posix())
    (yolo / "data.yaml").write_text(yaml_text, encoding="utf-8")
    # ultralytics 需要 images/ 下有图；用软链接在 Windows 上不稳，这里改为写路径清单
    (yolo / "images.txt").write_text(
        "\n".join(sorted(str(C.IMAGES_DIR / n) for n in gt)), encoding="utf-8")
    print(f"  YOLO 格式   {yolo}  （labels 已导出；images 用 images.txt 指向原目录）")

    ok = ok_count and ok_faces and not missing
    print(f"\n  -> {'T2 通过' if ok else 'T2 存在问题，见上方 FAIL/WARN'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
