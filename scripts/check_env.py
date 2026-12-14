#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T0.4 环境自检脚本

一次性核对本项目所需的全部环境要素，避免在写业务代码时被环境问题卡住。

检查项（对应 todolist.md T0.4）：
  1. 运行环境   python 版本 / 解释器路径 / 是否 venv / 操作系统 / CPU 型号 / 内存
  2. 依赖       torch(含线程数) / ultralytics / gradio / opencv / numpy / pillow
  3. 模型       yolo26n-face.pt 是否存在、能否加载、task / 类别 / 参数量
  4. 推理       自带 warmup，报告"预热后"的单帧耗时（中位数/最小/最大）与检出数
  5. 结论       统计 pass / warn / fail，有 fail 时以退出码 1 结束

用法：
    .\\.venv\\Scripts\\python.exe scripts\\check_env.py
    .\\.venv\\Scripts\\python.exe scripts\\check_env.py --imgsz 960
    .\\.venv\\Scripts\\python.exe scripts\\check_env.py --image ..\\yolo-face\\examples\\face.jpg

注意：
  - 本方案为纯 CPU 推理，因此**不检查 torch.cuda**（见 todolist.md T0.4）。
  - 顶部设置 YOLO_OFFLINE，避免 ultralytics 在无外网环境下卡在联网检查。
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import statistics
import sys
import time
from pathlib import Path

# ----------------------------------------------------------------------------
# 离线加固（T0.5）：必须在 import ultralytics / gradio 之前设置
# ----------------------------------------------------------------------------
os.environ.setdefault("YOLO_OFFLINE", "True")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

# 路径约定：scripts/check_env.py -> 项目根目录
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model" / "yolo26n-face.pt"

# 与 detector.py 的 RECOMMENDED_* 保持一致（T1.3 基准结论）。
# 这里不 import detector，避免检查脚本因 detector 的依赖问题而崩掉。
BENCH_THREADS = 8       # torch.set_num_threads 最优值
BENCH_IMGSZ = 416       # 摄像头默认值（图片页用 960）

WIDTH = 16          # 标签列宽（用 ASCII 标签保证对齐）
LINE = "=" * 68

# 统计
_fails: list[str] = []
_warns: list[str] = []
_passes: list[str] = []


# ----------------------------------------------------------------------------
# 输出与记账
# ----------------------------------------------------------------------------
def head(step: str, title: str) -> None:
    print(f"\n{LINE}\n [{step}] {title}\n{LINE}")


def row(label: str, value: str, status: str = "") -> None:
    """打印一行 '标签  值  [状态]'。标签保持 ASCII 以确保列对齐。"""
    tail = f"[{status}]" if status else ""
    print(f"  {label:<{WIDTH}}{value:<34}{tail}")


def record(kind: str, name: str, detail: str = "") -> None:
    if kind == "fail":
        _fails.append(f"{name}: {detail}" if detail else name)
    elif kind == "warn":
        _warns.append(f"{name}: {detail}" if detail else name)
    else:
        _passes.append(name)


def ok(label: str, value: str, name: str = "") -> None:
    row(label, value, " OK ")
    record("pass", name or label)


def warn(label: str, value: str, name: str = "", detail: str = "") -> None:
    row(label, value, "WARN")
    record("warn", name or label, detail)


def fail(label: str, value: str, name: str = "", detail: str = "") -> None:
    row(label, value, "FAIL")
    record("fail", name or label, detail)


def human_mb(num_bytes: float) -> str:
    return f"{num_bytes / 1024 / 1024:.1f} MB"


# ----------------------------------------------------------------------------
# 1. 运行环境
# ----------------------------------------------------------------------------
def check_runtime() -> None:
    head("1/5", "运行环境")

    py_ver = f"{platform.python_version()} ({platform.architecture()[0]})"
    row("python", py_ver)

    is_venv = sys.prefix != sys.base_prefix
    row("exe", sys.executable)
    if is_venv:
        ok("is_venv", f"True  ({Path(sys.prefix).name})")
    else:
        fail("is_venv", "False  当前不是虚拟环境！", "venv",
             "请用 .\\.venv\\Scripts\\python.exe 运行本脚本")

    row("os", f"{platform.system()} {platform.release()}")

    # CPU 型号：Windows 下 platform.processor() 通常返回 "Intel64 Family 6 Model 197 ..."
    cpu = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown")
    row("cpu", cpu.split(",")[0].strip())      # 型号较长，单独一行不占状态列
    record("pass", "cpu")

    # 逻辑核 / 物理核 / 内存（psutil 随 ultralytics 安装，缺失则降级处理）
    try:
        import psutil

        logical = psutil.cpu_count(logical=True)
        physical = psutil.cpu_count(logical=False)
        ram_gb = psutil.virtual_memory().total / 1024**3
        cores_txt = f"{logical} logical"
        if physical:
            cores_txt += f" / {physical} physical"
        row("cores", cores_txt)
        row("ram", f"{ram_gb:.1f} GB")
    except Exception as exc:                                    # pragma: no cover
        warn("psutil", f"不可用 ({exc.__class__.__name__})", "psutil")

    # T1.3 实测：14 线程（拉满）反而比 8 线程慢 15%，混合架构下 E 核会被调度到
    row("note", f"T1.3 结论: threads={BENCH_THREADS} 最优，不是越多越好")


# ----------------------------------------------------------------------------
# 2. 依赖
# ----------------------------------------------------------------------------
def get_version(mod) -> str:
    return str(getattr(mod, "__version__", "?"))


def check_deps() -> dict:
    """返回已成功导入的模块，供后续步骤复用。"""
    head("2/5", "依赖")
    mods: dict = {}

    # torch —— 本项目必须的推理后端
    try:
        import torch

        mods["torch"] = torch
        ver = torch.__version__
        if "+cpu" in ver:
            ok("torch", ver, "torch")
        else:
            # 不是致命错误，但和既定方案不符，记录一下
            warn("torch", ver, "torch", "预期为 +cpu 版本（本方案纯 CPU）")
        # 按 T1.3 结论设置线程数，保证与 detector / app 的测量条件一致
        before = torch.get_num_threads()
        if before != BENCH_THREADS:
            torch.set_num_threads(BENCH_THREADS)
        row("threads", f"{torch.get_num_threads()}  (T1.3 推荐, 原 {before})")
        record("pass", "torch.threads")
    except Exception as exc:
        fail("torch", f"导入失败: {exc.__class__.__name__}", "torch", str(exc))

    # ultralytics —— 推理框架
    try:
        import ultralytics

        mods["ultralytics"] = ultralytics
        ok("ultralytics", get_version(ultralytics), "ultralytics")
    except Exception as exc:
        fail("ultralytics", f"导入失败: {exc.__class__.__name__}", "ultralytics", str(exc))

    # gradio —— UI
    try:
        t0 = time.perf_counter()
        gradio = importlib.import_module("gradio")
        cost = time.perf_counter() - t0
        mods["gradio"] = gradio
        ok("gradio", f"{get_version(gradio)}  (import {cost:.1f}s)", "gradio")
    except Exception as exc:
        fail("gradio", f"导入失败: {exc.__class__.__name__}", "gradio",
             f"{exc}；确认用的是 .venv\\Scripts\\python.exe")

    # 图像处理
    for alias, name, required in (("opencv", "cv2", True),
                                  ("numpy", "numpy", True),
                                  ("pillow", "PIL", False)):
        try:
            mod = importlib.import_module(name)
            mods[name] = mod
            ok(alias, get_version(mod), alias)
        except Exception as exc:
            (fail if required else warn)(alias, f"导入失败: {exc.__class__.__name__}", alias, str(exc))

    return mods


# ----------------------------------------------------------------------------
# 3. 模型
# ----------------------------------------------------------------------------
def check_model(mods: dict):
    head("3/5", "模型")
    if not MODEL_PATH.exists():
        fail("path", "文件不存在", "model.path", MODEL_PATH.as_posix())
        return None

    size_mb = human_mb(MODEL_PATH.stat().st_size)
    ok("path", MODEL_PATH.name, "model.path")
    row("size", size_mb)

    if "ultralytics" not in mods:
        fail("load", "跳过（ultralytics 不可用）", "model.load")
        return None

    try:
        from ultralytics import YOLO

        t0 = time.perf_counter()
        model = YOLO(str(MODEL_PATH))
        load_s = time.perf_counter() - t0
    except Exception as exc:
        fail("load", f"失败: {exc.__class__.__name__}", "model.load", str(exc))
        return None

    ok("load", f"{load_s:.2f} s", "model.load")

    # task / 类别 / 参数量
    task = getattr(model, "task", "?")
    row("task", str(task))
    names = getattr(model, "names", {}) or {}
    row("names", str(names))

    try:
        params = sum(p.numel() for p in model.model.parameters()) / 1e6
        row("params", f"{params:.3f} M")
    except Exception:
        row("params", "?")

    # 本模型是 pose 任务，必须提醒后续绘制时关掉关键点（T1.2）
    if str(task).lower() == "pose":
        row("note", "pose 任务：绘制时必须关闭关键点（T1.2）")

    return model


# ----------------------------------------------------------------------------
# 4. 推理
# ----------------------------------------------------------------------------
def pick_image(explicit: str | None) -> tuple[object | None, str]:
    """返回 (图像, 描述)。找不到任何真实图片时返回 (None, 原因)。"""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates += [
        ROOT.parent / "yolo-face" / "examples" / "face.jpg",   # 兄弟目录的演示图
        ROOT / "assets" / "test.jpg",
        ROOT / "outputs" / "demo" / "test.jpg",
    ]
    for path in candidates:
        try:
            if path.is_file():
                return str(path), f"{path}  ({human_mb(path.stat().st_size)})"
        except OSError:
            continue
    return None, "未找到测试图片"


def check_inference(mods: dict, model, imgsz: int, image_arg: str | None,
                    warmup: int = 3, rounds: int = 5) -> None:
    head("4/5", "推理（预热后计时）")

    if model is None:
        fail("infer", "跳过（模型未加载）", "infer")
        return
    if "cv2" not in mods or "numpy" not in mods:
        fail("infer", "跳过（opencv/numpy 不可用）", "infer")
        return

    import cv2
    import numpy as np

    image_src, image_desc = pick_image(image_arg)
    if image_src is None:
        # 兜底：合成一张灰色图，保证脚本总能跑完（检出数为 0 属正常）
        frame = np.full((480, 640, 3), 114, dtype=np.uint8)
        row("image", "（无测试图，使用合成灰图 640x480）")
        warn("image", "合成图", "image", "未找到真实测试图，检出数无参考意义")
    else:
        frame = cv2.imread(image_src) if isinstance(image_src, str) else image_src
        if frame is None:
            frame = np.full((480, 640, 3), 114, dtype=np.uint8)
            warn("image", "读取失败，改用合成灰图", "image")
        else:
            h, w = frame.shape[:2]
            row("image", f"{Path(image_src).name}  ({w}x{h})")
            record("pass", "image")

    row("imgsz", str(imgsz))
    row("warmup", f"{warmup} 次")

    predict_kwargs = dict(imgsz=imgsz, conf=0.25, max_det=1000, verbose=False)

    # --- warmup：首次推理会明显偏慢（todolist 坑 1），必须先跑几遍 ---
    try:
        for _ in range(warmup):
            model(frame, **predict_kwargs)
    except Exception as exc:
        fail("warmup", f"失败: {exc.__class__.__name__}", "infer", str(exc))
        return

    # --- 正式计时 ---
    totals: list[float] = []
    stages: dict[str, list[float]] = {"pre": [], "infer": [], "post": []}
    faces = 0
    try:
        for _ in range(rounds):
            result = model(frame, **predict_kwargs)[0]
            speed = getattr(result, "speed", {}) or {}
            pre = float(speed.get("preprocess", 0.0))
            inf = float(speed.get("inference", 0.0))
            post = float(speed.get("postprocess", 0.0))
            totals.append(pre + inf + post)
            stages["pre"].append(pre)
            stages["infer"].append(inf)
            stages["post"].append(post)
            faces = len(result.boxes) if getattr(result, "boxes", None) is not None else 0
    except Exception as exc:
        fail("infer", f"失败: {exc.__class__.__name__}", "infer", str(exc))
        return

    med = statistics.median(totals)
    lo, hi = min(totals), max(totals)
    ok("median", f"{med:.1f} ms   ({1000 / med:.1f} FPS)", "infer")
    row("min / max", f"{lo:.1f} / {hi:.1f} ms")
    # 各阶段取中位数，避免出现"单次各段之和 ≠ 总耗时中位数"的观感矛盾
    p_med, i_med, o_med = (statistics.median(stages[k]) for k in ("pre", "infer", "post"))
    row("breakdown", f"pre {p_med:.1f} / infer {i_med:.1f} / post {o_med:.1f} ms")
    row("faces", str(faces))

    # 波动过大说明被测机器当时有其它负载，提醒重测
    if med > 0 and (hi - lo) / med > 0.5:
        warn("stability", f"波动 {((hi - lo) / med * 100):.0f}%", "stability",
             "机器可能有其它负载，建议空闲时重测（T1.3）")


# ----------------------------------------------------------------------------
# 5. 结论
# ----------------------------------------------------------------------------
def summary() -> int:
    head("5/5", "结论")
    print(f"  pass {len(_passes)}   warn {len(_warns)}   fail {len(_fails)}")

    if _warns:
        print("\n  警告：")
        for item in _warns:
            print(f"    - {item}")
    if _fails:
        print("\n  未通过：")
        for item in _fails:
            print(f"    - {item}")

    print()
    if _fails:
        print("  -> 环境未就绪，请先解决上面 [FAIL] 的项目，再继续 T1.1。")
        return 1

    print("  -> 环境就绪，T1.1~T1.3 已完成，可以开始 T1.4（边界情况）或 T2.1（绘制层）。")
    if _warns:
        print("     警告项不影响继续，但建议顺手看一眼。")
    return 0


# ----------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="YOLO 人脸检测项目 - 环境自检（todolist T0.4）")
    parser.add_argument("--imgsz", type=int, default=BENCH_IMGSZ,
                        help=f"推理尺寸，默认 {BENCH_IMGSZ}（T1.3 摄像头推荐值；图片页用 960）")
    parser.add_argument("--image", type=str, default=None,
                        help="自定义测试图片路径")
    parser.add_argument("--warmup", type=int, default=3, help="预热次数，默认 3")
    parser.add_argument("--rounds", type=int, default=5, help="计时次数，默认 5")
    args = parser.parse_args(argv)

    print(LINE)
    print(" YOLO 人脸检测 · 环境自检                      T0.4")
    print(LINE)
    print(f"  项目根目录  {ROOT}")
    print(f"  时间        {time.strftime('%Y-%m-%d %H:%M:%S')}")

    check_runtime()
    mods = check_deps()
    model = check_model(mods)
    check_inference(mods, model, args.imgsz, args.image, args.warmup, args.rounds)
    return summary()


if __name__ == "__main__":
    sys.exit(main())
