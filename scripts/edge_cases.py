#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T1.4 边界情况验证

对应 todolist.md T1.4 的四条：
  1. 无人脸图片      -> count=0，不崩
  2. 极多人脸(>300)  -> max_det=1000 生效，不截断
  3. 灰度 / RGBA / float / 超大图(4000px) -> 统一转 BGR 后再推理
  4. 摄像头断流      -> 循环能优雅退出而不是死循环

本文档同时给出 app.py(T3.3) 应当遵循的取帧循环范式：``_run_camera_loop``。
注意它只是**参考实现**，不是 T3.3 的界面代码。

用法：
    .\\.venv\\Scripts\\python.exe scripts\\edge_cases.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# --- T0.5 离线加固：必须在 import ultralytics 之前 ---
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import offline_env  # noqa: E402,F401  (import 即生效)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detector import DEFAULT_IMGSZ, FaceDetector  # noqa: E402

LINE = "=" * 68
_results: list[tuple[str, bool, str]] = []


# ---------------------------------------------------------------------------
# 输出与记账
# ---------------------------------------------------------------------------
def section(idx: str, title: str) -> None:
    print(f"\n{LINE}\n [{idx}] {title}\n{LINE}")


def kv(label: str, value: str) -> None:
    print(f"  {label:<18}{value}")


def record(name: str, ok: bool, detail: str = "") -> None:
    _results.append((name, ok, detail))
    tail = f"  ({detail})" if detail and not ok else ""
    print(f"  {'[ OK ]' if ok else '[FAIL]'} {name}{tail}")


def valid_out(out: dict, w: int, h: int) -> tuple[bool, str]:
    """检查 predict 返回值的自洽性，以及框是否落在图像范围内。"""
    boxes, scores, count = out["boxes"], out["scores"], out["count"]
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        return False, f"boxes.shape={boxes.shape}"
    if scores.ndim != 1:
        return False, f"scores.shape={scores.shape}"
    if not (len(boxes) == len(scores) == count):
        return False, f"count={count} len(boxes)={len(boxes)} len(scores)={len(scores)}"
    if boxes.dtype != np.float32 or scores.dtype != np.float32:
        return False, f"dtype={boxes.dtype}/{scores.dtype}"
    if count:
        pad = 1.0
        if boxes[:, 0].min() < -pad or boxes[:, 1].min() < -pad:
            return False, "存在负坐标"
        if boxes[:, 2].max() > w + pad or boxes[:, 3].max() > h + pad:
            return False, f"框越界 (max_x={boxes[:, 2].max():.0f} > w={w})"
    return True, ""


# ---------------------------------------------------------------------------
# 参考循环：app.py(T3.3) 断流时必须照此退出
# ---------------------------------------------------------------------------
def _run_camera_loop(cap, det: FaceDetector, limit: int = 300) -> int:
    """从 camera 取帧并检测，读完即退出；``limit`` 是防死循环的保险丝。

    Args:
        cap: 任意具有 ``read() -> (ok, frame)`` 与 ``release()`` 的对象。
        det: FaceDetector 实例。
        limit: 最多处理多少帧，避免意外死循环。

    Returns:
        实际处理的帧数。
    """
    frames = 0
    try:
        while frames < limit:
            ok, frame = cap.read()
            if not ok or frame is None:      # 断流 / 设备拔掉 / 读失败
                break
            try:
                det.predict(frame)
            except ValueError:
                break                        # 坏帧不该让整个循环崩掉
            frames += 1
    finally:
        cap.release()                        # 任何退出路径都要释放设备
    return frames


class _FlakyCap:
    """模拟"读若干帧后断流"的摄像头。"""

    def __init__(self, good_frames: int, size: tuple[int, int] = (320, 240)) -> None:
        self.good_frames = good_frames
        self.i = 0
        self.released = False
        self.size = size

    def read(self):
        if self.i < self.good_frames:
            self.i += 1
            return True, np.full((self.size[1], self.size[0], 3), 100, np.uint8)
        return False, None

    def release(self) -> None:
        self.released = True


# ---------------------------------------------------------------------------
# 用例 1：无人脸
# ---------------------------------------------------------------------------
def test_no_face(det: FaceDetector) -> None:
    section("1/4", "无人脸图片 -> count=0，不崩")

    flat = np.full((480, 640, 3), 127, dtype=np.uint8)
    out = det.predict(flat)
    ok, why = valid_out(out, 640, 480)
    record("纯色图不崩且 count=0", ok and out["count"] == 0, why or f"count={out['count']}")
    kv("耗时", f"{out['ms']:.1f} ms")

    # 竖直渐变，仍然没有人脸结构
    grad = np.tile(np.linspace(0, 255, 480, dtype=np.uint8)[:, None, None], (1, 640, 3))
    out = det.predict(grad)
    ok, why = valid_out(out, 640, 480)
    record("渐变图不崩且 count=0", ok and out["count"] == 0, why or f"count={out['count']}")

    # 真实的无人物照片（存在才测）
    for name in ("parking.jpg", "drone.jpg", "smartcity1.JPG"):
        path = ROOT.parent / "yolo-face" / "examples" / name
        if path.is_file():
            img = cv2.imread(str(path))
            if img is not None:
                h, w = img.shape[:2]
                out = det.predict(img)
                ok, why = valid_out(out, w, h)
                record(f"真实无人物照 {name} 不崩", ok,
                       why or f"{w}x{h} count={out['count']} {out['ms']:.1f}ms")
            break


# ---------------------------------------------------------------------------
# 用例 2：极多人脸
# ---------------------------------------------------------------------------
def test_crowd(det: FaceDetector, crowd: np.ndarray) -> None:
    section("2/4", "极多人脸(>300) -> max_det=1000 生效，不截断")
    h, w = crowd.shape[:2]
    kv("测试图", f"face.jpg ({w}x{h})")

    # 恢复到 T1.1 的默认 640 才能出 300+ 张脸
    det.imgsz = 640
    det.max_det = 1000
    det.warmup(2, frame=crowd)               # 换尺寸后重新预热，避免首帧偏慢
    full = det.predict(crowd)

    det.max_det = 300
    capped = det.predict(crowd)

    # 还原
    det.max_det = 1000
    det.imgsz = DEFAULT_IMGSZ

    kv("max_det=1000", f"count={full['count']}  ({full['ms']:.1f} ms)")
    kv("max_det=300", f"count={capped['count']}  ({capped['ms']:.1f} ms)")

    ok, why = valid_out(full, w, h)
    record("max_det=1000 检出 > 300 张", ok and full["count"] > 300,
           why or f"count={full['count']}")
    record("max_det=300 恰好截断到 300", capped["count"] == 300,
           f"count={capped['count']}（说明 max_det 确实生效）")
    record("不截断", full["count"] > capped["count"],
           f"{full['count']} > {capped['count']}")


# ---------------------------------------------------------------------------
# 用例 3：输入格式
# ---------------------------------------------------------------------------
def test_formats(det: FaceDetector, base: np.ndarray) -> None:
    section("3/4", "灰度 / RGBA / float / 超大图 -> 统一转 BGR")
    h, w = base.shape[:2]
    kv("基准", f"BGR {w}x{h}, imgsz={det.imgsz}")

    ref = det.predict(base)
    base_count = ref["count"]
    ok, why = valid_out(ref, w, h)
    record("BGR 基准", ok, why or f"count={base_count}")

    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    auto = det.predict(gray)                                  # 走 _as_bgr 自动转换
    manual = det.predict(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))   # 手动转好后直接喂
    ok, why = valid_out(auto, w, h)
    record(f"灰度 (H,W) 可推理 -> count={auto['count']}",
           ok and auto["count"] > 0, why or "检出 > 0")
    # 关键断言：内部转换的结果必须与"手动转成 3 通道"完全一致，才说明转换无损
    same = (auto["count"] == manual["count"]
            and (auto["count"] == 0 or np.allclose(auto["boxes"], manual["boxes"])))
    record("灰度自动转 BGR 与手动转 3 通道结果一致", same,
           f"auto={auto['count']} manual={manual['count']}")
    kv("说明", f"灰度丢色彩，count {base_count} -> {auto['count']}（模型特性，非缺陷）")

    rgba = cv2.cvtColor(base, cv2.COLOR_BGR2BGRA)
    out = det.predict(rgba)
    ok, why = valid_out(out, w, h)
    record(f"RGBA (H,W,4) -> count={out['count']}",
           ok and out["count"] == base_count,
           why or f"与基准差 {out['count'] - base_count}")

    flt = base.astype(np.float32) / 255.0
    out = det.predict(flt)
    ok, why = valid_out(out, w, h)
    record(f"float32 0~1 -> count={out['count']}",
           ok and out["count"] == base_count,
           why or f"与基准差 {out['count'] - base_count}")

    big = cv2.resize(base, (4000, int(4000 * h / w)), interpolation=cv2.INTER_CUBIC)
    bh, bw = big.shape[:2]
    t0 = time.perf_counter()
    out = det.predict(big)
    cost = (time.perf_counter() - t0) * 1000
    ok, why = valid_out(out, bw, bh)
    record(f"超大图 {bw}x{bh} -> count={out['count']}",
           ok and out["count"] > 0,
           why or f"耗时 {cost:.1f} ms")

    # 非法输入应当是"可捕获的异常"，而不是崩溃或挂死
    for label, bad, exc in (
        ("None", None, ValueError),
        ("空数组", np.zeros((0, 0, 3), np.uint8), ValueError),
        ("字符串", "not-an-image", TypeError),
        ("5 通道", np.zeros((64, 64, 5), np.uint8), ValueError),
    ):
        try:
            det.predict(bad)
            record(f"非法输入 {label} 应抛异常", False, "没有抛异常")
        except exc:
            record(f"非法输入 {label} -> {exc.__name__}", True)
        except Exception as e:                              # noqa: BLE001
            record(f"非法输入 {label} 应抛 {exc.__name__}", False, f"实际 {type(e).__name__}")


# ---------------------------------------------------------------------------
# 用例 4：摄像头断流
# ---------------------------------------------------------------------------
def test_stream(det: FaceDetector) -> None:
    section("4/4", "摄像头断流 -> 循环优雅退出，不死循环")

    # (a) 不存在的设备索引：open 失败，read 立即返回 False，不能挂住
    # 注意：OpenCV 会往 stderr 打一行
    #   "VIDEOIO(DSHOW): backend is generally available but can't be used to
    #    capture by index"
    # 这正是"设备不存在"的证据，属正常输出，不是脚本报错。
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(99, cv2.CAP_DSHOW)
    opened = cap.isOpened()
    frames = 0
    if not opened:
        ok, frame = cap.read()
        frames = 0 if not ok else 1
    cap.release()
    cost = time.perf_counter() - t0
    record(f"不存在的设备(索引 99) 不挂死 -> {cost:.2f}s",
           (not opened) and cost < 8.0,
           f"isOpened={opened} 耗时 {cost:.2f}s")
    record("不存在的设备 read() 立即返回 False", frames == 0,
           "设备意外打开" if opened else "")

    # (b) 不存在的视频文件
    t0 = time.perf_counter()
    vc = cv2.VideoCapture(str(ROOT / "outputs" / "__no_such_video__.mp4"))
    opened_f = vc.isOpened()
    ok_f, _ = vc.read()
    vc.release()
    cost_f = time.perf_counter() - t0
    record(f"不存在的视频文件 立即失败 -> {cost_f:.2f}s",
           (not opened_f) and (not ok_f) and cost_f < 8.0,
           f"isOpened={opened_f} read_ok={ok_f}")

    # (c) 中途断流：读 3 帧后设备失效，循环必须退出且释放设备
    cap = _FlakyCap(3)
    t0 = time.perf_counter()
    processed = _run_camera_loop(cap, det, limit=300)
    cost_c = time.perf_counter() - t0
    record(f"中途断流 处理 {processed} 帧后退出", processed == 3,
           f"实际 {processed} 帧")
    record("断流后 release() 被调用", cap.released is True)
    record(f"断流未触发死循环（{cost_c:.2f}s < 5s）", cost_c < 5.0, f"{cost_c:.2f}s")

    # (d) 设备一直失败（0 帧）
    cap0 = _FlakyCap(0)
    processed0 = _run_camera_loop(cap0, det)
    record("设备立即失效 -> 处理 0 帧并退出", processed0 == 0 and cap0.released is True)

    # (e) 坏帧进入 predict 必须是可捕获异常，而不是静默吞掉或崩溃
    try:
        det.predict(None)
        record("坏帧(None) 抛 ValueError 供循环捕获", False)
    except ValueError:
        record("坏帧(None) 抛 ValueError 供循环捕获", True)


# ---------------------------------------------------------------------------
def main() -> int:
    print(LINE)
    print(" T1.4 边界情况验证")
    print(LINE)

    crowd_path = ROOT.parent / "yolo-face" / "examples" / "face.jpg"
    crowd = cv2.imread(str(crowd_path)) if crowd_path.is_file() else None
    if crowd is None:
        print(f"! 找不到测试图 {crowd_path}，用例 2/3 将被跳过")
        crowd = np.full((480, 640, 3), 127, dtype=np.uint8)

    det = FaceDetector()
    det.warmup(3, frame=crowd)
    print(f"  模型        {det.weights.name}")
    print(f"  默认参数    imgsz={det.imgsz} conf={det.conf} iou={det.iou} max_det={det.max_det}")

    test_no_face(det)
    test_crowd(det, crowd)
    test_formats(det, crowd)
    test_stream(det)

    total = len(_results)
    failed = [r for r in _results if not r[1]]
    print(f"\n{LINE}\n 结论\n{LINE}")
    print(f"  用例 {total} 项   通过 {total - len(failed)}   失败 {len(failed)}")
    if failed:
        print("\n  未通过：")
        for name, _, detail in failed:
            print(f"    - {name}{'  ' + detail if detail else ''}")
        print("\n  -> T1.4 未全部通过，见上方 [FAIL]。")
        return 1
    print("\n  -> T1.4 全部通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
