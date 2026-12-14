#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T0.5 离线加固 —— 统一关闭外网依赖与匿名遥测

本项目运行在「不能直连 GitHub」的环境，模型权重已在本地
（``model/yolo26n-face.pt``），因此运行期不需要任何在线能力。
本模块把所有相关开关集中到一处，避免每个脚本各写一遍。

用法：**必须在 import ultralytics / gradio 之前**执行::

    import offline_env              # import 即生效（模块级 apply）
    from ultralytics import YOLO    # 之后才导入

自检（打印实际生效值）::

    python src/offline_env.py

开关依据（本机实测版本：ultralytics 8.4.228 / gradio 6.33.0）：

* ``YOLO_OFFLINE``
    ultralytics 的 ``utils/__init__.py`` 中 ``is_online()`` 一进入就检查
    ``env_bool("YOLO_OFFLINE")``，为真则直接返回 False；模块级
    ``ONLINE = is_online()`` 随之变 False。``utils/events.py`` 的
    ``Events.enabled`` 依赖 ``ONLINE``，因此匿名使用统计不会发送；
    ``utils/checks.py`` 的版本检查同样被 ``ONLINE`` 挡住。
    取值按 ``env_bool`` 规则解析："1"/"true"/"yes"/"on"/"y"/"t"（忽略大小写）。

* ``GRADIO_ANALYTICS_ENABLED``
    gradio 的 ``analytics.py`` 判断为 ``os.getenv("GRADIO_ANALYTICS_ENABLED",
    "True") == "True"``，即**只有**字符串 "True" 才开启上报，故设为 "False"。

* ``HF_HUB_DISABLE_TELEMETRY``
    gradio 依赖 huggingface_hub；本模块不使用其下载/上传能力，这里只关掉
    它自己的遥测，不影响功能。

注意：加载本地 ``.pt`` 本身不触发任何下载；ultralytics 仅在权重缺失时
才会走 ``attempt_download_asset``。真正需要联网的只剩「绘图时的 Arial 字体
下载」与「版本检查」，前者本项目用自绘 + 系统字库规避（见 todolist T2.1）。
"""

from __future__ import annotations

import os

__all__ = ["OFFLINE_ENV", "apply", "verify", "describe"]

# ---------------------------------------------------------------------------
# 需要设置的开关。值统一用字符串（环境变量只能是字符串）。
# ---------------------------------------------------------------------------
OFFLINE_ENV: dict[str, str] = {
    # ultralytics：关闭联网判定 -> 版本检查、匿名统计全部跳过
    "YOLO_OFFLINE": "True",
    # gradio：仅当值为 "True" 才上报
    "GRADIO_ANALYTICS_ENABLED": "False",
    # huggingface_hub：不发遥测（gradio 的间接依赖）
    "HF_HUB_DISABLE_TELEMETRY": "1",
}

# ultralytics 的 env_bool 认可的真值集合
_TRUTHY = {"1", "true", "yes", "on", "y", "t"}


def _truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _TRUTHY


def apply(env: dict[str, str] | None = None) -> dict[str, str]:
    """幂等地写入环境变量（对应 todolist 里要求的 ``setdefault`` 语义）。

    已存在的变量**不覆盖**，避免把用户/系统刻意设置的值改掉。

    Args:
        env: 要写入的键值对，默认使用 :data:`OFFLINE_ENV`。

    Returns:
        本次实际由本函数写入的键值对（已存在的不会出现在结果里）。
    """
    applied: dict[str, str] = {}
    for key, value in (env or OFFLINE_ENV).items():
        if key not in os.environ:
            os.environ[key] = value
            applied[key] = value
    return applied


def verify() -> tuple[bool, list[tuple[str, str, str, str]]]:
    """检查开关的**实际生效值**，而不是我们"以为"设置的值。

    Returns:
        (是否全部通过, [(变量名, 当前值, 状态, 说明), ...])
    """
    rows: list[tuple[str, str, str, str]] = []
    all_ok = True

    # YOLO_OFFLINE：为真值才算关闭了 ultralytics 的联网能力
    val = os.environ.get("YOLO_OFFLINE")
    good = _truthy(val)
    all_ok &= good
    rows.append(("YOLO_OFFLINE", str(val), " OK " if good else "FAIL",
                 "为真值时 is_online() 直接返回 False"))

    # GRADIO_ANALYTICS_ENABLED：只要不等于字符串 "True" 就关闭上报
    val = os.environ.get("GRADIO_ANALYTICS_ENABLED")
    good = val is not None and val.strip() != "True"
    all_ok &= good
    rows.append(("GRADIO_ANALYTICS_ENABLED", str(val), " OK " if good else "FAIL",
                 'gradio 仅在值为字符串 "True" 时上报'))

    # HF_HUB_DISABLE_TELEMETRY：非必需，仅记录
    val = os.environ.get("HF_HUB_DISABLE_TELEMETRY")
    good = _truthy(val)
    rows.append(("HF_HUB_DISABLE_TELEMETRY", str(val), " OK " if good else "WARN",
                 "仅关闭 huggingface_hub 遥测，不影响功能"))

    return all_ok, rows


def describe(applied: dict[str, str] | None = None) -> str:
    """返回一段可直接 print 的多行文本，供其它脚本复用。"""
    lines = ["离线开关 (T0.5)"]
    if applied is not None:
        lines.append(f"  本次写入: {applied if applied else '(无，均已存在)'}")
    ok, rows = verify()
    for name, value, status, note in rows:
        lines.append(f"  {name:<28}{value:<10}[{status}]  {note}")
    lines.append(f"  结论: {'全部生效' if ok else '有未生效项，请检查'}")
    return "\n".join(lines)


# 模块级生效：`import offline_env` 即可，无需再调用 apply()
_applied = apply()


if __name__ == "__main__":  # pragma: no cover
    print("=" * 68)
    print(" T0.5 离线加固自检")
    print("=" * 68)
    print(describe(_applied))
    print("-" * 68)
    print("提示：本模块必须在 import ultralytics / gradio 之前导入。")
    raise SystemExit(0 if verify()[0] else 1)
