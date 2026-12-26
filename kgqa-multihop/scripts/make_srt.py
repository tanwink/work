"""按讲稿生成 SRT 字幕（时长按中文语速估算，剪映里可微调）。"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "video" / "narration.json"
OUT = ROOT / "video" / "字幕_参考.srt"

CHARS_PER_SEC = 4.3  # 中文配音语速
GAP = 0.4            # 页间停顿


def fmt(t: float) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}".replace(".", ",")


def main() -> int:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    t = 0.0
    lines = []
    rows = []
    for i, s in enumerate(data["slides"], 1):
        dur = max(3.0, round(len(s["text"]) / CHARS_PER_SEC, 1))
        start, end = t, t + dur
        lines += [str(i), f"{fmt(start)} --> {fmt(end)}", s["text"], ""]
        rows.append((s["n"], round(start, 1), round(end, 1), dur, len(s["text"])))
        t = end + GAP

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{'页':<4}{'开始':>7}{'结束':>8}{'时长':>7}{'字数':>6}")
    for n, a, b, d, c in rows:
        print(f"{n:<4}{a:>7.1f}{b:>8.1f}{d:>7.1f}{c:>6}")
    print(f"\n总时长 {t - GAP:.1f} 秒（约 {(t - GAP) / 60:.1f} 分钟）")
    print(f"写入 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
