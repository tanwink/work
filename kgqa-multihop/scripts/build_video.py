"""用 ffmpeg 合成讲解视频：图片 + 配音 + 烧录字幕。

产物：video/课程汇报_2分钟.mp4
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "video"
FF = ROOT / ".tools" / "ffmpeg.exe"
SLIDES = VIDEO / "slides"
AUDIO = VIDEO / "audio"
SRT = VIDEO / "字幕_精确.srt"
TMP = VIDEO / ".build"
OUT = VIDEO / "课程汇报_2分钟.mp4"
GAP = 0.45


def run(args: list[str]) -> None:
    proc = subprocess.run(args, cwd=VIDEO, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        print("FFMPEG 失败:")
        print((proc.stderr or "")[-1500:])
        raise SystemExit(1)


def main() -> int:
    if not FF.exists():
        print("缺少 ffmpeg.exe，先运行 scripts/get_ffmpeg.py")
        return 1
    TMP.mkdir(parents=True, exist_ok=True)

    durations = json.loads((AUDIO / "durations.json").read_text(encoding="utf-8"))["slides"]
    segs = []
    for item in durations:
        n = item["n"]
        dur = item["seconds"] + GAP
        seg = TMP / f"seg_{n}.mp4"
        if seg.exists() and seg.stat().st_size > 0:
            print(f"  复用第 {n} 段")
            segs.append(seg)
            continue
        print(f"  合成第 {n} 段：{dur:.2f}s")
        run([
            str(FF), "-y", "-loop", "1", "-framerate", "30",
            "-i", f"slides/slide_{n}.png",
            "-i", f"audio/slide_{n}.mp3",
            "-vf", "scale=1920:1080,setsar=1,format=yuv420p",
            "-af", f"apad=pad_dur={GAP}",
            "-t", f"{dur:.2f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-shortest", str(seg),
        ])
        segs.append(seg)

    list_file = TMP / "list.txt"
    list_file.write_text("".join(f"file '{s.as_posix()}'\n" for s in segs), encoding="utf-8")

    joined = TMP / "joined.mp4"
    print("  拼接中…")
    run([str(FF), "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(joined)])

    # 字幕烧录（放在工作目录下，用相对路径避开 libass 的盘符解析问题）
    shutil.copy(SRT, VIDEO / "subs_burn.srt")
    style = (
        "FontName=Microsoft YaHei,FontSize=8,PrimaryColour=&H00FFFFFF,"
        "BorderStyle=3,OutlineColour=&H8C000000,Outline=2,Shadow=0,MarginV=8"
    )
    print("  烧录字幕…")
    run([
        str(FF), "-y", "-i", str(joined),
        "-vf", f"subtitles=subs_burn.srt:force_style='{style}'",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-c:a", "copy", str(OUT),
    ])

    size = OUT.stat().st_size / 1024 / 1024
    print(f"\n完成：{OUT}  ({size:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
