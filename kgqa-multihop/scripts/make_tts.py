"""用微软 Edge 神经语音生成旁白（不依赖 pip 安装）。

做法：直接下载 edge-tts 的 wheel 解压到 .pylibs，再调用其 API。
产出：
    video/audio/slide_N.mp3      逐页旁白
    video/audio/durations.json   每页时长
    video/字幕_精确.srt           带真实时间轴的字幕（全局）
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBS = ROOT / ".pylibs"
DL = ROOT / ".pylibs_dl"
AUDIO = ROOT / "video" / "audio"
NARRATION = ROOT / "video" / "narration.json"
SRT = ROOT / "video" / "字幕_精确.srt"

PKG = "edge-tts"
MIRRORS = [
    "https://mirrors.cloud.tencent.com/pypi/simple",
    "https://repo.huaweicloud.com/repository/pypi/simple",
    "https://pypi.org/simple",
]
VOICE = "zh-CN-XiaoxiaoNeural"   # 也可换 zh-CN-YunxiNeural（男声）
RATE = "+3%"


def ensure_package() -> None:
    if (LIBS / "edge_tts").is_dir():
        return
    DL.mkdir(parents=True, exist_ok=True)
    LIBS.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0"}

    link = None
    # 首选 PyPI 的 JSON 接口，能拿到最新版
    try:
        meta = json.loads(
            urllib.request.urlopen(
                urllib.request.Request("https://pypi.org/pypi/edge-tts/json", headers=headers),
                timeout=20,
            ).read()
        )
        ver = meta["info"]["version"]
        for f in meta["releases"][ver]:
            if f["filename"].endswith("-py3-none-any.whl"):
                link = f["url"]
                break
        print(f"PyPI 最新版 {ver}")
    except Exception as e:  # noqa: BLE001
        print(f"  JSON 接口失败: {e}")

    if link is None:
        for base in MIRRORS:
            try:
                url = f"{base}/{PKG}/"
                html = urllib.request.urlopen(
                    urllib.request.Request(url, headers=headers), timeout=20
                ).read().decode("utf-8", "ignore")
                cands = re.findall(r'href="([^"]*edge_tts-[^"#]*py3-none-any\.whl[^"#]*)"', html)
                if cands:
                    link = cands[-1]
                    break
            except Exception as e:  # noqa: BLE001
                print(f"  镜像失败 {base}: {e}")
    if link is None:
        raise RuntimeError("找不到 wheel")

    whl = DL / Path(link).name
    if not whl.exists():
        print(f"下载 {link}")
        urllib.request.urlretrieve(link, whl)
    with zipfile.ZipFile(whl) as z:
        z.extractall(LIBS)
    print(f"已解压到 {LIBS}")


def fmt(t: float) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}".replace(".", ",")


def mp3_seconds(path: Path) -> float:
    """edge-tts 输出为 24kHz / 48kbps 单声道 CBR MP3，按码率反推时长。"""
    size = path.stat().st_size
    data = path.read_bytes()[:10]
    if data[:3] == b"ID3":
        tag = ((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14) | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F)
        size -= 10 + tag
    return round(size / 6000.0, 2)  # 48000 bit/s ÷ 8


async def synth_one(text: str, out: Path) -> tuple[float, list[dict]]:
    import edge_tts

    comm = edge_tts.Communicate(text, VOICE, rate=RATE)
    words: list[dict] = []
    with out.open("wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                off = chunk["offset"] / 1e7 if "offset" in chunk else 0
                words.append({"text": chunk.get("text", ""), "offset": off})
    dur = mp3_seconds(out)
    return dur, words


async def main() -> int:
    ensure_package()
    sys.path.insert(0, str(LIBS))
    import edge_tts  # noqa: F401

    AUDIO.mkdir(parents=True, exist_ok=True)
    data = json.loads(NARRATION.read_text(encoding="utf-8"))

    durations = []
    srt_lines = []
    t0 = 0.0
    for s in data["slides"]:
        out = AUDIO / f"slide_{s['n']}.mp3"
        dur, words = await synth_one(s["text"], out)
        durations.append({"n": s["n"], "seconds": round(dur, 2), "chars": len(s["text"])})
        print(f"  slide {s['n']}: {dur:5.2f}s  {out.stat().st_size // 1024:>4} KB")

        srt_lines += [str(s["n"]), f"{fmt(t0)} --> {fmt(t0 + dur)}", s["text"], ""]
        t0 += dur + 0.45

    total = t0 - 0.45
    (AUDIO / "durations.json").write_text(
        json.dumps({"voice": VOICE, "rate": RATE, "total": round(total, 2),
                    "slides": durations}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    SRT.write_text("\n".join(srt_lines), encoding="utf-8")

    print(f"\n总时长 {total:.1f}s（{total/60:.2f} 分钟）")
    print(f"字幕 {SRT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
