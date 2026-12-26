"""下载 imageio-ffmpeg 的 wheel 并解出 ffmpeg.exe（绕开 pip 的临时目录限制）。"""

from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / ".pylibs_dl"
OUT = ROOT / ".tools"
PKG = "imageio-ffmpeg"


def main() -> int:
    DL.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0"}
    meta = json.loads(
        urllib.request.urlopen(
            urllib.request.Request(f"https://pypi.org/pypi/{PKG}/json", headers=headers), timeout=30
        ).read()
    )
    ver = meta["info"]["version"]
    print(f"{PKG} {ver}")
    cand = [
        f["url"]
        for f in meta["releases"][ver]
        if f["filename"].endswith(".whl") and "win_amd64" in f["filename"]
    ]
    if not cand:
        print("没有找到 windows wheel")
        return 1
    whl = DL / Path(cand[0]).name
    if not whl.exists():
        print(f"下载 {cand[0]}")
        urllib.request.urlretrieve(cand[0], whl)
    with zipfile.ZipFile(whl) as z:
        for name in z.namelist():
            if name.endswith(".exe") and "ffmpeg" in name.lower():
                data = z.read(name)
                target = OUT / "ffmpeg.exe"
                target.write_bytes(data)
                print(f"已解出 {target}（{len(data) // 1024 // 1024} MB）")
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
