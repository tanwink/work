"""下载原始医疗知识图谱到 data/raw/（支持断点续传）。

用法:
    python scripts/fetch_raw.py            # 下载 / 续传 / 校验
    python scripts/fetch_raw.py --force    # 丢弃已有分片，重新下载

数据源: QASystemOnMedicalKG (liuhuanyong), 公开中文医疗知识图谱,
       每行 JSON 为一个疾病实体, 含 symptoms/drugs/complications/dept/check 等字段。

实现要点:
- 服务端支持 Range 时从 .part 已有字节处续传，网络中断不清空进度；
- 单次读取超时后自动重连续传，最多 20 轮；
- 全部完成后才把 .part 改名为正式文件。
"""

from __future__ import annotations

import argparse
import hashlib
import socket
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "medical.json"
TMP = RAW.with_suffix(".part")

_GH = "https://raw.githubusercontent.com/liuhuanyong/QASystemOnMedicalKG/master/data/medical.json"
# 实测速度：gh-proxy 412 KB/s > ghfast 349 KB/s > ghproxy.net 27 KB/s
URLS = [
    f"https://gh-proxy.com/{_GH}",
    f"https://ghfast.top/{_GH}",
    f"https://ghproxy.net/{_GH}",
    _GH,
]
EXPECTED_MIN_BYTES = 30 * 1024 * 1024
EXPECTED_MAX_BYTES = 60 * 1024 * 1024
CHUNK = 256 * 1024
MAX_ROUNDS = 20
READ_TIMEOUT = 45


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def size_of(p: Path) -> int:
    return p.stat().st_size if p.exists() else 0


def fetch_once(url: str) -> bool:
    """从当前 .part 大小处续传一次；返回是否已完整。"""
    have = size_of(TMP)
    headers = {"User-Agent": "kgqa-search/0.1"}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=READ_TIMEOUT)
    except Exception as e:  # noqa: BLE001
        print(f"\n  [连接失败] {type(e).__name__}: {e}", flush=True)
        return False

    with resp:
        status = resp.status
        if status == 206:
            total = have + int(resp.headers.get("Content-Length") or 0)
            mode = "ab"
            print(f"\n  [续传] 从 {have/1048576:.1f} MB / {total/1048576:.1f} MB", flush=True)
        else:
            # 服务端不支持 Range，从头写
            have, total, mode = 0, int(resp.headers.get("Content-Length") or 0), "wb"
            print(f"\n  [新传] 0 / {total/1048576:.1f} MB" if total else "\n  [新传]", flush=True)

        t0 = time.time()
        got = have
        last = 0.0
        try:
            with TMP.open(mode) as f:
                while True:
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    now = time.time()
                    if now - last > 1.0:
                        last = now
                        speed = (got - have) / max(now - t0, 1e-9) / 1048576
                        if total:
                            print(
                                f"\r  {100.0*got/total:5.1f}%  {got/1048576:6.1f}/{total/1048576:.1f} MB  {speed:.1f} MB/s",
                                end="",
                                flush=True,
                            )
                        else:
                            print(f"\r  {got/1048576:6.1f} MB  {speed:.1f} MB/s", end="", flush=True)
        except (TimeoutError, socket.timeout, ConnectionError, OSError) as e:
            print(f"\n  [中断] {type(e).__name__}: {e} 已保存 {size_of(TMP)/1048576:.1f} MB", flush=True)
            return False

    if total and got < total:
        print(f"\n  [不完整] {got}/{total} 字节", flush=True)
        return False
    print(f"\n  [本轮完成] {size_of(TMP)/1048576:.1f} MB, 耗时 {time.time()-t0:.1f}s", flush=True)
    return True


def run(url: str) -> bool:
    for rnd in range(1, MAX_ROUNDS + 1):
        print(f"  第 {rnd} 轮 ...", end="", flush=True)
        if fetch_once(url):
            return True
        time.sleep(1.5)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    RAW.parent.mkdir(parents=True, exist_ok=True)

    if RAW.exists() and not args.force and RAW.stat().st_size >= EXPECTED_MIN_BYTES:
        print(f"[跳过] 已存在 {RAW} ({RAW.stat().st_size/1048576:.1f} MB)")
        print(f"sha256 = {sha256_of(RAW)}")
        return 0

    if args.force and TMP.exists():
        TMP.unlink()
        print("[force] 已删除旧分片")

    for i, url in enumerate(URLS, 1):
        print(f"[镜像 {i}/{len(URLS)}] {url[:60]}...", flush=True)
        if run(url):
            size = size_of(TMP)
            if not (EXPECTED_MIN_BYTES <= size <= EXPECTED_MAX_BYTES):
                print(f"[错误] 文件大小异常: {size} 字节", flush=True)
                TMP.unlink()
                continue
            TMP.replace(RAW)
            print(f"[完成] {RAW}")
            print(f"sha256 = {sha256_of(RAW)}")
            return 0
        print(f"  镜像 {i} 放弃, 保留 {size_of(TMP)/1048576:.1f} MB 分片", flush=True)

    print("[错误] 所有镜像均失败；再次运行本脚本可继续续传")
    return 1


if __name__ == "__main__":
    sys.exit(main())
