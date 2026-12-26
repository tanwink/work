"""W1 一键流水线：下载 → 建图 → 生成问答 → 端到端校验 → 单元测试。

用法:
    python scripts/run_w1.py                 # 全流程
    python scripts/run_w1.py --skip-fetch    # 已有原始数据时
    python scripts/run_w1.py --anchors 500 --total 300   # 缩小规模快速验证
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(title: str, args: list[str]) -> None:
    print(f"\n{'='*70}\n>>> {title}\n{'='*70}")
    t0 = time.time()
    proc = subprocess.run([PY, *args], cwd=ROOT)
    dt = time.time() - t0
    if proc.returncode != 0:
        print(f"\n[失败] {title} 退出码 {proc.returncode}，耗时 {dt:.1f}s")
        raise SystemExit(proc.returncode)
    print(f"[完成] {title}  耗时 {dt:.1f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--anchors", type=int, default=700)
    ap.add_argument("--total", type=int, default=450)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()

    if not args.skip_fetch:
        run("1/6 下载原始医疗图谱", ["scripts/fetch_raw.py"])
    else:
        print("[跳过] 下载原始图谱")

    run("2/6 构建子图", ["-m", "src.kg.build_graph", "--anchors", str(args.anchors)])
    run("3/6 生成多跳问答集", ["-m", "src.data.build_questions", "--total", str(args.total), "--seed", str(args.seed)])
    run("4/6 端到端数据校验", ["scripts/verify_data.py"])
    run("5/6 形式化验证（gold 路径回放）", ["scripts/demo_formalization.py"])

    if not args.skip_tests:
        run("6/6 单元测试", ["-m", "pytest", "tests", "-q"])

    print("\n全部完成。产物：")
    for p in [
        "data/processed/schema.json",
        "data/processed/kg.jsonl",
        "data/processed/entities.jsonl",
        "data/processed/questions.jsonl",
        "data/processed/stats.json",
        "data/processed/stats.md",
        "data/splits/{train,val,test}.jsonl",
    ]:
        print(f"  - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
