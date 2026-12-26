"""DEMO 自检：逐项跑每个菜单，校验输出标记。

用法: python scripts/test_demo.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CASES = [
    ("选项1 症状检索", ["1", "咳嗽,乏力,恶心", "0"], ["候选疾病", "低钠血症"]),
    ("选项2 智能体", ["2", "0"], ["搜索 K=2", "搜索 K=4", "命中", "推断跳数"]),
    ("选项3 对比", ["3", "0"], ["BFS 盲目搜索", "A* GA 调参", "扩展节点数"]),
    ("选项4 出图", ["4", "0"], ["已生成到", "A_success.png", "B_bfs.png", "C_budget_cutoff.png"]),
    ("非法输入", ["9", "0"], ["请输入 0~4"]),
    ("选项0 退出", ["0"], ["再见"]),
    ("症状处直接回车用默认值", ["1", "", "0"], ["候选疾病", "低钠血症"]),
    ("全部症状都认不出", ["1", "zzz,qqq", "0"], ["没有可用症状"]),
]


def run(lines: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, "demo.py"],
        cwd=ROOT,
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def main() -> int:
    failures = 0
    for name, lines, marks in CASES:
        code, out = run(lines)
        missing = [m for m in marks if m not in out]
        ok = code == 0 and not missing
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<14} exit={code}  " +
              ("ok" if ok else f"缺少标记 {missing}"))
        if not ok:
            failures += 1
            print("     输出末尾：", out.strip().splitlines()[-3:])
    print(f"\n{len(CASES) - failures}/{len(CASES)} 通过")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
