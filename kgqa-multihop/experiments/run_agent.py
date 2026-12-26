"""智能体评测：不给跳数，看它自己推断的代价与准确率。

对照：C7（已知跳数）在 test 上是 100% / 12.34 次扩展。

用法: python experiments/run_agent.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.controller import AgentConfig, ReasoningAgent  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402

QUESTIONS = ROOT / "data" / "splits" / "test.jsonl"
OUT = ROOT / "experiments" / "results" / "agent_eval.json"


def main() -> int:
    questions = [json.loads(line) for line in QUESTIONS.open(encoding="utf-8")]
    kg = KGIndex.from_files()
    agent = ReasoningAgent(kg, AgentConfig())

    t0 = time.perf_counter()
    rows = []
    for q in questions:
        r = agent.solve(q)
        rows.append(
            {
                "qid": q["qid"],
                "gold_hop": q["hop"],
                "success": r.success,
                "inferred_hop": r.hop,
                "attempts": r.stats.get("attempts", 0),
                "expanded": r.stats.get("total_expanded", 0),
            }
        )
    elapsed = time.perf_counter() - t0

    n = len(rows)
    acc = sum(r["success"] for r in rows) / n
    hop_ok = sum(1 for r in rows if r["success"] and r["inferred_hop"] == r["gold_hop"]) / n
    avg_attempts = sum(r["attempts"] for r in rows) / n
    avg_expanded = sum(r["expanded"] for r in rows) / n
    dist = Counter(r["inferred_hop"] for r in rows if r["success"])

    print(f"样本 {n} 题   用时 {elapsed:.1f}s\n")
    print(f"  准确率            {acc:.3f}")
    print(f"  跳数推断正确率    {hop_ok:.3f}")
    print(f"  平均尝试次数      {avg_attempts:.2f}")
    print(f"  平均总扩展数      {avg_expanded:.2f}   （C7 已知跳数时为 12.34）")
    print(f"  成功时的跳数分布  {dict(sorted(dist.items()))}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "n": n,
                "acc": round(acc, 4),
                "hop_acc": round(hop_ok, 4),
                "avg_attempts": round(avg_attempts, 2),
                "avg_expanded": round(avg_expanded, 2),
                "oracle_expanded": 12.34,
                "elapsed_s": round(elapsed, 2),
                "per_question": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n写入 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
