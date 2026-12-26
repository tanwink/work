"""MCTS 模拟次数扫描：多少模拟才能追上 A* 的准确率。

用法: python experiments/sweep_mcts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import summarize  # noqa: E402
from src.eval.runner import SearchConfig, run_config  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402

SIMS = (100, 200, 500, 1000, 2000, 5000)


def main() -> int:
    questions = [
        json.loads(line)
        for line in (ROOT / "data" / "splits" / "test.jsonl").open(encoding="utf-8")
    ]
    kg = KGIndex.from_files()

    print(f"{'sims':>6} {'acc':>6} {'expanded':>9} {'R1':>6} {'b*':>6} {'rollout/题':>10}")
    rows = []
    for s in SIMS:
        cfg = SearchConfig(name=f"MCTS-{s}", kernel="mcts", heuristic="null", max_expanded=s)
        res = run_config(questions, kg, cfg)
        m = summarize(res)
        rollout_per_q = sum(r.generated for r in res) / len(res)
        print(f"{s:6d} {m['acc']:6.3f} {m['expanded']:9.1f} {m['r1']:6.3f} {m['b_star']:6.2f} "
              f"{rollout_per_q:10.1f}", flush=True)
        rows.append({"sims": s, "acc": m["acc"], "expanded": m["expanded"],
                     "r1": m["r1"], "b_star": m["b_star"], "generated_per_q": round(rollout_per_q, 1)})

    out = ROOT / "experiments" / "results" / "mcts_sweep.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
