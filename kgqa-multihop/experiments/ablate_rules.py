"""规则消融：只硬剪枝 vs 硬剪枝+软降权，看是谁把扩展数推高的。

用法: python experiments/ablate_rules.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import summarize  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402
from src.rules.engine import RuleEngine  # noqa: E402
from src.search.heuristics import HandHeuristic, HeuristicContext  # noqa: E402
from src.search.kernels import KERNELS  # noqa: E402
from src.search.kernels.base import Budget  # noqa: E402
from src.search.problem import ProblemConfig, problem_from_question  # noqa: E402
from src.search.rule_aware import RuleAwareHeuristic  # noqa: E402

C4 = json.loads((ROOT / "experiments" / "configs" / "c4_astar_ga.json").read_text(encoding="utf-8"))


def run(questions, kg, soft: bool):
    base = HandHeuristic(kg=kg, weights=tuple(C4["weights"]), alpha=C4["alpha"])
    kernel = KERNELS["astar"]
    budget = Budget(10000)
    results = []
    for q in questions:
        problem = problem_from_question(q, kg)
        engine = RuleEngine(
            kg, problem.spec, hub_weight=(0.5 if soft else 1.0), contra_weight=(0.5 if soft else 1.0)
        )
        problem = problem_from_question(q, kg, ProblemConfig(action_filter=engine.allow))
        h = RuleAwareHeuristic(base=base, engine=engine, alpha=C4["alpha"])
        ctx = HeuristicContext(q["question"], q.get("answer_type"), q["hop"])
        results.append(kernel.search(problem, h, ctx, budget))
    return summarize(results)


def main() -> int:
    questions = [
        json.loads(line)
        for line in (ROOT / "data" / "splits" / "test.jsonl").open(encoding="utf-8")
    ]
    kg = KGIndex.from_files()

    base = HandHeuristic(kg=kg, weights=tuple(C4["weights"]), alpha=C4["alpha"])
    kernel = KERNELS["astar"]
    budget = Budget(10000)
    plain = []
    for q in questions:
        problem = problem_from_question(q, kg)
        ctx = HeuristicContext(q["question"], q.get("answer_type"), q["hop"])
        plain.append(kernel.search(problem, base, ctx, budget))
    s0 = summarize(plain)

    hard = run(questions, kg, soft=False)
    allr = run(questions, kg, soft=True)

    print(f"{'配置':16s} {'Acc':>6} {'扩展数':>8} {'b*':>6} {'R2':>7}")
    for name, s in (("C4 无规则", s0), ("仅硬剪枝(R1)", hard), ("硬+软(全部)", allr)):
        print(f"{name:16s} {s['acc']:6.3f} {s['expanded']:8.2f} {s['b_star']:6.2f} {s['r2']:7.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
