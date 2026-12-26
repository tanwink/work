"""C6 试点：先量一下 LLM 打分的真实调用量与耗时，再决定跑多大。

用法:
    python scripts/c6_pilot.py --n 5 --budget 40 --weight 2.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import summarize  # noqa: E402
from src.eval.runner import SearchConfig, run_config  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402

C4 = json.loads((ROOT / "experiments" / "configs" / "c4_astar_ga.json").read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--weight", type=float, default=2.0)
    args = ap.parse_args()

    questions = [
        json.loads(line)
        for line in (ROOT / "data" / "splits" / "test.jsonl").open(encoding="utf-8")
    ][: args.n]
    kg = KGIndex.from_files()

    base = SearchConfig(
        name="C4", kernel="astar", heuristic="hand", alpha=C4["alpha"],
        weights=tuple(C4["weights"]), max_expanded=10000,
    )
    t0 = time.perf_counter()
    s4 = summarize(run_config(questions, kg, base))
    t4 = time.perf_counter() - t0
    print(f"C4  扩展 {s4['expanded']:6.1f}  acc {s4['acc']:.3f}  用时 {t4:.1f}s\n")

    from src.llm import LLMCache, LLMConfig, LLMService, OpenAICompatibleClient
    from src.search.hybrid import HybridHeuristic
    from src.search.heuristics import HandHeuristic

    cfg = LLMConfig()
    service = LLMService(
        OpenAICompatibleClient(cfg),
        LLMCache(cache_dir=ROOT / "data" / "cache" / "llm", model=cfg.model),
        model=cfg.model,
        budget_per_question=args.budget,
    )
    hybrid = HybridHeuristic(
        base=HandHeuristic(kg=kg, weights=tuple(C4["weights"]), alpha=C4["alpha"]),
        service=service,
        llm_weight=args.weight,
        alpha=C4["alpha"],
    )

    # 直接复用 run_config 的循环，但注入现成的启发式
    from src.eval.types import EpisodeResult
    from src.search.kernels import KERNELS
    from src.search.kernels.base import Budget
    from src.search.problem import problem_from_question
    from src.search.heuristics import HeuristicContext

    kernel = KERNELS["astar"]
    budget = Budget(10000)
    results: list[EpisodeResult] = []
    t0 = time.perf_counter()
    for q in questions:
        problem = problem_from_question(q, kg)
        ctx = HeuristicContext(q["question"], q.get("answer_type"), q["hop"])
        hybrid.begin_question()
        results.append(kernel.search(problem, hybrid, ctx, budget))
    t6 = time.perf_counter() - t0
    s6 = summarize(results)

    print(f"C6  扩展 {s6['expanded']:6.1f}  acc {s6['acc']:.3f}  用时 {t6:.1f}s")
    print("LLM 统计:", json.dumps(service.stats_dict(), ensure_ascii=False))
    per_q = service.stats.calls / max(len(questions), 1)
    print(f"每题调用 {per_q:.1f} 次；按此推算 90 题约 {per_q*90:.0f} 次、"
          f"{per_q*90*0.6/60:.0f} 分钟（未命中缓存时）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
