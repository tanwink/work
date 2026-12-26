"""C6 的 λ 扫描 + 分跳数拆解（复用已缓存的 LLM 分数，不产生新调用）。

前提：先跑过一次 experiments/run_c6.py，让相同 (question, path) 的分数进入缓存。
之后换 λ 只是改排序权重，不需要重新问模型。

用法: python experiments/sweep_c6_weight.py --per-hop 10
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import summarize  # noqa: E402
from src.eval.runner import SearchConfig, run_config  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402

C4 = json.loads((ROOT / "experiments" / "configs" / "c4_astar_ga.json").read_text(encoding="utf-8"))
LAMBDAS = (0.0, 0.5, 1.0, 2.0, 3.0)


def stratified(questions: list[dict], per_hop: int) -> list[dict]:
    by_hop: dict[int, list[dict]] = defaultdict(list)
    for q in questions:
        by_hop[q["hop"]].append(q)
    out: list[dict] = []
    for hop in sorted(by_hop):
        out.extend(by_hop[hop][:per_hop])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-hop", type=int, default=10)
    ap.add_argument("--budget", type=int, default=40)
    args = ap.parse_args()

    all_q = [
        json.loads(line)
        for line in (ROOT / "data" / "splits" / "test.jsonl").open(encoding="utf-8")
    ]
    questions = stratified(all_q, args.per_hop)
    kg = KGIndex.from_files()

    print(f"子集 {len(questions)} 题\n")
    print(f"{'λ':>4} {'acc':>6} {'expanded':>9} {'b*':>6} {'R1':>6}   分跳数 expanded (2/3/4)")
    rows = []
    for lam in LAMBDAS:
        if lam == 0.0:
            cfg = SearchConfig(
                name="C4", kernel="astar", heuristic="hand", alpha=C4["alpha"],
                weights=tuple(C4["weights"]), max_expanded=10000,
            )
        else:
            cfg = SearchConfig(
                name=f"C6-λ{lam}", kernel="astar", heuristic="hybrid", alpha=C4["alpha"],
                weights=tuple(C4["weights"]), max_expanded=10000,
                llm=True, llm_budget=args.budget, llm_weight=lam,
            )
        results = run_config(questions, kg, cfg)
        s = summarize(results)
        per = []
        for hop in (2, 3, 4):
            sub = [r for r in results if r.hop == hop]
            per.append(summarize(sub)["expanded"] if sub else 0.0)
        print(f"{lam:4.1f} {s['acc']:6.3f} {s['expanded']:9.2f} {s['b_star']:6.2f} {s['r1']:6.3f}   "
              f"{per[0]:.1f} / {per[1]:.1f} / {per[2]:.1f}")
        rows.append({"lambda": lam, **{k: s[k] for k in ("acc", "expanded", "b_star", "r1")},
                     "per_hop": {"2": per[0], "3": per[1], "4": per[2]}})

    out = ROOT / "experiments" / "results" / "c6_sweep.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
