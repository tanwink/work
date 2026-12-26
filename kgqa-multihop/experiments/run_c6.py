"""C6 单点对照：固定 λ，在同一 30 题子集上跑 C4 vs C6。

用法: python experiments/run_c6.py --per-hop 10 --weight 2.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import summarize  # noqa: E402
from src.eval.runner import SearchConfig, run_config  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402

C4 = json.loads((ROOT / "experiments" / "configs" / "c4_astar_ga.json").read_text(encoding="utf-8"))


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
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--rules", action="store_true", help="开启专家规则（C7）")
    ap.add_argument("--name", default="C6", help="输出文件名前缀")
    args = ap.parse_args()

    all_q = [
        json.loads(line)
        for line in (ROOT / "data" / "splits" / "test.jsonl").open(encoding="utf-8")
    ]
    questions = all_q if args.per_hop <= 0 else stratified(all_q, args.per_hop)
    kg = KGIndex.from_files()
    print(f"子集 {len(questions)} 题（per_hop={args.per_hop}，0 表示全部）  权重 λ={args.weight}", flush=True)

    base = SearchConfig(
        name="C4", kernel="astar", heuristic="hand", alpha=C4["alpha"],
        weights=tuple(C4["weights"]), max_expanded=10000,
    )
    res4 = run_config(questions, kg, base)
    s4 = summarize(res4)
    print(f"C4  acc={s4['acc']:.3f} expanded={s4['expanded']:.2f} b*={s4['b_star']:.2f}", flush=True)

    cfg = SearchConfig(
        name="C6" if not args.rules else "C7", kernel="astar", heuristic="hybrid",
        alpha=C4["alpha"], weights=tuple(C4["weights"]), max_expanded=10000,
        llm=True, llm_budget=args.budget, llm_weight=args.weight, rules=args.rules,
    )
    t0 = time.perf_counter()
    results = run_config(questions, kg, cfg, progress=True)
    s6 = summarize(results)
    print(f"C6  acc={s6['acc']:.3f} expanded={s6['expanded']:.2f} b*={s6['b_star']:.2f} "
          f"用时 {time.perf_counter()-t0:.0f}s", flush=True)

    per_hop = {}
    for hop in (2, 3, 4):
        sub = [r for r in results if r.hop == hop]
        sub4 = [r for r in res4 if r.hop == hop]
        per_hop[str(hop)] = {
            "C4": round(summarize(sub4)["expanded"], 2),
            "C6": round(summarize(sub)["expanded"], 2),
        }
        print(f"  {hop} 跳: C4={per_hop[str(hop)]['C4']:.2f}  C6={per_hop[str(hop)]['C6']:.2f}", flush=True)

    out = {
        "subset": len(questions),
        "per_hop_n": args.per_hop,
        "llm_weight": args.weight,
        "llm_budget": args.budget,
        "C4": {k: s4[k] for k in ("acc", "expanded", "b_star", "r1")},
        "C6": {k: s6[k] for k in ("acc", "expanded", "b_star", "r1")},
        "per_hop_expanded": per_hop,
    }
    path = ROOT / "experiments" / "results" / f"{args.name}_lambda{args.weight}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
