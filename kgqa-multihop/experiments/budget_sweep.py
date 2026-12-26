"""预算敏感度扫描：同一个内核，只改 max_expanded，看准确率怎么塌。

目的：准确率相同（BFS 完备，预算够就一定找得到）时，效率差异要靠「多小的预算还活着」
来体现。这是「启发式为什么高效」最直接的证据。

用法: python experiments/budget_sweep.py --split test
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import summarize  # noqa: E402
from src.eval.runner import SearchConfig, run_config  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402

BUDGETS = (10, 20, 50, 100, 200, 500, 1000, 10000)
CONFIGS = ("c1_bfs.json", "c3_astar_hand.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--budgets", default=",".join(str(b) for b in BUDGETS))
    ap.add_argument("--out-dir", default=str(ROOT / "experiments" / "results"))
    args = ap.parse_args()

    budgets = [int(b) for b in args.budgets.split(",")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    questions = [__import__("json").loads(l) for l in (ROOT / "data" / "splits" / f"{args.split}.jsonl").open(encoding="utf-8")]
    kg = KGIndex.from_files()

    rows: list[dict] = []
    for fname in CONFIGS:
        base = SearchConfig.from_file(ROOT / "experiments" / "configs" / fname)
        for b in budgets:
            cfg = dataclasses.replace(base, max_expanded=b)
            results = run_config(questions, kg, cfg)
            s = summarize(results)
            rows.append(
                {
                    "config": base.name,
                    "budget": b,
                    "acc": s["acc"],
                    "expanded": s["expanded"],
                    "budget_exhausted": s["budget_exhausted"],
                }
            )
            print(f"  {base.name:12s} budget={b:6d}  acc={s['acc']:.3f}  "
                  f"expanded={s['expanded']:6.1f}  exhausted={s['budget_exhausted']:.2f}", flush=True)

    # 也按跳数拆一份，4 跳最能看出差距
    per_hop = []
    for fname in CONFIGS:
        base = SearchConfig.from_file(ROOT / "experiments" / "configs" / fname)
        for b in budgets:
            cfg = dataclasses.replace(base, max_expanded=b)
            results = run_config(questions, kg, cfg)
            for hop in (2, 3, 4):
                sub = [r for r in results if r.hop == hop]
                s = summarize(sub)
                per_hop.append({"config": base.name, "budget": b, "hop": hop, "acc": s["acc"]})

    with (out_dir / f"budget_sweep_{args.split}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "budget", "hop", "acc"])
        for r in per_hop:
            w.writerow([r["config"], r["budget"], r["hop"], r["acc"]])

    # Markdown：行=配置，列=预算
    names = sorted({r["config"] for r in rows})
    lines = [f"# {args.split} 集预算敏感度（准确率）\n"]
    lines.append("| 配置 | " + " | ".join(f"b={b}" for b in budgets) + " |")
    lines.append("|---|" + "|".join(["---"] * len(budgets)) + "|")
    for name in names:
        cells = []
        for b in budgets:
            r = next(x for x in rows if x["config"] == name and x["budget"] == b)
            cells.append(f"{r['acc']:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines.append("\n## 4 跳题准确率\n")
    if per_hop:
        hops = sorted({r["hop"] for r in per_hop})
        for hop in hops:
            lines.append(f"\n**{hop} 跳**\n")
            lines.append("| 配置 | " + " | ".join(f"b={b}" for b in budgets) + " |")
            lines.append("|---|" + "|".join(["---"] * len(budgets)) + "|")
            for name in names:
                cells = []
                for b in budgets:
                    r = next(x for x in per_hop if x["config"] == name and x["budget"] == b and x["hop"] == hop)
                    cells.append(f"{r['acc']:.3f}")
                lines.append(f"| {name} | " + " | ".join(cells) + " |")

    (out_dir / f"budget_sweep_{args.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n写入 {out_dir}/budget_sweep_{args.split}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
