"""跑基线配置，产出 per-question CSV 与汇总表。

用法:
    python experiments/run_all.py                      # 全部配置，test 集
    python experiments/run_all.py --configs c1_bfs,c3_astar_hand
    python experiments/run_all.py --split val --limit 20   # 冒烟

产物（experiments/results/）:
    {config}_{split}.csv     每题一行
    summary_{split}.csv      每个配置一行
    summary_{split}.md       报告可直接引用的表
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import markdown_table, summarize, summarize_by_hop  # noqa: E402
from src.eval.runner import SearchConfig, run_config  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402

CONFIG_DIR = ROOT / "experiments" / "configs"
RESULT_DIR = ROOT / "experiments" / "results"


def load_questions(split: str, limit: int | None) -> list[dict]:
    path = ROOT / "data" / "splits" / f"{split}.jsonl"
    qs = [json.loads(line) for line in path.open(encoding="utf-8")]
    return qs[:limit] if limit else qs


def write_question_csv(path: Path, cfg: SearchConfig, results) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["config", "qid", "hop", "success", "expanded", "generated", "steps",
             "elapsed_ms", "budget_exhausted", "found"]
        )
        for r in results:
            w.writerow(
                [cfg.name, r.qid, r.hop, int(r.success), r.expanded, r.generated, r.steps,
                 r.elapsed_ms, int(r.budget_exhausted), ";".join(r.found)]
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="all", help="逗号分隔的配置名（不含 .json），all 表示全部")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default=str(RESULT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(CONFIG_DIR.glob("*.json"))
    if args.configs != "all":
        wanted = {c.strip() for c in args.configs.split(",")}
        files = [f for f in files if f.stem in wanted]
        if not files:
            print(f"[错误] 没有匹配的配置: {args.configs}")
            return 1

    questions = load_questions(args.split, args.limit or None)
    print(f"配置 {len(files)} 个 / {args.split} 集 {len(questions)} 题\n")

    kg = KGIndex.from_files()
    summaries: dict[str, dict] = {}
    per_hop: dict[str, dict] = {}

    for f in files:
        cfg = SearchConfig.from_file(f)
        print(f">>> {cfg.name}  (kernel={cfg.kernel}, heuristic={cfg.heuristic}, "
              f"alpha={cfg.alpha}, budget={cfg.max_expanded})", flush=True)
        t0 = time.perf_counter()
        results = run_config(questions, kg, cfg, progress=True)
        dt = time.perf_counter() - t0

        write_question_csv(out_dir / f"{f.stem}_{args.split}.csv", cfg, results)
        summaries[cfg.name] = summarize(results)
        per_hop[cfg.name] = summarize_by_hop(results)
        s = summaries[cfg.name]
        print(f"    acc={s['acc']:.3f}  expanded={s['expanded']:.1f}  "
              f"steps={s['steps']:.2f}  r1={s['r1']:.3f}  b*={s['b_star']:.2f}  "
              f"总耗时 {dt:.1f}s\n", flush=True)

    # ---------------- 汇总
    cols = ["n", "acc", "acc_all", "expanded", "steps", "r1", "r2", "b_star", "budget_exhausted"]
    with (out_dir / f"summary_{args.split}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config"] + cols)
        for name, m in summaries.items():
            w.writerow([name] + [m[c] for c in cols])

    lines = [f"# {args.split} 集基线结果\n", markdown_table(summaries, tuple(cols)), ""]
    for hop in (2, 3, 4):
        rows = {name: per_hop[name][hop] for name in per_hop}
        lines.append(f"\n## {hop} 跳\n")
        lines.append(markdown_table(rows, tuple(cols)))
    (out_dir / f"summary_{args.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=" * 78)
    print(markdown_table(summaries, tuple(cols)))
    print(f"\n结果已写入 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
