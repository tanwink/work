"""扫描 ML 分数权重 λ：看 C5 的退化是权重问题还是信号本身没用。

用法: python experiments/sweep_ml_weight.py --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import summarize  # noqa: E402
from src.eval.runner import SearchConfig, run_config  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402

WEIGHTS = [0.0, 0.3, 0.5, 1.0, 1.5, 2.5]
C4 = json.loads((ROOT / "experiments" / "configs" / "c4_astar_ga.json").read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    questions = [
        json.loads(line)
        for line in (ROOT / "data" / "splits" / f"{args.split}.jsonl").open(encoding="utf-8")
    ]
    kg = KGIndex.from_files()

    print(f"λ      acc    expanded   b*      R1")
    for w in WEIGHTS:
        cfg = SearchConfig(
            name=f"λ={w}",
            kernel="astar",
            heuristic="ml" if w > 0 else "hand",
            alpha=C4["alpha"],
            weights=tuple(C4["weights"]),
            max_expanded=10000,
            ml_model="models/path_value.joblib" if w > 0 else None,
            ml_weight=w,
        )
        s = summarize(run_config(questions, kg, cfg))
        print(f"{w:4.1f}  {s['acc']:.3f}  {s['expanded']:8.2f}  {s['b_star']:.2f}  {s['r1']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
