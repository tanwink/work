"""训练路径价值分类器（C5）。

用法:
    python scripts/train_path_model.py
    python scripts/train_path_model.py --split train --max-states 1200

产物:
    models/path_value.joblib
    experiments/results/path_model_metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.kg.query import KGIndex  # noqa: E402
from src.ml.path_value import (  # noqa: E402
    FeatureExtractor,
    build_matrix,
    save_model,
    train_model,
)


def load_split(split: str) -> list[dict]:
    path = ROOT / "data" / "splits" / f"{split}.jsonl"
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-states", type=int, default=1200)
    ap.add_argument("--label", default="reach", choices=("reach", "gold_prefix"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    questions = load_split(args.split)
    kg = KGIndex.from_files()
    print(f"样本来源: {args.split} 集 {len(questions)} 题，每题目最多 {args.max_states} 个状态，"
          f"标签={args.label}\n")

    t0 = time.perf_counter()
    X, y, groups = build_matrix(questions, kg, max_states=args.max_states, label_mode=args.label)
    build_s = time.perf_counter() - t0
    print(f"样本矩阵: {X.shape}  正样本率 {y.mean():.3f}  构建耗时 {build_s:.1f}s")

    t0 = time.perf_counter()
    model, metrics = train_model(X, y, groups, seed=args.seed)
    train_s = time.perf_counter() - t0
    print(f"训练耗时 {train_s:.1f}s\n")

    print("== 留出集指标 ==")
    for k in ("pr_auc", "roc_auc", "precision_at_recall80"):
        print(f"  {k:26s} {metrics[k]}")
    print("\n== 系数（标准化后）==")
    for name, c in metrics["coef"].items():
        print(f"  {name:8s} {c:+.3f}")

    metrics["build_seconds"] = round(build_s, 1)
    metrics["train_seconds"] = round(train_s, 1)
    metrics["split"] = args.split
    metrics["max_states"] = args.max_states

    path = save_model(model)
    out = ROOT / "experiments" / "results" / "path_model_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n模型已保存: {path}")
    print(f"指标已写入: {out}")

    # 用几道 val 题做一次冒烟打分
    val = load_split("val")[:3]
    ex = FeatureExtractor(kg=kg)
    from src.ml.path_value import PathScorer
    from src.search.heuristics import HeuristicContext
    from src.search.problem import problem_from_question

    scorer = PathScorer(model=model, extractor=ex)
    print("\n== val 冒烟 ==")
    for q in val:
        p = problem_from_question(q, kg)
        ctx = HeuristicContext(q["question"], q.get("answer_type"), q["hop"])
        s0 = p.initial_state()
        print(f"  {q['qid']}  p(root)={scorer(s0, ctx):.3f}  {q['question'][:28]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
