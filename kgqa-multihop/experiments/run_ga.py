"""GA 优化 h(n) 权重（C4）。

用法:
    python experiments/run_ga.py --gens 40 --pop 30
    python experiments/run_ga.py --gens 3 --pop 10      # 冒烟

流程:
    1. 在 val 上测 BFS 基准扩展数（适应度的归一化分母）；
    2. 手工权重在 val / test 上各测一次，作为 C3 对照；
    3. 跑 GA（只在 val 上选择），每代记录 test 指标（仅诊断）；
    4. 最优个体在 test 上用完整预算复测，与 C3 对比。

产物（experiments/results/）:
    ga_history.csv    每代曲线
    ga_best.json      最优基因组
    ga_report.md      对照表 + 曲线表
    ../configs/c4_astar_ga.json   可直接被 run_all.py 复用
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

from src.eval.metrics import summarize  # noqa: E402
from src.eval.runner import SearchConfig, run_config  # noqa: E402
from src.ga.evolve import GAConfig, evolve  # noqa: E402
from src.ga.fitness import FitnessConfig, evaluate  # noqa: E402
from src.ga.genome import Genome  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402

RESULT_DIR = ROOT / "experiments" / "results"
CONFIG_DIR = ROOT / "experiments" / "configs"


def load_split(split: str) -> list[dict]:
    path = ROOT / "data" / "splits" / f"{split}.jsonl"
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def run_search(questions, kg, genome: Genome, budget: int) -> dict:
    cfg = SearchConfig(
        name="X",
        kernel="astar",
        heuristic="hand",
        alpha=genome.alpha,
        weights=genome.weights,
        max_expanded=budget,
    )
    return summarize(run_config(questions, kg, cfg))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--pop", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=int, default=1000, help="适应度评估用的预算")
    ap.add_argument("--final-budget", type=int, default=10000)
    args = ap.parse_args()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    val_qs = load_split("val")
    test_qs = load_split("test")
    kg = KGIndex.from_files()
    print(f"val={len(val_qs)} 题  test={len(test_qs)} 题  图谱 {len(kg.entities())} 实体\n")

    # ---------------- 1. BFS 基准
    t0 = time.perf_counter()
    bfs_cfg = SearchConfig(name="BFS-ref", kernel="bfs", heuristic="null", max_expanded=args.final_budget)
    bfs_val = summarize(run_config(val_qs, kg, bfs_cfg))
    print(f"BFS 基准（val）: expanded={bfs_val['expanded']:.1f}  acc={bfs_val['acc']:.3f}  "
          f"耗时 {time.perf_counter()-t0:.1f}s\n")

    fit_cfg = FitnessConfig(budget=args.budget, bfs_reference=bfs_val["expanded"])

    # ---------------- 2. 手工权重对照
    hand = Genome.hand()
    hand_val = evaluate(hand, val_qs, kg, fit_cfg)
    hand_test = run_search(test_qs, kg, hand, args.final_budget)
    print(f"C3 手工: val_fit={hand_val['fitness']:.4f} val_exp={hand_val['expanded']:.1f} "
          f"| test_acc={hand_test['acc']:.3f} test_exp={hand_test['expanded']:.1f}\n")

    # ---------------- 3. GA
    ga_cfg = GAConfig(pop=args.pop, gens=args.gens, seed=args.seed)
    print(f"GA: pop={ga_cfg.pop} gens={ga_cfg.gens} seed={ga_cfg.seed} "
          f"budget={args.budget}\n")
    t0 = time.perf_counter()
    res = evolve(val_qs, kg, ga_cfg, fit_cfg, test_qs=test_qs, progress=True)
    ga_elapsed = time.perf_counter() - t0
    print(f"\nGA 完成：{res.generations_run} 代，{ga_elapsed:.1f}s")
    print(f"最优基因组: weights={[round(w,3) for w in res.best.weights]} alpha={res.best.alpha:.3f}")

    # ---------------- 4. 最优个体在 test 上按完整预算复测
    ga_test = run_search(test_qs, kg, res.best, args.final_budget)
    print(f"GA 最优（test, budget={args.final_budget}）: acc={ga_test['acc']:.3f} "
          f"expanded={ga_test['expanded']:.1f} b*={ga_test['b_star']:.2f}\n")

    # ---------------- 5. 落盘
    with (RESULT_DIR / "ga_history.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gen", "best_fit", "gen_best_fit", "mean_fit", "val_acc", "val_expanded",
                    "test_acc", "test_expanded", "weights", "alpha"])
        for row in res.history:
            w.writerow([
                row["gen"], row["best_fit"], row["gen_best_fit"], row["mean_fit"],
                row["val_acc"], row["val_expanded"], row["test_acc"], row["test_expanded"],
                "|".join(f"{x:.3f}" for x in row["weights"]), f"{row['alpha']:.3f}",
            ])

    (RESULT_DIR / "ga_best.json").write_text(
        json.dumps({"genome": res.best.to_dict(), "val": res.best_val,
                    "test": ga_test, "generations": res.generations_run}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    c4 = {
        "name": "C4 A*-GA",
        "kernel": "astar",
        "heuristic": "hand",
        "alpha": round(res.best.alpha, 4),
        "weights": [round(w, 4) for w in res.best.weights],
        "max_expanded": args.final_budget,
    }
    (CONFIG_DIR / "c4_astar_ga.json").write_text(json.dumps(c4, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- 6. 报告
    def row(name: str, m: dict) -> str:
        return (f"| {name} | {m['acc']:.3f} | {m['expanded']:.1f} | {m['b_star']:.2f} | "
                f"{m['r1']:.3f} | {m['steps']:.2f} |")

    lines = [
        "# C4：GA 优化 h(n)\n",
        f"- 种群 {ga_cfg.pop} / 代数 {ga_cfg.gens} / seed {ga_cfg.seed} / 适应度预算 {args.budget}",
        f"- 实际运行 {res.generations_run} 代，用时 {ga_elapsed:.1f}s",
        f"- 最优基因组：`w={[round(w,3) for w in res.best.weights]}`  `alpha={res.best.alpha:.3f}`\n",
        "## 1. test 集对照（budget=%d）\n" % args.final_budget,
        "| 配置 | Acc | 扩展数 | b\\* | R1 | 步数 |",
        "|---|---|---|---|---|---|",
        row("C3 手工 h", hand_test),
        row("C4 GA h", ga_test),
        "",
        "## 2. 适应度（val，budget=%d）\n" % args.budget,
        "| 配置 | 适应度 | Acc | 扩展数 | 相对 BFS |",
        "|---|---|---|---|---|",
        f"| C3 手工 | {hand_val['fitness']:.4f} | {hand_val['acc']:.3f} | {hand_val['expanded']:.1f} | {hand_val['ratio']:.3f} |",
        f"| C4 GA | {res.best_val['fitness']:.4f} | {res.best_val['acc']:.3f} | {res.best_val['expanded']:.1f} | {res.best_val['ratio']:.3f} |",
        "",
        "## 3. 进化曲线\n",
        "| 代 | 最优适应度 | 本代最优 | val Acc | val 扩展 | test Acc | test 扩展 |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in res.history:
        lines.append(
            f"| {h['gen']} | {h['best_fit']:.4f} | {h['gen_best_fit']:.4f} | {h['val_acc']:.3f} | "
            f"{h['val_expanded']:.1f} | {h['test_acc'] if h['test_acc'] is not None else '-'} | "
            f"{h['test_expanded'] if h['test_expanded'] is not None else '-'} |"
        )
    (RESULT_DIR / "ga_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"结果已写入 {RESULT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
