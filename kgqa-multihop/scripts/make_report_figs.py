"""生成课程报告用的统计图（用 Anaconda python 跑，需要 matplotlib）。

产出 experiments/results/figs/
    fig_ga.png        GA 收敛曲线（val / test 扩展数）
    fig_budget.png    预算敏感度（整体 + 4 跳）
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "results" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

BUDGETS = [10, 20, 50, 100, 200, 500, 1000, 10000]
BFS_ALL = [.133, .422, .544, .778, .911, .967, .989, 1.0]
ASTAR_ALL = [.589, .756, .878, .956, .989, 1.0, 1.0, 1.0]
BFS_4 = [.0, .0, .111, .5, .722, .833, .944, 1.0]
ASTAR_4 = [.0, .056, .444, .778, .944, 1.0, 1.0, 1.0]


def fig_budget() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (bfs, astar, title) in zip(
        axes,
        [(BFS_ALL, ASTAR_ALL, "全部题目（90 题）"), (BFS_4, ASTAR_4, "仅 4 跳题（18 题）")],
    ):
        ax.plot(BUDGETS, bfs, "o-", label="BFS（盲目）", color="#c0392b")
        ax.plot(BUDGETS, astar, "s-", label="A*（启发式）", color="#2e9e5b")
        ax.set_xscale("log")
        ax.set_xlabel("扩展预算 max_expanded")
        ax.set_ylabel("准确率")
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.3, linestyle="--")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle("预算收紧时，谁先崩：BFS 与 A* 的准确率对比", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_budget.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_ga() -> None:
    path = ROOT / "experiments" / "results" / "ga_history.csv"
    gens, val, test, fit = [], [], [], []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gens.append(int(row["gen"]))
            val.append(float(row["val_expanded"]))
            test.append(float(row["test_expanded"]))
            fit.append(float(row["best_fit"]))

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(gens, val, "o-", markersize=3, label="验证集扩展数（GA 选择用）", color="#2c6fbb")
    ax.plot(gens, test, "s-", markersize=3, label="测试集扩展数（仅诊断）", color="#d9822b")
    ax.set_xlabel("进化代数")
    ax.set_ylabel("平均扩展节点数")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(gens, fit, "--", color="#888", linewidth=1, label="最优适应度")
    ax2.set_ylabel("适应度")
    ax2.legend(fontsize=8, loc="lower right")
    ax.set_title("GA 优化 h(n)：27.6 → 15.7（val），24.5 → 14.7（test）", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ga.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_budget()
    fig_ga()
    print("已生成：")
    for p in sorted(OUT.glob("*.png")):
        print(f"  {p.name}  {p.stat().st_size // 1024} KB")
