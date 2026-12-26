"""适应度函数（开发文档 §6.4）。

    F = SR_val − λ · min(Expanded_val / Expanded_BFS, cap)

- 归一化：扩展数以 BFS 在 val 上的扩展数为 1.0，两项同量纲，λ 才有意义；
- 截断：坏个体会把预算跑满（扩展数 = 预算），不截断的话惩罚项会彻底淹没成功率，
  GA 会进化出「什么都不扩」的退化个体；
- 只用 val，test 只在诊断时记录，绝不参与选择。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..eval.metrics import summarize
from ..eval.runner import SearchConfig, run_config
from ..kg.query import KGIndex
from .genome import Genome


@dataclass(frozen=True)
class FitnessConfig:
    budget: int = 1000
    lam: float = 0.3
    bfs_reference: float = 93.2  # val 集上 BFS 的平均扩展数，由 run_ga 实测填入
    max_ratio: float = 3.0

    def with_reference(self, ref: float) -> "FitnessConfig":
        return FitnessConfig(self.budget, self.lam, ref, self.max_ratio)


def evaluate(genome: Genome, questions: list[dict], kg: KGIndex, cfg: FitnessConfig) -> dict:
    search_cfg = SearchConfig(
        name="GA",
        kernel="astar",
        heuristic="hand",
        alpha=genome.alpha,
        weights=genome.weights,
        max_expanded=cfg.budget,
    )
    results = run_config(questions, kg, search_cfg)
    s = summarize(results)
    ratio = min(s["expanded"] / max(cfg.bfs_reference, 1e-9), cfg.max_ratio)
    return {
        "fitness": round(s["acc"] - cfg.lam * ratio, 6),
        "ratio": round(ratio, 4),
        **s,
    }
