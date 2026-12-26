"""带外部信号的启发式：手工 σ + 机器学习分数（C5），结构与 LLM 版对称。

    σ(s) = sigmoid( w·φ(s) + λ · (p(s) − 0.5) )

p(s) 是分类器预测「从该前缀出发能到达答案」的概率。用 0.5 居中，
p=0.5 时不改变原有排序；λ 控制机器学习的话语权。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .heuristics import HandHeuristic, HeuristicContext
from .problem import State

Signal = Callable[[State, HeuristicContext], float]


@dataclass
class MLHeuristic:
    base: HandHeuristic
    scorer: Signal
    weight: float = 1.5
    alpha: float = 0.9
    name = "ml"

    def score(self, s: State, ctx: HeuristicContext) -> float:
        z = self.base.z(s, ctx)
        p = self.scorer(s, ctx)
        return 1.0 / (1.0 + math.exp(-(z + self.weight * (p - 0.5))))
