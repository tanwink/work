"""规则感知的启发式：在底层打分上乘一个降权系数。

    σ_rule(s) = σ_base(s) × w(s)

硬规则不在这里（它们通过 ProblemConfig.action_filter 直接砍掉动作）。
拆开的好处：剪枝逻辑留在 problem 层，加权逻辑留在 heuristic 层，互不污染。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..rules.engine import RuleEngine
from .heuristics import Heuristic, HeuristicContext
from .problem import State


@dataclass
class RuleAwareHeuristic:
    base: Heuristic
    engine: RuleEngine
    alpha: float
    name = "rules"

    def score(self, s: State, ctx: HeuristicContext) -> float:
        w, _ = self.engine.weight(s)
        return self.base.score(s, ctx) * w

    def begin_question(self) -> None:
        if hasattr(self.base, "begin_question"):
            self.base.begin_question()
