"""LLM 增强的启发式：在手工 σ 的基础上叠一层 LLM 分数（C6）。

    σ(s) = sigmoid( w·φ(s) + λ · (llm_score − 0.5) )

- 用 0.5 居中：LLM 给中性分时不改变原有排序；
- λ 控制 LLM 话语权，默认 2.0（与特征权重同一量级）；
- 只在「已走路径」上打分，不看答案集——这是防止「模型直接答题」的接口级约束。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..llm.prompts import render_path
from ..llm.service import LLMService
from .heuristics import HandHeuristic, HeuristicContext
from .problem import State


@dataclass
class HybridHeuristic:
    base: HandHeuristic
    service: LLMService
    llm_weight: float = 2.0
    alpha: float = 0.9
    name = "hybrid"

    def score(self, s: State, ctx: HeuristicContext) -> float:
        z = self.base.z(s, ctx)
        llm = self.service.score(ctx.question, s.path, self.base.kg, s.k, ctx.answer_type)
        return 1.0 / (1.0 + math.exp(-(z + self.llm_weight * (llm - 0.5))))

    def phi_dict(self, s: State, ctx: HeuristicContext) -> dict[str, float]:
        d = self.base.phi_dict(s, ctx)
        d["llm"] = self.service.score(ctx.question, s.path, self.base.kg, s.k, ctx.answer_type)
        return d

    def begin_question(self) -> None:
        """每题重置 LLM 预算计数器，由 runner 调用。"""
        self.service.begin_question()
