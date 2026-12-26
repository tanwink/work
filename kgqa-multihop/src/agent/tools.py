"""智能体的工具集：把已有能力包装成统一接口。

设计原则：工具只做一件事、返回结构化的观察，不做决策。
决策全部交给 controller —— 这样"智能体"与"算法"的边界是清楚的。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..kg.query import KGIndex
from ..rules.engine import RuleEngine
from ..search.heuristics import HandHeuristic, HeuristicContext
from ..search.kernels import KERNELS
from ..search.kernels.base import Budget
from ..search.problem import KGSearchProblem, ProblemConfig, ProblemSpec, problem_from_question


@dataclass
class Observation:
    """一次工具调用的结果（智能体看到的东西）。"""

    tool: str
    ok: bool
    data: dict = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict:
        return {"tool": self.tool, "ok": self.ok, **self.data, "elapsed_ms": round(self.elapsed_ms, 1)}


class SearchTool:
    """工具 1：在图上搜索一条 K 跳路径。"""

    name = "search"

    def __init__(self, kg: KGIndex, weights: tuple[float, ...], alpha: float, kernel: str = "astar"):
        self.kg = kg
        self.heuristic = HandHeuristic(kg=kg, weights=weights, alpha=alpha)
        self.kernel = KERNELS[kernel]

    def run(self, q: dict, hop: int, budget: int) -> Observation:
        t0 = time.perf_counter()
        spec = ProblemSpec(
            qid=q["qid"],
            topic_entity=q["topic_entity"],
            answers=frozenset(q["answers"]),
            hop=hop,
            answer_type=q.get("answer_type"),
        )
        problem = KGSearchProblem(spec, self.kg)
        ctx = HeuristicContext(q["question"], q.get("answer_type"), hop)
        r = self.kernel.search(problem, self.heuristic, ctx, Budget(budget))
        return Observation(
            tool=self.name,
            ok=r.success,
            data={
                "hop": hop,
                "budget": budget,
                "success": r.success,
                "expanded": r.expanded,
                "budget_exhausted": r.budget_exhausted,
                "answer": r.found[0] if r.found else None,
                "path": r.path,
            },
            elapsed_ms=(time.perf_counter() - t0) * 1000,
        )


class RuleCheckTool:
    """工具 2：检查一条路径是否触发了高风险规则。"""

    name = "rule_check"

    def __init__(self, kg: KGIndex):
        self.kg = kg

    def run(self, q: dict, path: tuple) -> Observation:
        t0 = time.perf_counter()
        spec = ProblemSpec(q["qid"], q["topic_entity"], frozenset(q["answers"]), q["hop"], q.get("answer_type"))
        engine = RuleEngine(self.kg, spec)
        problem = KGSearchProblem(spec, self.kg, ProblemConfig(action_filter=engine.allow))

        cur = problem.initial_state()
        fired: list[dict] = []
        for head, rel, tail in path:
            from ..search.problem import Action

            action = Action(rel, tail)
            legal = engine.allow(cur, action)
            cur = problem.transition(cur, action)
            w, rule = engine.weight(cur)
            if not legal:
                fired.append({"step": rel, "rule": "R1", "effect": "prune"})
            elif rule:
                fired.append({"step": rel, "rule": rule, "effect": f"weight={w}"})

        return Observation(
            tool=self.name,
            ok=True,
            data={"rules_fired": fired, "risk": "high" if fired else "low"},
            elapsed_ms=(time.perf_counter() - t0) * 1000,
        )


class ExplainTool:
    """工具 3：把路径翻译成自然语言（可选，需要 LLM）。"""

    name = "explain"

    def __init__(self, service, kg: KGIndex):
        self.service = service
        self.kg = kg

    def run(self, q: dict, path: tuple, answer: str) -> Observation:
        t0 = time.perf_counter()
        if self.service is None:
            return Observation(self.name, False, {"explanation": "", "reason": "LLM 未启用"})
        self.service.begin_question()
        text = self.service.explain(q["question"], path, self.kg, self.kg.name(answer))
        return Observation(
            tool=self.name,
            ok=bool(text),
            data={"explanation": text},
            elapsed_ms=(time.perf_counter() - t0) * 1000,
        )
