"""搜索内核的公共设施：预算、过程记录、结果装配。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ...eval.types import EpisodeResult
from ..problem import KGSearchProblem, State


@dataclass(frozen=True)
class Budget:
    """扩展节点预算。所有内核共用同一个上限，否则扩展数不可比。"""

    max_expanded: int = 10_000


@dataclass
class Trace:
    """一次搜索的过程记录。"""

    expanded: int = 0
    generated: int = 0
    expansions: list[str] = field(default_factory=list)
    complete_paths: list[tuple] = field(default_factory=list)
    goal_paths: list[tuple] = field(default_factory=list)
    exhausted: bool = False

    def expand(self, s: State) -> None:
        self.expanded += 1
        self.expansions.append(s.entity)

    def generate(self, s2: State, problem: KGSearchProblem) -> None:
        """记录一条被生成的终止路径（死路）。口径：生成即记录，不要求被扩展。"""
        self.generated += 1
        if s2.k == 0 and not problem.is_goal(s2):
            self.complete_paths.append(s2.path)


def build_result(
    problem: KGSearchProblem, trace: Trace, t0: float, goal_state: State | None
) -> EpisodeResult:
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
    return EpisodeResult(
        qid=problem.spec.qid,
        hop=problem.spec.hop,
        answer_set=tuple(sorted(problem.spec.answers)),
        found=(goal_state.entity,) if goal_state else (),
        success=goal_state is not None,
        path=goal_state.path if goal_state else None,
        expanded=trace.expanded,
        generated=trace.generated,
        expansions=tuple(trace.expansions),
        complete_paths=tuple(trace.complete_paths),
        goal_paths=tuple(trace.goal_paths),
        budget_exhausted=trace.exhausted,
        elapsed_ms=elapsed_ms,
    )
