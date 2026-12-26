"""A* 搜索。

f(s) = g(s) + h(s) = (K − k) + (k − α·σ(s)) = K − α·σ(s)

注意 f 与深度无关——这是「剩余跳数 k 本身可采纳」带来的结果，意味着 A* 实际是
按置信度 σ 排序的贪婪最佳优先。这不是 bug，开发文档 §5.3 已论证并写进报告口径。

并列打破：f 相同时先扩「剩余跳数更大」的（更浅的）节点，于是 α=0 时严格退化为
层序扩展，C2 才能作为「A* 但没有有效 h」的对照。
"""

from __future__ import annotations

import heapq
import time

from ...eval.types import EpisodeResult
from ..heuristics import Heuristic, HeuristicContext
from ..problem import KGSearchProblem, State
from .base import Budget, Trace, build_result


def search(
    problem: KGSearchProblem,
    heuristic: Heuristic,
    ctx: HeuristicContext,
    budget: Budget,
) -> EpisodeResult:
    t0 = time.perf_counter()
    trace = Trace()
    start = problem.initial_state()

    def f_value(s: State) -> float:
        return (s.k + s.g) - heuristic.alpha * heuristic.score(s, ctx)

    counter = 0
    heap: list[tuple[float, int, int, State]] = []

    def push(s: State) -> None:
        nonlocal counter
        counter += 1
        heapq.heappush(heap, (f_value(s), -s.k, counter, s))

    push(start)
    closed: set[tuple[str, int]] = set()
    goal_state = None

    while heap:
        _, _, _, s = heapq.heappop(heap)
        sig = s.signature()
        if sig in closed:
            continue
        closed.add(sig)

        if problem.is_goal(s):
            goal_state = s
            trace.goal_paths.append(s.path)
            break

        if trace.expanded >= budget.max_expanded:
            trace.exhausted = True
            break

        trace.expand(s)
        for a in problem.actions(s):
            s2 = problem.transition(s, a)
            trace.generate(s2, problem)
            if s2.signature() in closed:
                continue
            push(s2)

    return build_result(problem, trace, t0, goal_state)
