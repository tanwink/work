"""宽度优先搜索（盲目基线）。

- 完备：在预算内一定找到最短路径；
- 扩展顺序按层，因此扩展量 = 深度 < K 的全部可达状态；
- 这是 C1 配置，也是所有启发式方法的对照组。
"""

from __future__ import annotations

import time
from collections import deque

from ...eval.types import EpisodeResult
from ..heuristics import Heuristic, HeuristicContext
from ..problem import KGSearchProblem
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

    frontier: deque = deque([start])
    visited = {start.signature()}
    goal_state = None

    while frontier:
        s = frontier.popleft()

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
            if s2.signature() in visited:
                continue
            visited.add(s2.signature())
            frontier.append(s2)

    return build_result(problem, trace, t0, goal_state)
