"""蒙特卡洛树搜索（C8）。

四阶段：选择(UCT) → 扩展 → 模拟(rollout) → 回溯。
奖励只在「走到第 K 层且落在答案上」时为 1，其余为 0 —— 这是 KGQA 上最要命的地方：
奖励极稀疏，绝大多数 rollout 在浪费。

预算语义与其他内核不同：`budget.max_expanded` 在这里表示**模拟次数**。
成本的大头是 rollout 步数（记在 `generated`），而不是树节点扩展数，
所以与 A* 的 expanded 不能直接比，报告里必须分开说明。
"""

from __future__ import annotations

import random
import time
import zlib
from dataclasses import dataclass, field

from ...eval.types import EpisodeResult
from ..heuristics import Heuristic, HeuristicContext
from ..problem import KGSearchProblem, State
from .base import Budget, Trace, build_result


@dataclass
class _Node:
    state: State
    parent: "_Node | None" = None
    untried: list = field(default_factory=list)
    children: list = field(default_factory=list)  # [(Action, _Node)]
    visits: int = 0
    value: float = 0.0


def _uct_select(node: _Node, c: float) -> _Node:
    best, best_score = None, float("-inf")
    for _action, child in node.children:
        score = child.value / child.visits + c * (node.visits**0.5) / (1 + child.visits)
        if score > best_score:
            best, best_score = child, score
    assert best is not None
    return best


def _rollout(problem: KGSearchProblem, s: State, rng: random.Random, max_steps: int = 8):
    steps = 0
    while s.k > 0 and steps < max_steps:
        acts = problem.actions(s)
        if not acts:
            return 0.0, None, steps
        s = problem.transition(s, rng.choice(acts))
        steps += 1
        if s.k == 0 and problem.is_goal(s):
            return 1.0, s.path, steps
    return 0.0, None, steps


def search(
    problem: KGSearchProblem,
    heuristic: Heuristic,
    ctx: HeuristicContext,
    budget: Budget,
) -> EpisodeResult:
    t0 = time.perf_counter()
    trace = Trace()
    rng = random.Random(zlib.crc32(problem.spec.qid.encode("utf-8")) ^ 20261104)

    start = problem.initial_state()
    root = _Node(start, None, list(problem.actions(start)))
    goal_path = None

    simulations = max(1, budget.max_expanded)
    for _ in range(simulations):
        node = root

        # ---- 选择
        while not node.untried and node.children:
            node = _uct_select(node, 1.414)

        # ---- 扩展
        if node.untried:
            a = node.untried.pop(0)
            s2 = problem.transition(node.state, a)
            trace.expanded += 1
            trace.expansions.append(node.state.entity)
            trace.generated += 1
            child = _Node(s2, node, list(problem.actions(s2)) if s2.k > 0 else [])
            node.children.append((a, child))
            node = child

        # ---- 模拟
        if problem.is_goal(node.state):
            reward, path, steps = 1.0, node.state.path, 0
        else:
            reward, path, steps = _rollout(problem, node.state, rng)
        trace.generated += steps

        if reward > 0 and path is not None and goal_path is None:
            goal_path = path

        # ---- 回溯
        cur: "_Node | None" = node
        while cur is not None:
            cur.visits += 1
            cur.value += reward
            cur = cur.parent

    if goal_path is not None:
        trace.goal_paths.append(goal_path)

    goal_state = State(entity=goal_path[-1][2], path=goal_path, k=0) if goal_path else None
    return build_result(problem, trace, t0, goal_state)
