"""把一次搜索录成树（开发文档 §10.1 的 JSON 格式）。

内核本身不记录父子关系（那是可视化需求，不是搜索需求）。这里用一份**镜像实现**
重放同一个循环，把每个节点的父子、f、σ、扩展顺序、剪枝原因都记下来。

一致性由测试保证：`run_traced` 的 expanded 与 path 必须与真实内核完全一致。
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field

from ..search.heuristics import Heuristic, HeuristicContext
from ..search.kernels.base import Budget
from ..search.problem import KGSearchProblem, State


@dataclass
class TraceNode:
    id: int
    parent: int | None
    relation: str | None
    entity: str
    k: int
    g: float
    sigma: float
    f: float
    order: int
    status: str = "frontier"  # frontier | expanded | goal | pruned

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "parent": self.parent,
            "relation": self.relation,
            "entity": self.entity,
            "k": self.k,
            "g": round(self.g, 3),
            "sigma": round(self.sigma, 4),
            "f": round(self.f, 3),
            "order": self.order,
            "status": self.status,
        }


@dataclass
class TracedRun:
    nodes: list[TraceNode] = field(default_factory=list)
    success: bool = False
    path: tuple | None = None
    expanded: int = 0
    generated: int = 0
    pruned: int = 0


def run_traced(
    problem: KGSearchProblem,
    heuristic: Heuristic,
    ctx: HeuristicContext,
    budget: Budget,
    kernel: str = "astar",
    raw_problem: KGSearchProblem | None = None,
) -> TracedRun:
    """重放搜索并记录树。raw_problem 用于识别被规则剪掉的动作。"""
    run = TracedRun()
    start = problem.initial_state()
    counter = 0

    def make_node(s: State, parent: int | None, relation: str | None) -> TraceNode:
        nonlocal counter
        sigma = heuristic.score(s, ctx)
        node = TraceNode(
            id=len(run.nodes),
            parent=parent,
            relation=relation,
            entity=s.entity,
            k=s.k,
            g=s.g,
            sigma=sigma,
            f=(s.k + s.g) - heuristic.alpha * sigma if kernel == "astar" else s.g,
            order=counter,
        )
        counter += 1
        run.nodes.append(node)
        return node

    def record_pruned(s: State, parent_id: int) -> None:
        if raw_problem is None:
            return
        kept = {(a.relation, a.tail) for a in problem.actions(s)}
        for a in raw_problem.actions(s):
            if (a.relation, a.tail) not in kept:
                s2 = problem.transition(s, a)
                n = make_node(s2, parent_id, a.relation)
                n.status = "pruned"
                run.pruned += 1

    root = make_node(start, None, None)
    goal_state: State | None = None

    if kernel == "astar":
        heap: list[tuple[float, int, int, State, TraceNode]] = []
        heapq.heappush(heap, (root.f, -root.k, 0, start, root))
        seq = 0
        closed: set[tuple[str, int]] = set()
        while heap:
            _, _, _, s, node = heapq.heappop(heap)
            sig = s.signature()
            if sig in closed:
                node.status = "pruned"
                continue
            closed.add(sig)

            if problem.is_goal(s):
                node.status = "goal"
                goal_state = s
                break
            if run.expanded >= budget.max_expanded:
                break

            node.status = "expanded"
            run.expanded += 1
            record_pruned(s, node.id)
            for a in problem.actions(s):
                s2 = problem.transition(s, a)
                run.generated += 1
                child = make_node(s2, node.id, a.relation)
                seq += 1
                heapq.heappush(heap, (child.f, -s2.k, seq, s2, child))
    else:  # bfs
        q: deque[tuple[State, TraceNode]] = deque([(start, root)])
        visited = {start.signature()}
        while q:
            s, node = q.popleft()
            if problem.is_goal(s):
                node.status = "goal"
                goal_state = s
                break
            if run.expanded >= budget.max_expanded:
                break
            node.status = "expanded"
            run.expanded += 1
            record_pruned(s, node.id)
            for a in problem.actions(s):
                s2 = problem.transition(s, a)
                run.generated += 1
                if s2.signature() in visited:
                    continue
                visited.add(s2.signature())
                child = make_node(s2, node.id, a.relation)
                q.append((s2, child))

    run.success = goal_state is not None
    run.path = goal_state.path if goal_state else None
    return run


def to_json(question: dict, run: TracedRun, config: str, kernel: str, names: dict[str, str]) -> dict:
    return {
        "qid": question["qid"],
        "question": question["question"],
        "config": config,
        "kernel": kernel,
        "answers": question.get("answer_names", []),
        "nodes": [
            {**n.to_dict(), "name": names.get(n.entity, n.entity)} for n in run.nodes
        ],
        "stats": {
            "expanded": run.expanded,
            "generated": run.generated,
            "pruned": run.pruned,
            "success": run.success,
            "path_len": len(run.path) if run.path else None,
        },
    }
