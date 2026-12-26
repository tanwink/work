"""BFS / A* 内核的单元测试。"""

import pytest

from src.kg.query import KGIndex
from src.search.heuristics import HandHeuristic, HeuristicContext, NullHeuristic
from src.search.kernels import astar, bfs
from src.search.kernels.base import Budget
from src.search.problem import KGSearchProblem, ProblemSpec

GOAL_PATH = (
    ("Disease:A", "has_complication", "Disease:B"),
    ("Disease:B", "treated_by", "Drug:M"),
)


def make_kg() -> KGIndex:
    triples = [
        ("Disease:A", "has_complication", "Disease:B"),
        ("Disease:A", "has_symptom", "Symptom:x"),
        ("Disease:B", "treated_by", "Drug:M"),
        ("Drug:M", "drug_for", "Disease:A"),
        ("Symptom:x", "symptom_of", "Disease:A"),
    ]
    types = {
        "Disease:A": "Disease",
        "Disease:B": "Disease",
        "Drug:M": "Drug",
        "Symptom:x": "Symptom",
    }
    return KGIndex(triples, types)


def make_problem(answers=("Drug:M",), hop=2) -> KGSearchProblem:
    return KGSearchProblem(ProblemSpec("q1", "Disease:A", frozenset(answers), hop, "Drug"), make_kg())


CTX = HeuristicContext(question="A的并发症常用什么药？", answer_type="Drug", K=2)


class TestBFS:
    def test_finds_goal(self):
        r = bfs.search(make_problem(), NullHeuristic(), CTX, Budget(100))
        assert r.success
        assert r.path == GOAL_PATH
        assert r.found == ("Drug:M",)
        assert r.expanded == 3  # 展开 A、B、x，弹出 M 时判定目标

    def test_budget_cutoff(self):
        r = bfs.search(make_problem(), NullHeuristic(), CTX, Budget(1))
        assert not r.success
        assert r.budget_exhausted
        assert r.expanded == 1

    def test_complete_paths_recorded(self):
        # 答案不存在 → 所有 k=0 的生成节点都是死路
        r = bfs.search(make_problem(answers=("Drug:Z",)), NullHeuristic(), CTX, Budget(100))
        assert not r.success
        assert r.complete_paths, "应记录死路"
        assert all(len(p) == 2 for p in r.complete_paths)

    def test_no_goal_when_exact_hop_not_reached(self):
        # 答案在 1 跳可达，但题目要求 2 跳 → 不应命中
        kg = make_kg()
        p = KGSearchProblem(ProblemSpec("q", "Disease:A", frozenset({"Symptom:x"}), 2, "Symptom"), kg)
        r = bfs.search(p, NullHeuristic(), CTX, Budget(100))
        assert not r.success or len(r.path) == 2


class TestAStar:
    def test_finds_goal(self):
        r = astar.search(make_problem(), NullHeuristic(), CTX, Budget(100))
        assert r.success
        assert r.path == GOAL_PATH

    def test_null_heuristic_equals_bfs(self):
        """α=0 时 f 恒为 K，退化成层序扩展，扩展数应与 BFS 一致。"""
        a = bfs.search(make_problem(), NullHeuristic(), CTX, Budget(100))
        b = astar.search(make_problem(), NullHeuristic(), CTX, Budget(100))
        assert a.expanded == b.expanded
        assert a.path == b.path

    def test_hand_heuristic_finds_goal(self):
        kg = make_kg()
        h = HandHeuristic(kg=kg, alpha=0.9)
        r = astar.search(make_problem(), h, CTX, Budget(100))
        assert r.success
        assert r.expanded <= 2

    def test_budget_cutoff(self):
        r = astar.search(make_problem(), NullHeuristic(), CTX, Budget(1))
        assert not r.success
        assert r.budget_exhausted

    def test_deterministic(self):
        h = HandHeuristic(kg=make_kg(), alpha=0.9)
        r1 = astar.search(make_problem(), h, CTX, Budget(100))
        r2 = astar.search(make_problem(), h, CTX, Budget(100))
        assert r1.path == r2.path and r1.expanded == r2.expanded


class TestHeuristic:
    def test_null_is_zero(self):
        assert NullHeuristic().score(None, CTX) == 0.0
        assert NullHeuristic().alpha == 0.0

    def test_features_range(self):
        kg = make_kg()
        h = HandHeuristic(kg=kg)
        p = make_problem()
        s = p.initial_state()
        phi = h.features(s, CTX)
        assert len(phi) == 5
        assert all(0.0 <= x <= 1.0 for x in phi)

    def test_type_match_feature(self):
        kg = make_kg()
        h = HandHeuristic(kg=kg)
        # 走到 Drug:M 时类型与答案类型一致
        s = kg and None
        p = make_problem()
        state = p.replay(GOAL_PATH)
        phi = h.phi_dict(state, CTX)
        assert phi["类型匹配"] == 1.0
        # 起点是 Disease，与 Drug 不符
        assert h.phi_dict(p.initial_state(), CTX)["类型匹配"] == 0.0

    def test_score_in_unit_interval(self):
        h = HandHeuristic(kg=make_kg())
        p = make_problem()
        for s in (p.initial_state(), p.replay(GOAL_PATH)):
            assert 0.0 <= h.score(s, CTX) <= 1.0
