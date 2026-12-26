"""MCTS 内核测试。"""

from src.kg.query import KGIndex
from src.search.heuristics import HeuristicContext, NullHeuristic
from src.search.kernels import KERNELS, mcts
from src.search.kernels.base import Budget
from src.search.problem import KGSearchProblem, ProblemSpec

CTX = HeuristicContext("A的并发症常用什么药？", "Drug", 2)


def make_kg() -> KGIndex:
    triples = [
        ("Disease:A", "has_complication", "Disease:B"),
        ("Disease:A", "has_symptom", "Symptom:x"),
        ("Disease:B", "treated_by", "Drug:M"),
        ("Drug:M", "drug_for", "Disease:A"),
        ("Symptom:x", "symptom_of", "Disease:A"),
    ]
    types = {"Disease:A": "Disease", "Disease:B": "Disease", "Drug:M": "Drug", "Symptom:x": "Symptom"}
    return KGIndex(triples, types)


def make_problem(answers=("Drug:M",), hop=2) -> KGSearchProblem:
    return KGSearchProblem(ProblemSpec("q1", "Disease:A", frozenset(answers), hop, "Drug"), make_kg())


class TestMCTS:
    def test_registered(self):
        assert "mcts" in KERNELS

    def test_finds_goal_with_enough_simulations(self):
        r = mcts.search(make_problem(), NullHeuristic(), CTX, Budget(200))
        assert r.success
        assert r.path is not None and len(r.path) == 2
        assert r.found == ("Drug:M",)

    def test_budget_is_simulation_count(self):
        r = mcts.search(make_problem(), NullHeuristic(), CTX, Budget(1))
        # 一次模拟只扩展一个节点
        assert r.expanded <= 1

    def test_unreachable_goal_fails(self):
        r = mcts.search(make_problem(answers=("Drug:Z",)), NullHeuristic(), CTX, Budget(50))
        assert not r.success
        assert r.path is None

    def test_deterministic_by_qid(self):
        a = mcts.search(make_problem(), NullHeuristic(), CTX, Budget(100))
        b = mcts.search(make_problem(), NullHeuristic(), CTX, Budget(100))
        assert a.success == b.success
        assert a.expanded == b.expanded
        assert a.path == b.path

    def test_counts_rollout_steps(self):
        r = mcts.search(make_problem(), NullHeuristic(), CTX, Budget(100))
        # generated 里包含 rollout 步数，应明显大于树节点数
        assert r.generated >= r.expanded
