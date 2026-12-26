"""可视化模块测试：录制的树必须与真实内核一致。"""

import pytest

from src.kg.query import KGIndex
from src.search.heuristics import HandHeuristic, HeuristicContext, NullHeuristic
from src.search.kernels import astar, bfs
from src.search.kernels.base import Budget
from src.search.problem import KGSearchProblem, ProblemSpec
from src.viz.render import render
from src.viz.trace import run_traced, to_json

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


def make_problem() -> KGSearchProblem:
    return KGSearchProblem(ProblemSpec("q1", "Disease:A", frozenset({"Drug:M"}), 2, "Drug"), make_kg())


class TestTrace:
    def test_astar_matches_kernel(self):
        kg = make_kg()
        h = HandHeuristic(kg=kg, alpha=0.9)
        p1 = make_problem()
        p2 = make_problem()
        run = run_traced(p1, h, CTX, Budget(100), kernel="astar")
        real = astar.search(p2, h, CTX, Budget(100))
        assert run.expanded == real.expanded
        assert run.success == real.success
        assert run.path == real.path

    def test_bfs_matches_kernel(self):
        p1, p2 = make_problem(), make_problem()
        run = run_traced(p1, NullHeuristic(), CTX, Budget(100), kernel="bfs")
        real = bfs.search(p2, NullHeuristic(), CTX, Budget(100))
        assert run.expanded == real.expanded
        assert run.path == real.path

    def test_nodes_have_parent_links(self):
        run = run_traced(make_problem(), NullHeuristic(), CTX, Budget(100), kernel="bfs")
        ids = {n.id for n in run.nodes}
        for n in run.nodes:
            if n.parent is not None:
                assert n.parent in ids

    def test_goal_node_marked(self):
        run = run_traced(make_problem(), NullHeuristic(), CTX, Budget(100), kernel="astar")
        assert any(n.status == "goal" for n in run.nodes)

    def test_budget_cutoff_fails(self):
        run = run_traced(make_problem(), NullHeuristic(), CTX, Budget(1), kernel="astar")
        assert not run.success
        assert run.expanded <= 1


class TestJson:
    def test_structure(self):
        run = run_traced(make_problem(), NullHeuristic(), CTX, Budget(100), kernel="astar")
        tree = to_json({"qid": "q1", "question": "问", "answer_names": ["M"]}, run, "C7", "astar",
                       {"Disease:A": "A", "Drug:M": "M"})
        assert tree["qid"] == "q1"
        assert {"expanded", "generated", "pruned", "success"} <= set(tree["stats"])
        for n in tree["nodes"]:
            assert {"id", "parent", "entity", "k", "f", "sigma", "status"} <= set(n)


class TestRender:
    def test_writes_file(self, tmp_work):
        run = run_traced(make_problem(), NullHeuristic(), CTX, Budget(100), kernel="astar")
        tree = to_json({"qid": "q1", "question": "测试", "answer_names": ["M"]}, run, "C7", "astar",
                       {"Disease:A": "A", "Drug:M": "M"})
        out = render(tree, tmp_work / "t.png", "标题")
        assert out.exists() and out.stat().st_size > 1000
