"""专家规则引擎测试。"""

import pytest

from src.kg.query import KGIndex
from src.rules.engine import RuleEngine, _p95_in_degree
from src.search.heuristics import HandHeuristic, HeuristicContext
from src.search.problem import Action, ProblemSpec, State
from src.search.rule_aware import RuleAwareHeuristic


def make_kg() -> KGIndex:
    triples = [
        ("Disease:A", "has_complication", "Disease:B"),
        ("Disease:B", "treated_by", "Drug:M"),
        ("Disease:B", "has_symptom", "Symptom:x"),
        ("Drug:M", "contraindication", "Disease:A"),
        ("Drug:M", "drug_for", "Disease:A"),
    ]
    types = {"Disease:A": "Disease", "Disease:B": "Disease", "Drug:M": "Drug", "Symptom:x": "Symptom"}
    return KGIndex(triples, types)


SPEC = ProblemSpec("q1", "Disease:A", frozenset({"Drug:M"}), 2, "Drug")
CTX = HeuristicContext("A的并发症常用什么药？", "Drug", 2)


class TestR1:
    def test_prunes_wrong_type_on_last_hop(self):
        e = RuleEngine(make_kg(), SPEC, p95_in_degree=99)
        s = State("Disease:B", (("Disease:A", "has_complication", "Disease:B"),), 1)
        assert not e.allow(s, Action("has_symptom", "Symptom:x"))
        assert e.allow(s, Action("treated_by", "Drug:M"))

    def test_does_not_apply_on_early_hops(self):
        e = RuleEngine(make_kg(), SPEC, p95_in_degree=99)
        s0 = State("Disease:A", (), 2)
        # 第一跳走向并发症（类型是 Disease，不是答案类型 Drug），不应被剪
        assert e.allow(s0, Action("has_complication", "Disease:B"))

    def test_no_answer_type_never_prunes(self):
        spec = ProblemSpec("q", "Disease:A", frozenset({"Drug:M"}), 2, None)
        e = RuleEngine(make_kg(), spec, p95_in_degree=99)
        s = State("Disease:B", (("Disease:A", "has_complication", "Disease:B"),), 1)
        assert e.allow(s, Action("has_symptom", "Symptom:x"))


class TestSoftRules:
    def test_r4_hub(self):
        e = RuleEngine(make_kg(), SPEC, p95_in_degree=0)
        s = State(
            "Symptom:x",
            (("Disease:A", "has_complication", "Disease:B"), ("Disease:B", "has_symptom", "Symptom:x")),
            0,
        )
        w, rule = e.weight(s)
        assert w == 0.5 and rule == "R4_hub"

    def test_r6_contraindication(self):
        e = RuleEngine(make_kg(), SPEC, p95_in_degree=99)
        s = State(
            "Drug:M",
            (("Disease:A", "has_complication", "Disease:B"), ("Disease:B", "treated_by", "Drug:M")),
            0,
        )
        w, rule = e.weight(s)
        assert w == 0.5 and rule == "R6_contra"

    def test_no_penalty_on_clean_path(self):
        e = RuleEngine(make_kg(), SPEC, p95_in_degree=99)
        s = State("Disease:B", (("Disease:A", "has_complication", "Disease:B"),), 1)
        assert e.weight(s) == (1.0, "")

    def test_root_has_no_weight(self):
        e = RuleEngine(make_kg(), SPEC, p95_in_degree=0)
        assert e.weight(State("Disease:A", (), 2)) == (1.0, "")


class TestP95:
    def test_p95_finite(self):
        assert _p95_in_degree(make_kg()) >= 0


class TestRuleAwareHeuristic:
    def test_multiplies(self):
        kg = make_kg()
        base = HandHeuristic(kg=kg)
        e = RuleEngine(kg, SPEC, p95_in_degree=99)
        h = RuleAwareHeuristic(base=base, engine=e, alpha=0.9)
        s = State(
            "Drug:M",
            (("Disease:A", "has_complication", "Disease:B"), ("Disease:B", "treated_by", "Drug:M")),
            0,
        )
        assert h.score(s, CTX) == pytest.approx(base.score(s, CTX) * 0.5)

    def test_delegates_begin_question(self):
        class Dummy:
            alpha = 0.9
            name = "dummy"
            called = 0

            def score(self, s, ctx):
                return 0.5

            def begin_question(self):
                Dummy.called += 1

        h = RuleAwareHeuristic(base=Dummy(), engine=RuleEngine(make_kg(), SPEC, 99), alpha=0.9)
        h.begin_question()
        assert Dummy.called == 1
