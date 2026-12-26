"""problem.py 的单元测试：状态、动作、转移、目标、代价与真实数据回放。"""

import json
from pathlib import Path

import pytest

from src.kg.query import KGIndex
from src.search.problem import (
    Action,
    KGSearchProblem,
    ProblemConfig,
    ProblemSpec,
    State,
    problem_from_question,
)

ROOT = Path(__file__).resolve().parents[1]


def tiny_kg() -> KGIndex:
    """A --comp--> B --treated_by--> M --drug_for--> A / C ; A --symptom--> x"""
    triples = [
        ("Disease:A", "has_complication", "Disease:B"),
        ("Disease:B", "treated_by", "Drug:M"),
        ("Drug:M", "drug_for", "Disease:A"),
        ("Drug:M", "drug_for", "Disease:C"),
        ("Disease:A", "has_symptom", "Symptom:x"),
        ("Symptom:x", "symptom_of", "Disease:A"),
    ]
    types = {
        "Disease:A": "Disease",
        "Disease:B": "Disease",
        "Disease:C": "Disease",
        "Drug:M": "Drug",
        "Symptom:x": "Symptom",
    }
    return KGIndex(triples, types)


def spec(**kw) -> ProblemSpec:
    base = dict(qid="q1", topic_entity="Disease:A", answers=frozenset({"Drug:M"}), hop=2)
    base.update(kw)
    return ProblemSpec(**base)


class TestState:
    def test_depth_and_g(self):
        s = State("Disease:B", (("Disease:A", "has_complication", "Disease:B"),), 1)
        assert s.depth == 1
        assert s.g == 1.0

    def test_signature_ignores_path(self):
        a = State("Drug:M", (), 2)
        b = State("Drug:M", (("Disease:B", "treated_by", "Drug:M"),), 1)
        assert a.signature() != b.signature()  # k 不同
        assert State("Drug:M", (), 1).signature() == b.signature()

    def test_path_entities(self):
        s = State("Disease:B", (("Disease:A", "has_complication", "Disease:B"),), 1)
        assert s.path_entities() == {"Disease:A", "Disease:B"}


class TestProblem:
    def test_initial_state(self):
        p = KGSearchProblem(spec(), tiny_kg())
        s = p.initial_state()
        assert s.entity == "Disease:A"
        assert s.k == 2
        assert s.path == ()

    def test_actions_sorted_and_deterministic(self):
        p = KGSearchProblem(spec(), tiny_kg())
        a1 = p.actions(p.initial_state())
        a2 = p.actions(p.initial_state())
        assert a1 == a2
        assert a1 == (Action("has_complication", "Disease:B"), Action("has_symptom", "Symptom:x"))

    def test_actions_empty_when_k_zero(self):
        p = KGSearchProblem(spec(), tiny_kg())
        s = State("Disease:B", (), 0)
        assert p.actions(s) == ()

    def test_actions_forbid_revisit(self):
        p = KGSearchProblem(spec(), tiny_kg())
        s = State("Disease:B", (("Disease:A", "has_complication", "Disease:B"),), 1)
        # B 只有 treated_by->M，M 未出现过，可走
        assert p.actions(s) == (Action("treated_by", "Drug:M"),)

        # 从 M 出发：drug_for 有 A 和 C 两个目标，A 已在路径中，应被禁止
        s2 = State(
            "Drug:M",
            (("Disease:A", "has_complication", "Disease:B"), ("Disease:B", "treated_by", "Drug:M")),
            1,
        )
        assert p.actions(s2) == (Action("drug_for", "Disease:C"),)
        assert Action("drug_for", "Disease:A") not in p.actions(s2)

    def test_transition(self):
        p = KGSearchProblem(spec(), tiny_kg())
        s0 = p.initial_state()
        s1 = p.transition(s0, Action("has_complication", "Disease:B"))
        assert s1.entity == "Disease:B"
        assert s1.k == 1
        assert s1.path == (("Disease:A", "has_complication", "Disease:B"),)
        s2 = p.transition(s1, Action("treated_by", "Drug:M"))
        assert s2.k == 0 and s2.depth == 2

    def test_goal_detection(self):
        p = KGSearchProblem(spec(), tiny_kg())
        assert not p.is_goal(p.initial_state())
        goal = p.replay(
            [
                ("Disease:A", "has_complication", "Disease:B"),
                ("Disease:B", "treated_by", "Drug:M"),
            ]
        )
        assert p.is_goal(goal)

    def test_goal_requires_exact_hops(self):
        """答案在 1 跳就可达时，2 跳题不应提前判成功（否则「K 跳」语义失效）。"""
        kg = tiny_kg()
        s1 = State("Symptom:x", (("Disease:A", "has_symptom", "Symptom:x"),), 1)
        p_strict = KGSearchProblem(spec(answers=frozenset({"Symptom:x"}), hop=2), kg)
        assert not p_strict.is_goal(s1)

        p_loose = KGSearchProblem(
            spec(answers=frozenset({"Symptom:x"}), hop=2),
            kg,
            ProblemConfig(require_exact_hops=False),
        )
        assert p_loose.is_goal(s1)

    def test_goal_respects_answer_type(self):
        p = KGSearchProblem(spec(answer_type="Symptom"), tiny_kg())
        goal = p.replay(
            [
                ("Disease:A", "has_complication", "Disease:B"),
                ("Disease:B", "treated_by", "Drug:M"),
            ]
        )
        assert not p.is_goal(goal), "答案类型不符时不应判为目标"

    def test_cost_is_unit(self):
        p = KGSearchProblem(spec(), tiny_kg())
        s = p.initial_state()
        a = Action("has_complication", "Disease:B")
        assert p.cost(s, a) == 1.0
        assert p.transition(s, a).g == s.g + p.cost(s, a)

    def test_replay_rejects_broken_path(self):
        p = KGSearchProblem(spec(), tiny_kg())
        with pytest.raises(ValueError):
            p.replay([("Disease:B", "treated_by", "Drug:M")])

    def test_validate_path(self):
        p = KGSearchProblem(spec(), tiny_kg())
        assert p.validate_path(
            [("Disease:A", "has_complication", "Disease:B"), ("Disease:B", "treated_by", "Drug:M")]
        )
        assert not p.validate_path([("Disease:A", "treated_by", "Drug:M")])
        assert not p.validate_path(
            [("Disease:A", "has_complication", "Disease:B"), ("Symptom:x", "symptom_of", "Disease:A")]
        )

    def test_action_filter_hook(self):
        kg = tiny_kg()
        only_complication = ProblemConfig(action_filter=lambda s, a: a.relation == "has_complication")
        p = KGSearchProblem(spec(), kg, only_complication)
        assert p.actions(p.initial_state()) == (Action("has_complication", "Disease:B"),)

    def test_unknown_topic_raises(self):
        with pytest.raises(ValueError):
            KGSearchProblem(spec(topic_entity="Disease:不存在"), tiny_kg())

    def test_bad_hop_raises(self):
        with pytest.raises(ValueError):
            KGSearchProblem(spec(hop=0), tiny_kg())

    def test_successors_match_actions(self):
        p = KGSearchProblem(spec(), tiny_kg())
        s = p.initial_state()
        succ = list(p.successors(s))
        assert len(succ) == len(p.actions(s))
        for a, s2, c in succ:
            assert s2.entity == a.tail
            assert c == 1.0


class TestFromQuestion:
    def test_problem_from_question(self):
        q = {
            "qid": "2hop_2A_0000",
            "topic_entity": "Disease:A",
            "answers": ["Drug:M"],
            "hop": 2,
            "answer_type": "Drug",
        }
        p = problem_from_question(q, tiny_kg())
        assert p.spec.qid == "2hop_2A_0000"
        assert p.spec.answers == frozenset({"Drug:M"})


# ---------------------------------------------------------------- 真实数据回放

REAL_KG = ROOT / "data" / "processed" / "kg.jsonl"
REAL_Q = ROOT / "data" / "processed" / "questions.jsonl"

skip_if_missing = pytest.mark.skipif(
    not (REAL_KG.exists() and REAL_Q.exists()), reason="需要先运行 scripts/run_w1.py"
)


@skip_if_missing
def test_real_gold_paths_are_replayable():
    """形式化与数据一致的硬证据：每题 gold 路径都能按 actions/transition 走通并判为目标。"""
    kg = KGIndex.from_files()
    questions = [json.loads(l) for l in REAL_Q.open(encoding="utf-8")]

    checked = 0
    for q in questions:
        p = problem_from_question(q, kg)
        for path in q["gold_paths"]:
            s = p.replay(path)
            assert s.k == 0
            assert s.depth == q["hop"]
            assert p.validate_path(path)
            assert p.is_goal(s), f"{q['qid']} 的 gold 路径走完不是目标"
            # 每一步都必须是合法性动作
            cur = p.initial_state()
            for edge in path:
                action = Action(edge[1], edge[2])
                assert action in p.actions(cur), f"{q['qid']} 的边不是合法动作: {edge}"
                cur = p.transition(cur, action)
            checked += 1
    assert checked > 400, f"应校验至少 400 条 gold 路径，实际 {checked}"


@skip_if_missing
def test_real_initial_states_have_actions():
    kg = KGIndex.from_files()
    questions = [json.loads(l) for l in REAL_Q.open(encoding="utf-8")]
    for q in questions:
        p = problem_from_question(q, kg)
        assert p.actions(p.initial_state()), f"{q['qid']} 的初始状态没有可用动作"
