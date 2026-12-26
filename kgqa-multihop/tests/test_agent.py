"""智能体层测试：工具边界、跳数推断、轨迹结构、失败路径。"""

from src.agent.controller import AgentConfig, ReasoningAgent, trace_text
from src.agent.tools import ExplainTool, RuleCheckTool, SearchTool
from src.kg.query import KGIndex

WEIGHTS = (0.37, 2.76, -0.69, -0.17, 0.11)


def make_kg() -> KGIndex:
    """A -comp-> B -treated_by-> M2（2 跳）；A -comp-> B -comp-> C -treated_by-> M3（3 跳）。"""
    triples = [
        ("Disease:A", "has_complication", "Disease:B"),
        ("Disease:B", "has_complication", "Disease:C"),
        ("Disease:B", "treated_by", "Drug:M2"),
        ("Disease:C", "treated_by", "Drug:M3"),
        ("Disease:A", "has_symptom", "Symptom:x"),
        ("Drug:M2", "drug_for", "Disease:A"),
        ("Drug:M3", "drug_for", "Disease:A"),
    ]
    types = {
        "Disease:A": "Disease",
        "Disease:B": "Disease",
        "Disease:C": "Disease",
        "Drug:M2": "Drug",
        "Drug:M3": "Drug",
        "Symptom:x": "Symptom",
    }
    return KGIndex(triples, types)


def make_q(hop: int, answers=("Drug:M2",)) -> dict:
    return {
        "qid": "q1",
        "question": "A的并发症常用什么药？",
        "topic_entity": "Disease:A",
        "answers": list(answers),
        "hop": hop,
        "answer_type": "Drug",
    }


class TestSearchTool:
    def test_hit(self):
        kg = make_kg()
        tool = SearchTool(kg, WEIGHTS, 0.686)
        obs = tool.run(make_q(3, ("Drug:M3",)), hop=3, budget=1000)
        assert obs.ok and obs.data["path"] is not None
        assert len(obs.data["path"]) == 3

    def test_miss_wrong_hop(self):
        kg = make_kg()
        tool = SearchTool(kg, WEIGHTS, 0.686)
        obs = tool.run(make_q(3, ("Drug:M3",)), hop=2, budget=1000)
        assert not obs.ok


class TestRuleCheckTool:
    def test_reports_risk(self):
        kg = make_kg()
        tool = RuleCheckTool(kg)
        path = (
            ("Disease:A", "has_complication", "Disease:B"),
            ("Disease:B", "has_complication", "Disease:C"),
            ("Disease:C", "treated_by", "Drug:M3"),
        )
        obs = tool.run(make_q(3, ("Drug:M3",)), path)
        assert obs.ok and "rules_fired" in obs.data


class TestExplainTool:
    def test_without_service(self):
        kg = make_kg()
        obs = ExplainTool(None, kg).run(make_q(2), (), "Drug:M2")
        assert not obs.ok and obs.data["reason"]


class TestAgent:
    def test_infers_two_hop(self):
        agent = ReasoningAgent(make_kg(), AgentConfig())
        r = agent.solve(make_q(2, ("Drug:M2",)))
        assert r.success and r.hop == 2
        assert r.stats["attempts"] == 1

    def test_infers_three_hop_by_trying(self):
        agent = ReasoningAgent(make_kg(), AgentConfig())
        r = agent.solve(make_q(3, ("Drug:M3",)))
        assert r.success and r.hop == 3
        assert r.stats["attempts"] >= 2, "应先试 2 跳失败，再试 3 跳"

    def test_trace_structure(self):
        agent = ReasoningAgent(make_kg(), AgentConfig())
        r = agent.solve(make_q(2, ("Drug:M2",)))
        assert r.steps
        for s in r.steps:
            assert {"step", "action", "args", "observation"} <= set(s)
        assert "搜索 K=" in trace_text(r)

    def test_failure_when_unreachable(self):
        agent = ReasoningAgent(make_kg(), AgentConfig())
        r = agent.solve(make_q(2, ("Drug:Z",)))
        assert not r.success
        assert r.answer is None
        assert "failed_reason" in r.stats

    def test_max_attempts_respected(self):
        cfg = AgentConfig(max_attempts=1)
        agent = ReasoningAgent(make_kg(), cfg)
        r = agent.solve(make_q(3, ("Drug:M3",)))
        assert len([s for s in r.steps if s["action"] == "search"]) <= 1

    def test_result_serializable(self):
        agent = ReasoningAgent(make_kg(), AgentConfig())
        d = agent.solve(make_q(2, ("Drug:M2",))).to_dict()
        assert d["success"] is True and d["hop"] == 2
