"""LLM 接入层测试：schema 校验、缓存、预算、回退、防泄漏。"""

import json

import pytest

from src.kg.query import KGIndex
from src.llm.cache import LLMCache
from src.llm.client import BrokenJSONClient, LLMRequest, MockClient
from src.llm.prompts import explain_request, legality_request, score_request
from src.llm.schema import extract_json, parse_explanation, parse_legality, parse_score
from src.llm.service import LLMService
from src.search.heuristics import HandHeuristic, HeuristicContext
from src.search.hybrid import HybridHeuristic
from src.search.problem import KGSearchProblem, ProblemSpec


def make_kg() -> KGIndex:
    triples = [
        ("Disease:A", "has_complication", "Disease:B"),
        ("Disease:B", "treated_by", "Drug:SECRET_NAME"),
        ("Drug:SECRET_NAME", "drug_for", "Disease:A"),
    ]
    types = {"Disease:A": "Disease", "Disease:B": "Disease", "Drug:SECRET_NAME": "Drug"}
    return KGIndex(triples, types)


class TestExtractJson:
    def test_plain(self):
        assert extract_json('{"legal": 1}') == {"legal": 1}

    def test_code_fence(self):
        assert extract_json('```json\n{"score": 0.7}\n```') == {"score": 0.7}

    def test_surrounded_by_prose(self):
        assert extract_json('好的，结果是 {"score": 0.4} 以上。') == {"score": 0.4}

    @pytest.mark.parametrize("text", ["", "不是 JSON", "[]", "{坏掉的}"])
    def test_invalid(self, text):
        assert extract_json(text) is None


class TestParsers:
    def test_legality_ok(self):
        assert parse_legality('{"legal": 0, "reason": "x"}')["legal"] == 0
        assert parse_legality('{"legal": true}')["legal"] == 1

    @pytest.mark.parametrize("text", ['{"legal": 2}', '{"legal": "yes"}', '{"reason": "x"}'])
    def test_legality_bad(self, text):
        assert parse_legality(text) is None

    def test_score_ok(self):
        assert parse_score('{"score": 0.35}')["score"] == pytest.approx(0.35)

    @pytest.mark.parametrize("text", ['{"score": 1.5}', '{"score": -0.1}', '{"score": "high"}'])
    def test_score_bad(self, text):
        assert parse_score(text) is None

    def test_explanation_ok(self):
        assert parse_explanation('{"explanation": "先这样再那样"}')["explanation"] == "先这样再那样"

    def test_explanation_empty(self):
        assert parse_explanation('{"explanation": "   "}') is None


class TestCache:
    def test_roundtrip(self, tmp_work):
        cache = LLMCache(cache_dir=tmp_work / "c", model="m")
        assert cache.get("fp") is None
        cache.put("fp", "score", '{"score": 0.5}')
        assert cache.get("fp") == '{"score": 0.5}'
        assert cache.hits == 1 and cache.misses == 1

    def test_persistent_across_instances(self, tmp_work):
        a = LLMCache(cache_dir=tmp_work / "c", model="m")
        a.put("fp", "score", "X")
        b = LLMCache(cache_dir=tmp_work / "c", model="m")
        assert b.get("fp") == "X"

    def test_model_isolation(self, tmp_work):
        a = LLMCache(cache_dir=tmp_work / "c", model="m1")
        a.put("fp", "score", "X")
        b = LLMCache(cache_dir=tmp_work / "c", model="m2")
        assert b.get("fp") is None


class TestService:
    def make_service(self, tmp_work, client=None, **kw):
        client = client or MockClient()
        cache = LLMCache(cache_dir=tmp_work / "c", model="mock")
        return LLMService(client, cache, model="mock", **kw), client

    def test_score_in_range(self, tmp_work):
        svc, _ = self.make_service(tmp_work)
        kg = make_kg()
        svc.begin_question()
        s = svc.score("A的并发症用什么药？", (), kg, 2, "Drug")
        assert 0.0 <= s <= 1.0

    def test_cache_avoids_second_call(self, tmp_work):
        svc, client = self.make_service(tmp_work)
        kg = make_kg()
        svc.begin_question()
        svc.score("q", (), kg, 2, "Drug")
        n1 = len(client.calls)
        svc.score("q", (), kg, 2, "Drug")
        assert len(client.calls) == n1, "第二次应命中缓存"
        assert svc.stats.cache_hits >= 1

    def test_budget_exhausted(self, tmp_work):
        svc, _ = self.make_service(tmp_work, budget_per_question=1)
        kg = make_kg()
        svc.begin_question()
        svc.score("q", (), kg, 2, "Drug")
        second = svc.score("q2", (), kg, 2, "Drug")  # 不同输入，缓存不命中
        assert second == 0.5
        assert svc.stats.budget_exhausted == 1

    def test_broken_json_falls_back(self, tmp_work):
        client = BrokenJSONClient()
        svc, _ = self.make_service(tmp_work, client=client)
        kg = make_kg()
        svc.begin_question()
        assert svc.score("q", (), kg, 2, "Drug") == 0.5
        assert svc.stats.fallbacks == 1
        assert client.calls == 2, "应重试一次后回退"

    def test_client_error_falls_back(self, tmp_work):
        client = MockClient(fail_times=2)
        svc, _ = self.make_service(tmp_work, client=client)
        kg = make_kg()
        svc.begin_question()
        assert svc.score("q", (), kg, 2, "Drug") == 0.5
        assert svc.stats.fallbacks == 1

    def test_disabled_makes_no_calls(self, tmp_work):
        svc, client = self.make_service(tmp_work, enabled=False)
        kg = make_kg()
        svc.begin_question()
        assert svc.score("q", (), kg, 2, "Drug") == 0.5
        assert len(client.calls) == 0

    def test_legality_default_allow(self, tmp_work):
        svc, _ = self.make_service(tmp_work)
        kg = make_kg()
        svc.begin_question()
        assert svc.legality("q", (), kg, "has_complication", "Disease:B")["legal"] == 1


class TestPromptLeakage:
    """答案实体绝不能出现在 prompt 里。"""

    ANSWER = "Drug:SECRET_NAME"

    def test_no_answer_in_prompts(self):
        kg = make_kg()
        name = kg.name(self.ANSWER)
        reqs = [
            legality_request("A的并发症用什么药？", "A -[r]→ B", "treated_by", "某实体"),
            score_request("A的并发症用什么药？", "A -[r]→ B", 1, "Drug"),
            explain_request("A的并发症用什么药？", "A -[r]→ B", "某实体"),
        ]
        for r in reqs:
            assert name not in r.system
            assert name not in r.user
            assert "SECRET" not in r.system and "SECRET" not in r.user

    def test_fingerprint_stable(self):
        a = LLMRequest("score", "s", "u")
        b = LLMRequest("score", "s", "u")
        c = LLMRequest("score", "s", "u2")
        assert a.fingerprint() == b.fingerprint()
        assert a.fingerprint() != c.fingerprint()


class TestSearchConfigLLM:
    def test_parses_llm_fields(self):
        from src.eval.runner import SearchConfig

        cfg = SearchConfig.from_dict(
            {"name": "C6", "kernel": "astar", "llm": True, "llm_budget": 10, "llm_weight": 1.5}
        )
        assert cfg.llm is True
        assert cfg.llm_budget == 10
        assert cfg.llm_weight == 1.5

    def test_defaults_off(self):
        from src.eval.runner import SearchConfig

        cfg = SearchConfig.from_dict({"name": "C1", "kernel": "bfs"})
        assert cfg.llm is False
        assert cfg.ml_model is None


class TestHybrid:
    def test_bounded_and_weighted(self, tmp_work):
        kg = make_kg()
        svc = LLMService(MockClient(), None, model="mock")
        base = HandHeuristic(kg=kg)
        hybrid = HybridHeuristic(base=base, service=svc, llm_weight=2.0, alpha=0.9)
        p = KGSearchProblem(ProblemSpec("q", "Disease:A", frozenset({"Drug:SECRET_NAME"}), 2, "Drug"), kg)
        ctx = HeuristicContext("A的并发症用什么药？", "Drug", 2)
        s = p.initial_state()
        svc.begin_question()
        h = hybrid.score(s, ctx)
        assert 0.0 <= h <= 1.0

    def test_zero_weight_equals_base(self, tmp_work):
        kg = make_kg()
        svc = LLMService(MockClient(), None, model="mock")
        base = HandHeuristic(kg=kg)
        hybrid = HybridHeuristic(base=base, service=svc, llm_weight=0.0, alpha=0.9)
        p = KGSearchProblem(ProblemSpec("q", "Disease:A", frozenset({"Drug:SECRET_NAME"}), 2, "Drug"), kg)
        ctx = HeuristicContext("A的并发症用什么药？", "Drug", 2)
        s = p.initial_state()
        svc.begin_question()
        assert hybrid.score(s, ctx) == pytest.approx(base.score(s, ctx), abs=1e-6)
