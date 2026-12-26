"""问答集生成的单元测试：路径枚举、配额分配、组装、划分与校验。"""

import random

import pytest

from src.data.build_questions import (
    HOP_QUOTA,
    SHAPES,
    Candidate,
    Shape,
    add_distractors,
    allocate,
    build_questions,
    enumerate_paths,
    make_candidates,
    render,
    split_by_topic,
    verify_questions,
)
from src.kg.schema import EType


def tiny_kg():
    """Disease:A --comp--> Disease:B --treated_by--> Drug:M --drug_for--> Disease:A / Disease:C"""
    adj = {
        "Disease:A": [("has_complication", "Disease:B"), ("has_symptom", "Symptom:x")],
        "Disease:B": [("treated_by", "Drug:M"), ("has_symptom", "Symptom:y")],
        "Disease:C": [],
        "Drug:M": [("drug_for", "Disease:A"), ("drug_for", "Disease:C")],
        "Symptom:x": [("symptom_of", "Disease:A")],
        "Symptom:y": [("symptom_of", "Disease:B")],
    }
    entities = {
        "Disease:A": {"id": "Disease:A", "name": "A", "type": "Disease", "out_degree": 2},
        "Disease:B": {"id": "Disease:B", "name": "B", "type": "Disease", "out_degree": 2},
        "Disease:C": {"id": "Disease:C", "name": "C", "type": "Disease", "out_degree": 0},
        "Drug:M": {"id": "Drug:M", "name": "M", "type": "Drug", "out_degree": 2},
        "Symptom:x": {"id": "Symptom:x", "name": "x", "type": "Symptom", "out_degree": 1},
        "Symptom:y": {"id": "Symptom:y", "name": "y", "type": "Symptom", "out_degree": 1},
    }
    return adj, entities


class TestEnumeratePaths:
    def test_exact_relation_sequence(self):
        adj, _ = tiny_kg()
        paths = enumerate_paths(adj, "Disease:A", ("has_complication", "treated_by"))
        assert len(paths) == 1
        assert paths[0] == (
            ("Disease:A", "has_complication", "Disease:B"),
            ("Disease:B", "treated_by", "Drug:M"),
        )

    def test_no_revisit(self):
        adj, _ = tiny_kg()
        # A -> B -> A -> ... 不允许回到起点
        paths = enumerate_paths(adj, "Disease:A", ("has_complication", "treated_by", "drug_for", "has_complication"))
        assert all(p[-1][2] != "Disease:A" for p in paths)

    def test_respects_max_paths(self):
        adj = {"Disease:S": [("has_complication", f"Disease:{i}") for i in range(50)]}
        paths = enumerate_paths(adj, "Disease:S", ("has_complication",), max_paths=7)
        assert len(paths) == 7

    def test_empty_when_relation_mismatch(self):
        adj, _ = tiny_kg()
        assert enumerate_paths(adj, "Disease:A", ("treated_by",)) == []


class TestAllocate:
    @pytest.mark.parametrize("quota,avail", [(10, [5, 5, 5]), (100, [1, 2, 3]), (7, [0, 10, 0])])
    def test_sum_never_exceeds_quota_or_availability(self, quota, avail):
        alloc = allocate(quota, avail)
        assert sum(alloc) <= quota
        assert all(a <= b for a, b in zip(alloc, avail))

    def test_proportional(self):
        alloc = allocate(100, [40, 40, 40])
        assert sum(alloc) == 100
        assert max(alloc) - min(alloc) <= 1

    def test_zero_availability(self):
        assert allocate(10, [0, 0]) == [0, 0]


class TestMakeCandidates:
    def test_two_hop_candidate(self):
        adj, entities = tiny_kg()
        shape = next(s for s in SHAPES if s.id == "2A")
        cands = make_candidates(adj, entities, shape, random.Random(0))
        assert len(cands) == 1
        assert cands[0].topic == "Disease:A"
        assert cands[0].answers == ["Drug:M"]
        assert len(cands[0].paths) == 1

    def test_excludes_topic_from_answers(self):
        adj, entities = tiny_kg()
        shape = next(s for s in SHAPES if s.id == "3A")  # comp -> treated_by -> drug_for
        cands = make_candidates(adj, entities, shape, random.Random(0))
        assert cands
        for c in cands:
            assert c.topic not in c.answers


class TestRender:
    def test_variant_differs(self):
        shape = SHAPES[0]
        t0, id0 = render(shape, "高血压", 0)
        t1, id1 = render(shape, "高血压", 1)
        assert "高血压" in t0 and "高血压" in t1
        assert t0 != t1
        assert id0 != id1

    def test_variant_cycles(self):
        shape = SHAPES[0]
        n = len(shape.templates)
        _, id0 = render(shape, "高血压", 0)
        _, idn = render(shape, "高血压", n)
        assert id0 == idn
        assert id0.endswith("v1")

    def test_all_templates_contain_placeholder(self):
        for s in SHAPES:
            for t in s.templates:
                assert "{X}" in t


class TestShapeTable:
    def test_hop_matches_relation_count(self):
        for s in SHAPES:
            assert s.hop == len(s.relations)
            assert 2 <= s.hop <= 4

    def test_all_hops_covered(self):
        hops = {s.hop for s in SHAPES}
        assert hops == {2, 3, 4}

    def test_unique_ids(self):
        ids = [s.id for s in SHAPES]
        assert len(ids) == len(set(ids))


class TestVerifyQuestions:
    def make_q(self):
        return {
            "qid": "2hop_X_0000",
            "question": "A的并发症常用什么药？",
            "hop": 2,
            "shape_id": "2A",
            "topic_entity": "Disease:A",
            "answer_type": "Drug",
            "answers": ["Drug:M"],
            "gold_paths": [
                [["Disease:A", "has_complication", "Disease:B"], ["Disease:B", "treated_by", "Drug:M"]]
            ],
        }

    def test_accepts_valid(self):
        adj, _ = tiny_kg()
        verify_questions([self.make_q()], adj)

    def test_rejects_missing_edge(self):
        adj, _ = tiny_kg()
        q = self.make_q()
        q["gold_paths"][0][1][2] = "Drug:Z"
        q["answers"] = ["Drug:Z"]
        with pytest.raises(AssertionError):
            verify_questions([q], adj)

    def test_rejects_wrong_length(self):
        adj, _ = tiny_kg()
        q = self.make_q()
        q["gold_paths"][0] = q["gold_paths"][0][:1]
        with pytest.raises(AssertionError):
            verify_questions([q], adj)

    def test_rejects_answer_not_terminal(self):
        adj, _ = tiny_kg()
        q = self.make_q()
        q["answers"] = ["Drug:Other"]
        with pytest.raises(AssertionError):
            verify_questions([q], adj)


class TestSplit:
    def test_no_topic_leakage(self):
        rng = random.Random(0)
        qs = []
        for i in range(60):
            topic = f"Disease:{i // 3}"  # 每个主题 3 题
            qs.append({"qid": f"q{i}", "hop": [2, 3, 4][i % 3], "topic_entity": topic, "answers": ["X"]})
        splits = split_by_topic(qs, rng)
        sets = {s: {q["topic_entity"] for q in v} for s, v in splits.items()}
        assert not (sets["train"] & sets["val"])
        assert not (sets["train"] & sets["test"])
        assert not (sets["val"] & sets["test"])
        assert sum(len(v) for v in splits.values()) == 60

    def test_ratios_close_to_target(self):
        rng = random.Random(1)
        qs = []
        for i in range(200):
            qs.append({"qid": f"q{i}", "hop": [2, 3, 4][i % 3], "topic_entity": f"Disease:{i}", "answers": ["X"]})
        splits = split_by_topic(qs, rng)
        assert abs(len(splits["train"]) - 120) <= 3
        assert abs(len(splits["val"]) - 40) <= 3
        assert abs(len(splits["test"]) - 40) <= 3


class TestBuildQuestions:
    def test_build_on_synthetic_kg(self):
        adj, entities = tiny_kg()
        qs, log = build_questions(adj, entities, random.Random(0), total=60)
        assert qs, "应生成题目"
        assert all(q["hop"] in (2, 3, 4) for q in qs)
        assert all(len(q["answers"]) >= 1 for q in qs)
        verify_questions(qs, adj)
        assert log

    def test_add_distractors_not_overlapping_answers(self):
        adj, entities = tiny_kg()
        qs, _ = build_questions(adj, entities, random.Random(0), total=10)
        add_distractors(qs, entities, random.Random(0), k=2)
        for q in qs:
            assert not (set(q["distractors"]) & set(q["answers"]))
