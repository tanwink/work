"""路径价值分类器测试：距离计算、样本构造、训练与打分。"""

import numpy as np
import pytest

from src.kg.query import KGIndex
from src.ml.path_value import (
    FeatureExtractor,
    PathScorer,
    build_matrix,
    dist_to_answers,
    enumerate_states,
    save_model,
    train_model,
)
from src.search.heuristics import HeuristicContext
from src.search.problem import KGSearchProblem, ProblemSpec

QUESTIONS = [
    {
        "qid": "q1",
        "question": "A的并发症常用什么药？",
        "topic_entity": "Disease:A",
        "answers": ["Drug:M"],
        "hop": 2,
        "answer_type": "Drug",
        "gold_paths": [[["Disease:A", "has_complication", "Disease:B"], ["Disease:B", "treated_by", "Drug:M"]]],
    },
    {
        "qid": "q2",
        "question": "A有什么症状？",
        "topic_entity": "Disease:A",
        "answers": ["Symptom:x"],
        "hop": 2,
        "answer_type": "Symptom",
        "gold_paths": [[["Disease:A", "symptom_of", "Symptom:x"]]],
    },
]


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


class TestDist:
    def test_reverse_bfs(self):
        kg = make_kg()
        d = dist_to_answers(kg, frozenset({"Drug:M"}), 3)
        assert d["Drug:M"] == 0
        assert d["Disease:B"] == 1
        assert d["Disease:A"] == 2

    def test_respects_max_hops(self):
        kg = make_kg()
        d = dist_to_answers(kg, frozenset({"Drug:M"}), 1)
        assert "Disease:A" not in d


class TestStates:
    def test_enumerate(self):
        kg = make_kg()
        p = KGSearchProblem(ProblemSpec("q1", "Disease:A", frozenset({"Drug:M"}), 2, "Drug"), kg)
        states = enumerate_states(p, max_states=50)
        assert states[0].entity == "Disease:A"
        assert all(s.depth <= 2 for s in states)

    def test_cap(self):
        kg = make_kg()
        p = KGSearchProblem(ProblemSpec("q1", "Disease:A", frozenset({"Drug:M"}), 2, "Drug"), kg)
        assert len(enumerate_states(p, max_states=1)) == 1


class TestMatrix:
    def test_shape_and_balance(self):
        kg = make_kg()
        X, y, g = build_matrix(QUESTIONS[:1], kg)
        assert X.shape[1] == 8
        assert len(X) == len(y) == len(g)
        assert set(np.unique(y)) <= {0, 1}

    def test_label_modes_differ(self):
        kg = make_kg()
        _, y1, _ = build_matrix(QUESTIONS[:1], kg, label_mode="reach")
        _, y2, _ = build_matrix(QUESTIONS[:1], kg, label_mode="gold_prefix")
        assert y1.sum() >= y2.sum(), "reach 标签应比 gold_prefix 宽松"

    def test_features_bounded(self):
        kg = make_kg()
        ex = FeatureExtractor(kg=kg)
        p = KGSearchProblem(ProblemSpec("q1", "Disease:A", frozenset({"Drug:M"}), 2, "Drug"), kg)
        ctx = HeuristicContext("A的并发症用什么药？", "Drug", 2)
        for s in enumerate_states(p, max_states=20):
            f = ex(s, ctx)
            assert len(f) == 8
            assert all(np.isfinite(x) for x in f)


class TestTrain:
    def test_train_and_metrics(self):
        kg = make_kg()
        X, y, g = build_matrix(QUESTIONS, kg)
        if len(np.unique(y)) < 2:
            pytest.skip("样本类别不足")
        model, metrics = train_model(X, y, g, seed=0)
        for k in ("pr_auc", "roc_auc", "coef"):
            assert k in metrics
        assert set(metrics["coef"]) == set(
            ("类型匹配", "关系重叠", "出度惩罚", "深度进度", "重复度", "入度", "出边相关率", "答案可达率")
        )

    def test_save_load_predict(self, tmp_work):
        kg = make_kg()
        X, y, g = build_matrix(QUESTIONS, kg)
        if len(np.unique(y)) < 2:
            pytest.skip("样本类别不足")
        model, _ = train_model(X, y, g, seed=0)
        path = save_model(model, tmp_work / "m.joblib")
        scorer = PathScorer.load(kg, path)

        p = KGSearchProblem(ProblemSpec("q1", "Disease:A", frozenset({"Drug:M"}), 2, "Drug"), kg)
        ctx = HeuristicContext("A的并发症用什么药？", "Drug", 2)
        prob = scorer(p.initial_state(), ctx)
        assert 0.0 <= prob <= 1.0
