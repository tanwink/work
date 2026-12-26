"""GA 模块测试：个体边界、算子确定性、适应度、进化不劣于手工基准。"""

import random

import pytest

from src.ga.evolve import GAConfig, evolve
from src.ga.fitness import FitnessConfig, evaluate
from src.ga.genome import (
    ALPHA_MAX,
    ALPHA_MIN,
    WEIGHT_MAX,
    WEIGHT_MIN,
    Genome,
    blx_alpha,
    mutate,
    random_genome,
)
from src.kg.query import KGIndex

QUESTIONS = [
    {
        "qid": "q1",
        "question": "A的并发症常用什么药？",
        "topic_entity": "Disease:A",
        "answers": ["Drug:M"],
        "hop": 2,
        "answer_type": "Drug",
    },
    {
        "qid": "q2",
        "question": "A有什么症状？",
        "topic_entity": "Disease:A",
        "answers": ["Symptom:x"],
        "hop": 2,
        "answer_type": "Symptom",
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
    types = {
        "Disease:A": "Disease",
        "Disease:B": "Disease",
        "Drug:M": "Drug",
        "Symptom:x": "Symptom",
    }
    return KGIndex(triples, types)


class TestGenome:
    def test_hand(self):
        g = Genome.hand()
        assert len(g.weights) == 5
        assert g.alpha == 0.9

    def test_genes_concat(self):
        g = Genome((1.0, 2.0, 3.0, 4.0, 5.0), 0.5)
        assert g.genes == (1.0, 2.0, 3.0, 4.0, 5.0, 0.5)

    def test_clip_bounds(self):
        g = Genome((10.0, -10.0, 0.0, 0.0, 0.0), 2.0).clipped()
        assert g.weights[0] == WEIGHT_MAX
        assert g.weights[1] == WEIGHT_MIN
        assert g.alpha == ALPHA_MAX

    def test_random_in_bounds(self):
        rng = random.Random(0)
        for _ in range(50):
            g = random_genome(rng)
            assert all(WEIGHT_MIN <= w <= WEIGHT_MAX for w in g.weights)
            assert ALPHA_MIN <= g.alpha <= ALPHA_MAX

    def test_roundtrip_dict(self):
        g = Genome((0.1, -0.2, 0.3, -0.4, 0.5), 0.6)
        assert Genome.from_dict(g.to_dict()).weights == pytest.approx(g.weights)
        assert Genome.from_dict(g.to_dict()).alpha == pytest.approx(g.alpha)


class TestOperators:
    def test_blx_in_bounds(self):
        rng = random.Random(1)
        p1, p2 = Genome.hand(), Genome((-2.0, 2.0, 0.0, 1.0, -1.0), 0.2)
        for _ in range(30):
            c = blx_alpha(p1, p2, rng)
            assert all(WEIGHT_MIN <= w <= WEIGHT_MAX for w in c.weights)
            assert ALPHA_MIN <= c.alpha <= ALPHA_MAX

    def test_blx_deterministic(self):
        p1, p2 = Genome.hand(), Genome((-2.0, 2.0, 0.0, 1.0, -1.0), 0.2)
        a = blx_alpha(p1, p2, random.Random(7))
        b = blx_alpha(p1, p2, random.Random(7))
        assert a == b

    def test_mutate_changes_and_stays_in_bounds(self):
        rng = random.Random(2)
        g = Genome.hand()
        changed = 0
        for _ in range(200):
            m = mutate(g, rng, sigma=0.1, prob=0.5)
            assert all(WEIGHT_MIN <= w <= WEIGHT_MAX for w in m.weights)
            assert ALPHA_MIN <= m.alpha <= ALPHA_MAX
            if m != g:
                changed += 1
        assert changed > 0


class TestFitness:
    def test_evaluate_keys(self):
        kg = make_kg()
        cfg = FitnessConfig(budget=100, bfs_reference=3.0)
        m = evaluate(Genome.hand(), QUESTIONS, kg, cfg)
        for key in ("fitness", "ratio", "acc", "expanded", "b_star"):
            assert key in m

    def test_fitness_formula(self):
        kg = make_kg()
        cfg = FitnessConfig(budget=100, bfs_reference=3.0, lam=0.5, max_ratio=3.0)
        m = evaluate(Genome.hand(), QUESTIONS, kg, cfg)
        assert m["fitness"] == pytest.approx(m["acc"] - 0.5 * m["ratio"], abs=1e-6)

    def test_ratio_capped(self):
        kg = make_kg()
        cfg = FitnessConfig(budget=100, bfs_reference=0.01, max_ratio=3.0)
        m = evaluate(Genome.hand(), QUESTIONS, kg, cfg)
        assert m["ratio"] <= 3.0 + 1e-9


class TestEvolve:
    def test_never_worse_than_hand(self):
        """手工个体是初始种群之一 + 精英保留 ⇒ 最优个体不劣于手工基准。"""
        kg = make_kg()
        fit = FitnessConfig(budget=100, bfs_reference=3.0)
        ga = GAConfig(pop=6, gens=3, seed=0, patience=10)
        res = evolve(QUESTIONS, kg, ga, fit, progress=False)
        hand = evaluate(Genome.hand(), QUESTIONS, kg, fit)
        assert res.best_val["fitness"] >= hand["fitness"] - 1e-9

    def test_history_shape(self):
        kg = make_kg()
        fit = FitnessConfig(budget=100, bfs_reference=3.0)
        ga = GAConfig(pop=4, gens=2, seed=1, patience=10)
        res = evolve(QUESTIONS, kg, ga, fit, progress=False)
        assert len(res.history) == res.generations_run
        for row in res.history:
            assert {"gen", "best_fit", "val_acc", "test_acc"} <= set(row)

    def test_deterministic(self):
        kg = make_kg()
        fit = FitnessConfig(budget=100, bfs_reference=3.0)
        ga = GAConfig(pop=4, gens=2, seed=5, patience=10)
        a = evolve(QUESTIONS, kg, ga, fit, progress=False)
        b = evolve(QUESTIONS, kg, ga, fit, progress=False)
        assert a.best == b.best
        assert a.best_val["fitness"] == b.best_val["fitness"]

    def test_early_stop(self):
        kg = make_kg()
        fit = FitnessConfig(budget=100, bfs_reference=3.0)
        ga = GAConfig(pop=4, gens=50, seed=3, patience=2)
        res = evolve(QUESTIONS, kg, ga, fit, progress=False)
        assert res.generations_run < 50
