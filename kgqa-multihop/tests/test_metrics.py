"""metrics.py 的单元测试：每个指标都用可手算的样例钉死口径。"""

import pytest

from src.eval.metrics import (
    accuracy,
    accuracy_all,
    avg_expanded,
    avg_steps,
    avg_steps_success,
    budget_exhausted_rate,
    effective_branching_factor,
    markdown_table,
    redundant_expansion_rate,
    redundant_path_ratio,
    summarize,
    summarize_by_hop,
)
from src.eval.types import EpisodeResult

P1 = (("Disease:A", "has_complication", "Disease:B"), ("Disease:B", "treated_by", "Drug:M"))
P2 = (("Disease:A", "has_symptom", "Symptom:x"),)
P3 = (("Disease:A", "has_symptom", "Symptom:y"),)


def make_success() -> EpisodeResult:
    return EpisodeResult(
        qid="q1",
        hop=2,
        answer_set=("Drug:M",),
        found=("Drug:M",),
        success=True,
        path=P1,
        expanded=10,
        generated=14,
        expansions=("Disease:A", "Disease:B", "Disease:B", "Drug:M"),
        complete_paths=(),
        goal_paths=(P1,),
    )


def make_failure() -> EpisodeResult:
    return EpisodeResult(
        qid="q2",
        hop=2,
        answer_set=("Drug:M",),
        found=(),
        success=False,
        path=None,
        expanded=20,
        generated=30,
        expansions=("Disease:A", "Disease:A", "Disease:B"),
        complete_paths=(P2, P3),
        goal_paths=(),
        budget_exhausted=True,
        llm_calls=4,
    )


@pytest.fixture
def results():
    return [make_success(), make_failure()]


class TestAccuracy:
    def test_basic(self, results):
        assert accuracy(results) == 0.5

    def test_empty(self):
        assert accuracy([]) == 0.0

    def test_all_answers(self):
        partial = EpisodeResult(
            qid="q", hop=2, answer_set=("A", "B"), found=("A",), success=True,
            path=P1, expanded=3, generated=3, expansions=("x",),
        )
        assert accuracy([partial]) == 1.0
        assert accuracy_all([partial]) == 0.0

    def test_all_answers_full_hit(self):
        full = EpisodeResult(
            qid="q", hop=2, answer_set=("A", "B"), found=("A", "B"), success=True,
            path=P1, expanded=3, generated=3, expansions=("x",),
        )
        assert accuracy_all([full]) == 1.0


class TestAverages:
    def test_avg_expanded_counts_failures(self, results):
        assert avg_expanded(results) == 15.0  # (10 + 20) / 2

    def test_avg_steps_failure_uses_hop(self, results):
        assert avg_steps(results) == 2.0  # 成功 2 步、失败按 hop=2 计

    def test_avg_steps_success_only(self, results):
        assert avg_steps_success(results) == 2.0

    def test_empty(self):
        assert avg_expanded([]) == 0.0
        assert avg_steps([]) == 0.0
        assert avg_steps_success([]) == 0.0


class TestRedundancy:
    def test_r1(self, results):
        # q1: 4 次扩展，重复 1 次；q2: 3 次扩展，重复 1 次 → 2/7
        assert redundant_expansion_rate(results) == pytest.approx(0.2857, abs=1e-4)

    def test_r1_no_duplicates(self):
        r = EpisodeResult(
            qid="q", hop=2, answer_set=(), found=(), success=False, path=None,
            expansions=("a", "b", "c"),
        )
        assert redundant_expansion_rate([r]) == 0.0

    def test_r2(self, results):
        # 死路 2 条，成功路径 1 条 → 2/3
        assert redundant_path_ratio(results) == pytest.approx(0.6667, abs=1e-4)

    def test_r2_no_terminal_paths(self):
        r = EpisodeResult(
            qid="q", hop=2, answer_set=(), found=(), success=False, path=None, expansions=("a",)
        )
        assert redundant_path_ratio([r]) == 0.0


class TestBranching:
    def test_b_star_success_only(self, results):
        # q1: 10^(1/2) = 3.1623；q2 失败不计
        assert effective_branching_factor(results) == 3.16

    def test_b_star_depth_one(self):
        r = EpisodeResult(
            qid="q", hop=1, answer_set=("x",), found=("x",), success=True,
            path=(("a", "r", "x"),), expanded=5, generated=5, expansions=("a",),
        )
        assert effective_branching_factor([r]) == 5.0

    def test_b_star_empty(self):
        assert effective_branching_factor([]) == 0.0


class TestBudget:
    def test_rate(self, results):
        assert budget_exhausted_rate(results) == 0.5

    def test_empty(self):
        assert budget_exhausted_rate([]) == 0.0


class TestSummarize:
    def test_keys_and_values(self, results):
        s = summarize(results)
        assert s["n"] == 2
        assert s["acc"] == 0.5
        assert s["expanded"] == 15.0
        assert s["r1"] == pytest.approx(0.2857, abs=1e-4)
        assert s["b_star"] == 3.16
        assert s["budget_exhausted"] == 0.5
        assert s["llm_calls"] == 2.0  # (0 + 4) / 2

    def test_empty(self):
        s = summarize([])
        assert s["n"] == 0 and s["acc"] == 0.0

    def test_by_hop(self, results):
        by = summarize_by_hop(results, hops=(2, 3))
        assert by[2]["n"] == 2
        assert by[3]["n"] == 0


class TestMarkdown:
    def test_format(self, results):
        md = markdown_table({"C1 BFS": summarize(results)})
        lines = md.splitlines()
        assert lines[0].startswith("| 配置 |")
        assert "C1 BFS" in lines[2]
        assert lines[2].count("|") == lines[0].count("|")
