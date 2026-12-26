"""把「配置 + 数据」跑成 EpisodeResult 序列。

配置是数据（JSON），不是代码分支——这是后面 8 组消融能只换配置不换代码的前提。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..kg.query import KGIndex
from ..search.heuristics import HandHeuristic, HeuristicContext, build_heuristic
from ..search.kernels import KERNELS
from ..search.kernels.base import Budget
from ..search.problem import problem_from_question
from .types import EpisodeResult

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = (2.0, 1.0, -0.8, 0.3, -1.5)


@dataclass(frozen=True)
class SearchConfig:
    name: str
    kernel: str
    heuristic: str
    alpha: float = 0.0
    weights: tuple[float, ...] = DEFAULT_WEIGHTS
    max_expanded: int = 10_000
    # 机器学习路径分类器（C5）：给了模型就走 MLHeuristic
    ml_model: str | None = None
    ml_weight: float = 1.5
    # LLM 打分（C6）：llm=True 时走 HybridHeuristic
    llm: bool = False
    llm_budget: int = 40
    llm_weight: float = 2.0
    # 专家规则（C7）：硬剪枝 + 软降权
    rules: bool = False
    rules_soft: bool = True  # False 时只保留 R1 硬剪枝

    @classmethod
    def from_dict(cls, d: dict) -> "SearchConfig":
        return cls(
            name=d["name"],
            kernel=d["kernel"],
            heuristic=d.get("heuristic", "null"),
            alpha=float(d.get("alpha", 0.0)),
            weights=tuple(d.get("weights", DEFAULT_WEIGHTS)),
            max_expanded=int(d.get("max_expanded", 10_000)),
            ml_model=d.get("ml_model"),
            ml_weight=float(d.get("ml_weight", 1.5)),
            llm=bool(d.get("llm", False)),
            llm_budget=int(d.get("llm_budget", 40)),
            llm_weight=float(d.get("llm_weight", 2.0)),
            rules=bool(d.get("rules", False)),
            rules_soft=bool(d.get("rules_soft", True)),
        )

    @classmethod
    def from_file(cls, path: Path) -> "SearchConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _build_heuristic(cfg: SearchConfig, kg: KGIndex):
    if cfg.llm:
        from ..llm import LLMCache, LLMConfig, LLMService, OpenAICompatibleClient
        from ..search.hybrid import HybridHeuristic

        llm_cfg = LLMConfig()
        client = OpenAICompatibleClient(llm_cfg)
        cache = LLMCache(cache_dir=ROOT / "data" / "cache" / "llm", model=llm_cfg.model)
        service = LLMService(client, cache, model=llm_cfg.model, budget_per_question=cfg.llm_budget)
        base = HandHeuristic(kg=kg, weights=tuple(cfg.weights), alpha=cfg.alpha)
        return HybridHeuristic(base=base, service=service, llm_weight=cfg.llm_weight, alpha=cfg.alpha)
    if cfg.ml_model:
        from ..ml.path_value import PathScorer
        from ..search.augmented import MLHeuristic

        model_path = Path(cfg.ml_model)
        if not model_path.is_absolute():
            model_path = ROOT / model_path
        scorer = PathScorer.load(kg, model_path)
        base = HandHeuristic(kg=kg, weights=tuple(cfg.weights), alpha=cfg.alpha)
        return MLHeuristic(base=base, scorer=scorer, weight=cfg.ml_weight, alpha=cfg.alpha)
    return build_heuristic(cfg.heuristic, kg, cfg.alpha, cfg.weights)


def run_config(
    questions: list[dict],
    kg: KGIndex,
    cfg: SearchConfig,
    progress: bool = False,
) -> list[EpisodeResult]:
    kernel = KERNELS.get(cfg.kernel)
    if kernel is None:
        raise ValueError(f"未知内核: {cfg.kernel}")
    heuristic = _build_heuristic(cfg, kg)
    budget = Budget(cfg.max_expanded)

    results: list[EpisodeResult] = []
    total = len(questions)
    for i, q in enumerate(questions, 1):
        problem = problem_from_question(q, kg)
        ctx = HeuristicContext(question=q["question"], answer_type=q.get("answer_type"), K=q["hop"])

        h = heuristic
        if cfg.rules:
            from ..rules.engine import RuleEngine
            from ..search.problem import ProblemConfig
            from ..search.rule_aware import RuleAwareHeuristic

            engine = RuleEngine(
                kg,
                problem.spec,
                hub_weight=0.5 if cfg.rules_soft else 1.0,
                contra_weight=0.5 if cfg.rules_soft else 1.0,
            )
            problem = problem_from_question(q, kg, ProblemConfig(action_filter=engine.allow))
            h = RuleAwareHeuristic(base=heuristic, engine=engine, alpha=cfg.alpha)

        if hasattr(h, "begin_question"):
            h.begin_question()
        results.append(kernel.search(problem, h, ctx, budget))
        if progress and (i % 25 == 0 or i == total):
            print(f"    [{cfg.name}] {i}/{total}", flush=True)
    return results
