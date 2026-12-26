"""遗传算法主循环：锦标赛选择 + BLX-α 交叉 + 高斯变异 + 精英保留。

设计要点（开发文档 §6.4 / §6.5）：
- 初始种群第 0 个个体固定为手工权重，保证 GA 的结果**不劣于** C3；
- 选择只用 val；test 每代记录一次，仅作诊断，从不参与选择；
- 早停：连续 patience 代最优适应度无提升；
- 去重缓存：精英会原样进入下一代，按基因组 key 缓存可省掉重复评估。
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from ..kg.query import KGIndex
from .fitness import FitnessConfig, evaluate
from .genome import Genome, blx_alpha, mutate, random_genome


@dataclass
class GAConfig:
    pop: int = 30
    gens: int = 40
    tournament: int = 3
    cx_prob: float = 0.8
    mut_prob: float = 0.2
    mut_sigma: float = 0.1
    elite: int = 2
    patience: int = 8
    seed: int = 42


@dataclass
class GAResult:
    best: Genome
    best_val: dict
    best_test: dict | None
    history: list[dict] = field(default_factory=list)
    generations_run: int = 0
    elapsed_s: float = 0.0


def _tournament(scored: list[tuple[dict, Genome]], rng: random.Random, k: int) -> Genome:
    contenders = rng.sample(scored, min(k, len(scored)))
    contenders.sort(key=lambda x: -x[0]["fitness"])
    return contenders[0][1]


def evolve(
    val_qs: list[dict],
    kg: KGIndex,
    ga_cfg: GAConfig,
    fit_cfg: FitnessConfig,
    test_qs: list[dict] | None = None,
    progress: bool = True,
) -> GAResult:
    rng = random.Random(ga_cfg.seed)
    t0 = time.perf_counter()

    population: list[Genome] = [Genome.hand()]
    while len(population) < ga_cfg.pop:
        population.append(random_genome(rng))

    cache: dict[tuple[float, ...], dict] = {}

    def eval_cached(g: Genome) -> dict:
        k = g.key()
        if k not in cache:
            cache[k] = evaluate(g, val_qs, kg, fit_cfg)
        return cache[k]

    best: Genome | None = None
    best_val: dict | None = None
    best_test: dict | None = None
    best_fit = float("-inf")
    stale = 0
    history: list[dict] = []
    gen_run = 0

    for gen in range(ga_cfg.gens):
        scored = [(eval_cached(g), g) for g in population]
        scored.sort(key=lambda x: (-x[0]["fitness"], x[1].key()))

        gen_best_val, gen_best = scored[0]
        mean_fit = sum(s["fitness"] for s, _ in scored) / len(scored)

        improved = gen_best_val["fitness"] > best_fit + 1e-9
        if improved:
            best, best_val, best_fit = gen_best, gen_best_val, gen_best_val["fitness"]
            stale = 0
            if test_qs is not None:
                best_test = evaluate(best, test_qs, kg, fit_cfg)
        else:
            stale += 1

        history.append(
            {
                "gen": gen,
                "best_fit": round(best_fit, 6),
                "gen_best_fit": round(gen_best_val["fitness"], 6),
                "mean_fit": round(mean_fit, 6),
                "val_acc": best_val["acc"],
                "val_expanded": best_val["expanded"],
                "test_acc": best_test["acc"] if best_test else None,
                "test_expanded": best_test["expanded"] if best_test else None,
                "weights": list(best.weights),
                "alpha": best.alpha,
            }
        )
        gen_run = gen + 1

        if progress:
            print(
                f"  gen {gen:02d}  best={best_fit:.4f}  gen_best={gen_best_val['fitness']:.4f}  "
                f"mean={mean_fit:.4f}  val_acc={best_val['acc']:.3f}  "
                f"val_exp={best_val['expanded']:.1f}"
                + (f"  test_acc={best_test['acc']:.3f}  test_exp={best_test['expanded']:.1f}" if best_test else ""),
                flush=True,
            )

        if stale >= ga_cfg.patience:
            if progress:
                print(f"  早停：连续 {ga_cfg.patience} 代无提升", flush=True)
            break

        # ---------------- 下一代 ----------------
        new_pop: list[Genome] = [g for _, g in scored[: ga_cfg.elite]]
        while len(new_pop) < ga_cfg.pop:
            p1 = _tournament(scored, rng, ga_cfg.tournament)
            p2 = _tournament(scored, rng, ga_cfg.tournament)
            child = blx_alpha(p1, p2, rng) if rng.random() < ga_cfg.cx_prob else p1
            child = mutate(child, rng, ga_cfg.mut_sigma, ga_cfg.mut_prob)
            new_pop.append(child)
        population = new_pop

    elapsed = time.perf_counter() - t0
    assert best is not None and best_val is not None
    return GAResult(
        best=best,
        best_val=best_val,
        best_test=best_test,
        history=history,
        generations_run=gen_run,
        elapsed_s=round(elapsed, 2),
    )
