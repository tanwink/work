"""GA 的个体表示：染色体 = [w1..w5, α]。

- 权重范围 [-3, 3]，α ∈ [0, 1]（α > 1 会让 h 越界，失去「可采纳」的性质）；
- 交叉用 BLX-α，变异用高斯扰动，两者都做边界裁剪，保证个体始终合法。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

N_WEIGHTS = 5
WEIGHT_MIN, WEIGHT_MAX = -3.0, 3.0
ALPHA_MIN, ALPHA_MAX = 0.0, 1.0

DEFAULT_WEIGHTS = (2.0, 1.0, -0.8, 0.3, -1.5)


@dataclass(frozen=True)
class Genome:
    weights: tuple[float, ...]
    alpha: float

    @property
    def genes(self) -> tuple[float, ...]:
        return self.weights + (self.alpha,)

    def clipped(self) -> "Genome":
        w = tuple(min(WEIGHT_MAX, max(WEIGHT_MIN, x)) for x in self.weights)
        a = min(ALPHA_MAX, max(ALPHA_MIN, self.alpha))
        return Genome(w, a)

    def key(self) -> tuple[float, ...]:
        return tuple(round(g, 4) for g in self.genes)

    def to_dict(self) -> dict:
        return {
            "weights": [round(x, 4) for x in self.weights],
            "alpha": round(self.alpha, 4),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Genome":
        return cls(tuple(float(x) for x in d["weights"]), float(d["alpha"]))

    @classmethod
    def hand(cls) -> "Genome":
        return cls(DEFAULT_WEIGHTS, 0.9)


def random_genome(rng: random.Random) -> Genome:
    w = tuple(rng.uniform(WEIGHT_MIN, WEIGHT_MAX) for _ in range(N_WEIGHTS))
    return Genome(w, rng.uniform(ALPHA_MIN, ALPHA_MAX))


def blx_alpha(p1: Genome, p2: Genome, rng: random.Random, alpha: float = 0.5) -> Genome:
    """BLX-α 交叉：每个基因在 [min−α·d, max+α·d] 内均匀采样。"""
    g1, g2 = p1.genes, p2.genes
    child = []
    for a, b in zip(g1, g2):
        lo, hi = min(a, b), max(a, b)
        d = hi - lo
        child.append(rng.uniform(lo - alpha * d, hi + alpha * d))
    return Genome(tuple(child[:-1]), child[-1]).clipped()


def mutate(g: Genome, rng: random.Random, sigma: float = 0.1, prob: float = 0.2) -> Genome:
    """逐基因高斯变异，步长为取值范围的 sigma 倍。"""
    genes = list(g.genes)
    for i, x in enumerate(genes):
        if rng.random() < prob:
            span = (WEIGHT_MAX - WEIGHT_MIN) if i < N_WEIGHTS else (ALPHA_MAX - ALPHA_MIN)
            genes[i] = x + rng.gauss(0.0, sigma * span)
    return Genome(tuple(genes[:-1]), genes[-1]).clipped()
