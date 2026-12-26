"""启发函数（开发文档 §1.3 / §6.1 的实现）。

    h(s) = k − α · σ(s),   σ(s) = sigmoid(w · φ(s))

σ 只是「这个节点通向答案」的置信度；α 是把置信度换算成「预计能省几跳」的乐观系数，
由内核按 f = g + h = (K − k) + (k − ασ) = K − ασ 使用。

φ 的 5 个特征与 §6.1 一一对应。C2（α=0）时 f 恒为 K，A* 退化成层序扩展，
正好用来证明「有 h 不等于 h 有用」。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

from ..kg.query import KGIndex
from .problem import State


@dataclass(frozen=True)
class HeuristicContext:
    """一道题的启发式上下文（与搜索状态无关的常量部分）。"""

    question: str
    answer_type: str | None
    K: int


class Heuristic(Protocol):
    alpha: float
    name: str

    def score(self, s: State, ctx: HeuristicContext) -> float: ...


# 关系 → 问句里出现哪些词就算「对上了」
RELATION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "has_symptom": ("症状", "表现"),
    "symptom_of": ("症状", "表现", "病"),
    "treated_by": ("药", "治疗", "治"),
    "drug_for": ("药", "治疗", "治"),
    "has_complication": ("并发症", "并发"),
    "belongs_to": ("科",),
    "needs_exam": ("检查", "查"),
    "has_side_effect": ("副作用", "不良反应", "反应"),
    "contraindication": ("禁忌", "禁用"),
}

PHI_NAMES = ("类型匹配", "关系-问句重叠", "出度惩罚", "深度进度", "重复度")


class NullHeuristic:
    """σ ≡ 0。配 α=0 时 f 恒为 K。"""

    alpha = 0.0
    name = "null"

    def score(self, s: State, ctx: HeuristicContext) -> float:
        return 0.0


@dataclass
class HandHeuristic:
    """手工权重的启发函数（C3）。"""

    kg: KGIndex
    weights: tuple[float, ...] = (2.0, 1.0, -0.8, 0.3, -1.5)
    alpha: float = 0.9
    max_out_degree: int = field(init=False, default=1)

    name = "hand"

    def __post_init__(self) -> None:
        if len(self.weights) != len(PHI_NAMES):
            raise ValueError(f"权重维数应为 {len(PHI_NAMES)}，实际 {len(self.weights)}")
        self.max_out_degree = self.kg.max_out_degree

    # ---------------- 特征 ----------------

    def features(self, s: State, ctx: HeuristicContext) -> tuple[float, ...]:
        # f1 类型匹配：末实体类型 == 问句期望答案类型
        type_match = 0.0
        if ctx.answer_type is not None and self.kg.entity_type(s.entity) == ctx.answer_type:
            type_match = 1.0

        # f2 关系-问句重叠：路径上各关系的中文关键词有多少出现在问句里，取均值
        if s.path:
            hits = 0
            for _, rel, _ in s.path:
                words = RELATION_KEYWORDS.get(rel, ())
                if any(w in ctx.question for w in words):
                    hits += 1
            rel_overlap = hits / len(s.path)
        else:
            rel_overlap = 0.0

        # f3 出度惩罚：枢纽实体多半是噪声出口
        degree = math.log1p(self.kg.out_degree(s.entity)) / math.log1p(self.max_out_degree)

        # f4 深度进度
        progress = s.depth / max(ctx.K, 1)

        # f5 重复度：路径内实体重复比例（防环开启时恒为 0，保留以便消融）
        if s.path:
            ents = [h for h, _, _ in s.path] + [t for _, _, t in s.path]
            repeated = (len(ents) - len(set(ents))) / len(ents)
        else:
            repeated = 0.0

        return (type_match, rel_overlap, degree, progress, repeated)

    # ---------------- 打分 ----------------

    def z(self, s: State, ctx: HeuristicContext) -> float:
        """线性打分（logit），供混合启发式叠加外部信号。"""
        return sum(w * f for w, f in zip(self.weights, self.features(s, ctx)))

    def score(self, s: State, ctx: HeuristicContext) -> float:
        return 1.0 / (1.0 + math.exp(-self.z(s, ctx)))

    def phi_dict(self, s: State, ctx: HeuristicContext) -> dict[str, float]:
        return dict(zip(PHI_NAMES, self.features(s, ctx)))


def build_heuristic(kind: str, kg: KGIndex, alpha: float, weights: tuple[float, ...]) -> Heuristic:
    if kind == "null":
        return NullHeuristic()
    if kind == "hand":
        return HandHeuristic(kg=kg, weights=tuple(weights), alpha=alpha)
    raise ValueError(f"未知启发式: {kind}")
