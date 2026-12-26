"""轻量专家规则引擎（开发文档 §8.4）。

只做两件事：**返回剪枝决定** 和 **返回降权系数**，不碰排序逻辑。

规则表（R2/R3 已由 problem.actions 实现，这里不重复）：

| 规则 | 条件 | 动作 |
|---|---|---|
| R1 末跳类型 | k=1 且目标实体类型 ≠ 答案类型 | 硬剪枝 |
| R4 枢纽惩罚 | 目标实体的入度 > P95 且类型不符 | 降权 0.5 |
| R6 禁忌冲突 | 刚走过的边是 treated_by，且该药对本路径上某个疾病有禁忌 | 降权 0.5 |

R1 只对**最后一跳**生效。若对每一跳都要求类型匹配，第一步就会被剪光
（疾病→并发症 得到的是疾病，而答案类型可能是药物）。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..kg.query import KGIndex
from ..search.problem import Action, KGSearchProblem, ProblemSpec, State


@dataclass(frozen=True)
class Decision:
    allow: bool
    weight: float = 1.0
    rule: str = ""


class RuleEngine:
    def __init__(
        self,
        kg: KGIndex,
        spec: ProblemSpec,
        p95_in_degree: int | None = None,
        hub_weight: float = 0.5,
        contra_weight: float = 0.5,
    ):
        self.kg = kg
        self.spec = spec
        self.p95_in = p95_in_degree if p95_in_degree is not None else _p95_in_degree(kg)
        self.hub_weight = hub_weight
        self.contra_weight = contra_weight

    def _type_ok(self, entity: str) -> bool:
        if self.spec.answer_type is None:
            return True
        return self.kg.entity_type(entity) == self.spec.answer_type

    # ---------------- 硬规则 ----------------

    def allow(self, s: State, a: Action) -> bool:
        # R1：最后一跳必须落到答案类型上，否则这棵子树不可能命中目标
        if s.k == 1 and not self._type_ok(a.tail):
            return False
        return True

    # ---------------- 软规则 ----------------

    def weight(self, s: State) -> tuple[float, str]:
        if not s.path:
            return 1.0, ""
        _head, rel, tail = s.path[-1]

        # R4：枢纽实体（被大量疾病指向）多半是噪声出口
        if not self._type_ok(tail) and self.kg.in_degree(tail) > self.p95_in:
            return self.hub_weight, "R4_hub"

        # R6：刚用了这个药，而它对本路径上的疾病有禁忌 → 高风险分支
        if rel == "treated_by":
            on_path = s.path_entities()
            for e in self.kg.out_edges(tail):
                if e.relation == "contraindication" and e.tail in on_path:
                    return self.contra_weight, "R6_contra"

        return 1.0, ""


_P95_CACHE: dict[int, int] = {}


def _p95_in_degree(kg: KGIndex) -> int:
    key = id(kg)
    if key in _P95_CACHE:
        return _P95_CACHE[key]
    degs = sorted(kg.in_degree(e) for e in kg.entities())
    idx = int(round(0.95 * (len(degs) - 1)))
    val = degs[idx] if degs else 1
    _P95_CACHE[key] = val
    return val
