"""多跳问答的状态空间形式化（开发文档 §2 的可执行版本）。

定义
----
状态  s = (entity, path, k)
      entity  当前所在实体
      path    已经走过的边序列，元素为 (head, relation, tail)
      k       剩余跳数，初始等于问题的 hop 数

动作  a = (relation, tail)，取自当前实体的出边
      合法性（基类）：k > 0 且 tail 不在 path 出现过的实体里
      —— 类型过滤、枢纽惩罚、LLM 校验属于「引导层」，通过 action_filter 注入，
         不写死在形式化里，否则后面的消融实验无法对比。

转移  T(s, a) = (a.tail, path + ((s.entity, a.relation, a.tail),), k - 1)
      确定性转移，无随机性 —— 这是 BFS / A* / MCTS 可比的前提。

目标  Goal(s) ⇔ s.entity ∈ answers ∧（若给定类型则匹配）∧ s.k = 0
      必须走满 K 跳，理由见 ProblemConfig.require_exact_hops。

代价  c(s, a) = 1，因此 g(s) = 已走边数 = hop - k

状态去重（visited 语义）
------------------------
完整状态含 path，直接拿它去重等于不做去重（每条路径都不同）。因此
visited 使用 (entity, k) 作为签名：同一实体在相同剩余跳数下，未来的
可达集合完全一致，可以安全合并。注意这会让「同一实体、不同深度」被
重复扩展，R1 冗余扩展率正是用来度量这部分开销的。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

from ..kg.query import KGIndex, OutEdge

Edge = tuple[str, str, str]  # (head, relation, tail)


@dataclass(frozen=True, slots=True)
class State:
    entity: str
    path: tuple[Edge, ...] = ()
    k: int = 0

    @property
    def depth(self) -> int:
        """已走边数。"""
        return len(self.path)

    @property
    def g(self) -> float:
        """累计代价（单位边代价）。"""
        return float(len(self.path))

    def signature(self) -> tuple[str, int]:
        """visited 去重签名。"""
        return (self.entity, self.k)

    def path_entities(self) -> frozenset[str]:
        """路径上出现过的全部实体（含当前实体），用于防环。"""
        ents = {self.entity}
        for h, _, t in self.path:
            ents.add(h)
            ents.add(t)
        return frozenset(ents)

    def last_edge(self) -> Edge | None:
        return self.path[-1] if self.path else None


Action = OutEdge


@dataclass(frozen=True)
class ProblemSpec:
    """一道题的形式化输入。"""

    qid: str
    topic_entity: str
    answers: frozenset[str]
    hop: int
    answer_type: str | None = None

    @classmethod
    def from_question(cls, q: dict) -> "ProblemSpec":
        return cls(
            qid=q["qid"],
            topic_entity=q["topic_entity"],
            answers=frozenset(q["answers"]),
            hop=int(q["hop"]),
            answer_type=q.get("answer_type"),
        )


@dataclass
class ProblemConfig:
    """可插拔的约束配置。默认全开基类规则，引导层规则留空。"""

    forbid_revisit: bool = True
    # 目标必须落在第 K 层（k == 0）。
    # 为什么不是「命中答案即可」：答案集是「某形状可达的全部终点」的并集，其中不少实体
    # 同时也被更短的路径连通（例如某药主治 A，而 A 的并发症 B 恰好也是它主治的病）。
    # 若允许提前终止，4 跳题可能 1~2 跳就被判成功——W1 实测：40 道 2 跳题里 8 道 1 跳命中，
    # 平均扩展数从数百掉到 51，准确率虚高到 100%。要求 k == 0 才符合「K 跳问答」的语义。
    require_exact_hops: bool = True
    # 专家规则 / LLM 校验的注入点：返回 False 表示该动作非法
    action_filter: Callable[[State, Action], bool] | None = None


class KGSearchProblem:
    """把 (KGIndex, ProblemSpec) 绑定成一个可搜索的问题实例。"""

    __slots__ = ("spec", "kg", "config")

    def __init__(self, spec: ProblemSpec, kg: KGIndex, config: ProblemConfig | None = None):
        if spec.topic_entity not in kg:
            raise ValueError(f"主题实体不在图谱中: {spec.topic_entity}")
        if spec.hop < 1:
            raise ValueError(f"hop 必须 >= 1，实际 {spec.hop}")
        self.spec = spec
        self.kg = kg
        self.config = config or ProblemConfig()

    # ---------------- 五元组 ----------------

    def initial_state(self) -> State:
        return State(entity=self.spec.topic_entity, path=(), k=self.spec.hop)

    def actions(self, s: State) -> tuple[Action, ...]:
        if s.k <= 0:
            return ()
        seen = s.path_entities() if self.config.forbid_revisit else frozenset({s.entity})
        out: list[Action] = []
        for e in self.kg.out_edges(s.entity):
            if e.tail in seen:
                continue
            if self.config.action_filter is not None and not self.config.action_filter(s, e):
                continue
            out.append(e)
        return tuple(out)

    def transition(self, s: State, a: Action) -> State:
        return State(
            entity=a.tail,
            path=s.path + ((s.entity, a.relation, a.tail),),
            k=s.k - 1,
        )

    def is_goal(self, s: State) -> bool:
        if self.config.require_exact_hops and s.k != 0:
            return False
        if s.entity not in self.spec.answers:
            return False
        if self.spec.answer_type is not None and self.kg.entity_type(s.entity) != self.spec.answer_type:
            return False
        return True

    def cost(self, s: State, a: Action) -> float:
        return 1.0

    # ---------------- 便捷方法 ----------------

    def is_terminal(self, s: State) -> bool:
        """既不能扩展、也不再是目标。"""
        return s.k <= 0 or not self.actions(s)

    def successors(self, s: State) -> Iterable[tuple[Action, State, float]]:
        for a in self.actions(s):
            yield a, self.transition(s, a), self.cost(s, a)

    def validate_path(self, path: Iterable[Edge]) -> bool:
        """校验一条路径是否与图谱一致（用于测试与 gold 路径核对）。"""
        prev = None
        for h, r, t in path:
            if not self.kg.has_edge(h, r, t):
                return False
            if prev is not None and h != prev:
                return False
            prev = t
        return True

    def replay(self, path: Iterable[Edge]) -> State:
        """按路径回放状态序列（测试用）。"""
        s = self.initial_state()
        for edge in path:
            h, r, t = edge
            if h != s.entity:
                raise ValueError(f"路径不连续: 期望从 {s.entity} 出发，实际 {h}")
            s = self.transition(s, Action(r, t))
        return s

    def branching(self, s: State) -> int:
        return len(self.actions(s))


def problem_from_question(q: dict, kg: KGIndex, config: ProblemConfig | None = None) -> KGSearchProblem:
    return KGSearchProblem(ProblemSpec.from_question(q), kg, config)
