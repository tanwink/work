"""一次搜索（episode）的结果契约。

搜索内核（BFS / A* / MCTS）都产出这个结构，指标模块只依赖它，
从而保证「换内核不改指标、换指标不改内核」。
"""

from __future__ import annotations

from dataclasses import dataclass, field

Edge = tuple[str, str, str]


@dataclass
class EpisodeResult:
    qid: str
    hop: int
    answer_set: tuple[str, ...]
    found: tuple[str, ...]
    success: bool
    path: tuple[Edge, ...] | None

    # ---- 搜索过程量 ----
    expanded: int = 0
    generated: int = 0
    # 扩展顺序的实体 id 序列（含重复，用于计算冗余扩展率）
    expansions: tuple[str, ...] = ()
    # 走到 k=0 仍未命中答案的完整路径。
    # 口径：**生成即记录**（不要求被扩展），否则 R2 会随内核的提前终止策略漂移。
    complete_paths: tuple[tuple[Edge, ...], ...] = ()
    # 命中答案的路径（若命中多个答案，全部记录）
    goal_paths: tuple[tuple[Edge, ...], ...] = ()

    # ---- 资源 ----
    budget_exhausted: bool = False
    elapsed_ms: float = 0.0
    llm_calls: int = 0

    @property
    def steps(self) -> int:
        """推理步数：成功取答案路径长度，失败取预算跳数（口径见开发文档 §9.1）。"""
        if self.success and self.path is not None:
            return len(self.path)
        return self.hop

    @property
    def terminal_paths(self) -> tuple[tuple[Edge, ...], ...]:
        """全部终止路径 = 死路 + 成功路径。"""
        return self.complete_paths + self.goal_paths

    def __post_init__(self) -> None:
        if self.success and self.path is None:
            raise ValueError("success=True 时必须提供 path")
        if self.expanded < 0 or self.generated < 0:
            raise ValueError("expanded / generated 不能为负")
