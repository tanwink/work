"""推理智能体的控制器：观察 → 决策 → 行动 → 观察 的循环。

它和"跑一次搜索"的区别在于**会做决策**：

1. 不知道跳数 → 按 2/3/4 逐个假设，用观察结果排除；
2. 预算耗尽（而不是"找不到"）→ 提高预算重试，而不是直接放弃；
3. 命中后 → 追加规则检查与自然语言解释，再交付结果。

跳数候选与预算升级策略来自 C1–C8 的实测结论，不是拍脑袋：
4 跳 BFS 需约 232 次扩展，所以预算取 10000 足够，耗尽的只会是"方向错了"。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..kg.query import KGIndex
from .tools import ExplainTool, Observation, RuleCheckTool, SearchTool

DEFAULT_WEIGHTS = (0.3697, 2.7567, -0.6861, -0.1668, 0.1119)


@dataclass
class AgentConfig:
    hop_candidates: tuple[int, ...] = (2, 3, 4)
    alpha: float = 0.686
    weights: tuple[float, ...] = DEFAULT_WEIGHTS
    budget: int = 10_000
    budget_escalation: float = 2.0
    max_attempts: int = 6
    kernel: str = "astar"


@dataclass
class AgentResult:
    success: bool
    answer: str | None
    path: tuple | None
    hop: int | None
    steps: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    explanation: str | None = None

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "answer": self.answer,
            "hop": self.hop,
            "steps": len(self.steps),
            "stats": self.stats,
            "explanation": self.explanation,
        }


class ReasoningAgent:
    def __init__(self, kg: KGIndex, config: AgentConfig | None = None, llm_service=None):
        self.kg = kg
        self.cfg = config or AgentConfig()
        self.search = SearchTool(kg, self.cfg.weights, self.cfg.alpha, self.cfg.kernel)
        self.rules = RuleCheckTool(kg)
        self.explain = ExplainTool(llm_service, kg) if llm_service else None

    # ---------------- 主循环 ----------------

    def solve(self, q: dict, explain: bool = False) -> AgentResult:
        steps: list[dict] = []
        budget = self.cfg.budget
        attempts = 0
        total_expanded = 0
        hops_tried: list[int] = []

        for hop in self.cfg.hop_candidates:
            escalated = False
            while attempts < self.cfg.max_attempts:
                attempts += 1
                hops_tried.append(hop)
                obs = self.search.run(q, hop, budget)
                total_expanded += int(obs.data.get("expanded", 0))
                steps.append(
                    {
                        "step": attempts,
                        "action": "search",
                        "args": {"hop": hop, "budget": budget},
                        "observation": obs.to_dict(),
                    }
                )

                if obs.ok:
                    return self._finish(q, hop, obs, steps, attempts, total_expanded, hops_tried, explain)

                # 观察 → 决策：预算耗尽说明"没找完"，值得加预算重试；否则是"方向错"，换跳数
                if not obs.data.get("budget_exhausted") or escalated:
                    break
                budget = int(budget * self.cfg.budget_escalation)
                escalated = True

            budget = self.cfg.budget  # 换跳数时重置预算

        return AgentResult(
            success=False,
            answer=None,
            path=None,
            hop=None,
            steps=steps,
            stats={
                "attempts": attempts,
                "total_expanded": total_expanded,
                "hops_tried": hops_tried,
                "failed_reason": "所有跳数与预算组合都未命中",
            },
        )

    # ---------------- 命中后的收尾 ----------------

    def _finish(self, q, hop, obs: Observation, steps, attempts, total_expanded, hops_tried, explain) -> AgentResult:
        path = obs.data["path"]
        answer = obs.data["answer"]

        chk = self.rules.run(q, path)
        steps.append({"step": attempts + 1, "action": "rule_check", "args": {"path_len": len(path)}, "observation": chk.to_dict()})

        explanation = None
        if explain and self.explain is not None:
            ex = self.explain.run(q, path, answer)
            steps.append({"step": attempts + 2, "action": "explain", "args": {}, "observation": ex.to_dict()})
            explanation = ex.data.get("explanation") or None

        return AgentResult(
            success=True,
            answer=answer,
            path=path,
            hop=hop,
            steps=steps,
            stats={
                "attempts": attempts,
                "total_expanded": total_expanded,
                "hops_tried": hops_tried,
                "risk": chk.data.get("risk"),
            },
            explanation=explanation,
        )


def trace_text(result: AgentResult) -> str:
    """把轨迹渲染成可读文本（答辩演示用）。"""
    lines = []
    for s in result.steps:
        obs = s["observation"]
        if s["action"] == "search":
            if obs["success"]:
                status = "命中"
                why = ""
            else:
                status = "未命中"
                why = "，预算耗尽" if obs.get("budget_exhausted") else "，方向错"
            lines.append(
                f"  [{s['step']}] 搜索 K={s['args']['hop']} budget={s['args']['budget']} "
                f"→ {status}（扩展 {obs['expanded']}{why}）"
            )
        elif s["action"] == "rule_check":
            lines.append(f"  [{s['step']}] 规则检查 → 风险={obs['risk']}")
        elif s["action"] == "explain":
            lines.append(f"  [{s['step']}] 生成解释 → {(obs.get('explanation') or '（空）')[:40]}")
    return "\n".join(lines)
