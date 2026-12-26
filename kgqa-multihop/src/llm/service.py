"""LLM 服务层：缓存 → 预算 → 调用 → 校验 → 回退。

三道闸门保证「LLM 挂了也不影响搜索」：
1. 预算：每题最多 N 次调用，超了直接给中性值；
2. 校验：输出不符合 schema 就重试一次，仍失败则回退；
3. 回退：合法性默认放行（1）、分数默认中性（0.5）、解释默认空串。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .cache import LLMCache
from .client import LLMClient, LLMRequest
from .prompts import explain_request, legality_request, render_path, score_request
from .schema import FALLBACKS, PARSERS
from ..kg.query import KGIndex


@dataclass
class LLMStats:
    calls: int = 0
    cache_hits: int = 0
    fallbacks: int = 0
    budget_exhausted: int = 0
    by_role: Counter = field(default_factory=Counter)

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "fallbacks": self.fallbacks,
            "budget_exhausted": self.budget_exhausted,
            "by_role": dict(self.by_role),
        }


class LLMService:
    def __init__(
        self,
        client: LLMClient,
        cache: LLMCache | None = None,
        model: str = "mock",
        budget_per_question: int = 40,
        enabled: bool = True,
    ):
        self.client = client
        self.cache = cache
        self.model = model
        self.budget_per_question = budget_per_question
        self.enabled = enabled
        self.stats = LLMStats()
        self._used_this_q = 0

    # ---------------- 生命周期 ----------------

    def begin_question(self) -> None:
        self._used_this_q = 0

    # ---------------- 核心 ----------------

    def _ask(self, req: LLMRequest) -> dict:
        parser = PARSERS[req.role]
        fallback = FALLBACKS[req.role]
        if not self.enabled:
            return fallback
        if self._used_this_q >= self.budget_per_question:
            self.stats.budget_exhausted += 1
            return fallback
        # 预算按「查询次数」计，缓存命中也算 —— 否则热缓存下能问更多状态，
        # 同一份配置会因为缓存冷热跑出不同结果（实测 15.80 vs 13.17）。
        self._used_this_q += 1

        if self.cache is not None:
            cached = self.cache.get(req.fingerprint())
            if cached is not None:
                parsed = parser(cached)
                if parsed is not None:
                    self.stats.cache_hits += 1
                    return parsed

        for _ in range(2):  # 首次 + 一次重试
            self.stats.calls += 1
            self.stats.by_role[req.role] += 1
            try:
                text = self.client.complete(req)
            except Exception:  # noqa: BLE001 - 任何异常都走回退
                continue
            parsed = parser(text)
            if parsed is not None:
                if self.cache is not None:
                    self.cache.put(req.fingerprint(), req.role, text)
                return parsed

        self.stats.fallbacks += 1
        return fallback

    # ---------------- 三个角色 ----------------

    def legality(
        self,
        question: str,
        path: tuple[tuple[str, str, str], ...],
        kg: KGIndex,
        relation: str,
        tail: str,
        variant: str = "strict",
    ) -> dict:
        req = legality_request(question, render_path(path, kg), relation, kg.name(tail), variant)
        return self._ask(req)

    def score(
        self,
        question: str,
        path: tuple[tuple[str, str, str], ...],
        kg: KGIndex,
        remaining: int,
        answer_type: str | None,
    ) -> float:
        req = score_request(question, render_path(path, kg), remaining, answer_type)
        return float(self._ask(req)["score"])

    def explain(
        self,
        question: str,
        path: tuple[tuple[str, str, str], ...],
        kg: KGIndex,
        answer_name: str,
    ) -> str:
        req = explain_request(question, render_path(path, kg), answer_name)
        return str(self._ask(req)["explanation"])

    # ---------------- 统计 ----------------

    def stats_dict(self) -> dict:
        d = self.stats.to_dict()
        if self.cache is not None:
            d["cache"] = self.cache.stats()
        return d
