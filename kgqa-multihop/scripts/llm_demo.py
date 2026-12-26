"""LLM 接入层演示：三角色调用 + 缓存命中 + 预算回退。

用法:
    python scripts/llm_demo.py              # Mock（离线，确定性）
    python scripts/llm_demo.py --live       # 走真实 API（需设置 DEEPSEEK_API_KEY）

演示内容：
1. 对同一路径打分两次 → 第二次命中缓存；
2. 合法性校验 + 自然语言解释；
3. 打印调用数、缓存命中率、回退次数。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.kg.query import KGIndex  # noqa: E402
from src.llm import (  # noqa: E402
    LLMCache,
    LLMConfig,
    LLMService,
    MockClient,
    OpenAICompatibleClient,
)
from src.search.problem import problem_from_question  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()

    questions = [
        json.loads(line)
        for line in (ROOT / "data" / "splits" / "test.jsonl").open(encoding="utf-8")
    ][: args.n]

    kg = KGIndex.from_files()
    cfg = LLMConfig()
    if args.live:
        client = OpenAICompatibleClient(cfg)
        model = cfg.model
    else:
        client = MockClient()
        model = "mock"

    cache = LLMCache(cache_dir=ROOT / "data" / "cache" / "llm", model=model)
    svc = LLMService(client, cache, model=model, budget_per_question=20)

    print(f"后端={'live:' + model if args.live else 'mock'}  题目 {len(questions)} 道\n")

    for q in questions:
        svc.begin_question()
        problem = problem_from_question(q, kg)
        s0 = problem.initial_state()

        score1 = svc.score(q["question"], s0.path, kg, s0.k, q["answer_type"])
        score2 = svc.score(q["question"], s0.path, kg, s0.k, q["answer_type"])

        actions = problem.actions(s0)
        legal = {"legal": "-", "reason": ""}
        if actions:
            a = actions[0]
            legal = svc.legality(q["question"], s0.path, kg, a.relation, a.tail)

        gold = q["gold_paths"][0]
        exp = svc.explain(q["question"], gold, kg, q["answer_names"][0])

        print(f"[{q['qid']}] {q['question']}")
        print(f"   root score: {score1:.3f} / 二次调用 {score2:.3f}")
        print(f"   legality: {legal['legal']}  ({legal['reason']})")
        print(f"   explain : {exp or '（空）'}")
        print()

    print("首轮统计:", json.dumps(svc.stats_dict(), ensure_ascii=False))

    # 第二轮：全部命中缓存
    for q in questions:
        svc.begin_question()
        problem = problem_from_question(q, kg)
        s0 = problem.initial_state()
        svc.score(q["question"], s0.path, kg, s0.k, q["answer_type"])
        actions = problem.actions(s0)
        if actions:
            svc.legality(q["question"], s0.path, kg, actions[0].relation, actions[0].tail)

    print("二轮统计:", json.dumps(svc.stats_dict(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
