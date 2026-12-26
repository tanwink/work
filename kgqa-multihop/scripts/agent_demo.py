"""智能体演示：给定问题，看它如何自己选跳数、重试、解释。

用法:
    python scripts/agent_demo.py --n 3
    python scripts/agent_demo.py --qid 4hop_4A_0360 --explain
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.controller import AgentConfig, ReasoningAgent, trace_text  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--qid", default="")
    ap.add_argument("--explain", action="store_true")
    args = ap.parse_args()

    questions = [
        json.loads(line)
        for line in (ROOT / "data" / "splits" / "test.jsonl").open(encoding="utf-8")
    ]
    if args.qid:
        questions = [q for q in questions if q["qid"] == args.qid]
        if not questions:
            print(f"[错误] 找不到 {args.qid}")
            return 1
    else:
        questions = questions[: args.n]

    kg = KGIndex.from_files()

    service = None
    if args.explain:
        from src.llm import LLMCache, LLMConfig, LLMService, OpenAICompatibleClient

        cfg = LLMConfig()
        service = LLMService(OpenAICompatibleClient(cfg), LLMCache(model=cfg.model), model=cfg.model)
        print(f"[LLM] {cfg.model} 已启用（解释角色）\n")

    agent = ReasoningAgent(kg, AgentConfig(), llm_service=service)

    ok = 0
    for q in questions:
        print("=" * 70)
        print(f"[{q['qid']}] {q['question']}")
        print(f"  真实跳数={q['hop']}  答案={q['answer_names'][:3]}")
        r = agent.solve(q, explain=args.explain)
        print(trace_text(r))
        if r.success:
            ok += 1
            print(f"  → 命中：{kg.name(r.answer)}（推断跳数 K={r.hop}，"
                  f"总扩展 {r.stats['total_expanded']}，尝试 {r.stats['attempts']} 次）")
        else:
            print(f"  → 失败：{r.stats.get('failed_reason')}")

    print("=" * 70)
    print(f"命中 {ok}/{len(questions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
