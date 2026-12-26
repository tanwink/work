"""LLM 审计：误剪率（A4）、分数区分度、问句敏感性（A2）。

回答两个决定性问题：
1. legality 能不能当**硬过滤**用？→ gold 路径上被判非法的比例（误剪率）
2. score 能不能当 **h 的一项**用？→ 根节点上 gold 动作的排名（top-1 / MRR）

同时对比两版 legality prompt：严格版（"是否语义一致"）vs 宽松版（"是否可能通向答案"）。

用法:
    python scripts/llm_audit.py --n 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.kg.query import KGIndex  # noqa: E402
from src.llm import LLMCache, LLMConfig, LLMService, OpenAICompatibleClient  # noqa: E402
from src.search.problem import Action, problem_from_question  # noqa: E402

VARIANTS = ("strict", "loose")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--split", default="test")
    ap.add_argument("--budget", type=int, default=60)
    args = ap.parse_args()

    questions = [
        json.loads(line)
        for line in (ROOT / "data" / "splits" / f"{args.split}.jsonl").open(encoding="utf-8")
    ][: args.n]
    kg = KGIndex.from_files()

    cfg = LLMConfig()
    client = OpenAICompatibleClient(cfg)
    cache = LLMCache(cache_dir=ROOT / "data" / "cache" / "llm", model=cfg.model)
    svc = LLMService(client, cache, model=cfg.model, budget_per_question=args.budget)

    # ---------------- A4：两个 prompt 变体的误剪率
    prune_stats = {v: {"edges": 0, "pruned": 0, "examples": []} for v in VARIANTS}
    for q in questions:
        problem = problem_from_question(q, kg)
        gold_path = q["gold_paths"][0]
        for variant in VARIANTS:
            svc.begin_question()
            s = problem.initial_state()
            for _, rel, tail in gold_path:
                res = svc.legality(q["question"], s.path, kg, rel, tail, variant=variant)
                prune_stats[variant]["edges"] += 1
                if res["legal"] == 0:
                    prune_stats[variant]["pruned"] += 1
                    if len(prune_stats[variant]["examples"]) < 3:
                        prune_stats[variant]["examples"].append(
                            (q["qid"], rel, kg.name(tail), res["reason"])
                        )
                s = problem.transition(s, Action(rel, tail))

    print(f"样本 {len(questions)} 题 / split={args.split}\n")
    print("== A4 误剪率（legality 判 gold 边为非法）==")
    for variant in VARIANTS:
        st = prune_stats[variant]
        rate = st["pruned"] / max(st["edges"], 1)
        print(f"  {variant:6s}: {st['pruned']:2d}/{st['edges']:2d} = {rate:.1%}")
        for ex in st["examples"]:
            print(f"      {ex[0]}  -[{ex[1]}]→ {ex[2]}   理由: {ex[3]}")

    # ---------------- A4b：对「错误动作」的拒绝率（判断是不是橡皮图章）
    wrong_stats = {v: {"total": 0, "rejected": 0} for v in VARIANTS}
    for q in questions:
        problem = problem_from_question(q, kg)
        root = problem.initial_state()
        first_edge = q["gold_paths"][0][0]
        gold_first = (first_edge[1], first_edge[2])
        wrong = [a for a in problem.actions(root) if (a.relation, a.tail) != gold_first]
        for variant in VARIANTS:
            svc.begin_question()
            for a in wrong:
                res = svc.legality(q["question"], (), kg, a.relation, a.tail, variant=variant)
                wrong_stats[variant]["total"] += 1
                if res["legal"] == 0:
                    wrong_stats[variant]["rejected"] += 1

    print("\n== A4b 错误动作拒绝率（越高越有区分力）==")
    for variant in VARIANTS:
        st = wrong_stats[variant]
        rate = st["rejected"] / max(st["total"], 1)
        print(f"  {variant:6s}: {st['rejected']:2d}/{st['total']:2d} = {rate:.1%}")

    # ---------------- 区分度 + A2
    top1 = 0
    rr_sum = 0.0
    ranked_qs = 0
    saturated = 0
    all_scores: list[float] = []
    swap_deltas: list[float] = []

    for idx, q in enumerate(questions):
        svc.begin_question()
        problem = problem_from_question(q, kg)
        gold_path = q["gold_paths"][0]
        gold_first = (gold_path[0][1], gold_path[0][2])

        root = problem.initial_state()
        actions = problem.actions(root)
        if len(actions) < 2:
            continue

        scored = []
        for a in actions:
            s1 = problem.transition(root, a)
            sc = svc.score(q["question"], s1.path, kg, s1.k, q["answer_type"])
            scored.append(((a.relation, a.tail), sc))
            all_scores.append(sc)
        scored.sort(key=lambda x: -x[1])

        ranked_qs += 1
        rank = next(i for i, (key, _) in enumerate(scored, 1) if key == gold_first)
        top1 += int(rank == 1)
        rr_sum += 1.0 / rank
        if len({round(sc, 2) for _, sc in scored}) == 1:
            saturated += 1

        other = questions[(idx + 1) % len(questions)]
        gold_state = problem.transition(root, Action(gold_first[0], gold_first[1]))
        base = svc.score(q["question"], gold_state.path, kg, gold_state.k, q["answer_type"])
        swapped = svc.score(other["question"], gold_state.path, kg, gold_state.k, q["answer_type"])
        swap_deltas.append(abs(base - swapped))

    print("\n== 区分度（根节点上 gold 动作的排名）==")
    if ranked_qs:
        print(f"  可排名题数 : {ranked_qs}")
        print(f"  top-1 命中 : {top1}/{ranked_qs} = {top1/ranked_qs:.1%}")
        print(f"  MRR        : {rr_sum/ranked_qs:.3f}")
        if all_scores:
            print(f"  分数均值   : {sum(all_scores)/len(all_scores):.3f}  "
                  f"区间 [{min(all_scores):.2f}, {max(all_scores):.2f}]")
            print(f"  同题分数全同（饱和）: {saturated}/{ranked_qs}")

    print("\n== A2 问句置换对照 ==")
    if swap_deltas:
        print(f"  平均 |Δscore| = {sum(swap_deltas)/len(swap_deltas):.3f}")
        print("  （若接近 0，说明模型没在看问句，只按实体名猜）")

    print("\n调用统计:", json.dumps(svc.stats_dict(), ensure_ascii=False))

    summary = {
        "split": args.split,
        "n_questions": len(questions),
        "false_prune": {
            v: {
                "pruned": prune_stats[v]["pruned"],
                "edges": prune_stats[v]["edges"],
                "rate": round(prune_stats[v]["pruned"] / max(prune_stats[v]["edges"], 1), 4),
            }
            for v in VARIANTS
        },
        "wrong_rejection": {
            v: {
                "rejected": wrong_stats[v]["rejected"],
                "total": wrong_stats[v]["total"],
                "rate": round(wrong_stats[v]["rejected"] / max(wrong_stats[v]["total"], 1), 4),
            }
            for v in VARIANTS
        },
        "ranking": {
            "n": ranked_qs,
            "top1": round(top1 / ranked_qs, 4) if ranked_qs else None,
            "mrr": round(rr_sum / ranked_qs, 4) if ranked_qs else None,
            "saturated": saturated,
            "score_mean": round(sum(all_scores) / len(all_scores), 4) if all_scores else None,
        },
        "question_swap_delta": round(sum(swap_deltas) / len(swap_deltas), 4) if swap_deltas else None,
        "usage": svc.stats_dict(),
    }
    out = ROOT / "experiments" / "results" / f"llm_audit_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
