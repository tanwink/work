"""形式化落地验证：在真实图谱上回放 gold 路径，并实测各层分支因子。

产出（报告第 9 章 Q1 需要的数据）：
- 450 题、1,424 条 gold 路径是否都能按 actions/transition 走通；
- 初始状态与沿 gold 路径各深度的实测分支因子；
- 每题的状态轨迹样例。

用法: python scripts/demo_formalization.py
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.kg.query import KGIndex  # noqa: E402
from src.search.problem import Action, problem_from_question  # noqa: E402


def main() -> int:
    kg = KGIndex.from_files()
    questions = [json.loads(l) for l in (ROOT / "data" / "processed" / "questions.jsonl").open(encoding="utf-8")]

    print("=" * 70)
    print(f"[1] 图谱索引  entities={len(kg.entities())}  triples={len(kg.triples())}  "
          f"avg_out={kg.stats()['avg_out_degree']}  max_out={kg.stats()['max_out_degree']}")

    # ---------------- 回放
    total_paths = 0
    failures = []
    for q in questions:
        p = problem_from_question(q, kg)
        for path in q["gold_paths"]:
            total_paths += 1
            s = p.initial_state()
            ok = True
            for edge in path:
                a = Action(edge[1], edge[2])
                if a not in p.actions(s):
                    failures.append((q["qid"], edge, "非法动作"))
                    ok = False
                    break
                s = p.transition(s, a)
            if ok and not p.is_goal(s):
                failures.append((q["qid"], None, "终点不是目标"))
    print(f"[2] gold 路径回放  questions={len(questions)}  paths={total_paths}  failures={len(failures)}")
    for f in failures[:5]:
        print("    FAIL", f)

    # ---------------- 分支因子
    root_branch = defaultdict(list)
    depth_branch = defaultdict(list)
    for q in questions:
        p = problem_from_question(q, kg)
        s = p.initial_state()
        root_branch[q["hop"]].append(len(p.actions(s)))
        path = q["gold_paths"][0]
        s = p.initial_state()
        for d, edge in enumerate(path):
            depth_branch[d].append(len(p.actions(s)))
            s = p.transition(s, Action(edge[1], edge[2]))

    print("\n[3] 初始状态分支因子（按跳数）")
    for hop in sorted(root_branch):
        vals = root_branch[hop]
        print(f"    跳数 {hop}: n={len(vals):3d}  mean={statistics.fmean(vals):5.2f}  "
              f"median={statistics.median(vals):5.1f}  max={max(vals)}")

    print("\n[4] 沿 gold 路径各深度的分支因子（合并所有跳数）")
    for d in sorted(depth_branch):
        vals = depth_branch[d]
        print(f"    深度 {d}: n={len(vals):4d}  mean={statistics.fmean(vals):5.2f}  "
              f"median={statistics.median(vals):5.1f}  max={max(vals)}")

    # ---------------- 轨迹样例
    print("\n[5] 状态轨迹样例")
    seen_hops = set()
    for q in questions:
        if q["hop"] in seen_hops:
            continue
        seen_hops.add(q["hop"])
        p = problem_from_question(q, kg)
        s = p.initial_state()
        print(f"\n    {q['qid']}  hop={q['hop']}  {q['question']}")
        print(f"      s0 = ({kg.name(s.entity)}, k={s.k}, depth={s.depth})  |A(s0)|={len(p.actions(s))}")
        for edge in q["gold_paths"][0]:
            a = Action(edge[1], edge[2])
            s = p.transition(s, a)
            print(f"      --{edge[1]}--> ({kg.name(s.entity)}, k={s.k})  |A|={len(p.actions(s))}  goal={p.is_goal(s)}")
        assert p.is_goal(s)

    # ---------------- 去重语义验证
    sig_collisions = 0
    for q in questions:
        p = problem_from_question(q, kg)
        s = p.initial_state()
        for edge in q["gold_paths"][0]:
            s = p.transition(s, Action(edge[1], edge[2]))
        if s.signature() != (s.entity, s.k):
            sig_collisions += 1
    print(f"\n[6] visited 签名检查: {sig_collisions} 处异常（应为 0）")

    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
