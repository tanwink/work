"""生成搜索树可视化样例（开发文档 §10.2 的图 A / B / C）。

    A 成功例：C7（A*+规则）在 4 跳题上的树，标出被规则剪掉的分支
    B 对照：同一题用 BFS，展示扩展规模差异
    C 失败例：同一题把预算压到 8，触发预算截断

产物：experiments/results/viz/{A,B,C}.{json,png,svg}

用法: python experiments/make_viz.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.runner import SearchConfig  # noqa: E402
from src.kg.query import KGIndex  # noqa: E402
from src.rules.engine import RuleEngine  # noqa: E402
from src.search.heuristics import HeuristicContext  # noqa: E402
from src.search.kernels.base import Budget  # noqa: E402
from src.search.problem import ProblemConfig, problem_from_question  # noqa: E402
from src.search.rule_aware import RuleAwareHeuristic  # noqa: E402
from src.search.heuristics import HandHeuristic  # noqa: E402
from src.viz.render import render  # noqa: E402
from src.viz.trace import run_traced, to_json  # noqa: E402

OUT = ROOT / "experiments" / "results" / "viz"
C4 = json.loads((ROOT / "experiments" / "configs" / "c7_rules_hard.json").read_text(encoding="utf-8"))


def main() -> int:
    questions = [
        json.loads(line)
        for line in (ROOT / "data" / "splits" / "test.jsonl").open(encoding="utf-8")
    ]
    kg = KGIndex.from_files()
    names = {e: kg.name(e) for e in kg.entities()}
    OUT.mkdir(parents=True, exist_ok=True)

    weights = tuple(C4["weights"])
    alpha = C4["alpha"]
    base = HandHeuristic(kg=kg, weights=weights, alpha=alpha)

    # ---- 选一道 4 跳题：C7 下树不要太大，便于阅读
    chosen = None
    for q in questions:
        if q["hop"] != 4:
            continue
        problem = problem_from_question(q, kg)
        engine = RuleEngine(kg, problem.spec)
        p = problem_from_question(q, kg, ProblemConfig(action_filter=engine.allow))
        h = RuleAwareHeuristic(base=base, engine=engine, alpha=alpha)
        ctx = HeuristicContext(q["question"], q.get("answer_type"), q["hop"])
        run = run_traced(p, h, ctx, Budget(10000), kernel="astar", raw_problem=problem)
        if run.success and 10 <= run.expanded <= 40:
            chosen = (q, run, p, h, ctx, problem)
            break

    if chosen is None:
        print("[失败] 没找到合适的 4 跳样例")
        return 1
    q, run_a, p, h, ctx, raw = chosen
    print(f"样例: {q['qid']}  {q['question']}")
    print(f"  A(C7): 扩展 {run_a.expanded} / 生成 {run_a.generated} / 剪枝 {run_a.pruned}")

    tree_a = to_json(q, run_a, "C7 A*-GA+规则", "astar", names)
    (OUT / "A_success.json").write_text(json.dumps(tree_a, ensure_ascii=False, indent=2), encoding="utf-8")
    render(tree_a, OUT / "A_success.png", "图 A｜C7（A\\* + GA + 规则）成功例")
    render(tree_a, OUT / "A_success.svg", "图 A｜C7（A\\* + GA + 规则）成功例")

    # ---- B：同一题 BFS
    run_b = run_traced(p, base, ctx, Budget(10000), kernel="bfs")
    print(f"  B(BFS): 扩展 {run_b.expanded} / 生成 {run_b.generated}")
    tree_b = to_json(q, run_b, "C1 BFS", "bfs", names)
    (OUT / "B_bfs.json").write_text(json.dumps(tree_b, ensure_ascii=False, indent=2), encoding="utf-8")
    render(tree_b, OUT / "B_bfs.png", "图 B｜同一题用 BFS（盲目搜索）", max_nodes=45)
    render(tree_b, OUT / "B_bfs.svg", "图 B｜同一题用 BFS（盲目搜索）", max_nodes=45)

    # ---- C：预算截断失败
    run_c = run_traced(p, h, ctx, Budget(8), kernel="astar", raw_problem=raw)
    print(f"  C(预算8): 扩展 {run_c.expanded} / 成功 {run_c.success}")
    tree_c = to_json(q, run_c, "C7 预算=8", "astar", names)
    tree_c["stats"]["budget"] = 8
    (OUT / "C_budget_cutoff.json").write_text(json.dumps(tree_c, ensure_ascii=False, indent=2), encoding="utf-8")
    render(tree_c, OUT / "C_budget_cutoff.png", "图 C｜预算截断失败（max_expanded=8）")
    render(tree_c, OUT / "C_budget_cutoff.svg", "图 C｜预算截断失败（max_expanded=8）")

    print(f"\n产物目录: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
