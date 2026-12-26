"""课程项目 DEMO：多跳推理搜索智能体。

双击「运行DEMO.bat」或执行 `python demo.py` 即可。
不需要网络、不需要 API key。

四个演示：
  1. 症状 → 候选疾病（检索能力）
  2. 智能体自己试出跳数（决策能力）
  3. 同一道题：BFS vs A* 差多少（核心实验结论）
  4. 生成搜索树图（可视化）
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

BANNER = r"""
======================================================================
  大模型推理路径搜索 · 知识图谱多跳推理智能体 DEMO
======================================================================
  把多跳问答变成"在知识图谱上找路径"：
      实体 = 路口，关系 = 路，问题 = "走哪几条路能到答案"

  四种搜索方式对比（同一道题，同样答对，翻的节点数不同）：
      BFS  盲目搜          → 88.9 个节点
      A*   启发式（手工）  → 24.5
      A*   启发式（GA 调参）→ 14.7
      A*   启发式（+规则）  → 12.3   ← 最快

  本 DEMO 演示四个能力：检索 / 决策 / 对比 / 可视化
======================================================================
"""


def _kg():
    from src.kg.query import KGIndex

    return KGIndex.from_files()


def _questions():
    path = ROOT / "data" / "splits" / "test.jsonl"
    return [json.loads(line) for line in path.open(encoding="utf-8")]


# ---------------------------------------------------------------- 演示 1


def demo_retrieval(kg=None, symptoms: list[str] | None = None) -> None:
    print("\n【演示 1】按症状找疾病（图谱检索）")
    print("-" * 66)
    kg = kg or _kg()
    if symptoms:
        names = symptoms
        print("  症状：" + "、".join(names))
    else:
        raw = input("输入症状，逗号分隔（直接回车用示例「咳嗽,乏力,恶心」）：").strip()
        names = [s.strip() for s in raw.replace("，", ",").split(",") if s.strip()] or ["咳嗽", "乏力", "恶心"]

    matched = []
    for name in names:
        eid = f"Symptom:{name}"
        if eid in kg:
            matched.append(eid)
            print(f"  ✓ {name}")
        else:
            near = [kg.name(e) for e in kg.entities_of_type("Symptom") if name in kg.name(e)][:4]
            print(f"  ✗ {name} 不在图谱里" + (f"，相近的：{'、'.join(near)}" if near else ""))

    if not matched:
        print("  没有可用症状。")
        return

    hits: dict[str, set[str]] = defaultdict(set)
    for sid in matched:
        for head, rel in kg.in_edges(sid):
            if rel == "has_symptom":
                hits[head].add(sid)

    print(f"\n  候选疾病共 {len(hits)} 个，按命中症状数排序：\n")
    print(f"  {'疾病':<20}{'命中'}")
    print("  " + "-" * 40)
    for did, sids in sorted(hits.items(), key=lambda kv: (-len(kv[1]), -kg.in_degree(kv[0])))[:8]:
        print(f"  {kg.name(did):<20}{len(sids)}/{len(matched)}")

    print("\n  注：这是 1 跳检索，只算演示；项目研究的是 2~4 跳的搜索。")


# ---------------------------------------------------------------- 演示 2


def demo_agent(kg=None, questions=None) -> None:
    print("\n【演示 2】智能体自己试出该走几跳")
    print("-" * 66)
    from src.agent.controller import AgentConfig, ReasoningAgent, trace_text

    kg = kg or _kg()
    questions = questions or _questions()
    q = next((x for x in questions if x["hop"] == 4), questions[0])
    print(f"  问题：{q['question']}")
    print(f"  （真实跳数 {q['hop']}，但智能体不知道）\n")

    agent = ReasoningAgent(kg, AgentConfig())
    r = agent.solve(q)
    print(trace_text(r))
    if r.success:
        print(f"\n  → 命中：{kg.name(r.answer)}")
        print(f"    推断跳数 K={r.hop}，总扩展 {r.stats['total_expanded']} 次，尝试 {r.stats['attempts']} 次")
        print("    注意：两次试错的代价（12+54）比命中的那次（21）还高。")
    else:
        print("  → 未命中")


# ---------------------------------------------------------------- 演示 3


def demo_compare(kg=None, questions=None) -> None:
    print("\n【演示 3】同一道题：BFS vs A*")
    print("-" * 66)
    from src.eval.metrics import summarize
    from src.eval.runner import SearchConfig, run_config

    kg = kg or _kg()
    questions = questions or _questions()
    q = next((x for x in questions if x["hop"] == 4), questions[0])
    print(f"  问题：{q['question']}\n")

    configs = [
        ("BFS 盲目搜索", SearchConfig(name="BFS", kernel="bfs", heuristic="null")),
        ("A* 手工 h", SearchConfig(name="C3", kernel="astar", heuristic="hand", alpha=0.9)),
        ("A* GA 调参", SearchConfig(name="C4", kernel="astar", heuristic="hand", alpha=0.686,
                                  weights=(0.3697, 2.7567, -0.6861, -0.1668, 0.1119))),
    ]

    print(f"  {'方法':<16}{'答对':<8}{'扩展节点数'}")
    print("  " + "-" * 40)
    for label, cfg in configs:
        s = summarize(run_config([q], kg, cfg))
        print(f"  {label:<16}{'✓' if s['acc'] == 1 else '✗':<8}{s['expanded']:.0f}")

    print("\n  同样的题目、同样答对，A* 只翻了 BFS 的 1/7 的节点。")
    print("  这就是\"启发式搜索为什么高效\"的直接证据。")


# ---------------------------------------------------------------- 演示 4


def demo_viz() -> None:
    print("\n【演示 4】生成搜索树图")
    print("-" * 66)
    print("  正在渲染……")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "make_viz.py")],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="ignore",
    )
    if proc.returncode != 0:
        print("  渲染失败：", (proc.stderr or "")[-300:])
        return
    out = ROOT / "experiments" / "results" / "viz"
    print(f"  已生成到：{out}")
    for p in sorted(out.glob("*.png")):
        print(f"    - {p.name}")


# ---------------------------------------------------------------- 主菜单


def main() -> int:
    auto = "--auto" in sys.argv
    print(BANNER)

    if auto:
        kg, qs = _kg(), _questions()
        demo_retrieval(kg, symptoms=["咳嗽", "乏力", "恶心"])
        demo_agent(kg, qs)
        demo_compare(kg, qs)
        demo_viz()
        print("\n全部演示完成。")
        return 0

    kg = qs = None
    while True:
        print("\n请选择：")
        print("  1  按症状找疾病")
        print("  2  智能体自己试跳数")
        print("  3  BFS vs A* 对比")
        print("  4  生成搜索树图")
        print("  0  退出")
        choice = input("输入编号：").strip()

        if choice == "0":
            break
        if choice == "1":
            demo_retrieval(kg)
        elif choice == "2":
            kg = kg or _kg()
            qs = qs or _questions()
            demo_agent(kg, qs)
        elif choice == "3":
            kg = kg or _kg()
            qs = qs or _questions()
            demo_compare(kg, qs)
        elif choice == "4":
            demo_viz()
        else:
            print("  请输入 0~4")
    print("\n再见。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
