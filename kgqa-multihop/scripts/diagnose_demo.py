"""演示层：输入症状 → 输出候选疾病（1 跳检索）。

⚠ 这不是项目的实验目标，只是把图谱当检索库用的展示脚本。
项目的核心是 2~4 跳搜索的对比实验（见 experiments/）。

用法:
    python scripts/diagnose_demo.py --symptoms 发热,咳嗽,乏力
    python scripts/diagnose_demo.py            # 交互输入
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.kg.query import KGIndex  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symptoms", default="", help="逗号分隔的症状名")
    ap.add_argument("--topk", type=int, default=10)
    args = ap.parse_args()

    kg = KGIndex.from_files()
    raw = args.symptoms.strip() or input("请输入症状（逗号分隔）：").strip()
    wanted = [s.strip() for s in raw.replace("，", ",").split(",") if s.strip()]

    print("\n" + "=" * 62)
    print("  说明：这是演示层，用图谱做 1 跳检索；不是项目的实验结论。")
    print("=" * 62)

    # 1) 症状名 → 实体（精确匹配，失败给建议）
    matched: list[str] = []
    for name in wanted:
        eid = f"Symptom:{name}"
        if eid in kg:
            matched.append(eid)
            print(f"  ✓ 识别症状：{name}")
            continue
        cands = [e for e in kg.entities_of_type("Symptom") if name in kg.name(e)][:5]
        if cands:
            print(f"  ✗ 未找到「{name}」，相近的有：" + "、".join(kg.name(c) for c in cands))
        else:
            print(f"  ✗ 未找到「{name}」（图谱无此症状）")

    if not matched:
        print("\n没有可用症状，退出。")
        return 1

    # 2) 症状 → 疾病（1 跳），按命中症状数排序
    #    注意方向：入边是 「疾病 -[has_symptom]→ 症状」，不是 symptom_of
    hits: dict[str, set[str]] = defaultdict(set)
    for sid in matched:
        for head, rel in kg.in_edges(sid):
            if rel == "has_symptom":
                hits[head].add(sid)

    ranked = sorted(
        hits.items(),
        key=lambda kv: (-len(kv[1]), -kg.in_degree(kv[0])),
    )[: args.topk]

    print(f"\n候选疾病（共 {len(hits)} 个，按命中症状数排序）：\n")
    print(f"{'排名':<4}{'疾病':<18}{'命中':<6}{'支持的路径'}")
    print("-" * 62)
    for i, (did, sids) in enumerate(ranked, 1):
        support = "；".join(f"{kg.name(did)} -has_symptom→ {kg.name(s)}" for s in sorted(sids))
        print(f"{i:<4}{kg.name(did):<18}{len(sids)}/{len(matched):<4}{support}")

    # 3) 同时把每个候选的并发症列出来，展示多跳能力
    print("\n这些疾病常见并发症（2 跳，来自图谱）：")
    for did, _ in ranked[:5]:
        comps = [e.tail for e in kg.out_edges(did) if e.relation == "has_complication"][:5]
        if comps:
            print(f"  {kg.name(did)}：" + "、".join(kg.name(c) for c in comps))

    print("\n⚠ 以上结果只是图谱检索，不构成医疗建议。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
