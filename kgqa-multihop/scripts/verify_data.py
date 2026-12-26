"""端到端数据校验：对 kg / entities / questions / splits 做完整性检查。

用法:
    python scripts/verify_data.py
    python scripts/verify_data.py --quiet     # 只打印失败项

退出码 0 表示全部通过，1 表示有失败项。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.build_questions import HOP_QUOTA, SHAPES, verify_questions  # noqa: E402
from src.kg.schema import check_triple, split_id  # noqa: E402

PROC = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"


class Report:
    def __init__(self, quiet: bool = False):
        self.rows: list[tuple[str, bool, str]] = []
        self.quiet = quiet

    def check(self, name: str, cond: bool, detail: str = "") -> bool:
        self.rows.append((name, cond, detail))
        if not self.quiet or not cond:
            mark = "PASS" if cond else "FAIL"
            print(f"[{mark}] {name}" + (f"  -- {detail}" if detail else ""))
        return cond

    @property
    def failed(self) -> int:
        return sum(1 for _, ok, _ in self.rows if not ok)

    def summary(self) -> int:
        total = len(self.rows)
        bad = self.failed
        print(f"\n{'-'*60}\n{total - bad}/{total} 项通过" + ("" if not bad else f"，{bad} 项失败"))
        return 0 if bad == 0 else 1


def load_jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    r = Report(args.quiet)

    kg = load_jsonl(PROC / "kg.jsonl")
    entities = load_jsonl(PROC / "entities.jsonl")
    questions = load_jsonl(PROC / "questions.jsonl")
    splits = {s: load_jsonl(SPLITS / f"{s}.jsonl") for s in ("train", "val", "test")}

    # ---------------- 三元组
    r.check("kg.jsonl 非空", len(kg) > 0, f"{len(kg)} 条")
    bad_type = 0
    for t in kg:
        try:
            check_triple(t["head"], t["relation"], t["tail"])
        except Exception:
            bad_type += 1
    r.check("全部三元组通过 schema 校验", bad_type == 0, f"{bad_type} 条违规")

    edge_set = {(t["head"], t["relation"], t["tail"]) for t in kg}
    r.check("无重复三元组", len(edge_set) == len(kg), f"{len(kg)} 条 / 去重后 {len(edge_set)}")

    synth_path = PROC / "synthetic_edges.json"
    if synth_path.exists():
        sy = json.loads(synth_path.read_text(encoding="utf-8"))
        n_synth = sum(1 for t in kg if t["relation"] in ("has_side_effect", "contraindication"))
        r.check("合成边数量与登记一致", sy["count"] == n_synth, f"{sy['count']} vs {n_synth}")

    ent_ids = {e["id"] for e in entities}
    dangling = [t for t in kg if t["head"] not in ent_ids or t["tail"] not in ent_ids]
    r.check("无悬挂边（头尾均在实体表）", not dangling, f"{len(dangling)} 条")

    # ---------------- 实体
    r.check("实体 id 唯一", len(ent_ids) == len(entities), f"{len(entities)} 个")
    bad_ent = [e for e in entities if e["id"] != f"{e['type']}:{e['name']}"]
    r.check("实体 id 与 type:name 一致", not bad_ent, f"{len(bad_ent)} 个不一致")

    out_deg = Counter(t["head"] for t in kg)
    in_deg = Counter(t["tail"] for t in kg)
    bad_deg = [e["id"] for e in entities if e["out_degree"] != out_deg[e["id"]] or e["in_degree"] != in_deg[e["id"]]]
    r.check("实体度数统计与边表一致", not bad_deg, f"{len(bad_deg)} 个不一致")

    # ---------------- 问答
    r.check("questions.jsonl 非空", len(questions) > 0, f"{len(questions)} 条")
    adj: dict[str, list[tuple[str, str]]] = {}
    for t in kg:
        adj.setdefault(t["head"], []).append((t["relation"], t["tail"]))

    try:
        verify_questions(questions, adj)
        r.check("全部题目通过 gold 路径校验", True)
    except AssertionError as e:
        r.check("全部题目通过 gold 路径校验", False, str(e))

    r.check("qid 唯一", len({q["qid"] for q in questions}) == len(questions))

    shape_by_id = {s.id: s for s in SHAPES}
    bad_hop = [q["qid"] for q in questions if q["hop"] != len(shape_by_id[q["shape_id"]].relations)]
    r.check("hop 与形状长度一致", not bad_hop, f"{len(bad_hop)} 条")

    bad_range = [q["qid"] for q in questions if not (2 <= q["hop"] <= 4)]
    r.check("所有题目跳数在 2~4", not bad_range, f"{len(bad_range)} 条越界")

    bad_topic = [q["qid"] for q in questions if q["topic_entity"] not in adj]
    r.check("主题实体均有出边", not bad_topic, f"{len(bad_topic)} 条无出边")

    overlap = [q["qid"] for q in questions if set(q["distractors"]) & set(q["answers"])]
    r.check("干扰项不与答案重叠", not overlap, f"{len(overlap)} 条重叠")

    hop_counts = Counter(q["hop"] for q in questions)
    r.check(
        "跳数分布符合 W1 目标 200/160/90",
        hop_counts[2] == HOP_QUOTA[2] and hop_counts[3] == HOP_QUOTA[3] and hop_counts[4] == HOP_QUOTA[4],
        str(dict(sorted(hop_counts.items()))),
    )

    # ---------------- 划分
    all_ids = {q["qid"] for q in questions}
    split_ids = [set(q["qid"] for q in v) for v in splits.values()]
    r.check("划分覆盖全部题目", set().union(*split_ids) == all_ids, f"{len(set().union(*split_ids))}/{len(all_ids)}")
    r.check(
        "划分互不重叠",
        len(split_ids[0] & split_ids[1]) == 0 and len(split_ids[0] & split_ids[2]) == 0 and len(split_ids[1] & split_ids[2]) == 0,
    )

    topic_sets = {s: {q["topic_entity"] for q in v} for s, v in splits.items()}
    leak = (topic_sets["train"] & topic_sets["val"]) | (topic_sets["train"] & topic_sets["test"]) | (topic_sets["val"] & topic_sets["test"])
    r.check("主题实体在 split 间无泄漏", not leak, f"{len(leak)} 个泄漏")

    ratios = {s: round(len(v) / len(questions), 3) for s, v in splits.items()}
    r.check(
        "划分比例接近 60/20/20",
        all(abs(ratios[s] - t) <= 0.03 for s, t in (("train", 0.6), ("val", 0.2), ("test", 0.2))),
        str(ratios),
    )

    # ---------------- 统计一致性
    stats = json.loads((PROC / "stats.json").read_text(encoding="utf-8"))
    r.check("stats.json 实体数一致", stats["entities"]["total"] == len(entities), f"{stats['entities']['total']} vs {len(entities)}")
    r.check("stats.json 三元组数一致", stats["triples"]["total"] == len(kg), f"{stats['triples']['total']} vs {len(kg)}")

    return r.summary()


if __name__ == "__main__":
    raise SystemExit(main())
