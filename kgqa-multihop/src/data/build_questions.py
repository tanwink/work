"""多跳问答集生成。

设计要点（对应开发文档 §3.3）：
- 问题模板只引用「主题实体」，不暴露中间实体，保证模型必须真的去图上搜索；
- gold 路径按「关系形状」精确枚举，答案 = 该形状可达的全部终点实体（去重）；
- 干扰项取同类型随机实体，用于后续构造难负例；
- 划分按主题实体分组（entity-level），同一疾病的问题不会同时出现在 train/test。

用法:
    python -m src.data.build_questions
    python -m src.data.build_questions --total 450 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..kg.schema import EType, entity_id, split_id

ROOT = Path(__file__).resolve().parents[2]
KG_PATH = ROOT / "data" / "processed" / "kg.jsonl"
ENT_PATH = ROOT / "data" / "processed" / "entities.jsonl"
OUT_PATH = ROOT / "data" / "processed" / "questions.jsonl"
SPLIT_DIR = ROOT / "data" / "splits"
STATS_PATH = ROOT / "data" / "processed" / "question_stats.json"
STATS_MD = ROOT / "data" / "processed" / "stats.md"

MAX_ANSWERS = 20  # 答案过多说明题目过易、且评测区分度低
MAX_GOLD_PATHS = 5
MAX_CANDIDATES_PER_SHAPE = 1200


@dataclass(frozen=True)
class Shape:
    id: str
    relations: tuple[str, ...]
    start: EType
    answer: EType
    desc: str
    templates: tuple[str, ...]

    @property
    def hop(self) -> int:
        return len(self.relations)


SHAPES: tuple[Shape, ...] = (
    # ---- 2 跳（2 条边）----
    Shape("2A", ("has_complication", "treated_by"), EType.DISEASE, EType.DRUG, "疾病→并发症→药物",
          ("{X}的并发症常用什么药？", "如果{X}出现并发症，通常用什么药治疗？")),
    Shape("2B", ("has_complication", "has_symptom"), EType.DISEASE, EType.SYMPTOM, "疾病→并发症→症状",
          ("{X}的并发症通常会有哪些症状？", "{X}引发并发症后会出现什么症状？")),
    Shape("2C", ("symptom_of", "has_complication"), EType.SYMPTOM, EType.DISEASE, "症状→疾病→并发症",
          ("出现{X}症状可能是哪种病？这种病还可能引发哪些并发症？",
           "有{X}表现的人可能患什么病？该病容易并发哪些疾病？")),
    Shape("2D", ("drug_for", "has_complication"), EType.DRUG, EType.DISEASE, "药物→疾病→并发症",
          ("{X}用于治疗的疾病可能引发哪些并发症？", "用{X}治疗的病，容易并发哪些疾病？")),
    Shape("2E", ("has_complication", "belongs_to"), EType.DISEASE, EType.DEPARTMENT, "疾病→并发症→科室",
          ("{X}的并发症一般挂什么科室？", "{X}引发并发症时应该去哪个科？")),
    Shape("2F", ("has_complication", "needs_exam"), EType.DISEASE, EType.EXAMINATION, "疾病→并发症→检查",
          ("{X}的并发症通常需要做哪些检查？", "{X}出现并发症时一般要查什么？")),
    # ---- 3 跳（3 条边）----
    Shape("3A", ("has_complication", "treated_by", "drug_for"), EType.DISEASE, EType.DISEASE,
          "疾病→并发症→药物→适应症",
          ("{X}的并发症常用什么药？这些药还用于治疗哪些其他疾病？",
           "治疗{X}并发症的药，通常还用来治哪些病？")),
    Shape("3B", ("has_complication", "has_complication", "treated_by"), EType.DISEASE, EType.DRUG,
          "疾病→并发症→并发症→药物",
          ("{X}的并发症又可能引发哪些并发症？后者常用什么药治疗？",
           "{X}的并发症再并发其他疾病时，常用什么药？")),
    Shape("3C", ("symptom_of", "has_complication", "treated_by"), EType.SYMPTOM, EType.DRUG,
          "症状→疾病→并发症→药物",
          ("出现{X}症状可能是哪种病？这种病的并发症常用什么药？",
           "有{X}表现的人可能患什么病？该病并发症一般用什么药？")),
    Shape("3D", ("drug_for", "has_complication", "treated_by"), EType.DRUG, EType.DRUG,
          "药物→疾病→并发症→药物",
          ("{X}用于治疗的疾病可能引发哪些并发症？这些并发症常用什么药？",
           "用{X}治疗的病若出现并发症，通常再用什么药？")),
    Shape("3E", ("has_complication", "treated_by", "has_side_effect"), EType.DISEASE, EType.SYMPTOM,
          "疾病→并发症→药物→副作用",
          ("{X}的并发症常用什么药？这些药有什么副作用？",
           "{X}的并发症用药后可能出现哪些不良反应？")),
    # ---- 4 跳（4 条边）----
    Shape("4A", ("symptom_of", "has_complication", "treated_by", "drug_for"), EType.SYMPTOM,
          EType.DISEASE, "症状→疾病→并发症→药物→适应症",
          ("出现{X}症状可能是哪种病？该病的并发症常用什么药？这些药还用于治疗哪些疾病？",
           "有{X}表现的人可能患什么病？这种病的并发症常用什么药？这些药还能治什么病？")),
    Shape("4B", ("has_complication", "has_complication", "treated_by", "drug_for"), EType.DISEASE,
          EType.DISEASE, "疾病→并发症→并发症→药物→适应症",
          ("{X}的并发症又可能引发哪些并发症？这些并发症常用什么药？这些药还治疗哪些疾病？",
           "{X}的并发症再并发别的病时常用什么药？这些药通常还治哪些病？")),
    Shape("4C", ("symptom_of", "has_complication", "has_complication", "treated_by"), EType.SYMPTOM,
          EType.DRUG, "症状→疾病→并发症→并发症→药物",
          ("出现{X}症状可能是哪种病？该病的并发症又可能引发哪些并发症？后者常用什么药？",
           "有{X}表现的人可能患什么病？该病并发症还会并发什么？这些病常用什么药？")),
    Shape("4D", ("symptom_of", "has_complication", "treated_by", "has_side_effect"), EType.SYMPTOM,
          EType.SYMPTOM, "症状→疾病→并发症→药物→副作用",
          ("出现{X}症状可能是哪种病？该病的并发症常用什么药？这些药有什么副作用？",
           "有{X}表现的人可能患什么病？该病并发症的用药会带来什么副作用？")),
)

HOP_QUOTA = {2: 200, 3: 160, 4: 90}
SPLIT_RATIO = {"train": 0.6, "val": 0.2, "test": 0.2}


# ---------------------------------------------------------------- 图谱读取


def load_kg(kg_path: Path = KG_PATH) -> tuple[dict[str, list[tuple[str, str]]], dict[str, dict]]:
    adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
    with kg_path.open(encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)
            adj[t["head"]].append((t["relation"], t["tail"]))
    for k in adj:
        adj[k].sort()

    entities: dict[str, dict] = {}
    with ENT_PATH.open(encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            entities[e["id"]] = e
    return adj, entities


def enumerate_paths(
    adj: dict[str, list[tuple[str, str]]],
    start: str,
    relations: tuple[str, ...],
    max_paths: int = 500,
) -> list[tuple[tuple[str, str, str], ...]]:
    """枚举从 start 出发、关系序列恰好为 relations 的所有简单路径。"""
    out: list[tuple[tuple[str, str, str], ...]] = []

    def dfs(node: str, i: int, visited: set[str], path: list[tuple[str, str, str]]) -> None:
        if len(out) >= max_paths:
            return
        if i == len(relations):
            out.append(tuple(path))
            return
        want = relations[i]
        for rel, nxt in adj.get(node, ()):
            if rel != want or nxt in visited:
                continue
            path.append((node, rel, nxt))
            visited.add(nxt)
            dfs(nxt, i + 1, visited, path)
            visited.discard(nxt)
            path.pop()

    dfs(start, 0, {start}, [])
    return out


# ---------------------------------------------------------------- 候选生成


@dataclass
class Candidate:
    shape: Shape
    topic: str
    answers: list[str]
    paths: list[tuple[tuple[str, str, str], ...]]


def eligible_topics(adj: dict[str, list[tuple[str, str]]], entities: dict[str, dict], shape: Shape) -> list[str]:
    first = shape.relations[0]
    out = []
    for eid, e in entities.items():
        if e["type"] != shape.start.value or e["out_degree"] == 0:
            continue
        if any(r == first for r, _ in adj.get(eid, ())):
            out.append(eid)
    return sorted(out)


def make_candidates(
    adj: dict[str, list[tuple[str, str]]],
    entities: dict[str, dict],
    shape: Shape,
    rng: random.Random,
    cap: int = MAX_CANDIDATES_PER_SHAPE,
) -> list[Candidate]:
    topics = eligible_topics(adj, entities, shape)
    rng.shuffle(topics)
    cands: list[Candidate] = []
    for topic in topics:
        paths = enumerate_paths(adj, topic, shape.relations)
        if not paths:
            continue
        seen: set[str] = set()
        answers: list[str] = []
        for p in paths:
            term = p[-1][2]
            if term == topic:
                continue  # 回到起点不算答案
            if term not in seen:
                seen.add(term)
                answers.append(term)
        if not (1 <= len(answers) <= MAX_ANSWERS):
            continue
        # 只保留 terminates 在答案集里的路径，并按终点去重
        by_terminal: dict[str, tuple[tuple[str, str, str], ...]] = {}
        for p in paths:
            if p[-1][2] in seen and p[-1][2] not in by_terminal:
                by_terminal[p[-1][2]] = p
        cands.append(
            Candidate(
                shape=shape,
                topic=topic,
                answers=answers,
                paths=list(by_terminal.values())[:MAX_GOLD_PATHS],
            )
        )
        if len(cands) >= cap:
            break
    return cands


def allocate(quota: int, availability: list[int]) -> list[int]:
    """按可用量比例分配配额（最大余数法）。"""
    total = sum(availability)
    if total == 0:
        return [0] * len(availability)
    raw = [quota * a / total for a in availability]
    base = [int(x) for x in raw]
    remain = quota - sum(base)
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - base[i]), i))
    for i in order[:remain]:
        base[i] += 1
    return [min(b, a) for b, a in zip(base, availability)]


# ---------------------------------------------------------------- 题目组装


def render(shape: Shape, topic_name: str, variant: int) -> tuple[str, str]:
    tpl = shape.templates[variant % len(shape.templates)]
    return tpl.format(X=topic_name), f"{shape.id}-v{variant % len(shape.templates) + 1}"


def build_questions(adj, entities, rng: random.Random, total: int = 450) -> tuple[list[dict], dict]:
    all_cands: dict[str, list[Candidate]] = {}
    for shape in SHAPES:
        all_cands[shape.id] = make_candidates(adj, entities, shape, rng)

    per_hop_shapes = {h: [s for s in SHAPES if s.hop == h] for h in (2, 3, 4)}
    scale = total / sum(HOP_QUOTA.values())
    questions: list[dict] = []
    allocation_log: dict[str, dict] = {}

    for hop, shapes in per_hop_shapes.items():
        quota = int(round(HOP_QUOTA[hop] * scale))
        avail = [len(all_cands[s.id]) for s in shapes]
        quota = min(quota, sum(avail))
        alloc = allocate(quota, avail)
        allocation_log[str(hop)] = {
            "quota": quota,
            "available": {s.id: len(all_cands[s.id]) for s in shapes},
            "allocated": {s.id: a for s, a in zip(shapes, alloc)},
        }
        for shape, n in zip(shapes, alloc):
            pool = all_cands[shape.id]
            rng.shuffle(pool)
            for cand in pool[:n]:
                topic_type, topic_name = split_id(cand.topic)
                variant = rng.randrange(len(shape.templates))
                text, template_id = render(shape, topic_name, variant)
                answers = sorted(cand.answers)
                answer_type, _ = split_id(answers[0])
                qid = f"{hop}hop_{shape.id}_{len(questions):04d}"
                questions.append(
                    {
                        "qid": qid,
                        "question": text,
                        "hop": hop,
                        "shape_id": shape.id,
                        "shape": list(shape.relations),
                        "shape_desc": shape.desc,
                        "template_id": template_id,
                        "topic_entity": cand.topic,
                        "topic_name": topic_name,
                        "topic_type": topic_type.value,
                        "answer_type": answer_type.value,
                        "answers": answers,
                        "answer_names": [split_id(a)[1] for a in answers],
                        "gold_paths": [[list(step) for step in p] for p in cand.paths],
                    }
                )

    return questions, allocation_log


def add_distractors(
    questions: list[dict], entities: dict[str, dict], rng: random.Random, k: int = 3
) -> None:
    """为每题补 k 个同类型干扰项（不在答案里），供后续难负例/误判分析用。"""
    by_type: dict[str, list[str]] = defaultdict(list)
    for eid, e in entities.items():
        by_type[e["type"]].append(eid)
    for q in questions:
        pool = sorted(set(by_type[q["answer_type"]]) - set(q["answers"]))
        if not pool:
            q["distractors"] = []
            continue
        q["distractors"] = rng.sample(pool, min(k, len(pool)))


# ---------------------------------------------------------------- 划分与校验


def split_by_topic(questions: list[dict], rng: random.Random) -> dict[str, list[dict]]:
    """按主题实体分组划分，保证 hop 分布在各 split 内尽量接近目标比例。"""
    groups: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        groups[q["topic_entity"]].append(q)

    hop_totals = Counter(q["hop"] for q in questions)
    targets = {s: {h: r * hop_totals[h] for h in (2, 3, 4)} for s, r in SPLIT_RATIO.items()}
    counts = {s: Counter() for s in SPLIT_RATIO}
    totals = {s: 0 for s in SPLIT_RATIO}

    items = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    rng.shuffle(items)
    items.sort(key=lambda kv: -len(kv[1]))

    for topic, qs in items:
        gh = Counter(q["hop"] for q in qs)
        best, best_score = None, -1e18
        for s in SPLIT_RATIO:
            score = sum((targets[s][h] - counts[s][h]) * gh.get(h, 0) for h in (2, 3, 4))
            score -= 0.001 * totals[s]
            if score > best_score:
                best, best_score = s, score
        counts[best].update(gh)
        totals[best] += len(qs)
        for q in qs:
            q["split"] = best

    return {s: [q for q in questions if q["split"] == s] for s in SPLIT_RATIO}


def verify_questions(questions: list[dict], adj: dict[str, list[tuple[str, str]]]) -> None:
    """校验：gold 路径真实存在、长度等于跳数、终点在答案集、答案类型一致。"""
    edge_set = {(h, r, t) for h, lst in adj.items() for r, t in lst}
    for q in questions:
        assert q["hop"] in (2, 3, 4), q["qid"]
        assert len(q["answers"]) == len({*q["answers"]}), f"{q['qid']} 答案重复"
        assert q["answers"], f"{q['qid']} 无答案"
        assert len(q["answers"]) <= MAX_ANSWERS
        assert all(split_id(a)[0].value == q["answer_type"] for a in q["answers"])
        for path in q["gold_paths"]:
            assert len(path) == q["hop"], f"{q['qid']} 路径长度不符"
            assert path[0][0] == q["topic_entity"], f"{q['qid']} 路径起点不符"
            for step in path:
                assert tuple(step) in edge_set, f"{q['qid']} 路径边不存在: {step}"
            for a, b in zip(path, path[1:]):
                assert a[2] == b[0], f"{q['qid']} 路径不连续"
            assert path[-1][2] in q["answers"], f"{q['qid']} 路径终点不在答案集"
        assert q["topic_entity"] not in q["answers"]


# ---------------------------------------------------------------- 统计与落盘


def compute_stats(questions: list[dict], splits: dict[str, list[dict]], alloc_log: dict) -> dict:
    def dist(key):
        return dict(sorted(Counter(q[key] for q in questions).items()))

    answers_per_q = [len(q["answers"]) for q in questions]
    split_stats = {}
    for s, qs in splits.items():
        split_stats[s] = {
            "count": len(qs),
            "hops": dict(sorted(Counter(q["hop"] for q in qs).items())),
            "topics": len({q["topic_entity"] for q in qs}),
        }
    return {
        "total": len(questions),
        "by_hop": {str(k): v for k, v in dist("hop").items()},
        "by_shape": dist("shape_id"),
        "by_template": dist("template_id"),
        "answer_count": {
            "mean": round(sum(answers_per_q) / max(len(answers_per_q), 1), 2),
            "min": min(answers_per_q) if answers_per_q else 0,
            "max": max(answers_per_q) if answers_per_q else 0,
            "hist": dict(sorted(Counter(answers_per_q).items())),
        },
        "topics": {
            "distinct": len({q["topic_entity"] for q in questions}),
            "by_type": dict(sorted(Counter(q["topic_type"] for q in questions).items())),
        },
        "splits": split_stats,
        "allocation": alloc_log,
    }


def _markdown_table(headers: list[str], rows: Iterable[Iterable[object]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def write_stats_md(kg_stats: dict, q_stats: dict, path: Path) -> None:
    ent = kg_stats["entities"]
    tri = kg_stats["triples"]
    deg = kg_stats["degree"]
    br = kg_stats["branching"]

    parts: list[str] = []
    parts.append("# 数据统计表（W1 产出）\n")
    parts.append("> 由 `python -m src.kg.build_graph` 与 `python -m src.data.build_questions` 自动生成，勿手改。\n")

    parts.append("## 1. 知识图谱规模\n")
    parts.append(_markdown_table(["类型", "实体数"], sorted(ent["by_type"].items())))
    parts.append("")
    parts.append(_markdown_table(["关系", "三元组数"], sorted(tri["by_relation"].items())))
    parts.append("")
    parts.append(
        _markdown_table(
            ["指标", "数值"],
            [
                ("实体总数", ent["total"]),
                ("三元组总数", tri["total"]),
                ("平均度数", deg["mean"]),
                ("度数 P50 / P95 / P99 / max", f"{deg['p50']} / {deg['p95']} / {deg['p99']} / {deg['max']}"),
                ("疾病平均出度（分支因子 b）", br["mean_out_degree_disease"]),
                ("BFS 深度 4 的叶子规模估计 b^4", br["estimated_bfs_leaves_depth4"]),
            ],
        )
    )

    parts.append("\n## 2. 原始数据清洗\n")
    up = kg_stats["upstream"]
    parts.append(
        _markdown_table(
            ["项目", "数值"],
            [
                ("原始记录数", up["raw"]["records_total"]),
                ("字段有效条数", ", ".join(f"{k}={v}" for k, v in up["raw"]["field_items_clean"].items())),
                ("同名多类型实体数", up["types"]["polysemous_names"]),
                ("同名多类型占比", up["types"]["polysemous_ratio"]),
                ("表面自环丢弃", up["triples_full"]["dropped_surface_self_loop"]),
                ("全图三元组", up["full_graph"]["triples"]),
                (
                    "合成边（副作用 / 禁忌）",
                    f"{up['synthetic']['side_effect_edges']} / {up['synthetic']['contraindication_edges']}",
                ),
                ("合成规则", "副作用：采样并排除所治疾病的症状；禁忌：所治疾病的并发症。明细见 synthetic_edges.json"),
                ("子图锚点疾病", up["subgraph"]["anchors_used"]),
                ("关系配额", json.dumps(up["subgraph"]["quota"], ensure_ascii=False)),
                ("因配额截断的关系实例", up["subgraph"]["capped_relation_instances"]),
                ("连通分量数 / 最大分量", f"{up['components']['components']} / {up['components']['largest_component']}"),
            ],
        )
    )

    parts.append("\n## 3. 问答集规模\n")
    parts.append(_markdown_table(["跳数", "题数"], sorted(q_stats["by_hop"].items())))
    parts.append("")
    parts.append(_markdown_table(["形状", "题数"], sorted(q_stats["by_shape"].items())))
    parts.append("")
    parts.append(
        _markdown_table(
            ["指标", "数值"],
            [
                ("题目总数", q_stats["total"]),
                ("主题实体去重数", q_stats["topics"]["distinct"]),
                ("主题实体类型分布", json.dumps(q_stats["topics"]["by_type"], ensure_ascii=False)),
                ("平均答案个数", q_stats["answer_count"]["mean"]),
                ("答案个数区间", f"{q_stats['answer_count']['min']} ~ {q_stats['answer_count']['max']}"),
            ],
        )
    )

    parts.append("\n## 4. 数据划分（按主题实体分层）\n")
    rows = []
    for s, st in q_stats["splits"].items():
        rows.append((s, st["count"], st["hops"], st["topics"]))
    parts.append(_markdown_table(["split", "题数", "跳数分布", "主题实体数"], rows))

    parts.append("\n## 5. 分配日志（配额 vs 可用量）\n")
    rows = []
    for hop, log in sorted(q_stats["allocation"].items()):
        for shape_id, allocated in log["allocated"].items():
            rows.append((hop, shape_id, log["available"].get(shape_id), allocated))
    parts.append(_markdown_table(["跳数", "形状", "候选可用量", "实际分配"], rows))

    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=450)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    adj, entities = load_kg()
    questions, alloc_log = build_questions(adj, entities, rng, total=args.total)
    add_distractors(questions, entities, rng)
    splits = split_by_topic(questions, rng)
    verify_questions(questions, adj)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    for s, qs in splits.items():
        with (SPLIT_DIR / f"{s}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for q in qs:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")

    q_stats = compute_stats(questions, splits, alloc_log)
    STATS_PATH.write_text(json.dumps(q_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    kg_stats = json.loads((ROOT / "data" / "processed" / "stats.json").read_text(encoding="utf-8"))
    write_stats_md(kg_stats, q_stats, STATS_MD)

    print(json.dumps(q_stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
