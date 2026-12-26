"""从原始医疗图谱构建子图，产出 data/processed/kg.jsonl + entities.jsonl + stats.json。

流程对应开发文档 §3.2：
  解析 → 类型归一（冲突按优先级）→ 全图三元组（含逆关系）
  → 锚点采样 + 2 跳闭包（控制规模）→ 度数截断（对抗超级节点）
  → 连通分量剪枝 → 落盘 + 统计

用法:
    python -m src.kg.build_graph --config default
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from .loader import extract_fields, load_records
from .schema import (
    FIELD_TO_RELATION,
    INVERSE_OF,
    RELATIONS,
    TYPE_PRIORITY,
    EType,
    check_triple,
    clean_list,
    entity_id,
    normalize_name,
    schema_dict,
    split_id,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "data" / "raw" / "medical.json"
DEFAULT_OUT = ROOT / "data" / "processed"

# 被截断时优先保留的关系（多跳路径的关键边）
KEEP_PRIORITY = {"has_complication": 0, "treated_by": 1, "drug_for": 2, "symptom_of": 3}


@dataclass
class BuildConfig:
    raw_path: Path = DEFAULT_RAW
    out_dir: Path = DEFAULT_OUT
    seed: int = 42
    n_anchors: int = 700
    max_symptoms: int = 4
    max_drugs: int = 3
    max_exams: int = 2
    max_depts: int = 1
    max_complications: int = 3
    max_out_degree: int = 150
    min_component: int = 5
    # 合成边配额（源数据无副作用 / 禁忌字段）
    synthetic_side_effects: int = 2
    synthetic_contraindications: int = 1

    @classmethod
    def from_dict(cls, d: dict) -> "BuildConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kw = {k: v for k, v in d.items() if k in known}
        for k in ("raw_path", "out_dir"):
            if k in kw:
                kw[k] = Path(kw[k])
        return cls(**kw)


# 每个病种的关系配额：控制分支因子 b，使盲目搜索基线仍然可跑
QUOTA_FIELDS = {
    "max_symptoms": ("has_symptom", "symptom"),
    "max_drugs": ("treated_by", "recommand_drug"),
    "max_exams": ("needs_exam", "check"),
    "max_depts": ("belongs_to", "cure_department"),
    "max_complications": ("has_complication", "acompany"),
}


# ---------------------------------------------------------------- 类型与三元组


def assign_types(records: list[dict]) -> tuple[dict[str, set[EType]], dict]:
    """两遍中的第一遍：确定每个实体名可能拥有的类型集合。

    同一名称在不同字段里可能是不同实体（"昏迷"既出现在症状里，也作为并发症出现在
    疾病字段里）。强制二选一会丢掉大量边——实测会丢掉 1.1 万条，症状只剩 145 个，
    图谱退化成疾病-疾病图。这里采用「同名多类型」：实体 id 带类型前缀，天然命名空间隔离。
    """
    name_types: dict[str, set[EType]] = defaultdict(set)

    def visit(name: str, etype: EType) -> None:
        name_types[name].add(etype)

    for rec in records:
        name = normalize_name(rec.get("name"))
        if name:
            visit(name, EType.DISEASE)
        for fld, (_, etype) in FIELD_TO_RELATION.items():
            for item in clean_list(rec.get(fld)):
                visit(item, etype)

    polysemous = {n: sorted(t.value for t in ts) for n, ts in name_types.items() if len(ts) > 1}
    return name_types, {
        "distinct_names": len(name_types),
        "polysemous_names": len(polysemous),
        "polysemous_ratio": round(len(polysemous) / max(len(name_types), 1), 4),
        "polysemous_examples": [
            [n, ts] for n, ts in sorted(polysemous.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:10]
        ],
    }


def build_triples(records: list[dict], name_types: dict[str, set[EType]]) -> tuple[list[tuple[str, str, str]], dict]:
    """两遍中的第二遍：生成三元组。"""
    triples: set[tuple[str, str, str]] = set()
    stats = {
        "dropped_surface_self_loop": 0,
        "dropped_empty_head": 0,
    }

    for rec in records:
        hname = normalize_name(rec.get("name"))
        if not hname or EType.DISEASE not in name_types.get(hname, ()):
            stats["dropped_empty_head"] += 1
            continue
        head = entity_id(hname, EType.DISEASE)
        for fld, (rel, ttype) in FIELD_TO_RELATION.items():
            for item in clean_list(rec.get(fld)):
                if ttype not in name_types.get(item, ()):
                    # 理论上不会发生：类型由同一遍扫描得出
                    continue
                if item == hname:
                    stats["dropped_surface_self_loop"] += 1
                    continue
                tail = entity_id(item, ttype)
                triples.add((head, rel, tail))

    # 逆关系
    rev = {v: k for k, v in INVERSE_OF.items()}
    forward_names = set(rev)
    for h, r, t in list(triples):
        if r in forward_names:
            triples.add((t, rev[r], h))

    return sorted(triples), stats


# ---------------------------------------------------------------- 子图与剪枝


def build_adjacency(triples: list[tuple[str, str, str]]) -> dict[str, list[tuple[str, str]]]:
    adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for h, r, t in triples:
        adj[h].append((r, t))
    return adj


def select_subgraph(
    triples: list[tuple[str, str, str]],
    cfg: BuildConfig,
) -> tuple[list[tuple[str, str, str]], dict]:
    """以疾病为锚点抽取子图。

    不用「2 跳闭包 + 实体预算」的原因：症状是超级节点（"乏力"连接 900+ 疾病），
    2 跳闭包会把预算全耗在疾病上。实测该策略下症状只剩 155 个、每病平均 2 个症状，
    图谱退化成疾病-疾病图，问题集也跟着退化。
    改为：实体集 = 锚点 ∪ 一跳邻居 ∪ 并发症的一跳邻居，再按病种关系配额抽样，
    把分支因子 b 控制在 BFS 可跑的 10 左右。
    """
    rng = random.Random(cfg.seed)
    adj = build_adjacency(triples)

    # ---- 1. 锚点：症状 >= 2 且有推荐药；优先带并发症的（多跳需要）
    disease_heads = sorted({h for h in adj if split_id(h)[0] is EType.DISEASE})
    rich: list[str] = []
    poor: list[str] = []
    for d in disease_heads:
        cnt = Counter(r for r, _ in adj[d])
        if cnt["has_symptom"] < 2 or cnt["treated_by"] < 1:
            continue
        (rich if cnt["has_complication"] > 0 else poor).append(d)
    rng.shuffle(rich)
    rng.shuffle(poor)
    anchors = (rich + poor)[: cfg.n_anchors]

    # ---- 2. 实体集：锚点 + 一跳邻居 + 并发症的一跳邻居
    entities: set[str] = set(anchors)
    comp_nodes: list[str] = []
    for a in anchors:
        for r, t in adj.get(a, ()):
            entities.add(t)
            if r == "has_complication":
                comp_nodes.append(t)
    for c in comp_nodes:
        for _, t in adj.get(c, ()):
            entities.add(t)

    # ---- 3. 按病种关系配额保留正向边
    quota = {
        "has_symptom": cfg.max_symptoms,
        "treated_by": cfg.max_drugs,
        "needs_exam": cfg.max_exams,
        "belongs_to": cfg.max_depts,
        "has_complication": cfg.max_complications,
    }
    forward: list[tuple[str, str, str]] = []
    capped_instances = 0
    for h in sorted(entities):
        if split_id(h)[0] is not EType.DISEASE:
            continue
        by_rel: dict[str, list[str]] = defaultdict(list)
        for r, t in adj.get(h, ()):
            if t in entities:
                by_rel[r].append(t)
        for r, ts in by_rel.items():
            ts = sorted(set(ts))
            q = quota.get(r)
            if q is not None and len(ts) > q:
                capped_instances += 1
                ts = rng.sample(ts, q)
            forward.extend((h, r, t) for t in ts)

    # ---- 4. 逆关系只从保留的正向边派生，保证双向一致
    rev = {v: k for k, v in INVERSE_OF.items()}
    inverse = [(t, rev[r], h) for h, r, t in forward if r in rev]
    sub = sorted(set(forward) | set(inverse))

    # ---- 5. 全局出度截断（症状枢纽的 symptom_of 等），并同步丢弃反向边
    out_adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for h, r, t in sub:
        out_adj[h].append((r, t))
    drop: set[tuple[str, str, str]] = set()
    for h, edges in out_adj.items():
        if len(edges) <= cfg.max_out_degree:
            continue
        keep = sorted(edges, key=lambda rt: (KEEP_PRIORITY.get(rt[0], 99), rt[1]))
        for r, t in keep[cfg.max_out_degree :]:
            drop.add((h, r, t))
            if r in rev:
                drop.add((t, rev[r], h))
    sub = [t for t in sub if t not in drop]

    stats = {
        "anchors_used": len(anchors),
        "anchors_with_complication": sum(
            1 for a in anchors if any(r == "has_complication" for r, _ in adj.get(a, ()))
        ),
        "entities_in_scope": len(entities),
        "forward_edges": len(forward),
        "inverse_edges": len(inverse),
        "capped_relation_instances": capped_instances,
        "globally_truncated_edges": len(drop),
        "quota": quota,
    }
    return sub, stats


def prune_components(
    triples: list[tuple[str, str, str]], min_size: int
) -> tuple[list[tuple[str, str, str]], dict]:
    """丢弃过小的连通分量。"""
    und = defaultdict(set)
    for h, _, t in triples:
        und[h].add(t)
        und[t].add(h)

    seen: set[str] = set()
    drop: set[str] = set()
    sizes: list[int] = []
    for node in sorted(und):
        if node in seen:
            continue
        comp = set()
        q = deque([node])
        seen.add(node)
        while q:
            cur = q.popleft()
            comp.add(cur)
            for nb in und[cur]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        sizes.append(len(comp))
        if len(comp) < min_size:
            drop |= comp

    kept = [t for t in triples if t[0] not in drop and t[2] not in drop]
    return kept, {
        "components": len(sizes),
        "largest_component": max(sizes) if sizes else 0,
        "dropped_components": sum(1 for s in sizes if s < min_size),
        "dropped_entities": len(drop),
    }


# ---------------------------------------------------------------- 合成边

# 源数据没有副作用 / 禁忌字段，按「就近派生」规则合成，避免纯随机造成语义断裂。
# 合成边全部登记在 data/processed/synthetic_edges.json，报告里与真实边分开统计。
SYNTHETIC_RULES = {
    "has_side_effect": "从图谱症状中均匀采样，排除该药所治疾病的症状（每药至多 2 条）",
    "contraindication": "取该药所治疾病的并发症，作为该药的禁忌症（每药至多 1 条）",
}


def augment_synthetic(
    triples: list[tuple[str, str, str]], cfg: BuildConfig
) -> tuple[list[tuple[str, str, str]], dict]:
    """按规则合成 副作用 / 禁忌症 边。

    副作用为什么不用「所治疾病的症状」派生：那样会与「并发症的症状」完全重合，
    3E 题（疾病→并发症→药物→副作用）的答案就退化成了 2B 题（疾病→并发症→症状）的答案，
    等于白加一条关系。改为从全图症状里采样并排除所治疾病的症状，答案才有多样性。

    确定性：同一 seed + 同一输入 → 同一结果，保证指标可复算。
    """
    rel_map: dict[str, dict[str, set[str]]] = {}
    for h, r, t in triples:
        rel_map.setdefault(r, {}).setdefault(h, set()).add(t)

    drug_to_diseases = rel_map.get("drug_for", {})
    disease_to_symptoms = rel_map.get("has_symptom", {})
    disease_to_complications = rel_map.get("has_complication", {})
    all_symptoms = sorted({t for _, heads in disease_to_symptoms.items() for t in heads})

    rng = random.Random(cfg.seed ^ 0x9E3779B9)
    side: set[tuple[str, str, str]] = set()
    contra: set[tuple[str, str, str]] = set()

    for drug in sorted(drug_to_diseases):
        diseases = sorted(drug_to_diseases[drug])

        treated_symptoms: set[str] = set()
        for d in diseases:
            treated_symptoms |= disease_to_symptoms.get(d, set())
        cand_sym = [s for s in all_symptoms if s not in treated_symptoms]
        if cand_sym:
            k = min(cfg.synthetic_side_effects, len(cand_sym))
            for s in rng.sample(cand_sym, k):
                side.add((drug, "has_side_effect", s))

        cand_dis: set[str] = set()
        for d in diseases:
            cand_dis |= disease_to_complications.get(d, set())
        cand_dis -= set(diseases)  # 不把「本药主治的病」列为禁忌
        if cand_dis:
            k = min(cfg.synthetic_contraindications, len(cand_dis))
            for c in rng.sample(sorted(cand_dis), k):
                contra.add((drug, "contraindication", c))

    existing = set(triples)
    merged = sorted(existing | side | contra)
    report = {
        "rules": SYNTHETIC_RULES,
        "side_effect_edges": len(side),
        "contraindication_edges": len(contra),
        "added": len(merged) - len(existing),
        "distinct_side_effect_targets": len({t for _, _, t in side}),
        "drugs_with_side_effect": len({h for h, _, _ in side}),
        "drugs_with_contraindication": len({h for h, _, _ in contra}),
    }
    return merged, report


# ---------------------------------------------------------------- 统计


def percentiles(values: list[int], ps: tuple[float, ...] = (50, 90, 95, 99)) -> dict[str, float]:
    if not values:
        return {}
    vals = sorted(values)
    out = {}
    for p in ps:
        idx = min(len(vals) - 1, max(0, int(round(p / 100.0 * (len(vals) - 1)))))
        out[f"p{int(p)}"] = vals[idx]
    return out


def compute_stats(
    triples: list[tuple[str, str, str]],
    upstream: dict,
) -> dict:
    out_deg: Counter[str] = Counter()
    in_deg: Counter[str] = Counter()
    rel_counter: Counter[str] = Counter()
    for h, r, t in triples:
        out_deg[h] += 1
        in_deg[t] += 1
        rel_counter[r] += 1

    entities = sorted(set(out_deg) | set(in_deg))
    by_type: Counter[str] = Counter()
    for e in entities:
        etype, _ = split_id(e)
        by_type[etype.value] += 1

    total_deg = {e: out_deg[e] + in_deg[e] for e in entities}
    deg_values = list(total_deg.values())

    disease_out = [out_deg[e] for e in entities if split_id(e)[0] is EType.DISEASE]
    mean_out_disease = statistics.fmean(out_deg[e] for e in entities if split_id(e)[0] is EType.DISEASE) if disease_out else 0.0

    top_hubs = sorted(total_deg.items(), key=lambda kv: (-kv[1], kv[0]))[:10]

    return {
        "entities": {
            "total": len(entities),
            "by_type": dict(sorted(by_type.items())),
        },
        "triples": {
            "total": len(triples),
            "by_relation": dict(sorted(rel_counter.items())),
        },
        "degree": {
            "mean": round(statistics.fmean(deg_values), 3) if deg_values else 0,
            "max": max(deg_values) if deg_values else 0,
            **percentiles(deg_values),
            "mean_out_degree_disease": round(mean_out_disease, 3),
            "top_hubs": [
                {"entity": e, "type": split_id(e)[0].value, "name": split_id(e)[1], "degree": d}
                for e, d in top_hubs
            ],
        },
        "branching": {
            "mean_out_degree_all": round(statistics.fmean(out_deg[e] for e in entities), 3) if entities else 0,
            "mean_out_degree_disease": round(mean_out_disease, 3),
            "estimated_bfs_leaves_depth4": int(mean_out_disease**4) if mean_out_disease else 0,
        },
        "upstream": upstream,
    }


# ---------------------------------------------------------------- 落盘


def _relpath(p: Path) -> str:
    """相对仓库根的展示路径；不在仓库内则返回绝对路径（测试用临时目录会走到这里）。"""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(Path(p).resolve())


def write_outputs(
    triples: list[tuple[str, str, str]],
    stats: dict,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    entities = sorted({h for h, _, _ in triples} | {t for _, _, t in triples})
    out_deg: Counter[str] = Counter(h for h, _, _ in triples)
    in_deg: Counter[str] = Counter(t for _, _, t in triples)

    ent_path = out_dir / "entities.jsonl"
    with ent_path.open("w", encoding="utf-8", newline="\n") as f:
        for e in entities:
            etype, name = split_id(e)
            f.write(
                json.dumps(
                    {
                        "id": e,
                        "name": name,
                        "type": etype.value,
                        "out_degree": out_deg[e],
                        "in_degree": in_deg[e],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    kg_path = out_dir / "kg.jsonl"
    with kg_path.open("w", encoding="utf-8", newline="\n") as f:
        for h, r, t in triples:
            f.write(json.dumps({"head": h, "relation": r, "tail": t}, ensure_ascii=False) + "\n")

    (out_dir / "schema.json").write_text(
        json.dumps(schema_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    synth_edges = [
        {"head": h, "relation": r, "tail": t} for h, r, t in triples if RELATIONS[r].synthetic
    ]
    (out_dir / "synthetic_edges.json").write_text(
        json.dumps(
            {
                "count": len(synth_edges),
                "rules": SYNTHETIC_RULES,
                "edges": synth_edges,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    stats = dict(stats)
    stats["files"] = {
        "kg": _relpath(kg_path),
        "entities": _relpath(ent_path),
        "kg_lines": len(triples),
        "entity_lines": len(entities),
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def build(cfg: BuildConfig) -> dict:
    records, total = load_records(cfg.raw_path)
    raw_stats = {
        "records_total": total,
        "records_with_name": len(records),
        "field_nonempty": {
            f: sum(1 for r in records if clean_list(r.get(f))) for f in FIELD_TO_RELATION
        },
        "field_items_raw": {
            f: sum(len(r.get(f) or []) if isinstance(r.get(f), list) else 0 for r in records)
            for f in FIELD_TO_RELATION
        },
        "field_items_clean": {
            f: sum(len(clean_list(r.get(f))) for r in records) for f in FIELD_TO_RELATION
        },
    }

    name_types, type_stats = assign_types(records)
    full_triples, trip_stats = build_triples(records, name_types)
    sub_triples, sub_stats = select_subgraph(full_triples, cfg)
    final_triples, comp_stats = prune_components(sub_triples, cfg.min_component)
    final_triples, synth_stats = augment_synthetic(final_triples, cfg)

    for h, r, t in final_triples:
        check_triple(h, r, t)

    upstream = {
        "raw": raw_stats,
        "types": type_stats,
        "triples_full": trip_stats,
        "subgraph": sub_stats,
        "components": comp_stats,
        "synthetic": synth_stats,
        "full_graph": {
            "distinct_names": len(name_types),
            "typed_entities": sum(len(v) for v in name_types.values()),
            "triples": len(full_triples),
        },
        "config": {
            "seed": cfg.seed,
            "n_anchors": cfg.n_anchors,
            "max_symptoms": cfg.max_symptoms,
            "max_drugs": cfg.max_drugs,
            "max_exams": cfg.max_exams,
            "max_depts": cfg.max_depts,
            "max_complications": cfg.max_complications,
            "max_out_degree": cfg.max_out_degree,
            "min_component": cfg.min_component,
            "synthetic_side_effects": cfg.synthetic_side_effects,
            "synthetic_contraindications": cfg.synthetic_contraindications,
        },
    }
    stats = compute_stats(final_triples, upstream)
    return write_outputs(final_triples, stats, cfg.out_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="default")
    ap.add_argument("--raw", default=str(DEFAULT_RAW))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--anchors", type=int, default=700)
    ap.add_argument("--max-degree", type=int, default=150)
    args = ap.parse_args()

    cfg = BuildConfig(raw_path=Path(args.raw), out_dir=Path(args.out), n_anchors=args.anchors, max_out_degree=args.max_degree)
    stats = build(cfg)
    print(json.dumps(stats, ensure_ascii=False, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
