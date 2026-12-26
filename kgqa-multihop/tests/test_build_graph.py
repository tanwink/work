"""图谱构建单元测试：用 4 条合成疾病记录覆盖锚点、配额、逆关系与确定性。"""

import json
from collections import Counter
from pathlib import Path

from src.kg.build_graph import BuildConfig, build
from src.kg.schema import check_triple

FIXTURE = [
    {
        "name": "甲病",
        "symptom": ["发热", "咳嗽", "头痛", "乏力", "盗汗"],
        "recommand_drug": ["A药", "B药", "C药", "D药"],
        "acompany": ["乙病"],
        "cure_department": ["内科", "呼吸内科"],
        "check": ["血常规", "胸片", "CT"],
    },
    {
        "name": "乙病",
        "symptom": ["发热", "关节痛"],
        "recommand_drug": ["A药", "E药"],
        "acompany": ["丙病"],
        "cure_department": ["风湿科"],
        "check": ["血常规"],
    },
    {
        "name": "丙病",
        "symptom": ["水肿", "发热"],
        "recommand_drug": ["B药"],
        "acompany": [],
        "cure_department": ["肾内科"],
        "check": ["尿常规"],
    },
    {
        "name": "丁病",
        "symptom": ["头痛"],
        "recommand_drug": [],
        "acompany": [],
        "cure_department": ["神经内科"],
        "check": [],
    },
]


def write_fixture(work: Path) -> Path:
    p = work / "raw.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for rec in FIXTURE:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p


def load_out(out_dir: Path):
    triples = [json.loads(l) for l in (out_dir / "kg.jsonl").open(encoding="utf-8")]
    entities = [json.loads(l) for l in (out_dir / "entities.jsonl").open(encoding="utf-8")]
    stats = json.loads((out_dir / "stats.json").read_text(encoding="utf-8"))
    return triples, entities, stats


def test_build_produces_valid_triples(tmp_work):
    cfg = BuildConfig(raw_path=write_fixture(tmp_work), out_dir=tmp_work / "out", n_anchors=10)
    build(cfg)
    triples, entities, _ = load_out(cfg.out_dir)

    assert triples, "应产出三元组"
    for t in triples:
        check_triple(t["head"], t["relation"], t["tail"])

    ids = {e["id"] for e in entities}
    for t in triples:
        assert t["head"] in ids and t["tail"] in ids


def test_inverse_relations_are_symmetric(tmp_work):
    cfg = BuildConfig(raw_path=write_fixture(tmp_work), out_dir=tmp_work / "out", n_anchors=10)
    build(cfg)
    triples, _, _ = load_out(cfg.out_dir)
    s = {(t["head"], t["relation"], t["tail"]) for t in triples}

    for h, r, t in list(s):
        if r == "has_symptom":
            assert (t, "symptom_of", h) in s
        if r == "treated_by":
            assert (t, "drug_for", h) in s
        if r in ("symptom_of", "drug_for"):
            back = "has_symptom" if r == "symptom_of" else "treated_by"
            assert (t, back, h) in s


def test_quota_limits_edges(tmp_work):
    cfg = BuildConfig(
        raw_path=write_fixture(tmp_work),
        out_dir=tmp_work / "out",
        n_anchors=10,
        max_symptoms=2,
        max_drugs=1,
        max_exams=1,
        max_depts=1,
    )
    build(cfg)
    triples, _, _ = load_out(cfg.out_dir)

    per_disease = Counter(t["head"] for t in triples if t["relation"] == "has_symptom")
    assert per_disease, "应有症状边"
    assert max(per_disease.values()) <= 2


def test_isolated_disease_is_pruned_and_anchor_count_correct(tmp_work):
    """丁病只有 1 个症状、无药物，且与其他病无连接：既不能当锚点，也会作为孤立分量被剪掉。

    甲/乙/丙 都满足「症状 >= 2 且 有推荐药」，故锚点应为 3 个。
    """
    cfg = BuildConfig(raw_path=write_fixture(tmp_work), out_dir=tmp_work / "out", n_anchors=10)
    build(cfg)
    _, entities, stats = load_out(cfg.out_dir)
    names = {e["name"] for e in entities}
    assert "丁病" not in names, "孤立病种应被连通分量剪枝丢弃"
    assert {"甲病", "乙病", "丙病"} <= names
    assert stats["upstream"]["subgraph"]["anchors_used"] == 3


def test_build_is_deterministic(tmp_work):
    raw = write_fixture(tmp_work)
    a = BuildConfig(raw_path=raw, out_dir=tmp_work / "a", n_anchors=10, seed=7)
    b = BuildConfig(raw_path=raw, out_dir=tmp_work / "b", n_anchors=10, seed=7)
    build(a)
    build(b)
    assert (tmp_work / "a" / "kg.jsonl").read_text(encoding="utf-8") == (
        tmp_work / "b" / "kg.jsonl"
    ).read_text(encoding="utf-8")


def test_stats_contain_required_keys(tmp_work):
    cfg = BuildConfig(raw_path=write_fixture(tmp_work), out_dir=tmp_work / "out", n_anchors=10)
    build(cfg)
    _, _, stats = load_out(cfg.out_dir)
    for key in ("entities", "triples", "degree", "branching", "upstream"):
        assert key in stats
    assert stats["entities"]["total"] > 0
    assert stats["branching"]["mean_out_degree_disease"] > 0
    assert "quota" in stats["upstream"]["subgraph"]
    assert "synthetic" in stats["upstream"]


def test_synthetic_edges_generated(tmp_work):
    cfg = BuildConfig(raw_path=write_fixture(tmp_work), out_dir=tmp_work / "out", n_anchors=10)
    build(cfg)
    triples, _, stats = load_out(cfg.out_dir)
    synth = [t for t in triples if t["relation"] in ("has_side_effect", "contraindication")]
    assert synth, "应生成合成边（副作用 / 禁忌症）"
    assert stats["upstream"]["synthetic"]["added"] == len(synth)


def test_synthetic_edges_follow_rules(tmp_work):
    """副作用必须取图中的症状、且不是该药所治疾病的症状；
    禁忌必须是所治疾病的并发症，且不能是本药主治的病。"""
    cfg = BuildConfig(raw_path=write_fixture(tmp_work), out_dir=tmp_work / "out", n_anchors=10)
    build(cfg)
    triples, _, _ = load_out(cfg.out_dir)

    treats: dict[str, set[str]] = {}
    symptoms: dict[str, set[str]] = {}
    comps: dict[str, set[str]] = {}
    all_symptoms: set[str] = set()
    for t in triples:
        if t["relation"] == "drug_for":
            treats.setdefault(t["head"], set()).add(t["tail"])
        elif t["relation"] == "has_symptom":
            symptoms.setdefault(t["head"], set()).add(t["tail"])
            all_symptoms.add(t["tail"])
        elif t["relation"] == "has_complication":
            comps.setdefault(t["head"], set()).add(t["tail"])

    checked = 0
    for t in triples:
        drug = t["head"]
        if t["relation"] == "has_side_effect":
            assert t["tail"] in all_symptoms, f"副作用必须是图中的症状: {t}"
            treated_sym: set[str] = set()
            for d in treats.get(drug, ()):
                treated_sym |= symptoms.get(d, set())
            assert t["tail"] not in treated_sym, f"副作用不应是所治疾病的症状: {t}"
            checked += 1
        elif t["relation"] == "contraindication":
            allowed = set()
            for d in treats.get(drug, ()):
                allowed |= comps.get(d, set())
            assert t["tail"] in allowed, f"禁忌不是所治疾病的并发症: {t}"
            assert t["tail"] not in treats.get(drug, set()), f"禁忌不能是本药主治的病: {t}"
            checked += 1
    assert checked > 0
