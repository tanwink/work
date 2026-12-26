"""知识图谱 schema v1.0（定稿）。

实体 5 类、关系 7 种（5 条原始关系 + 2 条为多跳可达性引入的逆关系）。
本模块只做「定义 + 清洗 + 校验」，不做 IO。

与开发文档 §3.1 的差异及原因：
- 文档设计 7 类实体，数据源（QASystemOnMedicalKG）实际只提供 5 类，
  BodyPart / Population 无可靠来源，v1.0 删除，避免伪造关系。
- 新增 symptom_of / drug_for 两条逆关系：没有它们，以「症状」「药物」为主题的
  问题在图上没有出边，搜索根本无法展开；同时把 4 跳路径从「必须是两级并发症链」
  放宽到「疾病-并发症-药物-适应症」，使 4 跳题量可满足 90 条的目标。
- 字段名按原始数据：symptom / recommand_drug / acompany / cure_department / check。
  原始数据另有 drug_detail（16 万条含厂商的品牌名）、category、cure_way 等字段，
  v1.0 不使用：品牌名会污染药物实体，category 与 cure_department 高度冗余。
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, asdict
from enum import Enum

SCHEMA_VERSION = "1.1"


class EType(str, Enum):
    DISEASE = "Disease"
    SYMPTOM = "Symptom"
    DRUG = "Drug"
    DEPARTMENT = "Department"
    EXAMINATION = "Examination"


# 类型冲突时的优先级：同一名称出现在多个类型的字段里时，取靠前的类型。
TYPE_PRIORITY = [
    EType.DISEASE,
    EType.DRUG,
    EType.SYMPTOM,
    EType.DEPARTMENT,
    EType.EXAMINATION,
]


@dataclass(frozen=True)
class Relation:
    name: str
    head: EType
    tail: EType
    source_field: str  # 原始数据中对应的字段；合成关系为 "synthetic"
    label: str  # 中文名，用于问题模板与可视化
    derived: bool = False  # True = 由逆关系生成
    synthetic: bool = False  # True = 源数据无此关系，按规则合成（见 build_graph.augment_synthetic）


RELATIONS: dict[str, Relation] = {
    "has_symptom": Relation("has_symptom", EType.DISEASE, EType.SYMPTOM, "symptom", "症状"),
    "treated_by": Relation("treated_by", EType.DISEASE, EType.DRUG, "recommand_drug", "常用药"),
    "has_complication": Relation(
        "has_complication", EType.DISEASE, EType.DISEASE, "acompany", "并发症"
    ),
    "belongs_to": Relation(
        "belongs_to", EType.DISEASE, EType.DEPARTMENT, "cure_department", "就诊科室"
    ),
    "needs_exam": Relation("needs_exam", EType.DISEASE, EType.EXAMINATION, "check", "检查项目"),
    # ---- 逆关系（derived）----
    "symptom_of": Relation(
        "symptom_of", EType.SYMPTOM, EType.DISEASE, "symptom", "所属疾病", derived=True
    ),
    "drug_for": Relation("drug_for", EType.DRUG, EType.DISEASE, "recommand_drug", "适应症", derived=True),
    # ---- 合成关系（synthetic）：源数据无此字段，按规则生成，见 build_graph.augment_synthetic ----
    # 禁忌症是模块 4「高风险分支约束」的作用对象；副作用是作业原题 4 跳例子的终点。
    "has_side_effect": Relation(
        "has_side_effect", EType.DRUG, EType.SYMPTOM, "synthetic", "副作用", synthetic=True
    ),
    "contraindication": Relation(
        "contraindication", EType.DRUG, EType.DISEASE, "synthetic", "禁忌症", synthetic=True
    ),
}

# 逆关系 -> 正向关系
INVERSE_OF: dict[str, str] = {
    "symptom_of": "has_symptom",
    "drug_for": "treated_by",
}

# 原始字段 -> (关系名, 目标实体类型)
# 注意：字段名以原始数据为准（QASystemOnMedicalKG 用 symptom / recommand_drug / acompany），
# 不是通用英文复数形式。改动此表必须同步更新 src/kg/loader.py 的 RAW_FIELDS_USED。
FIELD_TO_RELATION: dict[str, tuple[str, EType]] = {
    "symptom": ("has_symptom", EType.SYMPTOM),
    "recommand_drug": ("treated_by", EType.DRUG),
    "acompany": ("has_complication", EType.DISEASE),
    "cure_department": ("belongs_to", EType.DEPARTMENT),
    "check": ("needs_exam", EType.EXAMINATION),
}

# 视为噪声的取值
NOISE_NAMES = {
    "",
    "无",
    "不详",
    "暂无",
    "未知",
    "null",
    "none",
    "nan",
    "-",
    "—",
    "/",
    "其他",
    "其它",
}

# 人工核查发现的数据噪声（人名等混入症状字段），只列高频且会污染搜索的
# 复核方法：按 in_degree 排序人工过一遍前 65 个症状实体（见 docs/data_quality.md）
MANUAL_BLACKLIST = {
    "驻站医",
    "衣玉品",
    "栗东",
    "岳晗",
    "医师",
    "医生",
}

MAX_NAME_LEN = 24
_PUNCT_STRIP = "；;。.,，、 \t\r\n"
_STRONG_SENTENCE = "。！？!?"
_WEAK_SENTENCE = "；;"


class SchemaError(ValueError):
    """三元组违反 schema 约束。"""


def normalize_name(raw: object) -> str | None:
    """清洗单个实体名；返回 None 表示丢弃。"""
    if not isinstance(raw, str):
        return None
    s = unicodedata.normalize("NFKC", raw).strip()
    # 句末标点出现在任何位置都说明是句子片段（先判再剥，否则 "。:" 会被剥掉）
    if any(ch in s for ch in _STRONG_SENTENCE):
        return None
    s = s.strip(_PUNCT_STRIP)
    if not s:
        return None
    if any(ch in s for ch in _WEAK_SENTENCE):
        return None
    if s.lower() in NOISE_NAMES or s in MANUAL_BLACKLIST:
        return None
    if len(s) > MAX_NAME_LEN:
        return None
    # 括号不成对 / 以左括号结尾，说明是被截断的句子片段
    if s.endswith("(") or s.count("(") != s.count(")"):
        return None
    return s


def clean_list(values: object) -> list[str]:
    """清洗一个字段的实体名列表，去重保序。"""
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for v in values:
        name = normalize_name(v)
        if name is None or name in seen:
            continue
        seen.add(name)
        out.append(name)
    return out


def entity_id(name: str, etype: EType) -> str:
    return f"{etype.value}:{name}"


def split_id(eid: str) -> tuple[EType, str]:
    prefix, _, name = eid.partition(":")
    return EType(prefix), name


def check_triple(head: str, relation: str, tail: str) -> None:
    """校验一条三元组。head/tail 为实体 id。"""
    if relation not in RELATIONS:
        raise SchemaError(f"未知关系: {relation}")
    rel = RELATIONS[relation]
    ht, _ = split_id(head)
    tt, _ = split_id(tail)
    if ht is not rel.head:
        raise SchemaError(f"{relation} 的头实体类型应为 {rel.head.value}，实际 {ht.value}: {head}")
    if tt is not rel.tail:
        raise SchemaError(f"{relation} 的尾实体类型应为 {rel.tail.value}，实际 {tt.value}: {tail}")
    if head == tail:
        raise SchemaError(f"自环三元组: {head} -{relation}-> {tail}")


def relation_allowed(ht: EType, relation: str, tt: EType) -> bool:
    rel = RELATIONS.get(relation)
    return bool(rel) and rel.head is ht and rel.tail is tt


def schema_dict() -> dict:
    """导出 schema，写入 data/processed/schema.json。"""
    return {
        "schema_version": SCHEMA_VERSION,
        "entity_types": [
            {"name": t.value, "priority": i} for i, t in enumerate(TYPE_PRIORITY)
        ],
        "relations": [
            {
                **asdict(r),
                "head": r.head.value,
                "tail": r.tail.value,
            }
            for r in RELATIONS.values()
        ],
        "inverse_of": INVERSE_OF,
        "field_to_relation": {
            k: {"relation": v[0], "target_type": v[1].value} for k, v in FIELD_TO_RELATION.items()
        },
        "cleaning": {
            "noise_names": sorted(NOISE_NAMES),
            "manual_blacklist": sorted(MANUAL_BLACKLIST),
            "max_name_len": MAX_NAME_LEN,
            "normalization": "NFKC + strip",
            "drop_rules": [
                "空 / 噪声词 / 人工黑名单",
                "长度 > max_name_len",
                "含句末标点（句子片段）",
                "括号不成对或以左括号结尾（截断片段）",
            ],
        },
    }
