"""schema 单元测试。"""

import pytest

from src.kg.schema import (
    EType,
    SchemaError,
    check_triple,
    clean_list,
    entity_id,
    normalize_name,
    schema_dict,
    split_id,
)


class TestNormalizeName:
    def test_strips_whitespace_and_punct(self):
        assert normalize_name("  高血压； ") == "高血压"

    def test_fullwidth_to_halfwidth(self):
        assert normalize_name("ＣＴ检查") == "CT检查"

    @pytest.mark.parametrize("raw", ["", "   ", "无", "不详", "暂无", "未知", "-"])
    def test_rejects_noise(self, raw):
        assert normalize_name(raw) is None

    @pytest.mark.parametrize("raw", ["驻站医", "衣玉品", "医师"])
    def test_rejects_manual_blacklist(self, raw):
        assert normalize_name(raw) is None

    def test_rejects_sentence_fragment(self):
        assert normalize_name("患者出现发热伴咳嗽。") is None

    def test_rejects_truncated_parenthesis(self):
        assert normalize_name("Todd瘫痪(") is None
        assert normalize_name("某某(未闭合") is None

    def test_keeps_balanced_parenthesis(self):
        assert normalize_name("核磁共振成像(MRI)") == "核磁共振成像(MRI)"

    def test_rejects_overlong(self):
        assert normalize_name("症" * 40) is None

    def test_rejects_non_string(self):
        assert normalize_name(None) is None
        assert normalize_name(123) is None


class TestCleanList:
    def test_dedup_and_order(self):
        assert clean_list(["发热", "咳嗽", "发热", " 咳嗽 ", "无"]) == ["发热", "咳嗽"]

    def test_accepts_string(self):
        assert clean_list("发热") == ["发热"]

    def test_handles_none_and_non_list(self):
        assert clean_list(None) == []
        assert clean_list(42) == []


class TestEntityId:
    def test_roundtrip(self):
        eid = entity_id("高血压", EType.DISEASE)
        assert eid == "Disease:高血压"
        assert split_id(eid) == (EType.DISEASE, "高血压")

    def test_split_id_keeps_colon_in_name(self):
        etype, name = split_id("Symptom:Q-T间期延长")
        assert etype is EType.SYMPTOM
        assert name == "Q-T间期延长"


class TestCheckTriple:
    def test_accepts_valid(self):
        check_triple("Disease:高血压", "has_complication", "Disease:冠心病")

    def test_rejects_unknown_relation(self):
        with pytest.raises(SchemaError):
            check_triple("Disease:高血压", "causes", "Disease:冠心病")

    def test_rejects_wrong_head_type(self):
        with pytest.raises(SchemaError):
            check_triple("Symptom:头晕", "has_symptom", "Symptom:头痛")

    def test_rejects_wrong_tail_type(self):
        with pytest.raises(SchemaError):
            check_triple("Disease:高血压", "has_symptom", "Drug:硝苯地平")

    def test_rejects_self_loop(self):
        with pytest.raises(SchemaError):
            check_triple("Disease:高血压", "has_complication", "Disease:高血压")


class TestSchemaDict:
    def test_shape(self):
        d = schema_dict()
        assert d["schema_version"] == "1.1"
        assert len(d["entity_types"]) == 5
        assert len(d["relations"]) == 9
        names = {r["name"] for r in d["relations"]}
        assert names == {
            "has_symptom",
            "treated_by",
            "has_complication",
            "belongs_to",
            "needs_exam",
            "symptom_of",
            "drug_for",
            "has_side_effect",
            "contraindication",
        }

    def test_synthetic_relations_are_flagged(self):
        d = schema_dict()
        rels = {r["name"]: r for r in d["relations"]}
        assert rels["has_side_effect"]["synthetic"] is True
        assert rels["contraindication"]["synthetic"] is True
        assert rels["has_symptom"]["synthetic"] is False
        assert rels["symptom_of"]["derived"] is True

    def test_inverse_pairs_are_consistent(self):
        d = schema_dict()
        rels = {r["name"]: r for r in d["relations"]}
        for inverse, forward in d["inverse_of"].items():
            assert rels[inverse]["head"] == rels[forward]["tail"]
            assert rels[inverse]["tail"] == rels[forward]["head"]
