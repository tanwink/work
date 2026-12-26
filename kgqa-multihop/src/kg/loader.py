"""原始记录的读取与解析。

支持两种格式：
1. JSON Lines（每行一个疾病对象）—— QASystemOnMedicalKG 的实际格式；
2. JSON 数组（整个文件是一个 list）。

损坏行会被跳过并计数，而不是让整个流水线崩掉。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

RAW_FIELDS_USED = ("symptom", "recommand_drug", "acompany", "cure_department", "check")


def _looks_like_array(path: Path) -> bool:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        while True:
            ch = f.read(1)
            if not ch:
                return False
            if ch.isspace():
                continue
            return ch == "["


def iter_records(path: Path) -> Iterator[dict]:
    """逐条产出疾病记录 dict。"""
    path = Path(path)
    if _looks_like_array(path):
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, list):
            raise ValueError(f"{path} 顶层不是数组")
        for item in payload:
            if isinstance(item, dict):
                yield item
        return

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def load_records(path: Path) -> tuple[list[dict], int]:
    """返回 (有效记录列表, 记录总数)。记录总数用于统计损坏率。"""
    records: list[dict] = []
    total = 0
    for obj in iter_records(path):
        total += 1
        if obj.get("name"):
            records.append(obj)
    return records, total


def extract_fields(record: dict) -> dict[str, object]:
    """抽取本 schema 用到的 5 个字段。"""
    out: dict[str, object] = {"name": record.get("name")}
    for f in RAW_FIELDS_USED:
        out[f] = record.get(f)
    return out
