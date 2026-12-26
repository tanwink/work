"""LLM 输出校验：只接受约定 schema，其它一律视为失败并触发回退。

模型可能返回代码块、解释性前后缀、或干脆不输出 JSON，这里统一做宽容提取 + 严格校验。
"""

from __future__ import annotations

import json
import re
from typing import Any

_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> dict | None:
    """从文本里抠出第一个 JSON 对象。"""
    if not text:
        return None
    candidates = _CODE_FENCE.findall(text) + [text]
    for cand in candidates:
        cand = cand.strip()
        start = cand.find("{")
        end = cand.rfind("}")
        if start < 0 or end <= start:
            continue
        try:
            obj = json.loads(cand[start : end + 1])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_legality(text: str) -> dict | None:
    obj = extract_json(text)
    if obj is None or "legal" not in obj:
        return None
    legal = obj["legal"]
    if isinstance(legal, bool):
        legal = int(legal)
    if legal not in (0, 1):
        return None
    reason = str(obj.get("reason", ""))[:120]
    return {"legal": int(legal), "reason": reason}


def parse_score(text: str) -> dict | None:
    obj = extract_json(text)
    if obj is None or "score" not in obj:
        return None
    try:
        score = float(obj["score"])
    except (TypeError, ValueError):
        return None
    if not (0.0 <= score <= 1.0):
        return None
    return {"score": score, "reason": str(obj.get("reason", ""))[:120]}


def parse_explanation(text: str) -> dict | None:
    obj = extract_json(text)
    if obj is None or "explanation" not in obj:
        return None
    exp = str(obj["explanation"]).strip()
    if not exp:
        return None
    return {"explanation": exp[:400]}


PARSERS = {
    "legality": parse_legality,
    "score": parse_score,
    "explain": parse_explanation,
}

FALLBACKS: dict[str, Any] = {
    "legality": {"legal": 1, "reason": "fallback：默认放行"},
    "score": {"score": 0.5, "reason": "fallback：中性分"},
    "explain": {"explanation": ""},
}
