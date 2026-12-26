import re

_PUNC = re.compile(r"[^a-z0-9]+")


def norm(s):
    return " " + _PUNC.sub(" ", s.lower()).strip() + " "


def link(kg, question, max_mentions=3, max_ids_per_name=2):
    """把问题里的实体名匹配到 KG（整词、最长优先、去嵌套）。"""
    q = norm(question)
    hits = {}
    for name, ids in kg.name2ids.items():
        if not name:
            continue
        nl = norm(name)
        if len(nl.strip()) < 3:
            continue
        if nl in q:
            hits[name] = ids
    names = sorted(hits, key=lambda n: -len(norm(n)))
    kept = []
    for n in names:
        nn = norm(n)
        if any(nn != norm(k) and nn in norm(k) for k in kept):
            continue
        kept.append(n)
        if len(kept) >= max_mentions:
            break
    out = []
    for n in kept:
        for eid in hits[n][:max_ids_per_name]:
            out.append({"entity": eid, "name": n, "concepts": kg.concept_names(eid)})
    return out


def link_with_fallback(kg, question, max_mentions=3):
    """先走规则链接；没链接上就请 LLM 说出问题里的实体名，再做精确/模糊匹配。"""
    ents = link(kg, question, max_mentions=max_mentions)
    if ents:
        return ents, "rule"
    from difflib import get_close_matches

    from .llm import chat_json

    obj = chat_json(
        f"问题: {question}\n"
        "请找出这个问题里提到的、最可能作为知识图谱查询起点的实体名称（用英文原名），只输出 JSON：{\"entity\": \"实体名\"}",
        system="只输出 JSON。",
    )
    guess = (obj.get("entity") or "").strip()
    if not guess:
        return [], "llm_empty"
    g = norm(guess).strip()
    for name, ids in kg.name2ids.items():
        if norm(name).strip() == g:
            return [{"entity": ids[0], "name": name, "concepts": kg.concept_names(ids[0])}], "llm_exact"
    close = get_close_matches(guess, list(kg.name2ids), n=1, cutoff=0.75)
    if close:
        name = close[0]
        eid = kg.name2ids[name][0]
        return [{"entity": eid, "name": name, "concepts": kg.concept_names(eid)}], "llm_fuzzy"
    return [], "llm_miss"
