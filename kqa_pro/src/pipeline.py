from .kg import KG
from .linking import link_with_fallback
from .llm import chat_json
from .search import Searcher


def estimate_hops(question: str) -> int:
    obj = chat_json(
        f"问题: {question}\n为了在实体关系图上回答这个问题，需要沿「实体-关系」走几跳？只输出 JSON：{{\"hops\": 1}}（取值 1 或 2）",
        system="只输出 JSON。",
        max_tokens=50,
    )
    try:
        h = int(obj.get("hops") or 1)
    except (TypeError, ValueError):
        h = 1
    return max(1, min(h, 2))


def answer(kg: KG, question: str, method: str = "astar", max_depth: int = 2, budget: int = 6):
    ents, link_src = link_with_fallback(kg, question)
    if not ents:
        return {"answer": None, "score": 0.0, "path": [], "starts": [], "note": "no_entity_linked", "link": link_src, "calls": 0}
    starts = [e["entity"] for e in ents][:2]
    hops = estimate_hops(question)
    s = Searcher(kg, question, max_depth=max(1, max_depth), required_hops=hops)
    res = s.astar(starts, budget=budget) if method == "astar" else s.mcts(starts, budget=budget)
    if not res:
        return {"answer": None, "score": 0.0, "path": [], "starts": [kg.name(x) for x in starts], "note": "search_empty", "link": link_src, "calls": s.calls}
    return {
        "answer": res["answer"],
        "entity": res["entity"],
        "score": res["score"],
        "path": res["path"],
        "starts": [kg.name(x) for x in starts],
        "link": link_src,
        "hops": hops,
        "calls": s.calls,
    }
