import heapq
import itertools
import math

from .llm import chat_json

SYS = "你是知识图谱路径搜索的向导，只输出 JSON，不要多余文字。"


def _to_int_list(x):
    out = []
    if isinstance(x, list):
        for i in x:
            try:
                out.append(int(i))
            except (TypeError, ValueError):
                pass
    return out


def select_relations(question, entity_name, opts):
    lines = "\n".join(f"- {o['predicate']} | {o['direction']} | {o['count']}" for o in opts)
    prompt = (
        f"问题: {question}\n"
        f"当前位于知识图谱实体「{entity_name}」，可走的关系如下（关系名 | 方向 | 邻居数）：\n{lines}\n\n"
        "请选出最可能通往答案的 1-2 条关系，并给「当前实体是否在正确路径上」打 0-10 分。\n"
        '只输出 JSON：{"relations":[{"predicate":"...","direction":"forward/backward","score":0-10}],"node_score":0-10}'
    )
    return chat_json(prompt, system=SYS)


def rank_candidates(question, entity_name, predicate, direction, cand_names):
    lines = "\n".join(f"{i}. {n}" for i, n in enumerate(cand_names))
    prompt = (
        f"问题: {question}\n"
        f"站在实体「{entity_name}」，沿关系「{predicate} ({direction})」到达以下候选：\n{lines}\n\n"
        "任务：判断问题问的是不是已经可以直接用某个候选作最终答案，还是还要再走一跳。\n"
        "只选 1 个候选（pick 只能是一个数字）。\n"
        "score 含义（严格区分，不要都给高分）：10=就是最终答案；5-8=还要继续走的中间跳；0-3=基本无关。\n"
        '只输出 JSON：{"pick": 0, "score": 0-10, "is_answer": true/false}'
    )
    return chat_json(prompt, system=SYS)


class Searcher:
    def __init__(self, kg, question, max_depth=2, max_children=20, top_rel=2, required_hops=1):
        self.kg = kg
        self.question = question
        self.max_depth = max_depth
        self.required_hops = required_hops
        self.max_children = max_children
        self.top_rel = top_rel
        self.cache = {}
        self.calls = 0

    def expand(self, eid, exclude=()):
        if eid not in self.cache:
            self.cache[eid] = self._expand_raw(eid)
        return [c for c in self.cache[eid] if c["entity"] not in exclude]

    def _expand_raw(self, eid):
        opts = self.kg.relation_options(eid)
        if not opts:
            return []
        self.calls += 1
        sel = select_relations(self.question, self.kg.name(eid), opts)
        valid = {(o["predicate"], o["direction"]) for o in opts}
        chosen = []
        for r in sel.get("relations") or []:
            if isinstance(r, dict) and (r.get("predicate"), r.get("direction")) in valid:
                chosen.append(r)
        chosen = chosen[: self.top_rel]
        if not chosen:
            chosen = [{"predicate": opts[0]["predicate"], "direction": opts[0]["direction"], "score": 0}]
        out = []
        for r in chosen:
            nbrs = self.kg.neighbors(eid, r["predicate"], r["direction"], self.max_children)
            if not nbrs:
                continue
            names = [self.kg.name(x) for x in nbrs]
            self.calls += 1
            rank = rank_candidates(self.question, self.kg.name(eid), r["predicate"], r["direction"], names)
            picks = _to_int_list(rank.get("picks") or rank.get("pick"))[:1]
            try:
                score = float(rank.get("score") or 0)
            except (TypeError, ValueError):
                score = 0.0
            is_answer = bool(rank.get("is_answer"))
            if not picks:
                picks = [0]
            for i in picks:
                if i < len(nbrs):
                    out.append(
                        {
                            "entity": nbrs[i],
                            "score": score,
                            "predicate": r["predicate"],
                            "direction": r["direction"],
                            "from": eid,
                            "is_answer": is_answer,
                        }
                    )
        return out

    def astar(self, starts, budget=6):
        heap = []
        ctr = itertools.count()
        for s in starts:
            heapq.heappush(heap, (0.0, next(ctr), s, [], [s]))
        expanded = set()
        best = None
        while heap and len(expanded) < budget:
            _, _, eid, path, chain = heapq.heappop(heap)
            if eid in expanded:
                continue
            expanded.add(eid)
            if len(path) >= self.max_depth:
                continue
            for ch in self.expand(eid, exclude=set(chain)):
                np = path + [(ch["predicate"], ch["direction"])]
                cand = {
                    "entity": ch["entity"],
                    "answer": self.kg.name(ch["entity"]),
                    "score": ch["score"],
                    "path": np,
                    "from": eid,
                    "is_answer": bool(ch.get("is_answer")),
                }
                cand["qualified"] = len(np) >= self.required_hops
                key = (cand["qualified"], cand["is_answer"], cand["score"], len(np))
                if best is None or key > (best.get("qualified", False), best.get("is_answer", False), best["score"], len(best["path"])):
                    best = cand
                h = max(0.0, min(1.0, ch["score"] / 10.0))
                f = len(np) + (1.0 - h) * 1.5
                heapq.heappush(heap, (f, next(ctr), ch["entity"], np, chain + [ch["entity"]]))
        return best

    def mcts(self, starts, budget=6, c_uct=1.2):
        root = {"eid": None, "path": [], "score": 0.0, "visits": 0, "value": 0.0, "children": [], "expanded": False}
        for s in starts:
            root["children"].append(
                {"eid": s, "path": [], "chain": [s], "score": 0.0, "visits": 1, "value": 0.0, "children": [], "expanded": False}
            )
        all_nodes = list(root["children"])
        spent = 0
        while spent < budget and any(not c["expanded"] and len(c["path"]) < self.max_depth for c in all_nodes):
            node = root
            trail = [root]
            while node["expanded"] and node["children"]:
                node = max(
                    node["children"],
                    key=lambda c: c["value"] + c_uct * math.sqrt(math.log(node["visits"] + 1) / (c["visits"] + 1e-6)),
                )
                trail.append(node)
            if not node["expanded"] and len(node["path"]) < self.max_depth and node["eid"] is not None:
                kids = self.expand(node["eid"], exclude=set(node["chain"]))
                spent += 1
                for ch in kids:
                    np = node["path"] + [(ch["predicate"], ch["direction"])]
                    kid = {
                        "eid": ch["entity"],
                        "path": np,
                        "chain": node["chain"] + [ch["entity"]],
                        "score": ch["score"],
                        "is_answer": bool(ch.get("is_answer")),
                        "visits": 1,
                        "value": ch["score"],
                        "children": [],
                        "expanded": False,
                    }
                    node["children"].append(kid)
                    all_nodes.append(kid)
                node["expanded"] = True
            leaf_value = node["score"]
            node["visits"] += 1
            for n in trail:
                n["visits"] += 1
                n["value"] = max(n["value"], leaf_value) if n is not root else leaf_value
        cands = [n for n in all_nodes if n["eid"] is not None and n["path"]]
        if not cands:
            return None
        best = max(cands, key=lambda n: (n.get("is_answer", False), n["score"], -len(n["path"]), -n["visits"]))
        return {"entity": best["eid"], "answer": self.kg.name(best["eid"]), "score": best["score"], "path": best["path"]}
